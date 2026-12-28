"""深度学习方法（任务书核心）：CNN 训练、评估与实验记录。

支持三种架构（见 src/models.py）：
  --arch mobilenet   MobileNetV3-Small 迁移学习（默认）
  --arch simple_cnn  自行设计的轻量 CNN
  --arch resnet18    ResNet-18 迁移学习

产出（对应任务书 40 分「模型开发与对比实验」）：
  models/cnn_<arch>.pth                 最佳验证集权重（含 arch/classes）
  results/cnn_history.csv               训练损失 / 验证准确率曲线数据
  results/cnn_history.png               训练过程曲线图
  results/confusion_matrix.csv          测试集混淆矩阵
  results/cnn_metrics.json              准确率、单帧推理耗时、模型大小、参数量、分类报告
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import CLASSES, MODEL_DIR, RESULT_DIR
from dataset import HandGestureDataset, collect_samples, split_by_batch
from models import ARCHS, build_model, count_parameters

# 兼容：realtime.py / server.py 通过 from train_cnn import build_model 复用
__all__ = ["build_model", "main"]


def evaluate(model, loader, device, collect=False):
    """返回 (准确率, 平均单帧推理耗时 ms, 预测列表, 真值列表)。"""
    model.eval()
    correct, total = 0, 0
    preds, targets = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += y.size(0)
            if collect:
                preds.extend(pred.cpu().tolist())
                targets.extend(y.cpu().tolist())
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return correct / max(1, total), elapsed_ms / max(1, total), preds, targets


def save_history_plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ep = [r[0] for r in rows]
        fig, ax1 = plt.subplots(figsize=(7, 4))
        ax1.plot(ep, [r[1] for r in rows], "b-o", markersize=3, label="train loss")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("train loss", color="b")
        ax2 = ax1.twinx()
        ax2.plot(ep, [r[2] for r in rows], "r-s", markersize=3, label="val accuracy")
        ax2.set_ylabel("val accuracy", color="r")
        ax1.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return True
    except Exception as e:
        print("[warn] 训练曲线图未生成（可忽略）：", e)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=ARCHS, default="mobilenet")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=8, help="早停耐心轮数")
    ap.add_argument("--no-pretrained", action="store_true", help="不使用 ImageNet 预训练权重")
    ap.add_argument("--no-amp", action="store_true", help="禁用 CUDA 混合精度")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and not args.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    print("device:", device, "| arch:", args.arch, "| AMP:", use_amp)

    samples = collect_samples(classes=CLASSES)
    if len(samples) < 10:
        raise RuntimeError("自建样本不足，请先按 docs/一期类别清单与采集方案.md 采集并标注")
    train, val, test = split_by_batch(samples)
    print("samples: train=%d val=%d test=%d" % (len(train), len(val), len(test)))
    loaders = {
        k: DataLoader(HandGestureDataset(s, train=(k == "train")),
                      batch_size=args.batch_size, shuffle=(k == "train"),
                      num_workers=args.workers)
        for k, s in (("train", train), ("val", val), ("test", test))
    }

    model = build_model(len(CLASSES), pretrained=not args.no_pretrained, arch=args.arch).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = MODEL_DIR / ("cnn_%s.pth" % args.arch)
    best_val, best_epoch, bad = 0.0, 0, 0
    rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * y.size(0)
            n += y.size(0)
        scheduler.step()
        val_acc, _, _, _ = evaluate(model, loaders["val"], device)
        rows.append([epoch, round(loss_sum / max(1, n), 5), round(val_acc, 4)])
        print("epoch %02d train_loss=%.4f val_acc=%.4f" % (epoch, loss_sum / max(1, n), val_acc))
        if val_acc > best_val + 1e-6:
            best_val, best_epoch, bad = val_acc, epoch, 0
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES,
                        "arch": args.arch}, ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop at epoch", epoch)
                break

    with (RESULT_DIR / "cnn_history.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["epoch", "train_loss", "val_accuracy"]] + rows)
    save_history_plot(rows, RESULT_DIR / "cnn_history.png")

    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["state_dict"])
    test_acc, avg_ms, preds, targets = evaluate(model, loaders["test"], device, collect=True)

    # 混淆矩阵与分类报告
    cm, report = None, None
    try:
        from sklearn.metrics import classification_report, confusion_matrix
        cm = confusion_matrix(targets, preds, labels=list(range(len(CLASSES))))
        with (RESULT_DIR / "confusion_matrix.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["实际\\预测"] + list(CLASSES))
            for i, row in enumerate(cm):
                w.writerow([CLASSES[i]] + row.tolist())
        report = classification_report(targets, preds, labels=list(range(len(CLASSES))),
                                       target_names=CLASSES, output_dict=True, zero_division=0)
    except Exception as e:
        print("[warn] 混淆矩阵/分类报告未生成：", e)

    metrics = {
        "method": "CNN (%s)" % args.arch,
        "arch": args.arch,
        "pretrained": not args.no_pretrained,
        "classes": CLASSES,
        "device": str(device),
        "amp": use_amp,
        "train_count": len(train), "val_count": len(val), "test_count": len(test),
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val, 4),
        "test_accuracy": round(test_acc, 4),
        "avg_infer_ms": round(avg_ms, 2),
        "params": count_parameters(model),
        "model_size_kb": round(ckpt.stat().st_size / 1024, 1),
        "classification_report": report,
    }
    (RESULT_DIR / "cnn_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
