"""深度学习方法：MobileNetV3-Small 迁移学习（支持 CUDA 加速）。

输出：
  models/cnn_mobilenet.pth
  results/cnn_history.csv
  results/cnn_metrics.json  (准确率、单帧推理耗时、模型大小)
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from config import CLASSES, MODEL_DIR, RESULT_DIR
from dataset import HandGestureDataset, collect_samples, split_by_batch


def build_model(num_classes, pretrained=True):
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.mobilenet_v3_small(weights=weights)
    net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, num_classes)
    return net


def evaluate(model, loader, device):
    """返回 (准确率, 平均单帧推理耗时 ms)。"""
    model.eval()
    correct, total, t0 = 0, 0, time.perf_counter()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += y.size(0)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return correct / max(1, total), elapsed_ms / max(1, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    samples = collect_samples(classes=CLASSES)
    if len(samples) < 10:
        raise RuntimeError("自建样本不足，请先采集并标注")
    train, val, test = split_by_batch(samples)
    loaders = {
        "train": DataLoader(HandGestureDataset(train, train=True), batch_size=args.batch_size, shuffle=True),
        "val": DataLoader(HandGestureDataset(val), batch_size=args.batch_size),
        "test": DataLoader(HandGestureDataset(test), batch_size=args.batch_size),
    }

    model = build_model(len(CLASSES), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = MODEL_DIR / "cnn_mobilenet.pth"
    history_path = RESULT_DIR / "cnn_history.csv"
    best_val = 0.0
    rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * y.size(0)
            n += y.size(0)
        val_acc, _ = evaluate(model, loaders["val"], device)
        rows.append([epoch, round(loss_sum / max(1, n), 5), round(val_acc, 4)])
        print("epoch %02d train_loss=%.4f val_acc=%.4f" % (epoch, loss_sum / max(1, n), val_acc))
        if val_acc >= best_val:
            best_val = val_acc
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES}, ckpt)

    with history_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["epoch", "train_loss", "val_accuracy"]] + rows)

    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["state_dict"])
    test_acc, avg_ms = evaluate(model, loaders["test"], device)
    metrics = {
        "method": "MobileNetV3-Small (transfer)",
        "classes": CLASSES,
        "device": str(device),
        "train_count": len(train), "val_count": len(val), "test_count": len(test),
        "best_val_accuracy": round(best_val, 4),
        "test_accuracy": round(test_acc, 4),
        "avg_infer_ms": round(avg_ms, 2),
        "model_size_kb": round(ckpt.stat().st_size / 1024, 1),
    }
    (RESULT_DIR / "cnn_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
