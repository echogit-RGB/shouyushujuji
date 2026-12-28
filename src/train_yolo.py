"""可选增强路线：Ultralytics YOLO（YOLO11 / YOLO26）手势检测与分类。

YOLO 同样是基于 CNN 的深度学习模型，可作为「深度学习方法」的第三种实现或
手部定位前端；但任务书「两类方法对比」的口径仍是
「传统方法 HOG/LBP+SVM」vs「CNN/迁移学习」，故 YOLO 结果只作补充分析，
不替代两类对比实验（见 docs/YOLO 方案评估.md）。

依赖（可选）：pip install ultralytics   （AGPL-3.0，课程/研究用途）

用法：
  python src/voc_to_yolo.py                    # 先转 YOLO 格式
  python src/train_yolo.py --mode detect --epochs 50
  python src/train_yolo.py --mode classify --epochs 30
  python src/realtime.py --model yolo          # 用 YOLO 权重跑简化版演示
"""
import argparse
import json
import shutil
import time
from pathlib import Path

from config import CLASSES, MODEL_DIR, RESULT_DIR, DATASET_ROOT


def _require_ultralytics():
    try:
        from ultralytics import YOLO
        return YOLO
    except ImportError as e:
        raise RuntimeError("未安装 ultralytics，请执行 pip install ultralytics（AGPL-3.0）") from e


def yolo_predict_fn(model_path):
    """返回 predict(pil_rgb) -> (类别名, 置信度)，供 realtime.py / server.py 复用。"""
    import numpy as np
    YOLO = _require_ultralytics()
    model = YOLO(str(model_path))

    def predict(pil_rgb):
        res = model.predict(np.asarray(pil_rgb), verbose=False, imgsz=224)[0]
        if res.boxes is not None and len(res.boxes):
            b = max(res.boxes, key=lambda x: float(x.conf))
            return str(res.names[int(b.cls)]), float(b.conf)
        if res.probs is not None:                      # 分类模型
            idx = int(res.probs.top1)
            return str(res.names[idx]), float(res.probs.top1conf)
        return "", 0.0
    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["detect", "classify"], default="detect")
    ap.add_argument("--weights", default="yolo11n.pt",
                    help="detect 用 yolo11n.pt / yolo26n.pt；classify 用 yolo11n-cls.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0", help="CUDA 设备号，或 cpu")
    args = ap.parse_args()

    YOLO = _require_ultralytics()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    t0 = time.perf_counter()

    if args.mode == "detect":
        cfg = DATASET_ROOT / "yolo" / "data.yaml"
        if not cfg.exists():
            raise FileNotFoundError("未找到 %s，请先运行 python src/voc_to_yolo.py" % cfg)
        model.train(data=str(cfg), epochs=args.epochs, imgsz=args.imgsz,
                    batch=args.batch, device=args.device, project=str(RESULT_DIR / "yolo_runs"),
                    name="detect", exist_ok=True)
        metrics = model.val()
        acc = float(getattr(metrics.box, "map50_95", 0.0)) if hasattr(metrics, "box") else 0.0
        metric_name = "mAP50-95"
        best = Path(model.trainer.best) if getattr(model, "trainer", None) else None
    else:
        cls_root = DATASET_ROOT / "yolo_cls"
        if not cls_root.exists():
            raise FileNotFoundError("分类模式需先按 train/val/<类别>/ 组织图像到 dataset/yolo_cls/")
        model.train(data=str(cls_root), epochs=args.epochs, imgsz=args.imgsz,
                    batch=args.batch, device=args.device, project=str(RESULT_DIR / "yolo_runs"),
                    name="classify", exist_ok=True)
        metrics = model.val()
        acc = float(getattr(metrics, "top1", 0.0))
        metric_name = "top1_accuracy"
        best = Path(model.trainer.best) if getattr(model, "trainer", None) else None

    out = MODEL_DIR / "yolo_gesture.pt"
    if best and best.exists():
        shutil.copy2(best, out)
    predict = yolo_predict_fn(out if out.exists() else args.weights)
    import numpy as np
    from PIL import Image
    dummy = Image.fromarray(np.zeros((224, 224, 3), dtype="uint8"))
    ts = time.perf_counter()
    for _ in range(20):
        predict(dummy)
    avg_ms = (time.perf_counter() - ts) * 1000 / 20

    data = {
        "method": "YOLO (%s, %s)" % (args.mode, args.weights),
        "mode": args.mode,
        "metric_name": metric_name,
        "map50_95" if args.mode == "detect" else "top1_accuracy": round(acc, 4),
        "classes": CLASSES,
        "device": args.device,
        "epochs": args.epochs,
        "train_seconds": round(time.perf_counter() - t0, 1),
        "avg_infer_ms": round(avg_ms, 2),
        "model_size_kb": round(out.stat().st_size / 1024, 1) if out.exists() else 0,
        "license": "Ultralytics AGPL-3.0 / Enterprise",
    }
    (RESULT_DIR / "yolo_metrics.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False, indent=2))
    print("权重：", out)


if __name__ == "__main__":
    main()
