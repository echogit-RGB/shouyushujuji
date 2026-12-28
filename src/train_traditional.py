"""传统方法基线：HOG + LBP 手工特征 + SVM 分类器。

输出：
  models/traditional.pkl
  results/traditional_metrics.json  (准确率、单帧推理耗时、模型大小)
"""
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import CLASSES, MODEL_DIR, RESULT_DIR
from dataset import collect_samples, crop_hand, split_by_batch

HOG = cv2.HOGDescriptor((64, 128), (16, 16), (8, 8), (8, 8), 9)


def lbp_hist(gray):
    """半径 1、8 邻域基础 LBP 的 256 维直方图。"""
    padded = cv2.copyMakeBorder(gray, 1, 1, 1, 1, cv2.BORDER_REFLECT)
    center = padded[1:-1, 1:-1].astype(np.int16)
    neighbors = [
        padded[0:-2, 0:-2], padded[0:-2, 1:-1], padded[0:-2, 2:],
        padded[1:-1, 2:], padded[2:, 2:], padded[2:, 1:-1],
        padded[2:, 0:-2], padded[1:-1, 0:-2],
    ]
    code = np.zeros_like(center)
    for i, nb in enumerate(neighbors):
        code |= ((nb.astype(np.int16) >= center).astype(np.int16) << i)
    hist = np.bincount(code.ravel(), minlength=256).astype(np.float32)
    return hist / (hist.sum() + 1e-6)


def extract_features(samples):
    feats, labels = [], []
    for img_path, xml_path, label_idx, _, _ in samples:
        with Image.open(img_path) as im:
            crop = crop_hand(im.convert("RGB"), xml_path).resize((64, 128))
        gray = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        hog = HOG.compute(gray).ravel()
        lbp = lbp_hist(gray)
        feats.append(np.concatenate([hog, lbp]))
        labels.append(label_idx)
    return np.asarray(feats, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def main():
    samples = collect_samples(classes=CLASSES)
    if len(samples) < 10:
        raise RuntimeError("自建样本不足，请先按 docs/一期类别清单与采集方案.md 采集并标注")
    train, val, test = split_by_batch(samples)

    print("extracting features: train=%d val=%d test=%d" % (len(train), len(val), len(test)))
    x_tr, y_tr = extract_features(train)
    x_va, y_va = extract_features(val)
    x_te, y_te = extract_features(test)

    scaler = StandardScaler().fit(x_tr)
    clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
    clf.fit(scaler.transform(x_tr), y_tr)

    val_acc = float((clf.predict(scaler.transform(x_va)) == y_va).mean()) if len(y_va) else 0.0
    t0 = time.perf_counter()
    pred = clf.predict(scaler.transform(x_te))
    elapsed = time.perf_counter() - t0
    test_acc = float((pred == y_te).mean()) if len(y_te) else 0.0
    avg_ms = elapsed / max(1, len(y_te)) * 1000

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = MODEL_DIR / "traditional.pkl"
    joblib.dump({"clf": clf, "scaler": scaler, "classes": CLASSES}, out)

    metrics = {
        "method": "HOG+LBP+SVM",
        "classes": CLASSES,
        "train_count": len(train), "val_count": len(val), "test_count": len(test),
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "avg_infer_ms": round(avg_ms, 2),
        "model_size_kb": round(out.stat().st_size / 1024, 1),
    }
    (RESULT_DIR / "traditional_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
