"""实时手势识别、语义显示与静态手形纠错演示。

用法：
  python src/realtime.py --model cnn
  python src/realtime.py --model traditional --target A   (学习/纠错模式)
  空格键记录一次练习结果到 results/practice_log.csv，q 退出。
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from config import (
    CAMERA_ID, CAPTURE_SIZE, CLASSES, CONFIDENCE_THRESHOLD,
    ERROR_TIPS, IMG_SIZE, LABEL_CN, MODEL_DIR, RESULT_DIR,
)
from dataset import crop_hand
from train_cnn import build_model
from train_traditional import extract_features


def cnn_predict_fn(ckpt_path, device):
    state = torch.load(ckpt_path, map_location=device)
    names = state.get("classes", CLASSES)
    model = build_model(len(names), pretrained=False).to(device)
    model.load_state_dict(state["state_dict"])
    model.eval()
    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    def predict(crop_rgb):
        x = tf(crop_rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1).cpu().numpy().ravel()
        idx = int(probs.argmax())
        return names[idx], float(probs[idx])
    return predict


def traditional_predict_fn(pkl_path):
    bundle = joblib.load(pkl_path)
    clf, scaler, names = bundle["clf"], bundle["scaler"], bundle["classes"]

    def predict(crop_rgb):
        gray = cv2.cvtColor(np.asarray(crop_rgb.resize((64, 128))), cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        from train_traditional import HOG, lbp_hist
        feat = np.concatenate([HOG.compute(gray).ravel(), lbp_hist(gray)]).reshape(1, -1)
        probs = clf.predict_proba(scaler.transform(feat))[0]
        idx = int(probs.argmax())
        return names[idx], float(probs[idx])
    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "traditional"], default="cnn")
    ap.add_argument("--target", choices=CLASSES, default=None, help="学习模式的目标手势类别")
    ap.add_argument("--camera", type=int, default=CAMERA_ID)
    args = ap.parse_args()

    if args.model == "cnn":
        ckpt = MODEL_DIR / "cnn_mobilenet.pth"
        if not ckpt.exists():
            raise FileNotFoundError("未找到模型，请先运行 python src/train_cnn.py")
        predict = cnn_predict_fn(ckpt, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    else:
        pkl = MODEL_DIR / "traditional.pkl"
        if not pkl.exists():
            raise FileNotFoundError("未找到模型，请先运行 python src/train_traditional.py")
        predict = traditional_predict_fn(pkl)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULT_DIR / "practice_log.csv"
    fps_t0, fps_n, fps = time.perf_counter(), 0, 0.0
    print("实时识别已启动：空格记录结果，q 退出")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            side = int(min(h, w) * 0.7)
            x1, y1 = (w - side) // 2, (h - side) // 2
            x2, y2 = x1 + side, y1 + side
            crop_rgb = Image.fromarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
            cls, conf = predict(crop_rgb)

            fps_n += 1
            if time.perf_counter() - fps_t0 >= 1.0:
                fps = fps_n / (time.perf_counter() - fps_t0)
                fps_n, fps_t0 = 0, time.perf_counter()

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
            lines = [
                "PRED: %s | %.1f%% | %.1f FPS" % (LABEL_CN.get(cls, cls), conf * 100, fps),
            ]
            status = ""
            if args.target:
                if cls == args.target and conf >= CONFIDENCE_THRESHOLD:
                    status = "RESULT: CORRECT"
                elif cls == args.target:
                    status = "RESULT: CLOSE (keep steady, face camera)"
                else:
                    status = "RESULT: WRONG (target: %s)" % LABEL_CN.get(args.target, args.target)
                    lines.append("TIP: " + ERROR_TIPS.get(args.target, ""))
            lines.append(status if status else "MODE: translation | [SPACE] log [q] quit")
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 220, 0) if i != len(lines) - 1 or not status else (0, 140, 255),
                            1, cv2.LINE_AA)
            cv2.imshow("Sign Language Real-time", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == 32 and args.target:
                with log_path.open("a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([
                        time.strftime("%Y-%m-%d %H:%M:%S"), args.target, cls,
                        round(conf, 4), int(cls == args.target and conf >= CONFIDENCE_THRESHOLD),
                    ])
                print("logged:", args.target, cls, round(conf, 3))
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
