"""简化版实时演示：识别手势 → TTS 朗读对应数字或词 → 显示标准示例图与该词意思。

用法：
  python src/realtime.py --model cnn
  python src/realtime.py --model traditional --tts off
  python src/realtime.py --model cnn --tts edge        (在线高质量中文语音，可选)
按键：q 退出；s 开关语音；空格 手动重播当前词条。
"""
import argparse
import csv
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from config import (
    CAMERA_ID, CAPTURE_SIZE, CLASSES, CN_FONT_CANDIDATES,
    CONFIDENCE_THRESHOLD, EXAMPLE_DIR, HAND_TIPS, IMG_SIZE,
    LABEL_CN, MEANING, MODEL_DIR, RESULT_DIR, SPEAK_TEXT,
    STABLE_FRAMES, TTS_COOLDOWN, TTS_EDGE_VOICE, TTS_ENABLED,
    TTS_RATE, TTS_VOLUME,
)
from dataset import crop_hand
from train_cnn import build_model
from train_traditional import extract_features
from tts import Speaker

PANEL_W = 360
PANEL_H = CAPTURE_SIZE[1]
_FONT_CACHE = {}


def get_font(size):
    if size not in _FONT_CACHE:
        font = ImageFont.load_default()
        for p in CN_FONT_CANDIDATES:
            if Path(p).exists():
                try:
                    font = ImageFont.truetype(p, size)
                    break
                except Exception:
                    continue
        _FONT_CACHE[size] = font
    return _FONT_CACHE[size]


def wrap_text(draw, text, font, max_width):
    lines, cur = [], ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        if draw.textlength(cur + ch, font=font) <= max_width:
            cur += ch
        else:
            lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def load_example(cls):
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        p = EXAMPLE_DIR / (cls + ext)
        if p.exists():
            try:
                im = Image.open(p).convert("RGB")
                im.thumbnail((320, 220))
                return im
            except Exception:
                return None
    return None


def draw_cn(draw, xy, text, size, fill, stroke=0):
    draw.text(xy, text, font=get_font(size), fill=fill,
              stroke_width=stroke, stroke_fill=(255, 255, 255) if stroke else None)


def build_panel(cls, conf, fps, tts_on, stable):
    """右侧面板：标准示例图 + 该词意思 + 朗读文本（中文用 PIL 渲染）。"""
    panel = Image.new("RGB", (PANEL_W, PANEL_H), (247, 249, 252))
    d = ImageDraw.Draw(panel)
    d.rectangle((0, 0, PANEL_W, 46), fill=(32, 62, 108))
    draw_cn(d, (16, 10), "标准示例图与词义", 22, (255, 255, 255))

    # 示例图区域
    box = (20, 60, 340, 280)
    d.rounded_rectangle(box, radius=8, fill=(255, 255, 255), outline=(205, 214, 226), width=2)
    img = load_example(cls) if cls else None
    if img is not None:
        x = 20 + (320 - img.width) // 2
        y = 60 + (220 - img.height) // 2
        panel.paste(img, (x, y))
    else:
        draw_cn(d, (36, 150), "标准示例图待放置", 20, (120, 132, 150))
        if cls:
            for i, line in enumerate(wrap_text(d, "要点：" + HAND_TIPS.get(cls, ""), get_font(15), 290)):
                draw_cn(d, (36, 182 + 22 * i), line, 15, (120, 132, 150))
        draw_cn(d, (36, 244), "请放置 dataset/examples/%s.jpg" % (cls or "<类别ID>"), 13, (150, 158, 172))

    if cls:
        draw_cn(d, (20, 296), LABEL_CN.get(cls, cls), 26, (32, 62, 108))
        y = 336
        for line in wrap_text(d, MEANING.get(cls, ""), get_font(17), 320)[:3]:
            draw_cn(d, (20, y), line, 17, (55, 65, 80))
            y += 26
        draw_cn(d, (20, 418), "朗读：" + SPEAK_TEXT.get(cls, cls), 20, (190, 70, 40))
        draw_cn(d, (20, 448), "置信度 %.1f%%  |  %.1f FPS" % (conf * 100, fps), 15, (90, 100, 115))
    else:
        draw_cn(d, (20, 310), "等待稳定手势…", 22, (90, 100, 115))
        draw_cn(d, (20, 348), "将手放入画面中央取景框并保持", 16, (120, 132, 150))
        draw_cn(d, (20, 448), "%.1f FPS" % fps, 15, (90, 100, 115))

    draw_cn(d, (208, 448), "语音：%s" % ("开" if tts_on else "关"), 15,
            (30, 140, 90) if tts_on else (150, 60, 60))
    if cls and not stable:
        draw_cn(d, (20, 268), "（结果已保持，等待新的稳定手势）", 14, (150, 100, 40))
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)


def draw_overlay(frame_bgr, cls, conf, fps, stable, box):
    """左侧摄像头画面的中文叠加层。"""
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    x1, y1, x2, y2 = box
    d.rectangle((x1, y1, x2, y2), outline=(60, 200, 90), width=2)
    draw_cn(d, (12, 10), "识别：%s  %.1f%%" % (LABEL_CN.get(cls, cls) if cls else "识别中…", conf * 100),
            22, (255, 255, 255), stroke=2)
    draw_cn(d, (12, 42), "朗读：%s" % (SPEAK_TEXT.get(cls, "—") if (cls and stable) else "—"),
            20, (255, 235, 120), stroke=2)
    draw_cn(d, (12, PANEL_H - 34), "q 退出   s 语音开关   空格 重播", 16, (255, 255, 255), stroke=2)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def cnn_predict_fn(ckpt_path, device, arch="mobilenet"):
    state = torch.load(ckpt_path, map_location=device)
    names = state.get("classes", CLASSES)
    arch = state.get("arch", arch)
    model = build_model(len(names), pretrained=False, arch=arch).to(device)
    model.load_state_dict(state["state_dict"])
    model.eval()
    from models import normalize_transform
    tf = normalize_transform()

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
    ap.add_argument("--model", choices=["cnn", "traditional", "yolo"], default="cnn")
    ap.add_argument("--arch", default="mobilenet", help="CNN 权重架构（mobilenet/simple_cnn/resnet18）")
    ap.add_argument("--tts", choices=["auto", "edge", "off"], default="auto",
                    help="auto=本机离线 TTS；edge=在线中文语音；off=静音")
    ap.add_argument("--camera", type=int, default=CAMERA_ID)
    ap.add_argument("--cooldown", type=float, default=TTS_COOLDOWN)
    args = ap.parse_args()

    if args.model == "cnn":
        ckpt = MODEL_DIR / ("cnn_%s.pth" % args.arch)
        if not ckpt.exists():
            raise FileNotFoundError("未找到模型 %s，请先运行 python src/train_cnn.py --arch %s"
                                   % (ckpt, args.arch))
        predict = cnn_predict_fn(ckpt, torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                                 arch=args.arch)
    elif args.model == "yolo":
        yolo_pt = MODEL_DIR / "yolo_gesture.pt"
        if not yolo_pt.exists():
            raise FileNotFoundError("未找到 YOLO 权重，请先运行 python src/train_yolo.py")
        from train_yolo import yolo_predict_fn
        predict = yolo_predict_fn(yolo_pt)
    else:
        pkl = MODEL_DIR / "traditional.pkl"
        if not pkl.exists():
            raise FileNotFoundError("未找到模型，请先运行 python src/train_traditional.py")
        predict = traditional_predict_fn(pkl)

    speaker = Speaker(backend=args.tts, cooldown=args.cooldown, rate=TTS_RATE,
                      volume=TTS_VOLUME, enabled=TTS_ENABLED, edge_voice=TTS_EDGE_VOICE)
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
    if not cap.isOpened():
        speaker.close()
        raise RuntimeError("无法打开摄像头")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    EXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULT_DIR / "recognition_log.csv"
    if not log_path.exists():
        with log_path.open("w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(["时间", "类别", "朗读文本", "置信度"])
    hist = deque(maxlen=STABLE_FRAMES)
    committed, committed_conf = None, 0.0
    fps_t0, fps_n, fps = time.perf_counter(), 0, 0.0
    print("简化版实时演示已启动：q 退出，s 语音开关，空格 重播")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, CAPTURE_SIZE)
            h, w = frame.shape[:2]
            side = int(min(h, w) * 0.7)
            x1, y1 = (w - side) // 2, (h - side) // 2
            box = (x1, y1, x1 + side, y1 + side)
            crop_rgb = Image.fromarray(cv2.cvtColor(frame[y1:y1 + side, x1:x1 + side],
                                                    cv2.COLOR_BGR2RGB))
            cls, conf = predict(crop_rgb)
            hist.append(cls)
            stable = (len(hist) == STABLE_FRAMES and len(set(hist)) == 1
                      and conf >= CONFIDENCE_THRESHOLD)

            fps_n += 1
            if time.perf_counter() - fps_t0 >= 1.0:
                fps = fps_n / (time.perf_counter() - fps_t0)
                fps_n, fps_t0 = 0, time.perf_counter()

            if stable:
                if cls != committed:
                    committed, committed_conf = cls, conf
                    speaker.speak(SPEAK_TEXT.get(cls, cls))
                    with log_path.open("a", newline="", encoding="utf-8-sig") as f:
                        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), cls,
                                                SPEAK_TEXT.get(cls, cls), round(conf, 4)])
                    print("识别：%s → 朗读「%s」(%.3f)" %
                          (LABEL_CN.get(cls, cls), SPEAK_TEXT.get(cls, cls), conf))
                else:
                    committed_conf = conf
            left = draw_overlay(frame, committed if stable else None, conf, fps, stable, box)
            right = build_panel(committed, committed_conf, fps, speaker.enabled, stable)
            cv2.imshow("Sign Language Simple Demo", np.hstack([left, right]))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                speaker.set_enabled(not speaker.enabled)
                print("语音已", "开启" if speaker.enabled else "关闭")
            if key == 32 and committed:
                speaker.speak(SPEAK_TEXT.get(committed, committed), force=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        speaker.close()


if __name__ == "__main__":
    main()
