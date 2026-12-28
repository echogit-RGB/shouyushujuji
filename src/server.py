"""简化版 Web 交互服务：摄像头实时识别 + TTS 朗读 + 前端页面数据接口。

后端复用 src/realtime.py 的推理与中文叠加绘制、src/tts.py 的语音播报，
Flask 只负责把结果以 MJPEG 视频流与 JSON 接口提供给 web/ 下的前端页面。

用法：
  python src/server.py                 # 默认 http://127.0.0.1:5000
  python src/server.py --model traditional
  python src/server.py --model yolo     # 需先训练 YOLO 权重
"""
import argparse
import csv
import io
import json
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from flask import Flask, Response, jsonify, request, send_from_directory

from config import (
    CAMERA_ID, CAPTURE_SIZE, CLASSES, CONFIDENCE_THRESHOLD,
    EXAMPLE_DIR, LABEL_CN, MEANING, MODEL_DIR, RESULT_DIR,
    SPEAK_TEXT, STABLE_FRAMES, TTS_COOLDOWN, TTS_EDGE_VOICE,
    TTS_RATE, TTS_VOLUME, ROOT,
)
from models import ARCHS
from realtime import cnn_predict_fn, draw_overlay, traditional_predict_fn
from tts import Speaker

WEB_DIR = ROOT / "web"
MODEL_CHOICES = ("cnn", "traditional", "yolo")
app = Flask(__name__, static_folder=None)


class Runtime:
    """单例：持有摄像头、模型、TTS 与最新识别状态。"""

    def __init__(self, model="cnn", arch="mobilenet", tts="auto"):
        self.lock = threading.Lock()
        self.model, self.arch, self.tts_backend = model, arch, tts
        self.cap = None
        self.predict = None
        self.speaker = Speaker(backend=tts, cooldown=TTS_COOLDOWN, rate=TTS_RATE,
                               volume=TTS_VOLUME, edge_voice=TTS_EDGE_VOICE)
        self.frame = None
        self.hist = deque(maxlen=STABLE_FRAMES)
        self.committed = None
        self.committed_conf = 0.0
        self.fps = 0.0
        self.state = self._empty_state()
        self.running = True
        self.load_model(model, arch)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _empty_state(self):
        return {
            "cls": None, "label_cn": "", "speak_text": "", "meaning": "",
            "conf": 0.0, "fps": 0.0, "stable": False,
            "tts_on": self.speaker.enabled, "model": self.model, "arch": self.arch,
            "example_url": "", "time": "", "connected": False,
        }

    def load_model(self, model, arch):
        if model not in MODEL_CHOICES:
            raise ValueError("未知模型 %s" % model)
        import torch
        if model == "cnn":
            ckpt = MODEL_DIR / ("cnn_%s.pth" % arch)
            if not ckpt.exists():
                raise FileNotFoundError("未找到 %s，请先运行 python src/train_cnn.py --arch %s" % (ckpt, arch))
            p = cnn_predict_fn(ckpt, torch.device("cuda" if torch.cuda.is_available() else "cpu"), arch)
        elif model == "traditional":
            pkl = MODEL_DIR / "traditional.pkl"
            if not pkl.exists():
                raise FileNotFoundError("未找到 %s，请先运行 python src/train_traditional.py" % pkl)
            p = traditional_predict_fn(pkl)
        else:
            pt = MODEL_DIR / "yolo_gesture.pt"
            if not pt.exists():
                raise FileNotFoundError("未找到 %s，请先运行 python src/train_yolo.py" % pt)
            from train_yolo import yolo_predict_fn
            p = yolo_predict_fn(pt)
        with self.lock:
            self.predict, self.model, self.arch = p, model, arch
            self.hist.clear()
            self.committed = None
        return {"model": model, "arch": arch}

    def _open_camera(self):
        if self.cap is None:
            cap = cv2.VideoCapture(CAMERA_ID)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_SIZE[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
            self.cap = cap if cap.isOpened() else None

    def _log(self, cls, conf):
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        p = RESULT_DIR / "recognition_log.csv"
        new = not p.exists()
        with p.open("a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["时间", "类别", "朗读文本", "置信度"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), cls,
                        SPEAK_TEXT.get(cls, cls), round(conf, 4)])

    def _loop(self):
        fps_t0, fps_n = time.perf_counter(), 0
        while self.running:
            self._open_camera()
            if self.cap is None:
                time.sleep(0.5)
                continue
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.1)
                continue
            frame = cv2.resize(frame, CAPTURE_SIZE)
            h, w = frame.shape[:2]
            side = int(min(h, w) * 0.7)
            x1, y1 = (w - side) // 2, (h - side) // 2
            box = (x1, y1, x1 + side, y1 + side)
            crop = Image.fromarray(cv2.cvtColor(frame[y1:y1 + side, x1:x1 + side],
                                                cv2.COLOR_BGR2RGB))
            with self.lock:
                predict = self.predict
            if predict is None:
                time.sleep(0.1)
                continue
            try:
                cls, conf = predict(crop)
            except Exception as e:
                print("[server] 推理异常：", e)
                time.sleep(0.2)
                continue

            self.hist.append(cls)
            stable = (len(self.hist) == STABLE_FRAMES and len(set(self.hist)) == 1
                      and conf >= CONFIDENCE_THRESHOLD)
            fps_n += 1
            if time.perf_counter() - fps_t0 >= 1.0:
                self.fps = fps_n / (time.perf_counter() - fps_t0)
                fps_n, fps_t0 = 0, time.perf_counter()

            if stable:
                if cls != self.committed:
                    self.committed, self.committed_conf = cls, conf
                    self.speaker.speak(SPEAK_TEXT.get(cls, cls))
                    self._log(cls, conf)
                    print("[server] %s → 朗读「%s」 %.3f" %
                          (LABEL_CN.get(cls, cls), SPEAK_TEXT.get(cls, cls), conf))
                else:
                    self.committed_conf = conf

            annotated = draw_overlay(frame, self.committed if stable else None,
                                     conf, self.fps, stable, box)
            with self.lock:
                self.frame = annotated
                self.state = {
                    "cls": self.committed,
                    "label_cn": LABEL_CN.get(self.committed, "") if self.committed else "",
                    "speak_text": SPEAK_TEXT.get(self.committed, "") if self.committed else "",
                    "meaning": MEANING.get(self.committed, "") if self.committed else "",
                    "conf": round(conf, 4), "fps": round(self.fps, 1),
                    "stable": bool(stable), "tts_on": self.speaker.enabled,
                    "model": self.model, "arch": self.arch,
                    "example_url": ("/examples/%s.jpg" % self.committed) if self.committed else "",
                    "time": time.strftime("%H:%M:%S"), "connected": True,
                }
            time.sleep(0.005)
        if self.cap:
            self.cap.release()

    def stop(self):
        self.running = False
        self.speaker.close()


RUNTIME = None


def placeholder_jpeg():
    img = Image.new("RGB", CAPTURE_SIZE, (247, 249, 252))
    d = ImageDraw.Draw(img)
    d.text((180, 220), "Waiting for camera ...", fill=(90, 100, 115))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@app.route("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.route("/style.css")
def css():
    return send_from_directory(WEB_DIR, "style.css")


@app.route("/app.js")
def js():
    return send_from_directory(WEB_DIR, "app.js")


@app.route("/examples/<path:name>")
def examples(name):
    return send_from_directory(EXAMPLE_DIR, name)


@app.route("/api/stream")
def stream():
    def gen():
        while True:
            with RUNTIME.lock:
                fr = RUNTIME.frame
            jpg = placeholder_jpeg() if fr is None else cv2.imencode(".jpg", fr)[1].tobytes()
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            time.sleep(0.04)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/config")
def config_api():
    return jsonify({
        "classes": [{"id": c, "name": LABEL_CN.get(c, c), "speak": SPEAK_TEXT.get(c, c),
                     "meaning": MEANING.get(c, ""), "example": "/examples/%s.jpg" % c}
                    for c in CLASSES],
        "models": list(MODEL_CHOICES), "archs": list(ARCHS),
        "threshold": CONFIDENCE_THRESHOLD, "stable_frames": STABLE_FRAMES,
    })


@app.route("/api/result")
def result_api():
    with RUNTIME.lock:
        return jsonify(dict(RUNTIME.state))


@app.route("/api/log")
def log_api():
    p = RESULT_DIR / "recognition_log.csv"
    rows = []
    if p.exists():
        with p.open("r", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))[1:][-20:][::-1]
    return jsonify(rows)


@app.route("/api/tts", methods=["POST"])
def tts_api():
    body = request.get_json(silent=True) or {}
    RUNTIME.speaker.speak(body.get("text", ""), force=bool(body.get("force")))
    return jsonify({"ok": True})


@app.route("/api/tts/toggle", methods=["POST"])
def tts_toggle():
    body = request.get_json(silent=True) or {}
    RUNTIME.speaker.set_enabled(bool(body.get("enabled", True)))
    return jsonify({"tts_on": RUNTIME.speaker.enabled})


@app.route("/api/model", methods=["POST"])
def model_api():
    body = request.get_json(silent=True) or {}
    try:
        res = RUNTIME.load_model(body.get("model", "cnn"), body.get("arch", "mobilenet"))
        return jsonify({"ok": True, **res})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


def main():
    global RUNTIME
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODEL_CHOICES, default="cnn")
    ap.add_argument("--arch", default="mobilenet")
    ap.add_argument("--tts", choices=["auto", "edge", "off"], default="auto")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    RUNTIME = Runtime(args.model, args.arch, args.tts)
    print("前端页面：http://%s:%d" % (args.host, args.port))
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
