"""TTS 语音播报模块（简化版）：异步播报、去重冷却、多后端自动降级。

默认 auto = 本机离线 TTS（pyttsx3 / Windows SAPI），不依赖云端服务；
可选 edge = 在线高质量中文语音（edge-tts + pygame），需联网与额外依赖。
"""
from __future__ import annotations

import queue
import tempfile
import threading
import time
from pathlib import Path


def _build_offline_engine(rate: int, volume: float):
    """在工作线程内创建离线语音引擎，优先挑选中文语音。"""
    try:
        import pyttsx3
        eng = pyttsx3.init()
        eng.setProperty("rate", rate)
        eng.setProperty("volume", volume)
        try:
            for v in eng.getProperty("voices"):
                desc = (getattr(v, "name", "") + " " + str(getattr(v, "id", ""))).lower()
                if any(k in desc for k in ("chinese", "huihui", "yaoyao", "zh-cn", "zh_cn", "simplified")):
                    eng.setProperty("voice", v.id)
                    break
        except Exception:
            pass
        return ("pyttsx3", eng)
    except Exception:
        pass

    try:
        import pythoncom
        import win32com.client
        pythoncom.CoInitialize()
        voice = win32com.client.Dispatch("SAPI.SpVoice")
        voice.Rate = max(-10, min(10, int(rate / 30) - 5))
        voice.Volume = int(max(0.0, min(1.0, volume)) * 100)
        return ("sapi", voice)
    except Exception:
        pass
    return (None, None)


class Speaker:
    """非阻塞语音播报器：speak() 只入队，合成与播放在独立线程完成。"""

    def __init__(self, backend: str = "auto", cooldown: float = 3.0,
                 rate: int = 150, volume: float = 0.9, enabled: bool = True,
                 edge_voice: str = "zh-CN-XiaoxiaoNeural"):
        self.backend = backend
        self.cooldown = cooldown
        self.rate = rate
        self.volume = volume
        self.enabled = enabled and backend != "off"
        self.edge_voice = edge_voice
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._last_text = None
        self._last_time = 0.0
        self._offline = None
        self._warning_printed = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_enabled(self, value: bool):
        self.enabled = bool(value) and self.backend != "off"
        if not self.enabled:
            self._last_text = None

    def speak(self, text: str, force: bool = False):
        """触发一次朗读；同一文本在冷却时间内自动忽略，force 可强制重播。"""
        if not self.enabled or not text:
            return
        now = time.monotonic()
        if not force and text == self._last_text and now - self._last_time < self.cooldown:
            return
        self._last_text, self._last_time = text, now
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        try:
            self._q.put_nowait(text)
        except queue.Full:
            pass

    def _init_offline(self):
        if self._offline is None:
            self._offline = _build_offline_engine(self.rate, self.volume)
        if self._offline[0] is None and not self._warning_printed:
            self._warning_printed = True
            print("[TTS] 未找到可用离线语音引擎；请安装 pyttsx3 / 中文语音包，或使用 --tts edge")
        return self._offline

    def _speak_offline(self, text: str) -> bool:
        kind, eng = self._init_offline()
        if kind is None:
            return False
        try:
            if kind == "pyttsx3":
                eng.say(text)
                eng.runAndWait()
            else:
                eng.Speak(text)
            return True
        except Exception as e:
            print("[TTS] 离线播报失败：", e)
            return False

    def _speak_edge(self, text: str) -> bool:
        try:
            import asyncio
            import edge_tts
            import pygame

            with tempfile.TemporaryDirectory() as td:
                mp3 = Path(td) / "tts.mp3"

                async def synth():
                    await edge_tts.Communicate(text, self.edge_voice).save(str(mp3))

                asyncio.run(synth())
                pygame.mixer.init()
                pygame.mixer.music.load(str(mp3))
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.05)
                pygame.mixer.quit()
            return True
        except Exception as e:
            print("[TTS] 在线播报失败，回退离线引擎：", e)
            return self._speak_offline(text)

    def _loop(self):
        while not self._stop.is_set():
            try:
                text = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if text is None:
                break
            if not self.enabled:
                continue
            if self.backend == "edge":
                self._speak_edge(text)
            else:
                self._speak_offline(text)

    def close(self):
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)
