"""경보 출력 — 별도 스레드에서 경고음 + 음성 안내 반복, 스냅샷 저장, 이벤트 기록.

영상 처리 루프는 start_alarm() 만 부르고 바로 돌아간다. 재생은 전부 백그라운드 스레드.
음성 파일은 시작할 때 미리 만들어 data/sound_cache/ 에 저장 (문구를 바꾸면 자동으로 새로 만듦).
  TTS : edge-tts(신경망 음성) → gTTS → pyttsx3(오프라인, espeak-ng / Windows SAPI) 순으로 되는 것 사용
  재생: pygame.mixer → (없으면) ffplay / paplay / aplay / winsound
"""
import asyncio
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import wave
from datetime import datetime

import cv2
import numpy as np

import config


# ------------------------------------------------------------------ 음성 합성 (문구 → 파일, 캐시)
class TTSCache:
    ENGINES = ("edge", "gtts", "pyttsx3")

    def __init__(self, engine=config.TTS_ENGINE, cache_dir=config.SOUND_CACHE_DIR):
        self.order = self.ENGINES if engine == "auto" else (engine,)
        self.cache_dir = cache_dir
        self.errors = []
        os.makedirs(cache_dir, exist_ok=True)

    def _path(self, engine, text):
        voice = {"edge": config.TTS_EDGE_VOICE, "gtts": config.TTS_LANG, "pyttsx3": f"{config.TTS_LANG}{config.TTS_RATE}"}
        digest = hashlib.sha1(f"{engine}|{voice[engine]}|{text}".encode()).hexdigest()[:12]
        return os.path.join(self.cache_dir, f"{engine}_{digest}.{'wav' if engine == 'pyttsx3' else 'mp3'}")

    def get(self, text):
        """음성 파일 경로 (못 만들면 None)."""
        for engine in self.order:                      # 이미 만든 것
            path = self._path(engine, text)
            if os.path.exists(path) and os.path.getsize(path) > 0:
                return path
        for engine in self.order:
            path = self._path(engine, text)
            try:
                getattr(self, f"_synth_{engine}")(text, path)
                if os.path.exists(path) and os.path.getsize(path) > 0:
                    return path
            except Exception as e:
                self.errors.append(f"{engine}: {type(e).__name__} {str(e)[:60]}")
            if os.path.exists(path):
                os.remove(path)
        return None

    @staticmethod
    def _synth_edge(text, path):
        import edge_tts
        asyncio.run(asyncio.wait_for(edge_tts.Communicate(text, config.TTS_EDGE_VOICE).save(path), timeout=15))

    @staticmethod
    def _synth_gtts(text, path):
        from gtts import gTTS
        gTTS(text=text, lang=config.TTS_LANG, timeout=10).save(path)

    @staticmethod
    def _synth_pyttsx3(text, path):
        import pyttsx3
        engine = pyttsx3.init()
        for v in engine.getProperty("voices"):
            langs = " ".join(str(x) for x in (getattr(v, "languages", None) or []))
            if config.TTS_LANG in f"{v.id} {v.name} {langs}".lower():
                engine.setProperty("voice", v.id)
                break
        engine.setProperty("rate", config.TTS_RATE)
        engine.save_to_file(text, path)
        engine.runAndWait()
        engine.stop()


def make_siren(path, rate=44100):
    """두 음 경고음 (삐-뽀 ×3) wav."""
    if os.path.exists(path):
        return path
    seg = int(rate * 0.28)
    t = np.arange(seg) / rate
    fade = np.minimum(1.0, np.minimum(np.arange(seg), seg - np.arange(seg)) / (rate * 0.01))
    hi = np.sin(2 * np.pi * 988 * t) * fade
    lo = np.sin(2 * np.pi * 740 * t) * fade
    gap = np.zeros(int(rate * 0.04))
    wave_data = np.concatenate([hi, gap, lo, gap] * 3 + [np.zeros(int(rate * 0.25))])
    pcm = (wave_data * 0.6 * 32767).astype(np.int16)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return path


# ------------------------------------------------------------------ 재생
def pin_output_device(match=config.AUDIO_OUTPUT_MATCH):
    """이름에 match 가 든 출력 장치(예: 노트북 내장 "Speaker + Headphones")로 이 프로그램의 소리를 고정.
    PipeWire/PulseAudio 의 PULSE_SINK 를 쓴다 (pygame · paplay 모두 따름). 찾은 장치 설명, 못 찾으면 None."""
    if not match or not sys.platform.startswith("linux") or not shutil.which("pw-dump"):
        return None
    try:
        nodes = json.loads(subprocess.run(["pw-dump"], capture_output=True, text=True, timeout=5).stdout or "[]")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    for o in nodes:
        props = (o.get("info") or {}).get("props") or {}
        if props.get("media.class") != "Audio/Sink":
            continue
        desc, name = props.get("node.description", ""), props.get("node.name", "")
        if match.lower() in f"{desc} {name}".lower():
            os.environ["PULSE_SINK"] = name
            return desc
    return None


class AudioPlayer:
    def __init__(self):
        self.backend = None
        self.error = None
        self.output = pin_output_device()     # pygame 초기화 전에 정해야 함
        self._playing = 0                     # 지금 재생 중인 소리 수 (음성 해제가 자기 소리를 듣지 않게)
        self._last_end = 0.0
        self._procs = set()
        self._lock = threading.Lock()
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame
            pygame.mixer.init()
            self._pg = pygame
            self.backend = "pygame"
            return
        except Exception as e:
            self.error = f"pygame 사용 불가 ({type(e).__name__}: {str(e)[:60]})"
        if sys.platform == "win32":
            self.backend = "winsound"
        else:
            for name in ("ffplay", "paplay", "aplay"):
                if shutil.which(name):
                    self.backend = name
                    break

    @property
    def busy(self):
        """재생 중이거나 막 끝남 (0.6초 여유 — 방 울림)."""
        return self._playing > 0 or time.monotonic() - self._last_end < 0.6

    def play(self, path, stop_event):
        """끝까지 재생 (stop_event 가 켜지면 바로 멈춤). 재생했으면 True."""
        if not path or not self.backend:
            return False
        self._playing += 1
        try:
            return self._play(path, stop_event)
        finally:
            self._playing -= 1
            self._last_end = time.monotonic()

    def _play(self, path, stop_event):
        if self.backend == "pygame":
            return self._play_pygame(path, stop_event)
        if self.backend == "winsound":
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            with wave.open(path) as w:
                duration = w.getnframes() / w.getframerate()
            if stop_event.wait(duration):
                winsound.PlaySound(None, 0)
                return False
            return True
        if self.backend in ("paplay", "aplay") and not path.endswith(".wav"):
            return False                               # mp3 는 ffplay / pygame 만
        sink = os.environ.get("PULSE_SINK")
        cmd = {"ffplay": ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path],
               "paplay": ["paplay", *([f"--device={sink}"] if sink else []), path], "aplay": ["aplay", "-q", path]}[self.backend]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with self._lock:
            self._procs.add(proc)
        try:
            while proc.poll() is None:
                if stop_event.wait(0.05):
                    proc.terminate()
                    return False
            return True
        finally:
            with self._lock:
                self._procs.discard(proc)

    def _play_pygame(self, path, stop_event):
        mixer = self._pg.mixer
        try:
            channel = mixer.Sound(path).play()
            busy = channel.get_busy if channel else (lambda: False)
            halt = channel.stop if channel else (lambda: None)
        except Exception:                         # 일부 빌드는 Sound 로 mp3 를 못 읽음 → music
            mixer.music.load(path)
            mixer.music.play()
            busy, halt = mixer.music.get_busy, mixer.music.stop
        while busy():
            if stop_event.wait(0.05):
                halt()
                return False
        return True

    def stop(self):
        if self.backend == "pygame":
            self._pg.mixer.stop()
            self._pg.mixer.music.stop()
        with self._lock:
            for proc in list(self._procs):
                proc.terminate()

    def close(self):
        self.stop()
        if self.backend == "pygame":
            self._pg.mixer.quit()


# ------------------------------------------------------------------ 경보
class AlertSystem:
    def __init__(self, player=None, tts=None):
        for d in (config.DATA_DIR, config.SNAPSHOT_DIR, config.SOUND_CACHE_DIR):
            os.makedirs(d, exist_ok=True)
        self.player = player or AudioPlayer()
        self.tts = tts or TTSCache()
        self.siren = make_siren(os.path.join(config.SOUND_CACHE_DIR, "siren.wav"))
        self.muted = False
        self.alarm_voice = config.ALARM_VOICE  # 경보 중 반복할 안내 (장바구니가 돌아오면 "경보를 해제해주세요")
        self.voice_status = "음성 준비 중…"
        self._voices = {}
        self._alarm_stop = threading.Event()
        self._alarm_thread = None
        self._log_lock = threading.Lock()
        threading.Thread(target=self._prepare, daemon=True, name="tts-prepare").start()

    def _prepare(self):
        for text in (config.ALARM_VOICE, config.AUTH_VOICE, config.RETURNED_VOICE, config.RESET_VOICE):
            if text:
                self._voices[text] = self.tts.get(text)
        path = self._voices.get(config.ALARM_VOICE)
        if not self.player.backend:
            self.voice_status = "⚠ 스피커 출력 불가 (pygame 설치 필요)"
        elif path:
            self.voice_status = f"음성 준비 완료 ({os.path.basename(path).split('_')[0]})"
            if self.player.output:
                self.voice_status += f" · 출력: {self.player.output.split('Controller')[-1].strip() or self.player.output}"
        else:
            self.voice_status = "⚠ 음성 합성 실패 — 경고음만 재생 (" + "; ".join(self.tts.errors[-3:]) + ")"

    @property
    def alarm_active(self):
        return self._alarm_thread is not None and self._alarm_thread.is_alive()

    def start_alarm(self):
        """바로 돌아온다. 리셋(stop_alarm) 전까지 경고음 + 음성을 ALARM_REPEAT_SEC 간격으로 반복."""
        if self.alarm_active:
            return
        self.alarm_voice = config.ALARM_VOICE
        self._alarm_stop.clear()
        self._alarm_thread = threading.Thread(target=self._alarm_loop, daemon=True, name="alarm-voice")
        self._alarm_thread.start()

    def _alarm_loop(self):
        stop = self._alarm_stop
        while not stop.is_set():
            if not self.muted:
                if config.ALARM_SIREN:
                    self.player.play(self.siren, stop)
                if not stop.is_set():
                    self.player.play(self._voices.get(self.alarm_voice), stop)
            if stop.wait(config.ALARM_REPEAT_SEC):
                break

    def set_alarm_voice(self, text):
        """경보는 계속 울리면서 안내 음성만 바꿈 (다음 반복부터)."""
        self.alarm_voice = text
        if text not in self._voices:
            threading.Thread(target=lambda: self._voices.__setitem__(text, self.tts.get(text)), daemon=True).start()

    def stop_alarm(self):
        self._alarm_stop.set()
        self.player.stop()
        if self._alarm_thread is not None:
            self._alarm_thread.join(timeout=1.0)
            self._alarm_thread = None

    def set_muted(self, muted):
        self.muted = muted
        if muted:
            self.player.stop()

    def announce(self, text):
        """한 번 안내 (경보 중이거나 음소거면 생략)."""
        path = self._voices.get(text)
        if path and not self.muted and not self.alarm_active:
            threading.Thread(target=self.player.play, args=(path, threading.Event()), daemon=True).start()

    # ---------------------------------------------------------- 기록
    @staticmethod
    def save_snapshot(frame, tag, when=None):
        when = when or datetime.now()
        path = os.path.join(config.SNAPSHOT_DIR, f"{when:%Y%m%d_%H%M%S}_{tag}.jpg")
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.SNAPSHOT_JPEG_QUALITY])
        if ok:
            with open(path, "wb") as f:      # imwrite 는 Windows 한글 경로에서 실패 → 직접 기록
                f.write(buf.tobytes())
            return path
        return None

    def log_event(self, when, kind, message):
        with self._log_lock:
            new = not os.path.exists(config.EVENT_LOG_PATH)
            with open(config.EVENT_LOG_PATH, "a", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["time", "kind", "message"])
                w.writerow([when.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], kind, message])

    def close(self):
        self.stop_alarm()
        self.player.close()


if __name__ == "__main__":     # 스피커 확인: python alert_system.py
    a = AlertSystem()
    for _ in range(100):
        if not a.voice_status.endswith("…"):
            break
        time.sleep(0.2)
    print(a.voice_status, "/ 재생:", a.player.backend)
    a.start_alarm()
    time.sleep(8)
    a.close()
