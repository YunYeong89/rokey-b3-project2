"""음성으로 경보 해제 — 경보가 울리는 동안에만 노트북 내장 마이크로 "경보 해제해줘" 를 듣는다.

- 마이크: PipeWire 에서 VOICE_MIC_MATCH(노트북 내장 Digital Microphone) 를 골라 연다. PipeWire 를 거치므로
  음성 주문(자비스)과 같은 마이크를 같이 써도 된다.
- 스피커에서 경고음 · 안내 음성이 나오는 동안(+0.6초)은 듣지 않는다 → 우리가 내는 "경보를 해제해주세요" 를
  명령으로 착각하지 않음.
- 말소리 구간(소리 크기로 자름) → OpenAI Whisper 로 받아 적기(키는 LLM_sam2/.env) → "경보/알람/사이렌" 과
  "해제/꺼/끄/멈춰/그만/중지" 가 함께 들리면 해제하고 "경보를 해제했습니다" 안내.
"""
import io
import json
import os
import subprocess
import threading
import time
import wave

import numpy as np

import config

RATE = 16000
BLOCK = 1600            # 0.1초


def find_mic_node(match=config.VOICE_MIC_MATCH):
    """PipeWire 입력 장치 중 설명에 match 가 든 것의 node.name (못 찾으면 None → 기본 입력)."""
    try:
        nodes = json.loads(subprocess.run(["pw-dump"], capture_output=True, text=True, timeout=5).stdout or "[]")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None, None
    for o in nodes:
        props = (o.get("info") or {}).get("props") or {}
        if props.get("media.class") == "Audio/Source" and match.lower() in props.get("node.description", "").lower():
            return props.get("node.name"), props.get("node.description")
    return None, None


def load_api_key(path=config.VOICE_ENV_PATH):
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                name, _, value = line.strip().partition("=")
                if name.strip() in ("OPENAI_API_KEY", "OPENAI_APIKEY") and value.strip():
                    return value.strip().strip('"').strip("'")
    except OSError:
        pass
    return None


def is_reset_command(text):
    t = (text or "").replace(" ", "")
    return any(w in t for w in config.VOICE_RESET_WORDS) and any(a in t for a in config.VOICE_RESET_ACTIONS)


def to_wav(audio):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(audio.astype(np.int16).tobytes())
    return buf.getvalue()


class VoiceReset:
    def __init__(self, alert, post):
        self.alert, self.post = alert, post
        self.status_text = "준비 중"
        self.last_heard = None
        self.stt_error = None
        self._running = False

    def start(self):
        self._running = True
        threading.Thread(target=self._loop, daemon=True, name="voice-reset").start()

    def stop(self):
        self._running = False

    def _loop(self):
        key = load_api_key()
        if not key or len(key) < 20:                 # 비었거나 "sk-..." 같은 예시 값
            self.status_text = "OpenAI 키가 없거나 예시 값 — 음성 해제 꺼짐 (pickplace_LLM/LLM_sam2/.env 의 OPENAI_API_KEY)"
            return
        node, desc = find_mic_node()
        if node:
            os.environ["PIPEWIRE_NODE"] = node     # pipewire-alsa: 이 마이크에 연결 (입력 열 때 읽음)
        mic = desc.split("Controller")[-1].strip() if desc else "기본 입력"
        try:
            import sounddevice as sd
            from openai import OpenAI
            client = OpenAI(api_key=key)
        except Exception as e:
            self.status_text = f"음성 해제 꺼짐 ({type(e).__name__})"
            return
        idle = f"경보가 울리면 '경보 해제해줘' 를 듣습니다 ({mic})"
        self.status_text = idle
        while self._running:
            if not self.alert.alarm_active:
                self.status_text = idle
                time.sleep(0.3)
                continue
            try:
                self._listen(sd, client, mic)
            except Exception as e:
                self.status_text = f"마이크 오류 ({type(e).__name__}: {str(e)[:40]}) — 다시 시도"
                time.sleep(2.0)

    def _listen(self, sd, client, mic):
        self.status_text = f"경보 중 — '경보 해제해줘' 듣는 중 ({mic})"
        seg, silent, speaking = [], 0, False
        with sd.InputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=BLOCK, device="pipewire") as stream:
            while self._running and self.alert.alarm_active:
                data, _ = stream.read(BLOCK)
                if self.alert.player.busy:            # 우리 스피커 소리 — 듣지 않음
                    seg, silent, speaking = [], 0, False
                    continue
                x = data[:, 0].astype(np.float32)
                loud = float(np.sqrt((x * x).mean())) >= config.VOICE_RMS_MIN
                if loud:
                    speaking, silent = True, 0
                    seg.append(data[:, 0].copy())
                elif speaking:
                    silent += 1
                    seg.append(data[:, 0].copy())
                if speaking and (silent >= 6 or len(seg) >= 50):    # 0.6초 조용 · 최대 5초
                    audio = np.concatenate(seg)
                    seg, silent, speaking = [], 0, False
                    if len(audio) < RATE * 0.4 or self.alert.player.busy:
                        continue
                    text = self._stt(client, audio)
                    if self.stt_error:
                        self.status_text = self.stt_error
                        if "키" in self.stt_error:      # 키가 틀리면 계속 보내 봐야 소용없음
                            self._running = False
                            return
                    if text:
                        self.last_heard = text
                    if is_reset_command(text):
                        self.post("reset", source="음성 명령", heard=text.strip())
                        time.sleep(0.8)                # 처리 스레드가 경보를 끈 뒤 안내
                        self.alert.announce(config.RESET_VOICE)
                        return

    def _stt(self, client, audio):
        self.stt_error = None
        try:
            r = client.audio.transcriptions.create(model=config.VOICE_STT_MODEL, language="ko", prompt="경보 해제해줘",
                                                   file=("speech.wav", to_wav(audio), "audio/wav"))
            return getattr(r, "text", "") or ""
        except Exception as e:
            name = type(e).__name__
            self.stt_error = ("OpenAI 키가 올바르지 않음 — 음성 해제 꺼짐 (LLM_sam2/.env 확인)" if name == "AuthenticationError"
                              else f"음성 인식 실패 ({name}) — 다시 시도")
            return ""
