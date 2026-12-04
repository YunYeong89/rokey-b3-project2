"""Speech in and out for the voice-driven scan.

Two backends with the same three calls:
- `TextVoice`: prints what the robot says and reads typed answers. For testing.
- `OpenAIVoice`: microphone -> Whisper, text -> the team's TTS (`TeamTTS`) -> speaker.

The spoken lines use the same voice as the voice ordering (pickplace_LLM/LLM_sam2,
voice/speaker.py): edge-tts "선희" (ko-KR-SunHiNeural, no key; internet only the first
time a line is made), else the local espeak-ng voice so that the robot never goes
mute. Made lines are cached as wav files. That module cannot be imported here (its
`config` name clashes), so its engines are copied below with the same settings.

Silence is never sent to Whisper: it invents sentences for silence, and an invented
"yes" would start the robot.
"""

import asyncio
import ctypes
import io
import hashlib
import os
from pathlib import Path
import queue
import re
import subprocess
import tempfile
import wave

import numpy as np

SAMPLE_RATE = 16000
FRAME_S = 0.03
SPEECH_RMS_MIN = 500.0  # int16 units; lower it for a quiet microphone
MIN_SPEECH_S = 0.3
END_SILENCE_S = 0.7
MAX_UTTERANCE_S = 8.0
STT_MODEL = "whisper-1"
# Same as pickplace_LLM/LLM_sam2/config.py (TTS_VOICE, TTS_RATE, TTS_PITCH, ESPEAK_VOICE).
TTS_VOICE = "ko-KR-SunHiNeural"  # "선희"
TTS_RATE = "+0%"
TTS_PITCH = "+0Hz"
ESPEAK_VOICE = "ko+f3"
TTS_RATE_HZ = 24000


class EdgeTTS:
    """Microsoft neural voice through edge-tts (pip install edge-tts), mp3 -> wav by ffmpeg."""

    name = "edge"
    settings = f"{TTS_VOICE}|{TTS_RATE}|{TTS_PITCH}"

    def __init__(self):
        import edge_tts  # ImportError: the next engine is used

        self.edge_tts = edge_tts

    def synth(self, text, path):
        fd, mp3 = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
        try:
            speech = self.edge_tts.Communicate(text, TTS_VOICE, rate=TTS_RATE, pitch=TTS_PITCH)
            asyncio.run(speech.save(mp3))
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp3, "-ac", "1",
                            "-ar", str(TTS_RATE_HZ), "-sample_fmt", "s16", str(path)], check=True)
        finally:
            os.remove(mp3)


class EspeakTTS:
    """Local espeak-ng voice (libespeak-ng.so.1): robotic, but needs nothing else."""

    name = "espeak"
    settings = ESPEAK_VOICE
    _lib = _rate = _callback = None
    _chunks = []
    _SINO = dict(zip("123456789", ["일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]))

    def __init__(self):
        if EspeakTTS._lib is None:
            lib = ctypes.CDLL("libespeak-ng.so.1")
            proto = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int,
                                     ctypes.c_void_p)

            def callback(samples, n, _events):
                if samples and n > 0:
                    EspeakTTS._chunks.append(ctypes.string_at(samples, n * 2))
                return 0

            EspeakTTS._callback = proto(callback)  # kept from garbage collection
            EspeakTTS._rate = lib.espeak_Initialize(2, 0, None, 0)  # 2 = synchronous
            lib.espeak_SetSynthCallback(EspeakTTS._callback)
            lib.espeak_SetVoiceByName(ESPEAK_VOICE.encode())
            lib.espeak_SetParameter(1, 150, 0)  # speed
            EspeakTTS._lib = lib

    @classmethod
    def readable(cls, text):
        # espeak blurs "1번"; spelled out with a pause it is clear (as in LLM_sam2).
        return re.sub(r"([1-9])번\s*", lambda m: f"{cls._SINO[m.group(1)]} 번, ", text)

    def synth(self, text, path):
        EspeakTTS._chunks.clear()
        data = self.readable(text).encode("utf-8")
        self._lib.espeak_Synth(data, len(data) + 1, 0, 0, 0, 0x10, None, None)  # 0x10 = UTF-8
        self._lib.espeak_Synchronize()
        audio = np.frombuffer(b"".join(EspeakTTS._chunks), dtype=np.int16)
        if not len(audio):
            raise RuntimeError("espeak-ng made no sound")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(EspeakTTS._rate)
            w.writeframes(audio.tobytes())


class TeamTTS:
    """Text -> wav bytes with the first engine that works; cached per engine and line."""

    ENGINES = (EdgeTTS, EspeakTTS)

    def __init__(self, cache_dir, engines=None, log=print):
        self.cache = Path(cache_dir)
        self.engines = tuple(engines or self.ENGINES)
        self.made, self.log = {}, log

    def _engine(self, kind):
        if kind not in self.made:
            try:
                self.made[kind] = kind()
            except Exception as exc:
                self.log(f"  (speech engine {kind.name} unavailable: {type(exc).__name__}: {exc})")
                self.made[kind] = None
        return self.made[kind]

    def path(self, text):
        """The wav file of `text`, made now if no engine made it before."""
        self.cache.mkdir(parents=True, exist_ok=True)
        for kind in self.engines:
            digest = hashlib.sha1(f"{kind.name}|{kind.settings}|{text}".encode()).hexdigest()[:12]
            path = self.cache / f"{kind.name}_{digest}.wav"
            if path.exists():
                return path
            engine = self._engine(kind)
            if engine is None:
                continue
            try:
                engine.synth(text, path)
                return path
            except Exception as exc:
                self.log(f"  (speech engine {kind.name} failed: {type(exc).__name__}: {str(exc)[:80]})")
                self.made[kind] = None
                path.unlink(missing_ok=True)
        raise RuntimeError("No speech engine works (edge-tts, espeak-ng)")

    def wav(self, text):
        return self.path(text).read_bytes()


def load_api_key(env_file=None):
    """OPENAI_API_KEY from the environment, else from a .env file."""
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    if env_file and Path(env_file).exists():
        for line in Path(env_file).read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() in ("OPENAI_API_KEY", "OPENAI_APIKEY"):
                return value.strip().strip("\"'")
    raise ValueError("No OpenAI key: set OPENAI_API_KEY or pass --env-file")


class TextVoice:
    """Terminal stand-in for microphone and speaker."""

    def __init__(self, read=input, write=print):
        self.read, self.write = read, write

    def say(self, text):
        self.write(f"[robot] {text}")

    def listen(self, timeout_s=None):
        """One utterance as text; '' when nothing was said."""
        try:
            return self.read("[you] ").strip()
        except EOFError:
            return ""


def speech_frames(audio, threshold):
    frame = int(SAMPLE_RATE * FRAME_S)
    n = len(audio) // frame
    if n == 0:
        return np.zeros(0, bool)
    x = audio[: n * frame].astype(np.float32).reshape(n, frame)
    return np.sqrt((x**2).mean(axis=1)) > threshold


def has_speech(audio, threshold=SPEECH_RMS_MIN):
    return speech_frames(audio, threshold).sum() * FRAME_S >= MIN_SPEECH_S


def wav_bytes(audio):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(np.asarray(audio, np.int16).tobytes())
    return buffer.getvalue()


class OpenAIVoice:
    """Microphone -> Whisper (OpenAI key); speaker <- TeamTTS (no key)."""

    listens_in_background = True  # may listen for "멈춰" while the robot moves

    def __init__(self, api_key, cache_dir=None, device=None, threshold=SPEECH_RMS_MIN, tts=None):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, timeout=30, max_retries=1)
        self.tts = tts or TeamTTS(cache_dir or "data/voice/speech_cache")
        self.device, self.threshold = device, threshold

    # ---------------------------------------------------------------- speaking
    def prepare(self, texts):
        """Makes the fixed lines before they are needed (no delay at the first answer)."""
        for text in texts:
            try:
                self.tts.path(text)
            except Exception as exc:
                print(f"  (speech not prepared: {exc})", flush=True)
                return

    def say(self, text):
        print(f"[robot] {text}", flush=True)
        try:
            data = self.tts.wav(text)
        except Exception as exc:  # the text is printed; a mute robot must not stop
            print(f"  (speech failed: {exc})", flush=True)
            return
        self._play(data)

    def _play(self, data):
        import sounddevice as sd

        with wave.open(io.BytesIO(data)) as w:
            rate, width, channels = w.getframerate(), w.getsampwidth(), w.getnchannels()
            frames = w.readframes(w.getnframes())
        if width != 2:
            raise ValueError("Expected 16-bit speech audio")
        audio = np.frombuffer(frames, np.int16).reshape(-1, channels)
        sd.play(audio, rate)
        sd.wait()

    # --------------------------------------------------------------- listening
    def listen(self, timeout_s=None):
        """Records one utterance (ends after a short silence) and transcribes it.

        Returns '' if nobody spoke within `timeout_s` (None: wait for ever).
        """
        audio = self._record(timeout_s)
        if audio is None or not has_speech(audio, self.threshold):
            return ""
        result = self.client.audio.transcriptions.create(
            model=STT_MODEL, file=("speech.wav", wav_bytes(audio)), language="ko"
        )
        return result.text.strip()

    def _record(self, timeout_s):
        import sounddevice as sd

        frame = int(SAMPLE_RATE * FRAME_S)
        frames = queue.Queue()
        heard, quiet, waited = [], 0.0, 0.0
        before = []  # a little audio before the start of speech
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=frame,
            device=self.device,
            callback=lambda data, *_: frames.put(data[:, 0].copy()),
        ):
            while True:
                chunk = frames.get()
                loud = speech_frames(chunk, self.threshold).any()
                if not heard:
                    before = (before + [chunk])[-10:]
                    waited += FRAME_S
                    if loud:
                        heard = list(before)
                    elif timeout_s is not None and waited > timeout_s:
                        return None
                    continue
                heard.append(chunk)
                quiet = 0.0 if loud else quiet + FRAME_S
                if quiet >= END_SILENCE_S or len(heard) * FRAME_S >= MAX_UTTERANCE_S:
                    return np.concatenate(heard)
