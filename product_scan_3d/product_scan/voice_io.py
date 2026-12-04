"""Speech in and out for the voice-driven scan.

Two backends with the same three calls:
- `TextVoice`: prints what the robot says and reads typed answers. For testing.
- `OpenAIVoice`: microphone -> Whisper, text -> OpenAI TTS -> speaker.

Only the `openai` and `sounddevice` packages are used. Silence is never sent to
Whisper: it invents sentences for silence, and an invented "yes" would start the robot.
"""

import io
import hashlib
import os
from pathlib import Path
import queue
import wave

import numpy as np

SAMPLE_RATE = 16000
FRAME_S = 0.03
SPEECH_RMS_MIN = 500.0  # int16 units; lower it for a quiet microphone
MIN_SPEECH_S = 0.3
END_SILENCE_S = 0.7
MAX_UTTERANCE_S = 8.0
STT_MODEL = "whisper-1"
TTS_MODEL = "gpt-4o-mini-tts"
TTS_VOICE = "nova"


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
    listens_in_background = True  # may listen for "멈춰" while the robot moves

    def __init__(self, api_key, cache_dir=None, device=None, threshold=SPEECH_RMS_MIN):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, timeout=30, max_retries=1)
        self.cache = Path(cache_dir) if cache_dir else None
        self.device, self.threshold = device, threshold

    # ---------------------------------------------------------------- speaking
    def say(self, text):
        print(f"[robot] {text}", flush=True)
        try:
            data = self._speech(text)
        except Exception as exc:  # the text is printed; a mute robot must not stop
            print(f"  (speech failed: {exc})", flush=True)
            return
        self._play(data)

    def _speech(self, text):
        name = hashlib.sha1(f"{TTS_MODEL}|{TTS_VOICE}|{text}".encode()).hexdigest()
        path = self.cache / f"{name}.wav" if self.cache else None
        if path is not None and path.exists():
            return path.read_bytes()
        answer = self.client.audio.speech.create(
            model=TTS_MODEL, voice=TTS_VOICE, input=text, response_format="wav"
        )
        data = answer.read()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return data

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
