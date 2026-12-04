"""Logitech C270 카메라 — 720p · MJPG 로 열고, 깜빡임/노출 흔들림을 줄이고, 최신 프레임만 유지한다.

- 캡처 스레드가 계속 grab() 해서 카메라 버퍼에 옛 프레임이 쌓이지 않게 한다 (지연 없음).
- 디코딩(retrieve)은 필요할 때만: 대기 모드에서는 읽어 갈 때만 풀어서 CPU 를 아낀다 (decode_all=False).
- 리눅스: v4l2-ctl 로 전원 주파수(60Hz) · 저조도 FPS 유지 · 노출/화이트밸런스 고정. 끝낼 때 원래 값으로 복구.
- USB 가 빠지면 2초마다 다시 연결을 시도한다. 동영상 파일(--source)은 원래 속도로 반복 재생.
"""
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

import config


def _fourcc_str(value):
    value = int(value)
    return "".join(chr((value >> 8 * i) & 0xFF) for i in range(4))


def _is_device(source):
    return isinstance(source, int) or (isinstance(source, str) and source.isdigit())


def _is_file(source):
    return isinstance(source, str) and not source.isdigit() and os.path.exists(source)


def resolve_camera(source):
    """번호면 그대로, 이름(예: "C270")이면 그 이름을 가진 캡처 장치 번호. 못 찾으면 None."""
    if _is_device(source):
        return int(source)
    name = str(source).lower()
    base = "/sys/class/video4linux"
    if not os.path.isdir(base):
        return None
    for dev in sorted(os.listdir(base), key=lambda d: int(re.sub(r"\D", "", d) or 0)):
        try:
            with open(os.path.join(base, dev, "name")) as f:
                dev_name = f.read().strip().lower()
            index_path = os.path.join(base, dev, "index")
            capture = not os.path.exists(index_path) or open(index_path).read().strip() == "0"
        except OSError:
            continue
        if capture and name in dev_name:
            return int(re.sub(r"\D", "", dev))
    return None


def _quiet_opencv():
    """카메라를 못 열 때 OpenCV 가 2초마다 찍는 WARN 로그 숨김 (오류 내용은 화면에 따로 표시)."""
    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(2)     # 2 = ERROR


def _open_capture(source):
    _quiet_opencv()
    if _is_device(source):
        index = int(source)
        if sys.platform.startswith("linux"):
            return cv2.VideoCapture(index, cv2.CAP_V4L2)
        if sys.platform == "win32":
            return cv2.VideoCapture(index, cv2.CAP_DSHOW)   # MSMF 보다 빨리 열리고 MJPG 가 잘 먹힌다
        return cv2.VideoCapture(index)
    return cv2.VideoCapture(str(source))


# ------------------------------------------------------------------ 리눅스 UVC 컨트롤
class V4L2Controls:
    """v4l2-ctl 로 컨트롤 읽기/쓰기. 커널 버전마다 이름이 달라서 후보 중 있는 것을 쓴다."""
    ALIASES = {
        "power_line": ("power_line_frequency",),
        "auto_exposure": ("auto_exposure", "exposure_auto"),                    # 1 수동 / 3 자동
        "exposure": ("exposure_time_absolute", "exposure_absolute"),            # 100µs 단위
        "exposure_priority": ("exposure_dynamic_framerate", "exposure_auto_priority"),
        "awb": ("white_balance_automatic", "white_balance_temperature_auto"),
        "wb_temp": ("white_balance_temperature",),
    }

    def __init__(self, index):
        self.device = f"/dev/video{index}"
        self.names = {}
        self.ok = bool(shutil.which("v4l2-ctl")) and os.path.exists(self.device)
        if self.ok:
            listing = self._run("--list-ctrls") or ""
            found = set(re.findall(r"^\s*(\w+)\s+0x[0-9a-f]+", listing, re.M))
            for key, candidates in self.ALIASES.items():
                for name in candidates:
                    if name in found:
                        self.names[key] = name
                        break

    def _run(self, *args):
        try:
            r = subprocess.run(["v4l2-ctl", "-d", self.device, *args], capture_output=True, text=True, timeout=3)
            return r.stdout if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    def has(self, key):
        return key in self.names

    def get(self, key):
        if key not in self.names:
            return None
        m = re.search(r":\s*(-?\d+)", self._run(f"--get-ctrl={self.names[key]}") or "")
        return int(m.group(1)) if m else None

    def set(self, key, value):
        if key not in self.names:
            return False
        return self._run(f"--set-ctrl={self.names[key]}={int(value)}") is not None


# ------------------------------------------------------------------ 카메라
class Camera:
    def __init__(self, source=config.CAMERA_INDEX, width=config.CAMERA_WIDTH, height=config.CAMERA_HEIGHT,
                 fps=config.CAMERA_FPS, fourcc=config.CAMERA_FOURCC, name="main", tune=True):
        self.spec = source                       # 번호 · 이름("C270") · 동영상 경로
        self.is_file = _is_file(source)
        self.source = source if self.is_file else resolve_camera(source)
        self.width, self.height, self.fps, self.fourcc = width, height, fps, fourcc
        self.name = name
        self.tune = tune and not self.is_file
        self.decode_all = True          # False → 읽어 갈 때만 디코딩 (대기 모드)
        self.info = {}                  # 실제 적용된 해상도 · 코덱 · FPS · 컨트롤
        self.notes = []                 # 화면에 보여 줄 설정 결과
        self.error = None
        self.measured_fps = 0.0

        self._cap = None
        self._cond = threading.Condition()
        self._frame = None
        self._t = 0.0
        self._seq = 0
        self._waiting = 0
        self._running = False
        self._thread = None
        self._v4l2 = None
        self._saved_ctrls = {}

    # ---------------------------------------------------------- 열기 · 설정
    def open(self):
        self.notes = []
        if not self.is_file:
            self.source = resolve_camera(self.spec)      # 다시 꽂아서 번호가 바뀌어도 이름으로 다시 찾음
            if self.source is None:
                self.error = f"'{self.spec}' 카메라를 찾지 못했습니다 — USB 연결 확인 (--list-cameras)"
                return False
        cap = _open_capture(self.source)
        if not cap.isOpened():
            self.error = (f"카메라 {self.source} 를 열 수 없습니다 — 번호 확인(--list-cameras), "
                          f"다른 프로그램(브라우저 · 화상회의)이 쓰고 있지 않은지 확인")
            return False
        if not self.is_file:
            # 순서 중요: 코덱 → 해상도 → FPS
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            self.error = f"카메라 {self.source} 에서 영상을 받지 못했습니다"
            return False
        h, w = frame.shape[:2]
        self.info = {"width": w, "height": h, "fps": cap.get(cv2.CAP_PROP_FPS),
                     "fourcc": "file" if self.is_file else _fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))}
        self._cap = cap
        with self._cond:
            self._frame, self._t, self._seq = frame, time.monotonic(), self._seq + 1
        if self.is_file:
            self.notes.append(f"동영상 {os.path.basename(str(self.source))} {w}x{h}")
        else:
            self.notes.append(f"{w}x{h} {self.info['fourcc']} {self.info['fps']:.0f}fps")
            if self.info["fourcc"] != self.fourcc:
                self.notes.append(f"⚠ {self.fourcc} 미적용 → 720p 에서 FPS 가 떨어질 수 있음")
            if self.tune:
                self._apply_controls()
        self.error = None
        return True

    def _apply_controls(self):
        if sys.platform.startswith("linux"):
            self._v4l2 = V4L2Controls(self.source)
        v = self._v4l2
        if not (v and v.ok):
            self._apply_controls_opencv()
            return
        if not self._saved_ctrls:   # 끝낼 때 되돌릴 원래 값 (재연결 때는 다시 저장하지 않음)
            for key in v.names:
                value = v.get(key)
                if value is not None:
                    self._saved_ctrls[key] = value

        hz = config.CAMERA_POWER_LINE_HZ
        if v.set("power_line", {0: 0, 50: 1, 60: 2}.get(hz, 2)):
            self.notes.append(f"깜빡임 제거 {hz}Hz" if hz else "깜빡임 제거 끔")
        if config.CAMERA_KEEP_FPS_IN_LOW_LIGHT and v.set("exposure_priority", 0):
            self.notes.append("저조도 FPS 유지")

        exp, wb = config.CAMERA_EXPOSURE, config.CAMERA_WHITE_BALANCE
        if _is_number(exp):
            v.set("auto_exposure", 1)
            v.set("exposure", exp)
            self.notes.append(f"수동 노출 {exp}")
        else:
            v.set("auto_exposure", 3)
        if _is_number(wb):
            v.set("awb", 0)
            v.set("wb_temp", wb)
            self.notes.append(f"화이트밸런스 {wb}K")
        else:
            v.set("awb", 1)
        if "auto_lock" in (exp, wb):
            threading.Thread(target=self._auto_lock, daemon=True, name=f"cam-lock-{self.name}").start()

    def _apply_controls_opencv(self):
        """v4l2-ctl 이 없을 때 (Windows 등): OpenCV 속성으로 가능한 만큼."""
        cap = self._cap
        exp = config.CAMERA_EXPOSURE
        if _is_number(exp):
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25 if sys.platform == "win32" else 1)
            cap.set(cv2.CAP_PROP_EXPOSURE, exp)
            self.notes.append(f"수동 노출 {exp} (OpenCV)")
        if _is_number(config.CAMERA_WHITE_BALANCE):
            cap.set(cv2.CAP_PROP_AUTO_WB, 0)
            cap.set(cv2.CAP_PROP_WB_TEMPERATURE, config.CAMERA_WHITE_BALANCE)
        self.notes.append("전원 주파수는 Logitech 카메라 설정에서 60Hz 로 맞추세요 (v4l2-ctl 없음)")

    def _auto_lock(self):
        """자동 노출/화이트밸런스가 자리 잡은 뒤 그 값으로 고정. 고정 후 밝기·색이 크게 바뀌면 자동으로 되돌린다."""
        time.sleep(config.CAMERA_SETTLE_SEC)
        v = self._v4l2
        before = self._mean_bgr()
        locked = []
        if config.CAMERA_EXPOSURE == "auto_lock" and v.has("exposure"):
            cur = v.get("exposure")
            if cur and v.set("auto_exposure", 1) and v.set("exposure", cur):
                locked.append(f"노출 {cur}")
        if config.CAMERA_WHITE_BALANCE == "auto_lock" and v.has("wb_temp"):
            cur = v.get("wb_temp")
            if cur and v.set("awb", 0) and v.set("wb_temp", cur):
                locked.append(f"WB {cur}K")
        if not locked:
            return
        time.sleep(0.6)
        after = self._mean_bgr()
        if before is not None and after is not None:
            luma_change = abs(after.mean() - before.mean()) / max(before.mean(), 1.0)
            tint_change = np.abs(after / max(after.mean(), 1.0) - before / max(before.mean(), 1.0)).max()
            if luma_change > 0.25 or tint_change > 0.15:
                v.set("auto_exposure", 3)
                v.set("awb", 1)
                self.notes.append("노출 고정 시 밝기가 달라져 자동 노출 유지")
                return
        self.notes.append("고정: " + ", ".join(locked))

    def _mean_bgr(self, n=5):
        seq, values = -1, []
        for _ in range(n):
            frame, _, seq = self.read(after_seq=seq, timeout=0.5)
            if frame is None:
                return None
            values.append(frame[::8, ::8].reshape(-1, 3).mean(axis=0))
        return np.mean(values, axis=0)

    def _restore_controls(self):
        v = self._v4l2
        if not (v and v.ok and self._saved_ctrls and config.CAMERA_RESTORE_ON_EXIT):
            return
        # 자동 모드를 먼저 켜면 수동 값 쓰기가 막히므로 수동 값 → 자동 여부 순서로
        for key in ("exposure", "wb_temp", "power_line", "exposure_priority", "auto_exposure", "awb"):
            if key in self._saved_ctrls:
                v.set(key, self._saved_ctrls[key])

    # ---------------------------------------------------------- 캡처 스레드
    def start(self):
        if self._thread is not None:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"cam-{self.name}")
        self._thread.start()

    def _loop(self):
        fails = 0
        period = 1.0 / (self.info.get("fps") or 30) if self.is_file else 0.0
        next_t = time.monotonic()
        count, count_t = 0, time.monotonic()
        while self._running:
            cap = self._cap
            if cap is None:
                time.sleep(2.0)
                if self._running and self.open():
                    fails = 0
                continue
            if period:
                next_t += period
                delay = next_t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.monotonic()
            if not cap.grab():
                if self.is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # 동영상은 처음부터 반복
                    continue
                fails += 1
                if fails > 30:
                    cap.release()
                    self._cap = None
                    self.error = "카메라 연결이 끊겼습니다 — 다시 연결하는 중"
                time.sleep(0.01)
                continue
            fails = 0
            count += 1
            now = time.monotonic()
            if now - count_t >= 1.0:
                self.measured_fps = count / (now - count_t)
                count, count_t = 0, now
            with self._cond:
                want = self.decode_all or self._waiting > 0
            if not want:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            with self._cond:
                self._frame, self._t, self._seq = frame, now, self._seq + 1
                self._cond.notify_all()

    def read(self, after_seq=-1, timeout=1.0):
        """after_seq 보다 새 프레임을 기다려서 (frame, 시각, 번호). 시간 초과면 (None, 0, 번호)."""
        deadline = time.monotonic() + timeout
        with self._cond:
            self._waiting += 1
            try:
                while self._seq <= after_seq or self._frame is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None, 0.0, self._seq
                    self._cond.wait(remaining)
                return self._frame, self._t, self._seq
            finally:
                self._waiting -= 1

    def close(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._restore_controls()
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def list_cameras(max_index=10):
    """연결된 카메라 (번호, 이름, 해상도, 코덱 또는 '사용 중')."""
    rows = []
    for i in range(max_index):
        name = ""
        sys_dir = f"/sys/class/video4linux/video{i}"
        if os.path.isdir(sys_dir):
            with open(os.path.join(sys_dir, "name")) as f:
                name = f.read().strip()
            index_file = os.path.join(sys_dir, "index")
            if os.path.exists(index_file) and open(index_file).read().strip() != "0":
                continue                       # 같은 카메라의 메타데이터 노드
        elif sys.platform.startswith("linux"):
            continue
        cap = _open_capture(i)
        ok, frame = False, None
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ok, frame = cap.read()
        if ok and frame is not None:
            rows.append((i, name, f"{frame.shape[1]}x{frame.shape[0]}", _fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))))
        elif name:
            rows.append((i, name, "열 수 없음", "다른 프로그램이 사용 중?"))
        cap.release()
    return rows
