"""관리자 화면 (PyQt5) — 실시간 영상 + 구역/상자/상태 오버레이, QR 인증 상태, 경보 화면, 리셋 버튼.

단축키
  X  경보 해제 / 리셋        A  테스트 인증 (QR 대신)     T  테스트 경보
  B  장바구니 보관 구역(탁자) 드래그  R  사람 감시 구역(ROI) 드래그  C  장바구니 색상 등록 (클릭)
  1 / 2  가져가는 구역(핑크 테이프) 1번 · 2번 드래그
  D  구역 기본값으로          M  음소거                    Esc  설정 취소     Ctrl+Q  종료
"""
import time
import traceback

import cv2
import numpy as np
from PyQt5.QtCore import QRect, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow,
                             QPushButton, QShortcut, QSizePolicy, QVBoxLayout, QWidget)

import config

# ==================================================================== 영상 위 오버레이 (OpenCV — 스냅샷에도 남는다)
STATE_BGR = {"STANDBY": (120, 100, 80), "MONITORING": (0, 170, 250), "AUTHORIZED": (60, 150, 40),
             "ALARM": (40, 40, 210)}
BASKET_BGR = {"IN_ZONE": (60, 200, 60), "ARMING": (200, 200, 60), "OUT_PENDING": (0, 140, 255),
              "OCCLUDED": (0, 220, 255), "MISSING": (0, 140, 255), "LOST": (160, 160, 160),
              "REMOVED": (40, 40, 230), "UNARMED": (200, 200, 200), "ROBOT": (255, 160, 60),
              "CAMERA": (200, 120, 255)}
ZONE_BGR = (255, 200, 0)
SLOT_BGR = (180, 105, 255)
ROI_BGR = (0, 210, 255)


def _text(img, text, org, color, scale, bg=(0, 0, 0), thick=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + base), bg, -1)
    cv2.putText(img, text, (x, y), font, scale, color, thick, cv2.LINE_AA)


def _dashed_rect(img, box, color, thick, dash=10):
    x1, y1, x2, y2 = box
    for xa in range(x1, x2, dash * 2):
        cv2.line(img, (xa, y1), (min(xa + dash, x2), y1), color, thick)
        cv2.line(img, (xa, y2), (min(xa + dash, x2), y2), color, thick)
    for ya in range(y1, y2, dash * 2):
        cv2.line(img, (x1, ya), (x1, min(ya + dash, y2)), color, thick)
        cv2.line(img, (x2, ya), (x2, min(ya + dash, y2)), color, thick)


def draw_overlay(frame, v):
    """v: zone, roi, persons[(Detection, in_roi)], basket(Detection|None), qr[(text, pts, valid)], status, perf."""
    out = frame.copy()
    h, w = out.shape[:2]
    s = w / 1280.0
    lw = max(1, int(round(2 * s)))
    fs = 0.55 * s
    st = v["status"]

    # 구역 (보관 구역은 옅게 칠함)
    x1, y1, x2, y2 = v["zone"]
    if x2 > x1 and y2 > y1:
        sub = out[y1:y2, x1:x2]
        sub[:] = cv2.addWeighted(sub, 0.82, np.full_like(sub, ZONE_BGR), 0.18, 0)
    cv2.rectangle(out, v["roi"][:2], v["roi"][2:], ROI_BGR, lw)
    _text(out, "ALERT ROI", (v["roi"][0] + 6, v["roi"][1] + int(22 * s)), ROI_BGR, fs)
    cv2.rectangle(out, (x1, y1), (x2, y2), ZONE_BGR, lw + 1)
    _text(out, "BASKET ZONE", (x1 + 6, y2 - int(8 * s)), ZONE_BGR, fs)

    # 사람
    for det, in_roi in v["persons"]:
        color = (0, 140, 255) if in_roi else (170, 170, 170)
        cv2.rectangle(out, det.box[:2], det.box[2:], color, lw)
        _text(out, f"{det.label} {det.conf:.2f}", (det.box[0], det.box[1] - 4), color, fs * 0.9)

    # 가져가는 구역 (핑크 테이프)
    for k, r in (v.get("slots") or {}).items():
        cv2.rectangle(out, r[:2], r[2:], SLOT_BGR, lw)
        _text(out, f"SLOT {k}", (r[0] + 6, r[1] + int(22 * s)), SLOT_BGR, fs)

    # 찾은 장바구니 (얇게) + 감시 중인 장바구니마다 상태 (안 보이면 마지막 위치를 점선으로)
    for d in v.get("dets") or []:
        cv2.rectangle(out, d.box[:2], d.box[2:], (230, 230, 230), 1)
    for tr in st.get("tracks", []):
        if tr["box"] is None:
            continue
        b = tuple(int(c) for c in tr["box"])
        color = (40, 40, 230) if tr["alarm"] else (60, 200, 60) if tr["authorized"] else BASKET_BGR.get(tr["status"], (255, 255, 255))
        name = f"#{tr['slot']}" if tr["slot"] else "PACK"
        if tr["status"] == "OCCLUDED":
            label = f"{name} OCCLUDED {tr['occluded_for'] or 0:.1f}s - waiting"
        elif tr["status"] == "MISSING" and tr["grace_left"] is not None:
            label = f"{name} MISSING grace {tr['grace_left']:.1f}s"
        elif tr["status"] == "ROBOT":
            label = f"{name} ROBOT WORKING - hold"
        elif tr["status"] == "CAMERA":
            label = f"{name} CAMERA SHAKE - hold"
        else:
            label = f"{name} {tr['status']}" + (" (still there)" if tr["present_only"] else "") + (" AUTH" if tr["authorized"] else "")
        visible = tr["status"] in ("IN_ZONE", "ARMING", "OUT_PENDING", "REMOVED") and not tr["present_only"]
        if visible:
            cv2.rectangle(out, b[:2], b[2:], color, lw + 1)
            cv2.circle(out, (int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)), max(3, int(5 * s)), color, -1)
        else:
            _dashed_rect(out, b, color, lw)
        _text(out, label, (b[0], b[1] - 4), color, fs)

    # QR
    for text, pts, valid in v["qr"]:
        color = (60, 220, 60) if valid else (60, 60, 230)
        if pts is not None and len(pts) >= 3:
            cv2.polylines(out, [np.asarray(pts, np.int32).reshape(-1, 1, 2)], True, color, lw + 1)
            org = np.asarray(pts).reshape(-1, 2).min(axis=0)
        else:
            org = (10, h - 40)
        _text(out, f"QR {text} {'OK' if valid else 'INVALID'}", (org[0], org[1] - 6), color, fs)

    # 상단 상태줄
    state = st["state"]
    head = state
    if st["is_authorized"] and st.get("auth_code"):
        head += f"  {st['auth_code']}" + (f" SLOT {st['auth_slot']}" if st.get("auth_slot") else "") + f" {st['auth_remaining']:.0f}s"
    _text(out, head, (int(10 * s), int(36 * s)), (255, 255, 255), 1.0 * s, STATE_BGR[state], max(1, int(2 * s)))
    perf = v["perf"]
    _text(out, f"{perf['fps']:.1f} FPS | infer {perf['infer_ms']:.0f}ms | ROI persons {st['persons_in_roi']}"
               f" | {perf['mode']}", (int(10 * s), int(66 * s)), (230, 230, 230), fs * 0.9)
    _text(out, time.strftime("%Y-%m-%d %H:%M:%S"), (w - int(235 * s), int(34 * s)), (230, 230, 230), fs)

    if state == "ALARM":
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 0, 255), max(6, int(14 * s)))
        _text(out, "ALARM: UNAUTHORIZED BASKET REMOVAL", (int(10 * s), h - int(20 * s)), (255, 255, 255),
              0.9 * s, (0, 0, 200), max(1, int(2 * s)))
    return out


def bgr_to_qimage(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def no_signal_frame(message, w=config.CAMERA_WIDTH, h=config.CAMERA_HEIGHT):
    img = np.full((h, w, 3), 30, np.uint8)
    _text(img, "NO SIGNAL", (40, h // 2 - 20), (255, 255, 255), 1.6, (30, 30, 30), 3)
    _text(img, message.encode("ascii", "ignore").decode() or "camera", (40, h // 2 + 30), (200, 200, 200), 0.7,
          (30, 30, 30))
    return img


# ==================================================================== 영상 위젯 (드래그로 구역 지정)
class VideoView(QWidget):
    zoneSelected = pyqtSignal(str, tuple)     # "basket" / "roi", 정규화 좌표 (x1, y1, x2, y2)
    pointPicked = pyqtSignal(float, float)    # 정규화 좌표 (색상 등록)
    modeChanged = pyqtSignal(object)

    HINT = {"basket": ("장바구니 보관 구역을 드래그하세요  (Esc 취소)", QColor(0, 200, 255)),
            "roi": ("사람 감시 구역(ROI)을 드래그하세요  (Esc 취소)", QColor(255, 210, 0)),
            "color": ("장바구니 몸통을 클릭하면 색상을 등록합니다  (Esc 취소)", QColor(255, 120, 255)),
            "slot1": ("1번 가져가는 구역(핑크 테이프)을 드래그하세요  (Esc 취소)", QColor(255, 105, 180)),
            "slot2": ("2번 가져가는 구역(핑크 테이프)을 드래그하세요  (Esc 취소)", QColor(255, 105, 180))}

    def __init__(self):
        super().__init__()
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self._img = None
        self._mode = None
        self._drag = None          # (시작 QPoint, 현재 QPoint)
        self.placeholder = "카메라 · 모델 준비 중…"
        self.alarm = False

    @property
    def mode(self):
        return self._mode

    def set_mode(self, mode):
        self._mode = mode
        self._drag = None
        self.setCursor(Qt.CrossCursor if mode else Qt.ArrowCursor)
        self.modeChanged.emit(mode)
        self.update()

    def set_image(self, img):
        self._img = img
        self.update()

    def _target(self):
        if self._img is None or self._img.width() == 0:
            return QRect()
        iw, ih = self._img.width(), self._img.height()
        scale = min(self.width() / iw, self.height() / ih)
        tw, th = int(iw * scale), int(ih * scale)
        return QRect((self.width() - tw) // 2, (self.height() - th) // 2, tw, th)

    def _norm(self, pos):
        r = self._target()
        if r.isEmpty():
            return None
        return (min(max((pos.x() - r.x()) / r.width(), 0.0), 1.0),
                min(max((pos.y() - r.y()) / r.height(), 0.0), 1.0))

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(15, 15, 15))
        if self._img is None:
            p.setPen(QColor(200, 200, 200))
            p.setFont(QFont(self.font().family(), 14))
            p.drawText(self.rect(), Qt.AlignCenter, self.placeholder)
            return
        target = self._target()
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.drawImage(target, self._img)
        if self._mode:
            text, color = self.HINT[self._mode]
            p.setFont(QFont(self.font().family(), 13, QFont.Bold))
            band = QRect(target.x(), target.y(), target.width(), 40)
            p.fillRect(band, QColor(0, 0, 0, 170))
            p.setPen(color)
            p.drawText(band, Qt.AlignCenter, text)
            if self._drag:
                r = QRect(self._drag[0], self._drag[1]).normalized().intersected(target)
                fill = QColor(color)
                fill.setAlpha(60)
                p.fillRect(r, fill)
                p.setPen(QPen(color, 2, Qt.DashLine))
                p.drawRect(r)

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton or not self._mode:
            return
        if self._mode == "color":
            n = self._norm(e.pos())
            if n:
                self.pointPicked.emit(*n)
            self.set_mode(None)
        else:
            self._drag = (e.pos(), e.pos())
            self.update()

    def mouseMoveEvent(self, e):
        if self._drag:
            self._drag = (self._drag[0], e.pos())
            self.update()

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton or not self._drag:
            return
        a, b = self._norm(self._drag[0]), self._norm(e.pos())
        mode = self._mode
        self._drag = None
        if a and b and abs(a[0] - b[0]) > 0.02 and abs(a[1] - b[1]) > 0.02:
            self.zoneSelected.emit(mode, (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])))
            self.set_mode(None)
        else:
            self.update()     # 너무 작게 그리면 무시하고 다시 그리게 둠


# ==================================================================== 처리 스레드
class VisionWorker(QThread):
    frameReady = pyqtSignal(QImage, dict)
    eventsReady = pyqtSignal(list)
    alarmRaised = pyqtSignal(dict)
    message = pyqtSignal(str)
    quitRequested = pyqtSignal()

    def __init__(self, pipeline):
        super().__init__()
        self.pipeline = pipeline

    def run(self):
        try:
            self.pipeline.start(notify=self.message.emit)
        except Exception as e:
            traceback.print_exc()
            self.message.emit(f"초기화 실패: {type(e).__name__}: {e}")
            return
        while not self.isInterruptionRequested():
            try:
                res = self.pipeline.step()
            except Exception as e:
                traceback.print_exc()
                self.message.emit(f"처리 오류: {type(e).__name__}: {e}")
                self.msleep(300)
                continue
            if res is None:
                continue
            if self.pipeline.quit_requested:     # 웹 관리자 화면에서 "감시 끄기"
                self.quitRequested.emit()
                return
            self.frameReady.emit(bgr_to_qimage(res.frame), res.status)
            if res.events:
                self.eventsReady.emit(res.events)
            if res.alarm:
                payload = dict(res.alarm)
                payload["qimage"] = bgr_to_qimage(payload.pop("image"))
                self.alarmRaised.emit(payload)


# ==================================================================== 메인 창
STATE_STYLE = {"STANDBY": ("#455A64", "white"), "MONITORING": ("#F9A825", "black"),
               "AUTHORIZED": ("#2E7D32", "white"), "ALARM": ("#C62828", "white")}
LEVEL_COLOR = {"info": "#B0BEC5", "ok": "#81C784", "warn": "#FFB74D", "alarm": "#EF5350"}


class AdminWindow(QMainWindow):
    def __init__(self, pipeline):
        super().__init__()
        self.pipeline = pipeline
        self.setWindowTitle("장바구니 무단 반출 경보 — 관리자")
        self.resize(1560, 880)
        self._status = {}
        self._flash_on = False
        self._muted = False
        self._build()
        self._shortcuts()

        self.flash = QTimer(self, interval=400, timeout=self._flash_tick)
        self.worker = VisionWorker(pipeline)
        self.worker.frameReady.connect(self._on_frame)
        self.worker.eventsReady.connect(self._on_events)
        self.worker.alarmRaised.connect(self._on_alarm)
        self.worker.message.connect(self._on_message)
        self.worker.quitRequested.connect(self.close)
        self.worker.start()

    # ---------------------------------------------------------- 화면 구성
    def _build(self):
        central = QWidget(objectName="central")
        self.setCentralWidget(central)
        self.setStyleSheet("""
            QWidget#central { background: #1E1E1E; }
            QLabel { color: #ECEFF1; }
            QLabel.key { color: #90A4AE; }
            QPushButton { background: #37474F; color: white; border: 0; border-radius: 6px; padding: 8px; font-size: 13px; }
            QPushButton:hover { background: #455A64; }
            QPushButton:checked { background: #6A1B9A; }
            QPushButton#reset { background: #B71C1C; font-size: 17px; font-weight: bold; padding: 14px; }
            QPushButton#reset:hover { background: #D32F2F; }
            QListWidget { background: #121212; color: #ECEFF1; border: 1px solid #333; font-size: 12px; }
            QFrame#alarmBox { background: #7F0000; border: 3px solid #FF5252; border-radius: 8px; }
        """)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)

        self.video = VideoView()
        self.video.zoneSelected.connect(self._on_zone)
        self.video.pointPicked.connect(lambda x, y: self.pipeline.post("calibrate_color", point=(x, y)))
        self.video.modeChanged.connect(self._on_mode)
        root.addWidget(self.video, 1)

        side = QVBoxLayout()
        side_w = QWidget()
        side_w.setFixedWidth(400)
        side_w.setLayout(side)
        root.addWidget(side_w)

        self.state_label = QLabel("시작 중…", alignment=Qt.AlignCenter)
        self.state_label.setMinimumHeight(64)
        self.state_label.setStyleSheet("font-size: 26px; font-weight: bold; border-radius: 8px; background: #455A64;")
        side.addWidget(self.state_label)

        grid = QGridLayout()
        self.info = {}
        for row, (key, title) in enumerate([("auth", "QR 인증"), ("basket", "장바구니"), ("persons", "감시 구역 인원"),
                                            ("detect", "인식 방식"), ("perf", "처리 속도"), ("camera", "카메라"),
                                            ("voice", "경고 음성"), ("vreset", "음성 해제"), ("robot", "로봇 상태"),
                                            ("web", "웹 연동")]):
            k = QLabel(title)
            k.setProperty("class", "key")
            k.setStyleSheet("color: #90A4AE;")
            v = QLabel("-")
            v.setWordWrap(True)
            v.setStyleSheet("font-size: 14px;")
            grid.addWidget(k, row, 0, Qt.AlignTop)
            grid.addWidget(v, row, 1)
            self.info[key] = v
        grid.setColumnStretch(1, 1)
        self.info_box = QWidget()
        self.info_box.setLayout(grid)
        side.addWidget(self.info_box)          # 경보 중에는 숨기고 그 자리에 경보 패널

        # 경보 패널
        self.alarm_box = QFrame(objectName="alarmBox")
        ab = QVBoxLayout(self.alarm_box)
        self.alarm_title = QLabel(f"⚠ {config.ALARM_TITLE}", alignment=Qt.AlignCenter)
        self.alarm_title.setStyleSheet("font-size: 22px; font-weight: bold; color: white;")
        self.alarm_time = QLabel("", alignment=Qt.AlignCenter)
        self.alarm_time.setStyleSheet("font-size: 15px; color: white;")
        self.alarm_reason = QLabel("", alignment=Qt.AlignCenter, wordWrap=True)
        self.alarm_reason.setStyleSheet("font-size: 13px; color: #FFCDD2;")
        self.alarm_snap = QLabel(alignment=Qt.AlignCenter)
        self.alarm_snap_caption = QLabel("", alignment=Qt.AlignCenter, wordWrap=True)
        self.alarm_snap_caption.setStyleSheet("font-size: 11px; color: #FFCDD2;")
        self.alarm_basket = QLabel("", alignment=Qt.AlignCenter, wordWrap=True)
        self.alarm_basket.setStyleSheet("font-size: 14px; color: white; font-weight: bold;")
        for wdg in (self.alarm_title, self.alarm_time, self.alarm_reason, self.alarm_snap, self.alarm_snap_caption,
                    self.alarm_basket):
            ab.addWidget(wdg)
        self.alarm_box.hide()
        side.addWidget(self.alarm_box)

        self.reset_btn = QPushButton("경보 해제 / 리셋  (X)", objectName="reset")
        self.reset_btn.clicked.connect(self._reset)
        side.addWidget(self.reset_btn)

        buttons = QGridLayout()
        self.btn = {}
        for i, (key, text, slot) in enumerate([
            ("auth", "테스트 인증 (A)", lambda: self.pipeline.post("authorize")),
            ("test", "테스트 경보 (T)", lambda: self.pipeline.post("test_alarm")),
            ("basket", "보관 구역 설정 (B)", lambda: self._toggle_mode("basket")),
            ("roi", "감시 구역 설정 (R)", lambda: self._toggle_mode("roi")),
            ("color", "색상 등록 (C)", lambda: self._toggle_mode("color")),
            ("mute", "음소거 (M)", self._toggle_mute),
        ]):
            b = QPushButton(text)
            b.clicked.connect(slot)
            if key in ("basket", "roi", "color", "mute"):
                b.setCheckable(True)
            buttons.addWidget(b, i // 2, i % 2)
            self.btn[key] = b
        side.addLayout(buttons)

        side.addWidget(QLabel("이벤트 기록"))
        self.log = QListWidget()
        side.addWidget(self.log, 1)

        self.statusBar().setStyleSheet("color: #B0BEC5; background: #121212;")
        self.statusBar().showMessage("X 경보 해제 · A 테스트 인증 · T 테스트 경보 · B 보관 구역 · R 감시 구역 · "
                                     "C 색상 등록 · D 구역 기본값 · M 음소거 · Esc 취소 · Ctrl+Q 종료")

    def _shortcuts(self):
        keys = {"X": self._reset, "A": lambda: self.pipeline.post("authorize"),
                "T": lambda: self.pipeline.post("test_alarm"), "B": lambda: self._toggle_mode("basket"),
                "R": lambda: self._toggle_mode("roi"), "C": lambda: self._toggle_mode("color"),
                "D": lambda: self.pipeline.post("default_zones"), "M": self._toggle_mute,
                "1": lambda: self._toggle_mode("slot1"), "2": lambda: self._toggle_mode("slot2"),
                "Esc": lambda: self.video.set_mode(None), "Ctrl+Q": self.close}
        for seq, slot in keys.items():
            QShortcut(QKeySequence(seq), self, activated=slot)

    # ---------------------------------------------------------- 동작
    def _toggle_mode(self, mode):
        self.video.set_mode(None if self.video.mode == mode else mode)

    def _on_mode(self, mode):
        for key in ("basket", "roi", "color"):
            self.btn[key].setChecked(mode == key)
        if mode in ("slot1", "slot2"):
            self.statusBar().showMessage(f"{mode[4:]}번 가져가는 구역을 드래그하세요 (Esc 취소)")

    def _on_zone(self, kind, rect):
        self.pipeline.post("set_zone", kind=kind, rect=rect)

    def _toggle_mute(self):
        self._muted = not self._muted
        self.btn["mute"].setChecked(self._muted)
        self.btn["mute"].setText("음소거 해제 (M)" if self._muted else "음소거 (M)")
        self.pipeline.post("mute", value=self._muted)

    def _reset(self):
        self.pipeline.post("reset")

    def _on_message(self, text):
        self.video.placeholder = text
        self.video.update()
        self._add_log(time.strftime("%H:%M:%S"), text, "info")

    # ---------------------------------------------------------- 처리 스레드 → 화면
    def _on_frame(self, img, st):
        self.video.set_image(img)
        self._status = st
        state = st["state"]
        if state == "ALARM":
            if not self.flash.isActive():
                self._show_alarm(True)
        elif self.flash.isActive() or self.alarm_box.isVisible():
            self._show_alarm(False)
        if state != "ALARM" or not self._flash_on:
            bg, fg = STATE_STYLE[state]
            self.state_label.setStyleSheet(f"font-size: 26px; font-weight: bold; border-radius: 8px;"
                                           f" background: {bg}; color: {fg};")
        self.state_label.setText(st["state_text"])

        if st["is_authorized"]:
            extra = " · 반출 진행 중" if st["authorized_removal"] else ""
            self.info["auth"].setText(f"<b style='color:#81C784'>인증됨</b> {st['auth_code']} "
                                      f"({st['auth_source']}) · 남은 {st['auth_remaining']:.0f}초{extra}")
        else:
            self.info["auth"].setText("<span style='color:#FFB74D'>미인증</span>")
        basket = st["basket_text"]
        if st["basket"] == "OCCLUDED" and st["occluded_for"] is not None:
            basket += f" ({st['occluded_for']:.1f}초)"
        elif st["basket"] == "MISSING" and st["grace_left"] is not None:
            basket += f" (유예 {st['grace_left']:.1f}초 남음)"
        if state == "ALARM":
            self.alarm_basket.setText(("장바구니 제자리 복귀 확인 — 곧 자동 해제" if st.get("clear_on_return") else "장바구니 제자리 복귀 확인 — 확인 후 [경보 해제]") if st["basket_in_zone_now"]
                                      else "장바구니: 보관 구역에 없음")
        self.info["basket"].setText(basket)
        self.info["persons"].setText(f"{st['persons_in_roi']}명")
        self.info["detect"].setText(st["detect_text"])
        self.info["perf"].setText(st["perf_text"])
        self.info["camera"].setText(st["camera_text"])
        self.info["voice"].setText(st["voice_text"])
        self.info["web"].setText(st.get("web_text", "꺼짐"))
        self.info["robot"].setText(st.get("robot_text", "-"))
        self.info["vreset"].setText(st.get("voice_reset_text", "-"))

    def _on_events(self, events):
        for e in events:
            self._add_log(e["time"], e["message"], e["level"])

    def _add_log(self, when, message, level):
        item = QListWidgetItem(f"{when}  {message}")
        item.setForeground(QColor(LEVEL_COLOR.get(level, "#ECEFF1")))
        self.log.insertItem(0, item)
        while self.log.count() > 300:
            self.log.takeItem(self.log.count() - 1)

    def _on_alarm(self, a):
        self.alarm_time.setText(f"발생 시각 {a['time']}")
        self.alarm_reason.setText(a["reason"])
        pix = QPixmap.fromImage(a["qimage"]).scaled(360, 240, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.alarm_snap.setFixedHeight(pix.height())
        self.alarm_snap.setPixmap(pix)
        snap = a.get("snapshot") or ""
        self.alarm_snap_caption.setText(f"{a['caption']} · {snap.replace(chr(92), '/').split('/')[-1]}")
        self.alarm_snap_caption.setToolTip(snap)
        if not self.flash.isActive():
            self._show_alarm(True)
        self.raise_()
        self.activateWindow()

    def _show_alarm(self, on):
        self.info_box.setVisible(not on)
        self.alarm_box.setVisible(on)
        # 점멸 배경과 같은 빨강이면 묻히므로 경보 중에는 흰 바탕 버튼
        self.reset_btn.setStyleSheet("QPushButton#reset { background: white; color: #B71C1C; border: 3px solid #FFCDD2; }"
                                     if on else "")
        if on:
            self.flash.start()
        else:
            self.flash.stop()
            self._flash_on = False
            self.centralWidget().setStyleSheet("")

    def _flash_tick(self):
        self._flash_on = not self._flash_on
        on = self._flash_on
        self.centralWidget().setStyleSheet(f"QWidget#central {{ background: {'#B71C1C' if on else '#3B0000'}; }}")
        self.state_label.setStyleSheet(f"font-size: 26px; font-weight: bold; border-radius: 8px;"
                                       f" background: {'#FFFFFF' if on else '#C62828'};"
                                       f" color: {'#C62828' if on else '#FFFFFF'};")
        self.alarm_box.setStyleSheet(f"QFrame#alarmBox {{ background: {'#B71C1C' if on else '#7F0000'};"
                                     f" border: 3px solid #FF5252; border-radius: 8px; }}")

    def closeEvent(self, e):
        self.flash.stop()
        self.worker.requestInterruption()
        self.worker.wait(3000)
        self.pipeline.close()
        super().closeEvent(e)

