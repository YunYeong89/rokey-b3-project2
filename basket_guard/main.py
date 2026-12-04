"""장바구니 무단 반출 경보 — 실행 진입점 + 처리 파이프라인.

  python main.py                      # 기본 카메라(config.CAMERA_INDEX)로 관리자 화면 실행
  python main.py --camera 2           # C270 이 2번일 때
  python main.py --list-cameras       # 연결된 카메라 번호 확인
  python main.py --make-markers       # 장바구니용 ArUco 마커 · 테스트 QR 이미지 만들기 (data/markers/)
  python main.py --source clip.mp4    # 카메라 대신 동영상 (반복 재생, 테스트용)
  python main.py --no-yolo            # ultralytics 없이 (움직임으로 사람 대신)
  python main.py --headless           # 창 없이 실행 (웹 관리자 화면 🛒 반출 감시 탭으로 보기)

웹 연동 (web_link.py): 127.0.0.1:8010 으로 영상·상태를 내보내고, 웹 키오스크에서 QR 수령이 완료되면
웹 서버가 {"cmd": "authorize", "code": "A-017"} 을 보내 반출을 허용한다.

처리 흐름 (VisionWorker 스레드에서 step() 반복)
  카메라 최신 프레임 → 움직임(매 프레임, 저해상도) → [추론 차례면] YOLO 사람 + 장바구니
  → QR (별도 스레드) → StateManager.update() → 오버레이 → 이벤트 처리(경보 음성 · 스냅샷 · 기록)
  대기 모드: 10fps 로만 프레임을 풀고, 추론은 2.5fps (움직임이 보이면 즉시 추론 + 감시 모드 전환)
"""
import argparse
import json
import math
import os
import queue
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

import config
from camera import Camera, list_cameras
from admin_ui import AdminWindow, draw_overlay, no_signal_frame
from detector import (AsyncQRScanner, BasketScanner, MotionDetector, PersonDetector, PresenceChecker, QRReader,
                      SceneChecker, aruco_api, norm_to_px, overlap_ratio)
from state_manager import Event, MultiGuard, Observation, State


class AlreadyRunning(RuntimeError):
    """다른 감시 프로그램이 이미 웹 연동 포트(카메라)를 쓰는 중"""


@dataclass
class StepResult:
    frame: np.ndarray                    # 오버레이를 그린 BGR 영상
    status: dict
    events: list = field(default_factory=list)   # [{"time", "kind", "message", "level"}]
    alarm: dict | None = None            # 경보가 막 울렸으면 {"time", "reason", "image", "caption", "snapshot"}


class GuardPipeline:
    def __init__(self, source=None, qr_source=None, basket_method=None, use_yolo=True, imgsz=None,
                 tune_camera=True):
        self.runtime = config.load_runtime()
        self.camera = Camera(config.CAMERA_INDEX if source is None else source, tune=tune_camera)
        qr_src = config.QR_CAMERA_INDEX if qr_source is None else qr_source
        self.qr_enabled = config.QR_SCAN_ON_CAMERA or qr_source is not None
        self.qr_camera = Camera(qr_src, name="qr", tune=False) if (self.qr_enabled and qr_src is not None) else None
        self.persons = PersonDetector(imgsz=imgsz) if use_yolo else None          # 사람: YOLOv8n 매 프레임
        self.scanner = BasketScanner(config.BASKET_TEXT_PROMPTS if use_yolo else [],   # 장바구니: 별도 스레드
                                     color_calib=self.runtime.get("color"))
        self.basket = self.scanner.helper      # ArUco · 색상 등록 (C 키)
        self.motion = MotionDetector()
        self._presence = {}                    # 장바구니(Track)마다: 인식이 끊겼을 때 마지막 자리 모습 비교
        self.voice = None                      # 경보 중 "경보 해제해줘" 듣기 (start)
        self.scene = SceneChecker()            # 카메라 흔들림 · 이동 · 가림
        self._pending_events = []              # 시작할 때 생긴 이벤트 (해제 안 된 경보 이어서 등)
        self._pending_alarm = None
        self.qr = AsyncQRScanner(QRReader(), camera=self.qr_camera)
        self.alert = None                      # start() 에서 (pygame 초기화가 처리 스레드에서 되도록)
        self.bridge = None
        if config.WEB_BRIDGE_ENABLE:
            from web_link import GuardBridge
            self.bridge = GuardBridge(self.post)
        self.quit_requested = False            # 웹에서 "감시 끄기"
        from web_link import RobotStatusWatcher
        self.robot = RobotStatusWatcher()      # 웹 로봇 상태: 바구니에 담는 중이면 판단 보류

        self._frame_size = (config.CAMERA_WIDTH, config.CAMERA_HEIGHT)
        self._zone_px = self._roi_px = None
        self._slots_px = {}
        self.sm = None
        self._apply_zones(0.0)

        self._cmds = queue.Queue()
        self._seq = -1
        self._last_step_t = 0.0
        self._last_infer_t = -math.inf
        self._fps = 0.0
        self._infer_ms = 0.0
        self._persons = []                     # [(Detection, ROI 안인지)] — 대기 모드에선 마지막 추론 결과 유지
        self._baskets = []                     # 마지막 장바구니 찾기 결과 [Detection]
        self._basket_seq = 0
        self._history = deque()                # [(t, 오버레이 영상)] 반출 시작 순간 스냅샷용
        self._last_hist_t = -math.inf
        self._last_basket_frame = None
        self._closed = False

    # ---------------------------------------------------------- 시작 · 종료
    def start(self, notify=print):
        if self.bridge is not None:            # 웹 연동 포트를 가장 먼저: 이미 하나 돌고 있으면 바로 멈춤 (카메라 · CPU 다툼 방지)
            if self.bridge.start():
                notify(f"웹 연동 http://{self.bridge.host}:{self.bridge.port} (관리자 화면 🛒 반출 감시 탭)")
            else:
                notify(f"{self.bridge.error} — 감시 프로그램이 이미 실행 중이라 이 창은 멈춥니다")
                self.quit_requested = True
                raise AlreadyRunning(self.bridge.error)
        notify("카메라 여는 중…")
        if not self.camera.open():
            notify(f"{self.camera.error} — 2초마다 다시 시도합니다")
        self.camera.start()
        if self.qr_camera is not None:
            if not self.qr_camera.open():
                notify(f"QR 카메라: {self.qr_camera.error}")
            self.qr_camera.start()
        if self.persons is not None:
            notify(f"{self.persons.kind} 불러오는 중… (처음 한 번은 가중치 다운로드)")
            if not self.persons.load():
                notify(f"{self.persons.error} → 움직임으로 사람을 대신 감지합니다")
        if self.scanner.prompts:
            notify("장바구니 인식(YOLO-World) 불러오는 중…")
        if not self.scanner.load():
            notify(self.scanner.error)
        self.scanner.start()
        self.alert = _make_alert()
        self._restore_alarm()                  # 해제 안 된 경보가 남아 있으면 이어서 울림
        if config.VOICE_RESET_ENABLE:
            from voice_reset import VoiceReset
            self.voice = VoiceReset(self.alert, self.post)
            self.voice.start()
        if self.qr_enabled:
            self.qr.start()
        self.robot.start()
        notify("감시 시작")

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.bridge is not None:
            self.bridge.stop()
        self.robot.stop()
        self.scanner.stop()
        if self.voice is not None:
            self.voice.stop()
        self.qr.stop()
        if self.alert is not None:
            self.alert.close()
        self.camera.close()
        if self.qr_camera is not None:
            self.qr_camera.close()

    def post(self, cmd, **kw):
        """화면(다른 스레드)에서 보내는 명령. 다음 step() 시작 때 처리."""
        self._cmds.put((cmd, kw))

    # ---------------------------------------------------------- 한 프레임
    def step(self):
        active = self.sm.state != State.STANDBY
        self.camera.decode_all = active
        delay = self._last_step_t + 1.0 / (config.MAX_FPS if active else config.STANDBY_FRAME_FPS) - time.monotonic()
        if delay > 0:
            time.sleep(delay)

        frame, _, seq = self.camera.read(after_seq=self._seq, timeout=1.0)
        t = time.monotonic()
        if frame is None:
            pending, self._pending_events = self._pending_events, []
            events = self._finish_events(pending + self._run_commands(None, t), None)
            alarm, self._pending_alarm = self._pending_alarm, None
            res = StepResult(no_signal_frame(self.camera.error or "no camera frame"), self._status(t), events, alarm)
            if self.bridge is not None:
                self.bridge.publish(res.frame, res.status, res.events, alarm)
            return res
        self._seq = seq
        if self._last_step_t:
            self._fps = 0.9 * self._fps + 0.1 / max(t - self._last_step_t, 1e-3)
        self._last_step_t = t

        h, w = frame.shape[:2]
        events, self._pending_events = self._pending_events, []
        if (w, h) != self._frame_size:
            self._frame_size = (w, h)
            events += self._apply_zones(t)
        events += self._run_commands(frame, t)

        # 움직임은 매 프레임 (가벼움), 사람/장바구니 인식은 차례가 됐을 때만
        motion = self.motion.update(frame, [self._zone_px, self._roi_px])
        infer = active or motion.motion or t - self._last_infer_t >= 1.0 / config.STANDBY_INFER_FPS
        if infer:
            t0 = time.perf_counter()
            if self.persons is not None and self.persons.available:
                persons, _ = self.persons.detect(frame)
            else:
                persons = list(motion.boxes)
            self._persons = [(d, overlap_ratio(d.box, self._roi_px) >= config.PERSON_IN_ROI_OVERLAP) for d in persons]
            self._infer_ms = (time.perf_counter() - t0) * 1000
            self._last_infer_t = t
        self.scanner.submit(frame, t)          # 장바구니는 별도 스레드가 BASKET_DETECT_SEC 마다
        seq, dets, _ = self.scanner.latest()
        fresh = seq != self._basket_seq
        if fresh:
            self._basket_seq, self._baskets = seq, dets

        self.qr.enabled = self.qr_enabled and self.sm.state in (State.STANDBY, State.MONITORING)
        self.qr.submit(frame)
        qr_new = self.qr.take()

        scene_ok = self.scene.check(frame)     # 카메라 흔들림 · 이동 · 가림
        new = self.sm.update(Observation(
            t=t, inferred=infer or fresh, persons=[d.box for d, _ in self._persons],
            motion=motion.motion, qr_codes=[r.text for r in qr_new],
            robot_busy=self.robot.busy, scene_ok=scene_ok, basket_fresh=fresh),
            boxes=[d.box for d in self._baskets] if fresh else None,
            present_fn=lambda tr: self._presence_for(tr.id).check(frame, tr.sm.last_box))
        events += new
        if any(e.kind == "camera_moved" for e in new):   # 카메라가 움직임 → 기억한 모습 버리고 새 화면에서 다시
            self.scene.reset()
            self._presence.clear()
        # 보관 구역에서 잘 보이고 아무것도 안 가릴 때 모습 기억 (장바구니 2초 · 화면 전체 10초마다 새로)
        if fresh and scene_ok and not self.robot.busy:
            for tr in self.sm.tracks:
                box = tr.sm.last_box
                if (tr.last_det_t == t and box is not None and tr.sm.basket_status.value == "IN_ZONE"
                        and not tr.sm.present_only and not any(overlap_ratio(box, p.box) > 0.05 for p, _ in self._persons)):
                    self._presence_for(tr.id).remember(frame, box, t)
                    self.scene.remember(frame, t)
        alive = {tr.id for tr in self.sm.tracks}
        for tid in [k for k in self._presence if k not in alive]:
            del self._presence[tid]

        status = self._status(t)
        qr_draw = [] if self.qr_camera is not None else [(r.text, r.points, config.is_valid_qr(r.text))
                                                          for r in self.qr.recent]
        annotated = draw_overlay(frame, {
            "zone": self._zone_px, "roi": self._roi_px, "slots": self._slots_px, "persons": self._persons,
            "dets": self._baskets, "qr": qr_draw, "status": status,
            "perf": {"fps": self._fps, "infer_ms": self._infer_ms,
                     "mode": "full rate" if active else f"standby {config.STANDBY_INFER_FPS:g}fps infer"}})
        self._remember(t, annotated, fresh and bool(self._baskets))

        alarm = {}
        out = self._finish_events(events, annotated, alarm)
        if self._pending_alarm is not None:    # 다시 켜졌을 때 이어서 울리는 경보 (화면에 스냅샷)
            alarm.update(self._pending_alarm)
            self._pending_alarm = None
        if self.bridge is not None:
            self.bridge.publish(annotated, status, out, alarm or None, raw=frame)
        return StepResult(annotated, status, out, alarm or None)

    # ---------------------------------------------------------- 명령 · 이벤트
    def _run_commands(self, frame, t):
        ev = []
        while True:
            try:
                cmd, kw = self._cmds.get_nowait()
            except queue.Empty:
                return ev
            if cmd == "reset":
                ev += self.sm.reset(t)
                if kw.get("source"):
                    ev[-1].message = f"{kw['source']}으로 경보 해제 — 대기 모드로 복귀"
                    if kw.get("heard"):
                        ev[-1].message += f" (\"{kw['heard']}\")"
            elif cmd == "authorize":     # 키오스크 수령 완료(웹, 주문의 구역 번호) 또는 A 키 / 웹 테스트
                ev += self.sm.authorize(t, kw.get("code", "MANUAL-TEST"), kw.get("source", "키보드"), kw.get("slot"))
            elif cmd == "quit":
                self.quit_requested = True
                ev.append(Event("quit", "웹에서 감시 끄기 요청", t, "warn"))
            elif cmd == "test_alarm":
                ev += self.sm.force_alarm(t)
            elif cmd == "mute":
                if self.alert is not None:
                    self.alert.set_muted(kw["value"])
                ev.append(Event("mute", "음소거" if kw["value"] else "음소거 해제", t))
            elif cmd in ("set_zone", "default_zones"):
                if cmd == "set_zone" and kw["kind"].startswith("slot"):
                    k = kw["kind"][4:]
                    self.runtime.setdefault("slots", {})[k] = [round(v, 4) for v in kw["rect"]]
                    name = f"{k}번 가져가는 구역"
                elif cmd == "set_zone":
                    key = "basket_zone" if kw["kind"] == "basket" else "alert_roi"
                    self.runtime[key] = [round(v, 4) for v in kw["rect"]]
                    name = "장바구니 보관 구역(탁자)" if kw["kind"] == "basket" else "사람 감시 구역(ROI)"
                else:
                    defaults = config.default_runtime()
                    for key in ("basket_zone", "alert_roi", "slots"):
                        self.runtime[key] = defaults[key]
                    name = "구역 기본값"
                config.save_runtime(self.runtime)
                self._presence.clear()
                ev += self._apply_zones(t)
                ev.append(Event("zones", f"{name} 저장 ({os.path.relpath(config.ZONES_PATH, config.BASE_DIR)})", t, "ok"))
            elif cmd == "calibrate_color":
                if frame is None:
                    ev.append(Event("color", "영상이 없어 색상을 등록할 수 없습니다", t, "warn"))
                    continue
                h, w = frame.shape[:2]
                ok, msg = self.basket.calibrate_color(frame, (kw["point"][0] * w, kw["point"][1] * h))
                if ok:
                    self.runtime["color"] = self.basket.color
                    config.save_runtime(self.runtime)
                ev.append(Event("color", msg, t, "ok" if ok else "warn"))

    def _finish_events(self, events, annotated, alarm=None):
        out = []
        for e in events:
            when = datetime.now()
            if self.alert is not None:
                self.alert.log_event(when, e.kind, e.message)
            out.append({"time": when.strftime("%H:%M:%S"), "kind": e.kind, "message": e.message, "level": e.level})
            if self.alert is None:
                continue
            if e.kind == "alarm" and annotated is not None and alarm is not None:
                alarm.update(self._raise_alarm(e, annotated, when))
            elif e.kind == "authorized" and config.AUTH_VOICE:
                self.alert.announce(config.AUTH_VOICE)
            elif e.kind == "reset":
                self.alert.stop_alarm()
                _clear_alarm_state()
            elif e.kind == "returned" and self.sm.state == State.ALARM:
                if config.STOP_VOICE_WHEN_RETURNED:
                    self.alert.stop_alarm()
                else:                                   # 경보음은 계속, 안내 음성만 "경보를 해제해주세요" 로
                    self.alert.set_alarm_voice(config.RETURNED_VOICE)
        return out

    def _raise_alarm(self, e, annotated, when):
        self.alert.start_alarm()              # 바로 돌아옴 (재생은 별도 스레드)
        snap = self.alert.save_snapshot(annotated, "alarm", when)
        evidence, caption = self._evidence(e.data.get("evidence_t", e.t), e.t)
        ev_path = self.alert.save_snapshot(evidence, "evidence", when) if evidence is not None else None
        print(f"[ALARM] {when:%Y-%m-%d %H:%M:%S} {e.message} → {snap}", flush=True)
        info = {"time": when.strftime("%Y-%m-%d %H:%M:%S"), "reason": e.data.get("reason", ""),
                "caption": caption, "snapshot": os.path.relpath(snap, config.BASE_DIR) if snap else None}
        _save_alarm_state({**info, "image_path": ev_path or snap})   # 다시 켜져도 이어서 울리게
        return {**info, "image": evidence if evidence is not None else annotated}

    def _restore_alarm(self):
        saved = _load_alarm_state()
        if not saved:
            return
        t = time.monotonic()
        self._pending_events += self.sm.restore_alarm(t, saved.get("reason", ""), saved.get("time", ""))
        img = cv2.imread(saved.get("image_path") or "") if saved.get("image_path") else None
        self._pending_alarm = {k: saved.get(k) for k in ("time", "reason", "snapshot")}
        self._pending_alarm["caption"] = "다시 켜진 뒤 이어서 울리는 경보 · " + (saved.get("caption") or "")
        self._pending_alarm["image"] = img if img is not None else no_signal_frame("restored alarm")
        self.alert.start_alarm()

    def _remember(self, t, annotated, basket_seen):
        if t - self._last_hist_t >= 0.25:
            self._history.append((t, annotated))
            self._last_hist_t = t
            while self._history and t - self._history[0][0] > config.EVIDENCE_BUFFER_SEC:
                self._history.popleft()
            if basket_seen:
                self._last_basket_frame = (t, annotated)

    def _evidence(self, evidence_t, alarm_t):
        """반출이 시작된 순간의 화면 (없으면 장바구니가 마지막으로 보인 화면)."""
        if alarm_t - evidence_t < 0.05:
            return None, "경보 순간 화면"
        before = [(ht, f) for ht, f in self._history if ht <= evidence_t]
        if before:
            ht, frame = before[-1]
            return frame, f"반출 시작 순간 ({alarm_t - ht:.1f}초 전)"
        if self._last_basket_frame is not None:
            ht, frame = self._last_basket_frame
            return frame, f"장바구니가 마지막으로 보인 순간 ({alarm_t - ht:.1f}초 전)"
        return None, "경보 순간 화면"

    def _apply_zones(self, t):
        w, h = self._frame_size
        self._zone_px = norm_to_px(self.runtime["basket_zone"], w, h)
        self._roi_px = norm_to_px(self.runtime["alert_roi"], w, h)
        self._slots_px = {k: norm_to_px(v, w, h) for k, v in (self.runtime.get("slots") or {}).items()}
        if self.sm is None:
            self.sm = MultiGuard(self._zone_px, self._roi_px, w, self._slots_px)
            return []
        return self.sm.set_geometry(self._zone_px, self._roi_px, w, t, self._slots_px)

    def _presence_for(self, tid):
        if tid not in self._presence:
            self._presence[tid] = PresenceChecker()
        return self._presence[tid]

    # ---------------------------------------------------------- 화면 표시용 상태
    def _status(self, t):
        st = self.sm.status(t)
        if self.persons is not None and self.persons.available:
            person = f"사람: {self.persons.kind} ({self.persons.imgsz}px)"
        elif self.persons is not None and self.persons.error is None:
            person = f"사람: {self.persons.kind} 준비 중"
        else:
            person = "사람: 움직임으로 대신 (YOLO 없음)"
        methods = self.scanner.methods()
        found = ", ".join(sorted({d.label for d in self._baskets})) or "없음"
        basket = (f"장바구니: {' + '.join(methods)} · {self.scanner.last_ms:.0f}ms/{config.BASKET_DETECT_SEC:g}초 · 지금 보임: {found}"
                  if methods else "장바구니: 인식 방법 없음")
        if self.qr_enabled:
            qr = f"QR: {self.qr.reader.engine} ({'별도 카메라' if self.qr_camera is not None else '메인 카메라'})"
        else:
            qr = "QR: 웹 키오스크 수령 완료 시 인증"
        st["detect_text"] = f"{person}\n{basket}\n{qr}"
        mode = "정상 속도" if st["state"] != "STANDBY" else f"대기 (추론 {config.STANDBY_INFER_FPS:g}fps)"
        st["perf_text"] = f"{self._fps:.1f} FPS · 추론 {self._infer_ms:.0f}ms · {mode}"
        cam = self.camera.error or " · ".join(self.camera.notes) or "-"
        st["camera_text"] = f"{cam} (수신 {self.camera.measured_fps:.0f}fps)" if not self.camera.error else cam
        if self.alert is None:
            st["voice_text"] = "준비 중"
        else:
            st["voice_text"] = self.alert.voice_status + (" · 음소거" if self.alert.muted else "")
        st["muted"] = bool(self.alert and self.alert.muted)
        st["robot_text"] = self.robot.text()
        st["clear_on_return"] = config.ALARM_CLEAR_ON_RETURN
        if self.scene.last_ncc is not None and st["camera_hold"]:
            st["basket_text"] += f" (화면 일치 {self.scene.last_ncc:.2f})"
        if st["present_only"]:
            st["basket_text"] += " (인식 끊김 · 모습 비교로 자리 확인)"
        if self.bridge is not None:
            st["web_text"] = self.bridge.error or f"웹 연동 중 (보는 사람 {self.bridge.viewers}명)"
        st["voice_reset_text"] = self.voice.status_text if self.voice is not None else "꺼짐"
        return st


def _save_alarm_state(info):
    os.makedirs(config.DATA_DIR, exist_ok=True)
    with open(config.ALARM_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False)


def _load_alarm_state():
    try:
        with open(config.ALARM_STATE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _clear_alarm_state():
    try:
        os.remove(config.ALARM_STATE_PATH)
    except FileNotFoundError:
        pass


def _make_alert():
    from alert_system import AlertSystem
    return AlertSystem()


# ==================================================================== 마커 · 테스트 QR 만들기
def make_markers():
    os.makedirs(config.MARKER_DIR, exist_ok=True)
    paths = []
    _, generate = aruco_api()
    if generate is None:
        print("이 OpenCV 에는 aruco 가 없습니다 (opencv-contrib-python 또는 4.7+ 필요)")
    else:
        for mid in (config.ARUCO_BASKET_IDS or [0]):
            img = cv2.copyMakeBorder(generate(mid, 480), 60, 110, 60, 60, cv2.BORDER_CONSTANT, value=255)
            cv2.putText(img, f"{config.ARUCO_DICT} id={mid}  (basket marker)", (60, img.shape[0] - 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2, cv2.LINE_AA)
            path = os.path.join(config.MARKER_DIR, f"aruco_{mid}.png")
            cv2.imwrite(path, img)
            paths.append(path)
    for code in sorted(config.VALID_QR_CODES):
        qr = cv2.QRCodeEncoder.create().encode(code)
        qr = cv2.resize(qr, None, fx=16, fy=16, interpolation=cv2.INTER_NEAREST)
        img = cv2.copyMakeBorder(qr, 48, 100, 48, 48, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(img, code, (48, img.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2, cv2.LINE_AA)
        path = os.path.join(config.MARKER_DIR, f"qr_{code}.png")
        cv2.imwrite(path, img)
        paths.append(path)
    return paths


def run_headless(pipeline):
    """창 없이: 처리 루프만 돌고 이벤트는 터미널에 찍는다. 웹 관리자 화면(🛒 반출 감시 탭)에서 보고 조작."""
    import signal
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    try:
        pipeline.start(notify=lambda m: print(f"[guard] {m}", flush=True))
    except AlreadyRunning:
        pipeline.close()
        return 1
    try:
        while not stop and not pipeline.quit_requested:
            res = pipeline.step()
            for e in res.events:
                print(f"[guard] {e['time']} {e['message']}", flush=True)
    finally:
        pipeline.close()
        print("[guard] 종료", flush=True)
    if pipeline.quit_requested and os.environ.get("INVOCATION_ID"):
        # 상시 실행 서비스(systemd)로 도는 중에 웹에서 "감시 끄기" → 그냥 끝나면 systemd 가 3초 뒤 다시 켜므로 서비스를 멈춤.
        # ▶ 감시 시작(systemctl --user start basket-guard) 을 누를 때까지 꺼져 있음
        import subprocess
        subprocess.Popen(["systemctl", "--user", "stop", "basket-guard.service"], start_new_session=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description="장바구니 무단 반출 경보 (Logitech C270 + YOLOv8n)")
    ap.add_argument("--camera", help=f"카메라 번호 또는 이름 일부 (기본 {config.CAMERA_INDEX!r})")
    ap.add_argument("--source", help="카메라 대신 동영상 파일 (반복 재생, 테스트용)")
    ap.add_argument("--qr-camera", help="이 프로그램이 직접 QR 을 읽을 카메라 번호/이름 (기본: 안 읽음 — 웹 키오스크가 읽음)")
    ap.add_argument("--headless", action="store_true", help="창 없이 실행 (웹 관리자 화면에서 보기)")
    ap.add_argument("--basket-method", choices=["auto", "aruco", "yolo", "text", "color", "coco"])
    ap.add_argument("--no-yolo", action="store_true", help="YOLO 없이 움직임으로 사람 대신 감지")
    ap.add_argument("--imgsz", type=int, help=f"YOLO 입력 크기 (기본 YOLOv8n {config.YOLO_IMGSZ} / YOLO-World {config.OPEN_VOCAB_IMGSZ})")
    ap.add_argument("--no-tune", action="store_true", help="카메라 노출 · 깜빡임 설정을 건드리지 않음")
    ap.add_argument("--list-cameras", action="store_true", help="연결된 카메라 목록")
    ap.add_argument("--make-markers", action="store_true", help="ArUco 마커 · 테스트 QR 이미지 만들기")
    args = ap.parse_args()

    if args.list_cameras:
        rows = list_cameras()
        if not rows:
            print("열 수 있는 카메라가 없습니다")
        for i, name, size, fourcc in rows:
            print(f"  --camera {i}   {name or '(이름 없음)'}   {size} {fourcc}")
        return 0
    if args.make_markers:
        for p in make_markers():
            print("  ", os.path.relpath(p))
        print("ArUco 마커는 장바구니 옆면(카메라 쪽)에, QR 은 휴대폰 화면이나 종이로 카메라에 보여 주세요.")
        return 0

    source = args.source if args.source else args.camera
    pipeline = GuardPipeline(source=source, qr_source=args.qr_camera, basket_method=args.basket_method,
                             use_yolo=not args.no_yolo, imgsz=args.imgsz, tune_camera=not args.no_tune)
    if args.headless:
        return run_headless(pipeline)

    # opencv-python(비 headless)이 자기 Qt 플러그인 경로를 넣어 PyQt5 와 충돌하는 문제 방지
    os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
    from PyQt5.QtCore import QTimer
    from PyQt5.QtWidgets import QApplication

    app = QApplication(sys.argv)
    win = AdminWindow(pipeline)
    win.show()
    import signal
    signal.signal(signal.SIGINT, lambda *_: win.close())     # 터미널 Ctrl+C 로도 정상 종료
    tick = QTimer(interval=300, timeout=lambda: None)         # 파이썬이 시그널을 처리할 틈
    tick.start()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
