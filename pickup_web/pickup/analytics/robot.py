"""로봇 작업 기록·분석

ROS2 토픽은 바꾸지 않음. 웹 서버가 이미 받는 /order_status 를 그대로 보고 robot_logs 에 남김 (RobotTracker)
  status       상태가 바뀔 때마다 (checking / need_choice / picking / done / cancelled / error)
  pick         상품 하나 집어 담기: picking(done=n, current=pid) 다음 done 이 n+1 이 되면 성공, 그 사이 error 면 실패
               소요 시간 = picking 메시지부터 다음 진행까지 (Pick & Place 합계)
               done 이 늘지 않은 채 다음 상품으로 넘어가거나 끝나면 실패 (로봇이 건너뜀, error_type='skip')
  skip         로봇이 건너뛴 상품 하나당 한 줄 (done · error 의 skipped = [[id, 이유]]). error_type = 이유 분류
               (pickup/skip_reasons.classify), message = 로봇 원문
  order        주문 하나 처리: 첫 상태부터 done / error / cancelled 까지 (손님 선택 대기 시간은 wait_sec 로 따로)
로봇이 지금 보내지 않는 값 (놓기 성공)은 '미수집'으로 표시.
나중에 로봇 노드가 /order_status 에 아래처럼 event 를 덧붙이면 (선택 필드, 기존 필드는 그대로) 바로 집계됨
  "event": {"type": "place" | "pick", "product_id": "tuna_can", "success": false, "duration_sec": 3.2,
            "error_type": "place_fail"}
실제 로봇은 MoveIt 없이 두산 DRL(movej / movel)로 움직이므로 경로 계획 지표는 두지 않음 (이동 실패는 오류 유형 '이동 실패')
Instacart 손님 재생(source='replay')은 로봇 기록을 만들지 않고, 로봇 지표 계산에서도 뺌
"""
import threading
import time
from collections import Counter, defaultdict
from statistics import mean

from ..skip_reasons import TEXT as SKIP_TEXT, UNKNOWN as SKIP_UNKNOWN, classify as classify_skip
from .common import collecting, not_collected
from .sales import pname

EVENT_KINDS = ("pick", "place")


def classify_error(msg):
    m = (msg or "").lower()
    if "집기" in m or "grasp" in m or "pick" in m:
        return "grasp_fail"
    if "놓기" in m or "place" in m:
        return "place_fail"
    if "도달" in m or "관절 해" in m or "movel" in m or "movej" in m or "경로" in m:
        return "move_fail"
    if "카메라" in m or "vision" in m or "인식" in m:
        return "vision"
    return "other"


ERROR_NAME = {"grasp_fail": "집기 실패", "place_fail": "놓기 실패", "move_fail": "이동 실패 (도달 · 관절 해)",
              "vision": "인식 실패", "other": "기타", "skip": "건너뜀 (로봇이 담지 못함)"}


class RobotTracker:
    """handle_status 가 받은 상태를 robot_logs 로 (store.lock 안에서 호출되지만 자체 lock 도 가짐)"""

    def __init__(self, db):
        self.db = db
        self.lock = threading.Lock()
        self.jobs = {}   # order_id -> {"uid", "start", "pick": (pid, done, ts) | None, "wait", "wait_from", "last"}
        self.finished = {}   # order_id -> 끝난 상태 (같은 done / error 가 또 와도 다시 기록하지 않게)

    def on_status(self, st, order_uid=None, source=None, now=None):
        now = now or time.time()
        oid, state = st.get("order_id"), st.get("state")
        if oid is None or not state:
            return
        with self.lock:
            if state in ("done", "error", "cancelled") and oid in self.finished:
                return   # 이미 끝난 주문의 상태가 또 옴
            self.finished.pop(oid, None)   # 같은 번호로 새 주문이 시작됨 (orders.json 을 지운 경우 등)
            j = self.jobs.setdefault(oid, {"uid": order_uid, "start": now, "pick": None, "wait": 0.0,
                                           "wait_from": None, "last": None})
            j["uid"] = j["uid"] or order_uid
            key = (state, st.get("done"), st.get("current"))
            if key == j["last"]:
                return   # 같은 상태가 또 옴 (중복)
            log = lambda kind, **kw: self.db.log_robot(kind, ts=now, order_uid=j["uid"], order_id=oid,
                                                       source=source, **kw)
            if j["last"] is None or j["last"][0] != state:
                log("status", state=state, done=st.get("done"), total=st.get("total"), message=st.get("message"))
            j["last"] = key
            if j["wait_from"] is not None and state != "need_choice":
                j["wait"] += now - j["wait_from"]
                j["wait_from"] = None
            if state == "need_choice":
                j["wait_from"] = now

            pick = j["pick"]
            if state == "picking":
                if pick and (st.get("done") or 0) > pick[1]:
                    log("pick", product_id=pick[0], success=1, duration_sec=round(now - pick[2], 3))
                    pick = None
                elif pick and st.get("current") and pick[0] != st.get("current"):   # 담지 못하고 다음 상품으로
                    log("pick", product_id=pick[0], success=0, duration_sec=round(now - pick[2], 3), error_type="skip")
                    pick = None
                if pick is None or pick[0] != st.get("current"):
                    pick = (st.get("current"), st.get("done") or 0, now)
                j["pick"] = pick
            elif state in ("done", "error", "cancelled"):
                if pick and state == "done":
                    ok = st.get("done") is None or st["done"] > pick[1]   # 마지막 상품을 건너뛰었으면 done 이 그대로
                    log("pick", product_id=pick[0], success=int(ok), duration_sec=round(now - pick[2], 3),
                        error_type=None if ok else "skip")
                elif pick and state == "error":
                    log("pick", product_id=pick[0], success=0, duration_sec=round(now - pick[2], 3),
                        error_type=classify_error(st.get("message")), message=st.get("message"))
                log("order", state=state, done=st.get("done"), total=st.get("total"),
                    success=1 if state == "done" else 0 if state == "error" else None,
                    duration_sec=round(now - j["start"], 3), wait_sec=round(j["wait"], 3),
                    error_type=classify_error(st.get("message")) if state == "error" else None,
                    message=st.get("robot_message") or st.get("message"))
                for row in st.get("skipped") or []:          # 건너뛴 상품 (판매 방식과 상관없이 남김)
                    if isinstance(row, (list, tuple)) and row:
                        why = str(row[1]) if len(row) > 1 and row[1] is not None else ""
                        log("skip", product_id=str(row[0]), state=state, success=0,
                            error_type=classify_skip(why), message=why)
                self.jobs.pop(oid, None)
                self.finished[oid] = state
                if len(self.finished) > 1000:
                    self.finished.pop(next(iter(self.finished)))
            # 선택 필드: 로봇이 직접 보내는 세부 결과
            evs = st.get("event")
            for ev in (evs if isinstance(evs, list) else [evs] if isinstance(evs, dict) else []):
                if ev.get("type") in EVENT_KINDS:
                    s = ev.get("success")
                    log(ev["type"], product_id=ev.get("product_id"), success=None if s is None else int(bool(s)),
                        duration_sec=ev.get("duration_sec"), error_type=ev.get("error_type"), message=ev.get("message"))


def _rate(ok, n):
    return round(ok / n, 4) if n else None


REPLAY_NOTE = "재생 데이터에는 로봇 기록이 없어요 (Instacart 손님 재생은 로봇 없이 주문 · 추천만 재생)"


def robot(db, f):
    first = db.query("SELECT MIN(ts) AS t FROM robot_logs WHERE COALESCE(source,'') != 'replay'")[0]["t"]
    s_ts, e_ts, s, e = f.bounds(first)
    if f.source == "replay":
        return {"period": {"label": f.label(s, e), "start": s, "end": e}, "empty": True, "replay_only": True,
                "note": REPLAY_NOTE,
                "kpi": {"tasks": 0, "done": 0, "error": 0, "cancelled": 0, "success_rate": None, "avg_order_sec": None,
                        "avg_robot_sec": None, "errors": 0},
                "grasp": not_collected(REPLAY_NOTE), "place_note": None, "error_types": []}
    src, args = f.source_sql()
    rows = db.query(f"SELECT * FROM robot_logs WHERE ts >= ? AND ts < ?{src} AND COALESCE(source,'') != 'replay'"
                    " ORDER BY ts", (s_ts, e_ts, *args))
    kinds = defaultdict(list)
    for r in rows:
        kinds[r["kind"]].append(r)
    orders = kinds["order"]
    out = {"period": {"label": f.label(s, e), "start": s, "end": e}, "empty": not orders}

    done = [r for r in orders if r["state"] == "done"]
    err = [r for r in orders if r["state"] == "error"]
    canc = [r for r in orders if r["state"] == "cancelled"]
    place_fail = sum(1 for r in kinds["place"] if r["success"] == 0)
    out["kpi"] = {"tasks": len(orders), "done": len(done), "error": len(err), "cancelled": len(canc),
                  "success_rate": _rate(len(done), len(done) + len(err)),
                  "avg_order_sec": round(mean(r["duration_sec"] for r in done), 2) if done else None,
                  "avg_robot_sec": round(mean(r["duration_sec"] - (r["wait_sec"] or 0) for r in done), 2) if done else None,
                  "errors": len(err) + place_fail}

    def by_product(kind):
        by = defaultdict(lambda: [0, 0])
        for r in kinds[kind]:
            by[r["product_id"]][0] += 1
            by[r["product_id"]][1] += r["success"] == 1
        return {pid: (n, ok) for pid, (n, ok) in by.items()}

    # 상품별 집기 · 놓기 성공률 (한 표: 놓기는 로봇이 event 로 보낼 때만)
    picks, places = by_product("pick"), by_product("place")
    out["grasp"] = ({"status": "ok", "place_collected": bool(places), "rows": sorted((
        {"id": pid, "name": pname(pid) if pid else "-", "attempts": picks.get(pid, (0, 0))[0],
         "success": picks.get(pid, (0, 0))[1], "rate": _rate(picks.get(pid, (0, 0))[1], picks.get(pid, (0, 0))[0]),
         "place_attempts": places.get(pid, (0, 0))[0],
         "place_rate": _rate(places.get(pid, (0, 0))[1], places.get(pid, (0, 0))[0])}
        for pid in {*picks, *places}), key=lambda x: -x["attempts"])}
        if picks or places else collecting("집기 기록이 없어요 (주문을 로봇이 처리하면 쌓여요)"))
    out["place_note"] = None if places else \
        "놓기 성공률은 로봇이 /order_status 의 event 로 보내야 집계돼요 (지금은 미수집)"

    etypes = Counter(r["error_type"] or "other" for r in err)
    etypes.update(r["error_type"] or "place_fail" for r in kinds["place"] if r["success"] == 0)
    etypes.update("skip:" + (r["error_type"] or "unknown") for r in kinds["skip"])
    out["kpi"]["skipped"] = len(kinds["skip"])
    name = lambda t: ("건너뜀 · " + SKIP_TEXT.get(t[5:], SKIP_UNKNOWN)) if t.startswith("skip:") else ERROR_NAME.get(t, t)
    out["error_types"] = [{"type": t, "name": name(t), "count": c} for t, c in etypes.most_common()]
    return out


def success_rate(db, f):
    src, args = f.source_sql()
    r = db.query(f"SELECT SUM(state='done') AS d, SUM(state='error') AS e FROM robot_logs WHERE kind='order'{src}"
                 " AND COALESCE(source,'') != 'replay'", args)[0]
    d, e = r["d"] or 0, r["e"] or 0
    return _rate(d, d + e)
