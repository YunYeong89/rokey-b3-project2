"""장바구니 추천 방식(팔)을 손님마다 고르는 LinUCB 밴딧 (PICKUP_REC_CART_MODE=bandit 일 때만, 표준 라이브러리만)

오프라인 실험 (analysis/scripts/bandit_loop.py, pickup/analytics/bandit_loop.py) 의 최종 설정을 웹에 그대로 옮김
  팔 6개  A · B · C · D · A+newpop · R+newpop  (= bandit_sim.CART_ARMS: 팔마다 기존 Recommender 하나, 규칙은 그대로)
  특징 6개 x = [1, 이력 있음, log1p(n)/3, 평균 장바구니/5, 최고 재구매율, min(지난 주문 뒤 날짜, 30)/30]
           n = 상품 2개 이상인 지난 주문 수 (오프라인 replay.MIN_ITEMS 와 같음). 평균 · 표준편차 표준화 없음
  LinUCB  팔마다 A = I + Σ x xᵀ, b = Σ r x, θ = A⁻¹ b, 점수 = θ·x + α √(xᵀ A⁻¹ x)   (α 0.2)
  보상    r = (클릭 + λ × 새 상품 클릭) / 노출 — 장바구니 세션(주문 하나) 전체에서 한 번  (λ 3.5)
          새 상품 = 세션을 열 때 그 손님이 산 적 없는 상품 (구매 이력 전체 기준)
  시작값  data/recommend/bandit_v1/warm_start.json (기존 재생 손님 2,962명으로 미리 학습, analysis/scripts/bandit_export_warm.py)
          b 는 클릭 부분 · 새 상품 부분을 따로 들고 있어 λ 를 바꿔도 됨 (b = b_click + λ · b_new)

세션 (bandit_episodes 표)
  로그인 손님의 첫 장바구니 추천 → 팔을 고르고 세션 열기. 같은 세션의 다음 추천은 같은 팔
  ε (PICKUP_BANDIT_EPS) 확률로 무작위 팔. 고른 팔의 선택 확률(propensity)을 기록 (나중에 오프라인 정책 평가용)
  마감: 주문할 때 (place_order) 또는 장바구니 추천이 PICKUP_BANDIT_IDLE_MIN 분 없을 때 (다음 요청 · 관리자 조회 때 정리)
  마감할 때 한 번만 업데이트 (status='open' 인 행만 'closed' 로 바꾸고, 바뀐 행이 있을 때만 학습). 노출 0 이면 학습 안 함
  PICKUP_BANDIT_LEARN=0: 고르기 · 기록만, 학습 안 함 (시연 고정)
상태 (bandit_state 표, 구매 이력과 같은 SQLite 파일): 서버를 다시 켜도 이어짐. 처음이면 warm_start.json 으로
LightGBM 이 없으면 D, 새 상품 데이터가 없으면 A+newpop · R+newpop 은 고를 수 없는 팔로 빼고 동작
"""
import json
import math
import random
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path

from .config import BANDIT_ALPHA, BANDIT_EPS, BANDIT_IDLE_MIN, BANDIT_LAMBDA, BANDIT_LEARN, BANDIT_WARM_FILE
from .rec_lgbm import GAP_CAP_DAYS, day_gap      # Instacart days_since_prior_order 처럼 하루 단위 반올림 · 30일에서 자름

ARMS = {"A": {"cart_mode": "A", "newitem_mode": "sc"}, "B": {"cart_mode": "B", "newitem_mode": "sc"},
        "C": {"cart_mode": "C", "newitem_mode": "sc"}, "D": {"cart_mode": "D", "newitem_mode": "sc"},
        "A+newpop": {"cart_mode": "A", "newitem_mode": "newpop"},
        "R+newpop": {"cart_mode": "R+newpop", "newitem_mode": "sc"}}
FEATURES = ["bias", "has_history", "log_orders", "avg_basket", "max_repurchase", "gap_days"]
MIN_ITEMS = 2                    # 오프라인 replay.MIN_ITEMS (특징의 주문 수 n 에 넣는 주문의 최소 상품 수)
TIE = 1e-12                      # 오프라인 bandit_loop._argmax 와 같은 동점 기준

SCHEMA = """
CREATE TABLE IF NOT EXISTS bandit_state (
    arm        TEXT PRIMARY KEY,
    A_json     TEXT NOT NULL,
    b_json     TEXT NOT NULL,          -- {"click": [...], "new": [...]}  b = click + λ · new
    n_updates  INTEGER NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS bandit_episodes (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id  TEXT NOT NULL,
    arm          TEXT NOT NULL,
    propensity   REAL NOT NULL,
    x_json       TEXT NOT NULL,
    ucb_json     TEXT,                 -- 고를 때 팔별 점수 (확인용)
    known_json   TEXT NOT NULL,        -- 세션을 열 때 산 적 있는 상품 (새 상품 판정)
    clicked_json TEXT NOT NULL DEFAULT '[]',
    opened_at    REAL NOT NULL,
    last_at      REAL NOT NULL,
    imp          INTEGER NOT NULL DEFAULT 0,
    clk          INTEGER NOT NULL DEFAULT 0,
    new_clk      INTEGER NOT NULL DEFAULT 0,
    status       TEXT NOT NULL DEFAULT 'open',
    close_reason TEXT,
    reward       REAL,
    learned      INTEGER NOT NULL DEFAULT 0,
    closed_at    REAL,
    source       TEXT
);
CREATE INDEX IF NOT EXISTS idx_bandit_ep_customer ON bandit_episodes(customer_id, status);
"""


# ------------------------------------------------------------------ 특징
def features(orders, now):
    """orders = [(시각, {상품})] 오래된 것부터 (rec_lgbm.user_orders) → x (길이 6), 오프라인 bandit_sim.context 와 같은 규칙"""
    kept = [set(s) for _, s in orders if len(s) >= MIN_ITEMS]
    n = len(kept)
    counts = Counter(p for s in kept for p in s)
    avg = sum(len(s) for s in kept) / n if n else 0.0
    maxf = max(counts.values()) / n if n else 0.0
    gap = day_gap(max(t for t, _ in orders), now) if orders else 0
    return [1.0, 1.0 if n else 0.0, math.log1p(n) / 3, avg / 5, maxf, gap / GAP_CAP_DAYS]


# ------------------------------------------------------------------ 작은 선형대수 (6 × 6)
def _eye(d, v=1.0):
    return [[v if i == j else 0.0 for j in range(d)] for i in range(d)]


def _inv(M):
    """가우스-조던 역행렬 (A 는 대칭 양의 정부호라 부분 피벗으로 충분)"""
    d = len(M)
    a = [list(map(float, row)) + e for row, e in zip(M, _eye(d))]
    for c in range(d):
        p = max(range(c, d), key=lambda r: abs(a[r][c]))
        a[c], a[p] = a[p], a[c]
        piv = a[c][c]
        a[c] = [v / piv for v in a[c]]
        for r in range(d):
            if r != c and a[r][c]:
                f = a[r][c]
                a[r] = [v - f * w for v, w in zip(a[r], a[c])]
    return [row[d:] for row in a]


def _mv(M, v):
    return [sum(m * x for m, x in zip(row, v)) for row in M]


def _dot(u, v):
    return sum(a * b for a, b in zip(u, v))


class LinUCB:
    """팔마다 릿지 회귀. 오프라인 bandit_loop.LinUCB 와 같은 θ · 점수 (그쪽은 A⁻¹ 를 셔먼-모리슨으로, 여기는 A 를 들고 역행렬)"""

    def __init__(self, arms, d=len(FEATURES), alpha=BANDIT_ALPHA, lam=BANDIT_LAMBDA, ridge=1.0):
        self.arms, self.d, self.alpha, self.lam = list(arms), d, float(alpha), float(lam)
        self.A = {a: _eye(d, ridge) for a in self.arms}
        self.b_click = {a: [0.0] * d for a in self.arms}
        self.b_new = {a: [0.0] * d for a in self.arms}
        self.n = {a: 0 for a in self.arms}
        self._cache = {}

    def ainv(self, arm):
        if arm not in self._cache:
            self._cache[arm] = _inv(self.A[arm])
        return self._cache[arm]

    def theta(self, arm):
        b = [c + self.lam * n for c, n in zip(self.b_click[arm], self.b_new[arm])]
        return _mv(self.ainv(arm), b)

    def scores(self, x, arms=None):
        """{팔: (평균 θ·x, 불확실성 √(xᵀA⁻¹x), UCB)}"""
        out = {}
        for a in arms or self.arms:
            m = _dot(self.theta(a), x)
            s = math.sqrt(max(_dot(x, _mv(self.ainv(a), x)), 0.0))
            out[a] = (m, s, m + self.alpha * s)
        return out

    def select(self, x, rng=None, eps=0.0, arms=None):
        """→ (팔, 선택 확률, 점수). 최고 UCB (동점이면 무작위), eps 확률로 고를 수 있는 팔 중 무작위"""
        rng = rng or random
        cand = [a for a in (arms or self.arms) if a in self.A]
        if not cand:
            raise ValueError("고를 수 있는 팔이 없어요")
        sc = self.scores(x, cand)
        top = max(v[2] for v in sc.values())
        ties = [a for a in cand if sc[a][2] >= top - TIE]
        arm = rng.choice(ties) if len(ties) > 1 else ties[0]
        if eps > 0 and rng.random() < eps:
            arm = rng.choice(cand)
        p = (1 - eps) * (1 / len(ties) if arm in ties else 0.0) + eps / len(cand)
        return arm, p, sc

    def update(self, arm, x, click_rate, new_rate):
        """보상 = click_rate + λ · new_rate (각각 세션의 클릭 / 노출, 새 상품 클릭 / 노출)"""
        A = self.A[arm]
        for i in range(self.d):
            for j in range(self.d):
                A[i][j] += x[i] * x[j]
        self.b_click[arm] = [b + click_rate * v for b, v in zip(self.b_click[arm], x)]
        self.b_new[arm] = [b + new_rate * v for b, v in zip(self.b_new[arm], x)]
        self.n[arm] += 1
        self._cache.pop(arm, None)

    # ------------------------------------------------------------ 저장 형식
    def arm_dict(self, arm):
        return {"A": self.A[arm], "b": {"click": self.b_click[arm], "new": self.b_new[arm]}, "n_updates": self.n[arm]}

    def set_arm(self, arm, A, b_click, b_new, n_updates=0):
        self.A[arm] = [list(map(float, r)) for r in A]
        self.b_click[arm], self.b_new[arm] = list(map(float, b_click)), list(map(float, b_new))
        self.n[arm] = int(n_updates)
        self._cache.pop(arm, None)

    @classmethod
    def from_warm(cls, warm, arms=None, alpha=BANDIT_ALPHA, lam=BANDIT_LAMBDA):
        """warm_start.json dict → LinUCB (warm 에 없는 팔은 I, 0 에서 시작)"""
        m = cls(arms or warm["arms"], len(warm["features"]), alpha, lam, warm.get("ridge", 1.0))
        for a in m.arms:
            if a in warm["A"]:
                m.set_arm(a, warm["A"][a], warm["b_click"][a], warm["b_new"][a], warm["n_updates"].get(a, 0))
        return m


def load_warm(path=BANDIT_WARM_FILE):
    try:
        w = json.loads(Path(path).read_text(encoding="utf-8"))
        assert w.get("features") == FEATURES, "특징 이름이 달라요"
        return w
    except FileNotFoundError:
        print(f"[bandit] {Path(path).name} 없음 → 사전 학습 없이 (A = I, b = 0) 시작")
    except (ValueError, AssertionError, KeyError) as e:
        print(f"[bandit] {Path(path).name} 읽기 실패 ({e}) → 사전 학습 없이 시작")
    return None


# ------------------------------------------------------------------ 팔 = 기존 Recommender
def make_arms(stock_fn, orders_fn, lgbm=None, newitem=None, log=print):
    """→ ({팔: Recommender}, {못 쓰는 팔: 이유}). 모델은 한 번만 읽어 나눠 씀 (bandit_sim.ArmSet 과 같은 방식)"""
    from .recommender import Recommender
    recs, missing = {}, {}
    d = Recommender(stock_fn=stock_fn, orders_fn=orders_fn, home_model="r", lgbm=lgbm, newitem=newitem, **ARMS["D"])
    lgbm = d.lgbm
    if lgbm is None:
        missing["D"] = "LightGBM 없음"
    else:
        recs["D"] = d
    for name in ("A+newpop", "R+newpop"):
        r = Recommender(stock_fn=stock_fn, orders_fn=orders_fn, home_model="r", lgbm=lgbm, newitem=newitem, **ARMS[name])
        newitem = newitem or r.newitem
        if (r.cart_mode, r.newitem_mode) != (ARMS[name]["cart_mode"], ARMS[name]["newitem_mode"]):
            missing[name] = "새 상품 데이터 없음"           # Recommender 가 A 로 바꿔 동작함 → 팔로 쓰지 않음
        else:
            recs[name] = r
    for name in ("A", "B", "C"):
        recs[name] = Recommender(stock_fn=stock_fn, orders_fn=orders_fn, home_model="r", lgbm=lgbm, newitem=newitem,
                                 **ARMS[name])
    if missing:
        log(f"[bandit] 고를 수 없는 팔: {', '.join(f'{a}({why})' for a, why in missing.items())}")
    return {a: recs[a] for a in ARMS if a in recs}, missing


# ------------------------------------------------------------------ 웹 밴딧 (세션 · 저장)
class CartBandit:
    def __init__(self, db_path, recs, orders_fn, missing=None, warm=None, alpha=BANDIT_ALPHA, lam=BANDIT_LAMBDA,
                 eps=BANDIT_EPS, learn=BANDIT_LEARN, idle_min=BANDIT_IDLE_MIN, rng=None, clock=time.time,
                 source_fn=None, log=print):
        self.recs, self.orders_fn, self.missing = recs, orders_fn, dict(missing or {})
        self.available = [a for a in ARMS if a in recs]
        self.alpha, self.lam, self.eps, self.learn = float(alpha), float(lam), float(eps), bool(learn)
        self.idle = float(idle_min) * 60
        self.rng = rng or random.Random()
        self.clock, self.source_fn, self.log = clock, source_fn or (lambda: None), log
        self.warm = warm
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self.lock, self.db:
            self.db.executescript(SCHEMA)
        self.model = self._load_state()
        log(f"[bandit] 장바구니 밴딧 켜짐: 팔 {self.available} · α {self.alpha} · λ {self.lam} · ε {self.eps}"
            f" · 학습 {'켬' if self.learn else '끔'} · 세션 마감 {idle_min:g}분")

    # ------------------------------------------------------------ 상태
    def _fresh(self):
        if self.warm:
            return LinUCB.from_warm(self.warm, list(ARMS), self.alpha, self.lam)
        return LinUCB(list(ARMS), alpha=self.alpha, lam=self.lam)

    def _load_state(self):
        m = self._fresh()
        rows = {r["arm"]: r for r in self.db.execute("SELECT * FROM bandit_state")}
        for a in m.arms:
            if a in rows:
                b = json.loads(rows[a]["b_json"])
                m.set_arm(a, json.loads(rows[a]["A_json"]), b["click"], b["new"], rows[a]["n_updates"])
        missing = [a for a in m.arms if a not in rows]
        if missing:                                      # 처음 켤 때 (또는 새 팔): 시작값을 저장
            with self.lock, self.db:
                for a in missing:
                    self._save_arm(m, a)
        return m

    def _save_arm(self, m, arm):
        d = m.arm_dict(arm)
        self.db.execute("INSERT OR REPLACE INTO bandit_state VALUES (?,?,?,?,?)",
                        (arm, json.dumps(d["A"]), json.dumps(d["b"]), d["n_updates"], self.clock()))

    def reset(self):
        """사전 학습 값으로 되돌리기 (열린 세션은 그대로 두고, 앞으로의 학습은 이 값에서)"""
        with self.lock, self.db:
            self.model = self._fresh()
            for a in self.model.arms:
                self._save_arm(self.model, a)
        self.log("[bandit] 상태를 사전 학습 값으로 되돌림")

    # ------------------------------------------------------------ 세션
    def _open_episode(self, cid):
        return self.db.execute("SELECT * FROM bandit_episodes WHERE customer_id=? AND status='open' ORDER BY id DESC LIMIT 1",
                               (cid,)).fetchone()

    def _close(self, ep, reason, now):
        """세션 마감 + (한 번만) 학습. self.lock 안에서"""
        imp, clk, new = ep["imp"], ep["clk"], ep["new_clk"]
        reward = (clk + self.lam * new) / imp if imp else None
        learn = self.learn and imp > 0 and ep["arm"] in self.model.A
        with self.db:
            cur = self.db.execute("UPDATE bandit_episodes SET status='closed', close_reason=?, closed_at=?, reward=?, learned=?"
                                  " WHERE id=? AND status='open'", (reason, now, reward, int(learn), ep["id"]))
            if cur.rowcount != 1:                         # 이미 마감됨 → 다시 학습하지 않음
                return False
            if learn:
                self.model.update(ep["arm"], json.loads(ep["x_json"]), clk / imp, new / imp)
                self._save_arm(self.model, ep["arm"])
        return True

    def serve(self, cid, basket, now=None):
        """로그인 손님 cid 의 장바구니 추천 → (상품 목록, {"episode_id", "arm"}). serve_rec 안 (store.lock) 에서 부름"""
        now = now or self.clock()
        with self.lock:
            ep = self._open_episode(cid)
            if ep is not None and now - ep["last_at"] > self.idle:
                self._close(ep, "idle", now)
                ep = None
            if ep is not None and ep["arm"] not in self.recs:     # 다시 켰더니 그 팔을 못 씀 (예: LightGBM 없음)
                self._close(ep, "arm_unavailable", now)
                ep = None
            if ep is None:
                orders = self.orders_fn(cid) or []
                x = features(orders, now)
                known = sorted(set().union(*(s for _, s in orders))) if orders else []
                arm, p, sc = self.model.select(x, self.rng, self.eps, self.available)
                with self.db:
                    cur = self.db.execute(
                        "INSERT INTO bandit_episodes (customer_id, arm, propensity, x_json, ucb_json, known_json,"
                        " opened_at, last_at, source) VALUES (?,?,?,?,?,?,?,?,?)",
                        (cid, arm, p, json.dumps(x), json.dumps({a: round(v[2], 6) for a, v in sc.items()}),
                         json.dumps(known), now, now, self.source_fn()))
                ep_id = cur.lastrowid
            else:
                ep_id, arm = ep["id"], ep["arm"]
            items = self.recs[arm].for_basket(basket, customer_id=cid, now=now)
            with self.db:
                self.db.execute("UPDATE bandit_episodes SET imp = imp + ?, last_at=? WHERE id=?", (len(items), now, ep_id))
        return items, {"episode_id": ep_id, "arm": arm}

    def click(self, cid, rec_id, pid):
        """장바구니 추천 클릭 → 그 세션에 클릭 · 새 상품 클릭 더하기 (같은 세션의 같은 상품은 한 번). → {"episode_id","arm"} 또는 None"""
        if not (cid and rec_id and pid):
            return None
        with self.lock:
            row = self.db.execute("SELECT episode_id FROM rec_events WHERE rec_id=? AND product_id=? AND event='impression'"
                                  " AND slot='cart' AND episode_id IS NOT NULL LIMIT 1", (rec_id, pid)).fetchone()
            if row is None:
                return None
            ep = self.db.execute("SELECT * FROM bandit_episodes WHERE id=?", (row["episode_id"],)).fetchone()
            if ep is None or ep["customer_id"] != cid:
                return None
            info = {"episode_id": ep["id"], "arm": ep["arm"]}
            clicked = json.loads(ep["clicked_json"])
            if ep["status"] != "open" or pid in clicked:
                return info                               # 마감 뒤 · 두 번째 클릭은 보상에 안 넣음 (기록은 남김)
            new = int(pid not in set(json.loads(ep["known_json"])))
            with self.db:
                self.db.execute("UPDATE bandit_episodes SET clk = clk + 1, new_clk = new_clk + ?, clicked_json=?, last_at=?"
                                " WHERE id=? AND status='open'", (new, json.dumps(clicked + [pid]), self.clock(), ep["id"]))
            return info

    def close_customer(self, cid, reason="order", now=None):
        """주문할 때: 그 손님의 열린 세션 마감 (학습). 마감했으면 True"""
        if not cid:
            return False
        with self.lock:
            ep = self._open_episode(cid)
            return self._close(ep, reason, now or self.clock()) if ep is not None else False

    def sweep(self, now=None):
        """오래 안 쓴 세션 정리 → 마감한 수"""
        now = now or self.clock()
        with self.lock:
            eps = self.db.execute("SELECT * FROM bandit_episodes WHERE status='open' AND last_at < ?",
                                  (now - self.idle,)).fetchall()
            return sum(self._close(ep, "idle", now) for ep in eps)

    # ------------------------------------------------------------ 관리자
    def stats(self):
        """팔별 세션 수 · 노출 · 클릭 · 새 상품 클릭 · 클릭률 · 학습 횟수 + 설정"""
        self.sweep()
        with self.lock:
            rows = {r["arm"]: dict(r) for r in self.db.execute(
                "SELECT arm, COUNT(*) AS sessions, SUM(status='open') AS open, SUM(imp) AS imp, SUM(clk) AS clk,"
                " SUM(new_clk) AS new_clk, SUM(learned) AS learned FROM bandit_episodes GROUP BY arm")}
            n_upd = dict(self.model.n)
        arms = []
        for a in ARMS:
            r = rows.get(a, {})
            imp, clk = r.get("imp") or 0, r.get("clk") or 0
            arms.append({"arm": a, "available": a in self.available, "why": self.missing.get(a),
                         "sessions": r.get("sessions") or 0, "open": r.get("open") or 0, "imp": imp, "clk": clk,
                         "new_clk": r.get("new_clk") or 0, "ctr": round(clk / imp, 4) if imp else None,
                         "learned": r.get("learned") or 0, "n_updates": n_upd.get(a, 0)})
        return {"arms": arms, "alpha": self.alpha, "lam": self.lam, "eps": self.eps, "learn": self.learn,
                "idle_min": self.idle / 60, "warm": bool(self.warm)}
