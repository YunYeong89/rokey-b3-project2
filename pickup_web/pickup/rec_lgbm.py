"""첫 화면 추천의 선택 옵션: LightGBM 랭킹 모델 (analysis/05_LightGBM_Ranking.ipynb, lgbm_v1)

  rec = LGBMHome.load()                       # 모델 · 특징 정의 읽기. lightgbm 이 없거나 파일이 없으면 None (경고만, 추천은 R 로)
  orders = user_orders(history, "user1")      # 이 웹의 구매 이력(purchases) → [(시각, {상품})], 오래된 것부터
  scored = rec.score(orders, now)             # {상품 id: (점수, 특징 dict)} — 모델의 27개 상품군만

특징 (lgbm_features.json 의 순서 · 노트북 cell 6 과 같은 정의). 주문 k = 1..n (구매 완료 · 수령), 지금 주문 = n+1
  item        상품군 번호 (범주형)                    popularity  Instacart 주문 중 그 상품군이 든 비율 (hybrid 파일)
  R           그 상품을 산 주문 수 / n               cnt         그 상품을 산 주문 수
  n_prior_orders  n                                   user_mapped_per_order  (주문마다 모델 상품군 수의 합) / max(n, 1)
  last_gap    (n+1) - 마지막으로 산 주문 번호         days_since  지금까지 누적 날짜 - 마지막으로 산 날의 누적 날짜
  mean_interval  (마지막 - 처음 산 날의 누적 날짜) / (cnt - 1)   (2번 이상 산 경우만, 아니면 NaN)
  due_ratio   days_since / mean_interval (mean_interval > 0 일 때만)
  days_since_prior_order  지난 주문 후 날짜          dow · hour  지금 요일(0=일요일, Instacart 와 같게) · 시간 (한국 시간)
  S · C · S_evidence · C_evidence · lift_max · same_aisle_in_basket · basket_size  장바구니 특징 (04번 S · C 와 같은 데이터)
  산 적 없는 상품: cnt 0, R 0, last_gap · days_since · mean_interval · due_ratio 는 NaN (노트북과 같음)
날짜: Instacart 의 days_since_prior_order 처럼 주문 사이 간격을 하루 단위로 반올림하고 30일에서 자름 → 누적한 값이 '누적 날짜'
빈 장바구니(첫 화면): 학습 때는 장바구니에 1개 이상 있었음 → REC_LGBM_EMPTY_BASKET
  "zero" 장바구니 특징을 모두 0 (basket_size 0 — 학습에 없던 값)   "fill" 학습 평균 (lgbm_basket_means.json, 노트북 출력)
cold 모델(이력 · 시간 특징을 NaN)은 비교용으로만 (score(..., model="cold")) — 처음 온 손님의 첫 화면은 지금처럼 인기순
"""
import json
import math
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .config import ANALYTICS_TZ_HOURS, CROSS_FILE, HYBRID_FILE, REC_DATA

LGBM_DIR = REC_DATA / "lgbm_v1"
GAP_CAP_DAYS = 30                                   # Instacart days_since_prior_order 의 최댓값
COUNTED_STATUSES = ("completed", "picked_up")       # pickup/history.py 와 같음 (R 계산에 넣는 주문)
KST = timezone(timedelta(hours=ANALYTICS_TZ_HOURS))
NAN = float("nan")
EMPTY_BASKETS = ("zero", "fill")
_warned = set()


def _warn(msg):
    if msg not in _warned:
        _warned.add(msg)
        print(f"[rec_lgbm] {msg}")


# ------------------------------------------------------------------ 구매 이력
def user_orders(history, customer_id):
    """CustomerHistory(purchases) → [(시각, {상품 id})] 구매 완료 · 수령 주문만, 오래된 것부터. 없거나 오류면 []"""
    if history is None or not customer_id:
        return []
    marks = ",".join("?" * len(COUNTED_STATUSES))
    try:
        with history.lock:
            rows = history.db.execute(
                f"SELECT order_uid, MAX(purchased_at) AS t, product_id FROM purchases"
                f" WHERE customer_id=? AND order_status IN ({marks}) GROUP BY order_uid, product_id",
                (customer_id, *COUNTED_STATUSES)).fetchall()
    except Exception as e:                              # 이력 DB 문제로 추천이 멈추면 안 됨
        _warn(f"구매 이력 읽기 실패 ({e}) → LGBM 특징 없이")
        return []
    orders = {}
    for uid, t, pid in rows:
        o = orders.setdefault(uid, [t, set()])
        o[0] = max(o[0], t)
        o[1].add(pid)
    return sorted(((t, items) for t, items in orders.values()), key=lambda x: x[0])


def day_gap(t_from, t_to):
    """두 주문 사이 날짜 (Instacart days_since_prior_order 처럼 하루 단위 반올림, 30일에서 자름)"""
    return min(max(round((t_to - t_from) / 86400.0), 0), GAP_CAP_DAYS)


def instacart_dow(ts):
    """한국 시간 요일 → Instacart order_dow (0=일요일 로 학습)"""
    return (datetime.fromtimestamp(ts, KST).weekday() + 1) % 7


def history_features(orders, now, item_ids, group=None):
    """노트북 history_arrays 와 같은 정의 → ({상품: {cnt, last_gap, days_since, mean_interval, due_ratio, R}}, 손님 특징)
    group: {상품: 모델 상품군} (proxy 상품 포함). user_mapped_per_order 는 주문마다 상품군 수 (노트북처럼 상품군 단위로 중복 제거)"""
    n = len(orders)
    cum, days = [], 0
    for k, (t, _) in enumerate(orders):
        if k:
            days += day_gap(orders[k - 1][0], t)
        cum.append(days)
    dsp = day_gap(orders[-1][0], now) if orders else NAN
    cum_now = (cum[-1] + dsp) if orders else NAN
    model_items = set(item_ids)
    group = group or {p: p for p in item_ids}
    per = {}
    mapped_lines = 0
    for k, (_, items) in enumerate(orders, 1):
        mapped_lines += len({group[p] for p in items if p in group})
        for pid in items & model_items:
            e = per.setdefault(pid, {"cnt": 0, "first_no": k, "first_day": cum[k - 1]})
            e["cnt"] += 1
            e["last_no"], e["last_day"] = k, cum[k - 1]
    out = {}
    for pid in item_ids:
        e = per.get(pid)
        if e is None:
            out[pid] = {"cnt": 0, "R": 0.0, "last_gap": NAN, "days_since": NAN, "mean_interval": NAN, "due_ratio": NAN}
            continue
        mi = (e["last_day"] - e["first_day"]) / (e["cnt"] - 1) if e["cnt"] > 1 else NAN
        ds = cum_now - e["last_day"]
        out[pid] = {"cnt": e["cnt"], "R": e["cnt"] / n, "last_gap": (n + 1) - e["last_no"], "days_since": ds,
                    "mean_interval": mi, "due_ratio": ds / mi if (not math.isnan(mi) and mi > 0) else NAN}
    loc = datetime.fromtimestamp(now, KST)
    user = {"n_prior_orders": float(n), "user_mapped_per_order": mapped_lines / max(n, 1), "days_since_prior_order": dsp,
            "dow": float(instacart_dow(now)), "hour": float(loc.hour)}
    return out, user


# ------------------------------------------------------------------ 모델
class LGBMHome:
    def __init__(self, spec, models, means, hybrid, cross_rows, proxies=None):
        self.spec, self.models, self.means = spec, models, means
        self.item_ids = list(spec["item_ids"])
        self.index = {pid: i for i, pid in enumerate(self.item_ids)}
        # proxy 상품 (products.json 의 lgbm_proxy): 상품군 특징(item, popularity, S · C)은 proxy 것, 이력은 그 상품 자체
        self.proxy = {p: g for p, g in (proxies or {}).items() if g in self.index and p not in self.index}
        for p, g in (proxies or {}).items():
            if p not in self.proxy and p not in self.index:
                _warn(f"{p} 의 lgbm_proxy '{g}' 가 모델 상품군이 아님 → 무시")
        self.group = {**{p: p for p in self.item_ids}, **self.proxy}      # 후보 상품 → 모델 상품군
        self.candidates = self.item_ids + sorted(self.proxy)
        self.features = list(spec["features"])
        self.groups = spec.get("groups") or {}
        self.pop = {pid: float((hybrid.get("popularity") or {}).get(pid, 0.0)) for pid in self.item_ids}
        aisle = hybrid.get("item_aisle") or {}
        self.aisle = {pid: aisle.get(pid) for pid in self.item_ids}
        self.s_pairs = {(p["source"], p["target"]): float(p["score"]) for p in hybrid.get("s_pairs") or []}
        self.c_pairs = {(p["source"], p["target"]): float(p["score"]) for p in hybrid.get("c_pairs") or []}
        min_count, scope = hybrid.get("min_count", 200), hybrid.get("c_scope", "aisles_2_5")
        self.lift = {(r["source"], r["target"]): float(r["lift"]) for r in cross_rows
                     if isinstance(r, dict) and r.get("scope") == scope and r.get("observed") and r.get("count", 0) >= min_count}
        self.lock = threading.Lock()

    @classmethod
    def load(cls, model_dir=LGBM_DIR, hybrid_file=HYBRID_FILE, cross_file=CROSS_FILE, proxies=None):
        """모델 · 데이터 읽기 → LGBMHome 또는 None (경고만 — 첫 화면은 R 로)"""
        model_dir = Path(model_dir)
        try:
            import lightgbm as lgb
        except Exception as e:
            _warn(f"lightgbm 을 불러오지 못함 ({type(e).__name__}: {e}) → LightGBM 없이: 첫 화면은 R, 장바구니 D 의 1칸은 최근 구매 (pip install lightgbm)")
            return None
        try:
            spec = json.loads((model_dir / "lgbm_features.json").read_text(encoding="utf-8"))
            models = {"full": lgb.Booster(model_file=str(model_dir / "model_full.txt"))}
            if (model_dir / "model_cold.txt").exists():
                models["cold"] = lgb.Booster(model_file=str(model_dir / "model_cold.txt"))
            means_file = model_dir / "lgbm_basket_means.json"
            means = json.loads(means_file.read_text(encoding="utf-8"))["means"] if means_file.exists() else {}
            hybrid = json.loads(Path(hybrid_file).read_text(encoding="utf-8"))
            cross = json.loads(Path(cross_file).read_text(encoding="utf-8"))
        except Exception as e:
            _warn(f"LGBM 모델 · 데이터 읽기 실패 ({type(e).__name__}: {e}) → LightGBM 없이: 첫 화면은 R, 장바구니 D 의 1칸은 최근 구매")
            return None
        if models["full"].feature_name() != spec["features"]:
            _warn(f"모델 특징 이름이 lgbm_features.json 과 다름 ({models['full'].feature_name()[:3]}…) → LightGBM 없이: 첫 화면은 R, 장바구니 D 의 1칸은 최근 구매")
            return None
        if proxies is None:
            from .catalog import PRODUCTS
            proxies = {p["id"]: p["lgbm_proxy"] for p in PRODUCTS if p.get("lgbm_proxy")}
        return cls(spec, models, means, hybrid, cross, proxies)

    # -------------------------------------------------------------- 장바구니 특징
    def basket_features(self, pid, basket, empty_basket="zero"):
        """후보 pid 와 장바구니의 특징. 상품은 모두 모델 상품군으로 바꿔서 (proxy), 장바구니는 상품군 단위로 중복 제거.
        후보와 같은 상품군(예: 사이다 후보 + 콜라를 담음)은 장바구니에서 뺌 — 학습 때 후보 상품군은 장바구니에 없었음"""
        g = self.group.get(pid, pid)
        basket = list(dict.fromkeys(self.group[b] for b in basket if b in self.group and self.group[b] != g))
        if not basket:
            if empty_basket == "fill":
                return {k: float(self.means.get(k, 0.0)) for k in self.groups.get("basket", [])}
            return {k: 0.0 for k in self.groups.get("basket", [])}
        pid = g
        a = self.aisle.get(pid)
        s = c = 0.0
        s_ev = c_ev = same = 0
        lift_max = 0.0
        for b in basket:
            ab = self.aisle.get(b)
            if ab == a:
                same += 1
                if (b, pid) in self.s_pairs:
                    s += self.s_pairs[(b, pid)]
                    s_ev += 1
            else:
                if (ab, a) in self.c_pairs:
                    c += self.c_pairs[(ab, a)]
                    c_ev += 1
                lift_max = max(lift_max, self.lift.get((ab, a), 0.0))
        n = len(basket)
        return {"S": s / n, "C": c / n, "S_evidence": float(s_ev), "C_evidence": float(c_ev), "lift_max": lift_max,
                "same_aisle_in_basket": float(same), "basket_size": float(n)}

    # -------------------------------------------------------------- 점수
    def rows(self, orders, now, exclude=(), basket=(), cold=False, empty_basket="zero"):
        """후보(모델 상품군 + proxy 상품 중 exclude · 장바구니가 아닌 것)마다 특징 dict"""
        hist, user = history_features(orders, now, self.candidates, self.group)
        skip = set(exclude) | set(basket)
        out = {}
        for pid in self.candidates:
            if pid in skip:
                continue
            h, g = hist[pid], self.group[pid]
            f = {"item": float(self.index[g]), "popularity": self.pop[g], "R": h["R"], "cnt": float(h["cnt"]),
                 **user, "last_gap": float(h["last_gap"]), "days_since": float(h["days_since"]),
                 "mean_interval": float(h["mean_interval"]), "due_ratio": float(h["due_ratio"]),
                 **self.basket_features(pid, basket, empty_basket)}
            if cold:
                for k in self.groups.get("history", []) + self.groups.get("time", []):
                    f[k] = NAN
            out[pid] = f
        return out

    def score(self, orders, now=None, exclude=(), basket=(), model="full", empty_basket="zero"):
        """{상품 id: (점수, 특징)} — 클수록 앞. model: full / cold"""
        import numpy as np
        now = time.time() if now is None else now
        feats = self.rows(orders, now, exclude, basket, cold=(model == "cold"), empty_basket=empty_basket)
        if not feats:
            return {}
        pids = list(feats)
        X = np.array([[feats[p][k] for k in self.features] for p in pids], dtype=float)
        with self.lock:
            sc = self.models[model].predict(X)
        return {p: (float(s), feats[p]) for p, s in zip(pids, sc)}


def reason(f):
    """화면 이유 문장 (시간 특징으로)"""
    if f.get("cnt", 0) > 0 and not math.isnan(f.get("last_gap", NAN)):
        text = f"지난번 구매 후 {int(f['last_gap'])}번째 주문 · {int(f['days_since'])}일"
        due = f.get("due_ratio", NAN)
        if not math.isnan(due) and 0.7 <= due <= 1.5:
            text += " — 평소 이맘때 다시 사셨어요"
        elif not math.isnan(due) and due > 1.5:
            text += " — 평소보다 오래됐어요"
        return text
    return "처음 사 보는 상품 · 구매 패턴 추천"
