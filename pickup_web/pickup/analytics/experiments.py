"""실험 탭: 운영 데이터가 아닌 오프라인 실험 결과 (파일을 그대로 읽고, 값을 만들거나 고치지 않음)

1) LLM 담는 순서 입력 방식 비교   packing_planning/results/<실행>/comparison.csv (PACKING_RESULTS_DIR)
   계획 생성률 · 평균 시간 · 평균 비용만 보여 줌 (검사기(Validator)는 없앴으므로 검증 · 위반 지표는 안 씀)
2) 추천 오프라인 평가 Hit@3       analysis/recommender/evaluation_v3/experiment_results.csv (REC_EVAL_FILE)
   Instacart 테스트 주문, scenario=known (구매 이력 있음)
"""
import csv
from statistics import mean

from ..config import PACKING_RESULTS_DIR, REC_EVAL_FILE
from .common import collecting

MODES = ["Text-only", "Text + Vision", "Text + Physical Properties"]
REC_METHODS = {"R": "R · 재구매", "Popularity": "인기순", "S": "S · 같은 코너", "C": "C · 다른 코너",
               "Optimized Hybrid": "가중합 최적 (R=1, S=0, C=0)", "Random": "무작위"}


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return round(mean(xs), 4) if xs else None


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def llm_modes(root=PACKING_RESULTS_DIR):
    """comparison.csv 들을 입력 방식별로 요약"""
    if not root.is_dir():
        return collecting(f"LLM 실험 결과 폴더가 없어요 ({root.name}). PACKING_RESULTS_DIR 로 위치를 알려 주세요")
    rows = [r for f in sorted(root.glob("*/comparison.csv")) for r in _read(f)]
    if not rows:
        return collecting("comparison.csv 가 있는 실험 결과가 없어요")
    out = []
    for label in MODES:
        rs = [r for r in rows if r.get("label") == label]
        if not rs:
            continue
        gen = [r.get("plan_generated", "").strip().lower() == "true" if "plan_generated" in r
               else r.get("plan_status") == "planned" for r in rs]
        out.append({"mode": label, "runs": len(rs), "generation_rate": round(sum(gen) / len(gen), 4),
                    "avg_seconds": _avg([_num(r.get("seconds")) for r in rs]),
                    "avg_cost_usd": _avg([_num(r.get("estimated_cost_usd")) for r in rs])})
    return {"status": "ok", "source": root.name, "rows": out,
            "models": sorted({r["response_model"] for r in rows if r.get("response_model")})}


def rec_offline(path=REC_EVAL_FILE):
    if not path.is_file():
        return collecting(f"추천 평가 결과 파일이 없어요 ({path.name})")
    rows = [r for r in _read(path) if r.get("scenario") == "known" and r.get("method") in REC_METHODS]
    if not rows:
        return collecting("추천 평가 결과에 scenario=known 행이 없어요")
    return {"status": "ok", "n": int(_num(rows[0].get("n")) or 0), "rows": sorted((
        {"key": r["method"], "name": REC_METHODS[r["method"]], "hit1": _num(r.get("Hit1")), "hit3": _num(r.get("Hit3")),
         "mrr3": _num(r.get("MRR3"))} for r in rows), key=lambda x: -(x["hit3"] or 0))}


def experiments():
    return {"llm": llm_modes(), "rec": rec_offline()}
