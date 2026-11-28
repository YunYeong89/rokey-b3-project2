"""기준 성능 실험 — 지표 계산 · 실행기 · 평가 (API 없이, 가짜 응답)

  cd pickplace_LLM && python3 -m pytest packing_planner/tests -q
"""
import csv
import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))   # pickplace_LLM
from packing_planner.experiments import baskets as B  # noqa: E402
from packing_planner.experiments import evaluate as E  # noqa: E402


def resp(*pids):
    return json.dumps({"steps": [{"product_id": p, "reason": f"{p} 이유"} for p in pids], "notes": ""}, ensure_ascii=False)


def row(bid, seq=None, cond="C_props_rules", temp=0.0, variant="orig", rep=0, raw=None, error=None, diff="easy"):
    return {"key": f"{bid}|{cond}|{temp}|{variant}|{rep}", "basket_id": bid, "difficulty": diff, "condition": cond,
            "temperature": temp, "variant": variant, "repeat": rep, "model": "gpt-4o",
            "raw_response": raw if raw is not None else (resp(*seq) if seq is not None else None), "error": error,
            "seconds": 1.0, "input_tokens": 1000, "output_tokens": 100}


BASKETS = [
    {"id": "b1", "difficulty": "easy", "order": {"cola": 2, "snack_bag": 1, "egg_pack": 1},
     "must_before": [["cola", "snack_bag"], ["cola", "egg_pack"], ["snack_bag", "egg_pack"]], "free": []},
    {"id": "b2", "difficulty": "conflict", "order": {"spam_can": 1, "milk_pack": 1},
     "must_before": [["spam_can", "milk_pack"]], "free": []},
]


# ------------------------------------------------------------------ 응답 하나
def test_parse_format_kinds():
    order = {"cola": 2, "snack_bag": 1}
    assert E.parse_row(row("b", ["cola", "cola", "snack_bag"]), order)["format"] is None
    assert E.parse_row(row("b", ["cola", "snack_bag"]), order)["format"] == "count_wrong"
    assert E.parse_row(row("b", ["cola", "cola"]), order)["format"] == "missing"
    assert E.parse_row(row("b", ["cola", "cola", "snack_bag", "tuna_can"]), order)["format"] == "unknown_item"
    assert E.parse_row(row("b", raw="{깨진"), order)["format"] == "json_error"
    assert E.parse_row(row("b", raw='{"notes": ""}'), order)["format"] == "json_error"       # steps 없음
    assert E.parse_row(row("b", error="TimeoutError: x"), order)["format"] == "api_error"


def test_violated_pairs_with_duplicates():
    must = [["cola", "snack_bag"], ["snack_bag", "egg_pack"]]
    assert E.violated_pairs(["cola", "cola", "snack_bag", "egg_pack"], must) == []
    # 콜라 하나가 과자 뒤 → 콜라 '전부' 가 먼저가 아니므로 위반
    assert E.violated_pairs(["cola", "snack_bag", "cola", "egg_pack"], must) == [("cola", "snack_bag")]
    assert E.violated_pairs(["egg_pack", "snack_bag", "cola", "cola"], must) == [("cola", "snack_bag"), ("snack_bag", "egg_pack")]


def test_pair_disagreement():
    assert E.pair_disagreement(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert E.pair_disagreement(["a", "b", "c"], ["c", "b", "a"]) == 1
    assert E.pair_disagreement(["a", "b", "c"], ["b", "a", "c"]) == pytest.approx(1 / 3)
    assert E.pair_disagreement(["a", "a", "b"], ["a", "b", "a"]) == 0            # 같은 상품은 처음 위치로


def test_consistency():
    s1, s2 = ["a", "b", "c"], ["b", "a", "c"]
    modal, dis = E.consistency([s1, s1, s1, s2, None])
    assert modal == pytest.approx(3 / 5)
    # 형식이 맞는 4개끼리 6쌍: s1-s1 3쌍(0), s1-s2 3쌍(1/3) → 평균 1/6
    assert dis == pytest.approx((3 * (1 / 3)) / 6)


def test_human_agreement():
    b1 = [{"id": "x", "must_before": [["a", "b"], ["a", "c"]]}, {"id": "y", "must_before": [["p", "q"]]}]
    blank = [{"id": "x", "must_before": []}, {"id": "y", "must_before": []}]
    assert E.human_agreement(b1, blank) is None                                    # 아직 안 채움
    b2 = [{"id": "x", "must_before": [["a", "b"], ["c", "a"]]}, {"id": "y", "must_before": [["p", "q"]]}]
    ag = E.human_agreement(b1, b2)
    # 일치 {a→b, p→q} = 2, 합집합 {a→b, a→c, c→a, p→q} = 4
    assert ag["jaccard"] == pytest.approx(0.5) and ag["conflicts"] == [("x", "a", "c")]


# ------------------------------------------------------------------ 전체 평가
def test_evaluate_metrics():
    good, bad = ["cola", "cola", "snack_bag", "egg_pack"], ["cola", "cola", "egg_pack", "snack_bag"]
    rows = [row("b1", good, rep=0), row("b1", good, rep=1), row("b1", bad, rep=2),           # b1: 2 통과, 1 위반(1/3 쌍)
            row("b2", ["milk_pack", "spam_can"], rep=0, diff="conflict"),                     # b2: 위반
            row("b2", error="RuntimeError: 500", rep=1, diff="conflict"),                    # b2: API 오류
            row("b1", ["snack_bag", "cola", "cola", "egg_pack"], cond="A_name_only")]       # 다른 조건
    res = E.evaluate(rows, BASKETS)
    s = {(r["condition"], r["temperature"]): r for r in res["summary"]}[("C_props_rules", 0.0)]
    assert s["n_calls"] == 5
    assert s["format_error_rate"] == pytest.approx(1 / 5) and s["n_api_error"] == 1
    # 형식이 맞는 4개: b1 3개 × 3쌍 = 9쌍 중 1, b2 1개 × 1쌍 중 1 → 2/10
    assert s["pair_violation_rate"] == pytest.approx(2 / 10)
    assert s["basket_pass_rate"] == pytest.approx(2 / 5)
    assert s["pass_easy"] == pytest.approx(2 / 3) and s["pass_conflict"] == 0 and s["pass_many"] is None
    # 일관성: b1 [good, good, bad] → 2/3, b2 [seq, 오류] → 1/2 → 평균
    assert s["consistency_modal_share"] == pytest.approx((2 / 3 + 1 / 2) / 2)
    assert s["cost_usd"] == pytest.approx((5000 * 2.5 + 500 * 10) / 1e6)
    top = res["failures"][0]
    assert top["basket_id"] == "b2" and top["violations"] == [("spam_can", "milk_pack")]   # 어긴 비율 1/1 이 먼저


def test_sensitivity():
    seq = ["cola", "cola", "snack_bag", "egg_pack"]
    rows = [row("b1", seq), row("b1", seq, variant="shuf1"), row("b1", seq, variant="shuf2"),
            row("b2", ["spam_can", "milk_pack"], diff="conflict"), row("b2", ["milk_pack", "spam_can"], variant="shuf1", diff="conflict"),
            row("b1", seq, temp=0.7)]                                                     # 다른 temperature 는 안 셈
    res = E.evaluate(rows, BASKETS, shuffle_temp=0.0)
    sens = res["sensitivity"]["C_props_rules"]
    assert sens["n_baskets"] == 2 and sens["differs_rate"] == 0.5
    assert sens["mean_pair_disagreement"] == pytest.approx((0 + 0 + 1) / 3)
    t0 = [r for r in res["summary"] if r["temperature"] == 0.0][0]
    t7 = [r for r in res["summary"] if r["temperature"] == 0.7][0]
    assert t0["input_order_sensitivity"] == 0.5 and t7["input_order_sensitivity"] is None


# ------------------------------------------------------------------ 시험지
def test_basket_file_valid():
    meta, baskets = B.load()
    names = B.product_names()
    assert B.check(baskets, set(names)) == []
    assert meta["status"] == "검수 전" or meta["status"]
    counts = {d: sum(b["difficulty"] == d for b in baskets) for d in B.DIFFICULTY}
    assert counts == {"easy": 8, "medium": 10, "conflict": 7, "many": 3, "new": 2}
    assert all(sum(b["order"].values()) >= 6 and max(b["order"].values()) > 1 for b in baskets if b["difficulty"] == "many")
    assert {p for b in baskets if b["difficulty"] == "new" for p in b["order"]} >= {"water_2l", "glass_bottle"}
    _, blank = B.load(B.BLANK_FILE)
    assert [b["id"] for b in blank] == [b["id"] for b in baskets]
    assert all(not b["must_before"] and not b.get("note") for b in blank)


def test_check_catches_problems():
    bad = [{"id": "x", "difficulty": "easy", "order": {"cola": 1, "snack_bag": 1},
            "must_before": [["cola", "snack_bag"], ["snack_bag", "cola"], ["cola", "tuna_can"]], "free": [["cola", "snack_bag"]]}]
    probs = B.check(bad, {"cola", "snack_bag"})
    assert any("tuna_can" in p for p in probs) and any("이미 있음" in p for p in probs) and any("순환" in p for p in probs)


# ------------------------------------------------------------------ 실행기 → 평가 (가짜 클라이언트로 끝까지)
class FakeClient:
    """주문 순서 그대로 답함 (입력 순서가 바뀌면 답도 바뀜 → 민감도가 잡혀야 함)"""

    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        inp = json.loads(kw["messages"][1]["content"])
        seq = [p for p, n in inp["order"].items() for _ in range(n)]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=resp(*seq), refusal=None))],
                               usage=SimpleNamespace(prompt_tokens=900, completion_tokens=120))


def test_run_and_evaluate_end_to_end(tmp_path):
    pytest.importorskip("cv2")
    from packing_planner.experiments import run_baseline as R
    meta, baskets = B.load()
    baskets = baskets[:2]
    world = R.load_world()
    jobs = R.plan_jobs(baskets, list(R.CONDITIONS), [0.0, 0.7], 2, 2, 0.0, world)
    # 원래 순서: 2바구니 × 3조건 × 2 temp × 2반복 = 24, 섞은 순서: 2 × 3 × 2 = 12
    assert len(jobs) == 36 and len({j["key"] for j in jobs}) == 36
    a_inp = next(j for j in jobs if j["condition"] == "A_name_only")["input"]
    c_inp = next(j for j in jobs if j["condition"] == "C_props_rules")["input"]
    assert set(next(iter(a_inp["products"].values()))) == {"name"}                   # A: 이름만
    assert "top_only" in next(iter(c_inp["products"].values()))                       # B · C: 속성
    tin, tout, cost = R.estimate(jobs, "gpt-4o")
    assert tin > 0 and tout > 0 and cost > 0

    client = FakeClient()
    out = tmp_path / "run"
    assert R.run(jobs, str(out), client, "gpt-4o", workers=3, progress=False) == 36
    assert R.run(jobs, str(out), client, "gpt-4o", progress=False) == 0               # 이어서 돌리기: 다 있음
    temps = sorted({c["temperature"] for c in client.calls})
    assert temps == [0.0, 0.7] and all(c["response_format"]["json_schema"]["strict"] for c in client.calls)
    rows = E.load_rows(str(out))
    assert len(rows) == 36 and all(r["input_tokens"] == 900 for r in rows)

    args = SimpleNamespace(model="gpt-4o", temps=[0.0, 0.7], repeats=2, shuffles=2, shuffle_temp=0.0,
                           conditions=list(R.CONDITIONS), limit=2)
    R.write_config(str(out), args, meta, baskets, len(jobs))
    res = E.main([str(out)])
    assert (out / "report.html").exists() and (out / "summary.csv").exists()
    with open(out / "summary.csv", encoding="utf-8-sig") as f:
        summary = list(csv.DictReader(f))
    assert len(summary) == 6                                                          # 3조건 × 2 temp
    # 가짜는 주문 순서 그대로 답함 → 형식 오류 0, 반복은 늘 같음 → 같은 순서 비율 100%
    assert all(float(r["format_error_rate"]) == 0 and float(r["consistency_modal_share"]) == 1 for r in summary)
    # easy_01 (콜라, 과자) 는 주문 순서 = 정답 → 통과, 섞은 입력은 답이 바뀌므로 민감도 > 0
    assert any(p["basket_id"] == "easy_01" and p["passed"] for p in res["parsed"])
    assert all(v["differs_rate"] > 0 for v in res["sensitivity"].values())
    html_text = (out / "report.html").read_text(encoding="utf-8")
    assert "검수 전" in html_text and "<svg" in html_text and "details.html" in html_text
    details = (out / "details.html").read_text(encoding="utf-8")
    assert "id='easy_01'" in details and "LLM 이 쓴 이유" in details and "섞은 입력 순서" in details


def test_select_baskets():
    from packing_planner.experiments import run_baseline as R
    _, baskets = B.load()
    per1 = R.select_baskets(baskets, per_difficulty=1)
    assert [b["id"] for b in per1] == ["easy_01", "medium_01", "conflict_01", "many_01", "new_01"]
    assert len(R.select_baskets(baskets, per_difficulty=2)) == 10
    assert [b["id"] for b in R.select_baskets(baskets, ids=["new_02", "easy_03"])] == ["new_02", "easy_03"]
    assert [b["id"] for b in R.select_baskets(baskets, per_difficulty=1, limit=2)] == ["easy_01", "medium_01"]
    with pytest.raises(SystemExit):
        R.select_baskets(baskets, ids=["없음"])
