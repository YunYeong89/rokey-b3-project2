"""packing_planner 시험 — OpenAI 는 가짜 클라이언트 (네트워크 · 키 없이 돎)

  cd pickplace_LLM && python3 -m pytest packing_planner/tests -q
"""
import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))   # pickplace_LLM
from packing_planner import planner  # noqa: E402

BAG = planner.make_bag((250, 150), 150, 200)
PRODUCTS = {
    "cola": {"name": "콜라", "packing": {"rigid": True, "top_only": False, "stack_on_top": "light_only"}},
    "spam_can": {"name": "스팸", "packing": {"rigid": True, "top_only": False, "stack_on_top": "yes"}},
    "snack_bag": {"name": "과자", "packing": {"rigid": False, "top_only": True, "stack_on_top": "no"}},
    "egg_pack": {"name": "계란", "fragile": True, "packing": {"rigid": False, "top_only": True, "stack_on_top": "no"}},
    "mystery": {"name": "모르는 상품"},                     # packing 없음 → 보수적 기본값 (top_only)
}
SPECS = {
    "cola": {"weight_g": 370, "size_mm": [66, 66, 122], "fragile": False},
    "spam_can": {"weight_g": 340, "size_mm": [100, 60, 75], "fragile": False},
    "snack_bag": {"weight_g": 60, "size_mm": [180, 130, 60], "fragile": False},
    "egg_pack": {"weight_g": 100, "size_mm": [160, 100, 65], "fragile": True},
    "mystery": {"weight_g": 100, "size_mm": [80, 80, 80], "fragile": False},
}
ORDER = {"cola": 2, "spam_can": 1, "snack_bag": 1, "egg_pack": 1}


class FakeClient:
    """client.chat.completions.create(...) 만 흉내 — 답(문자열) 또는 예외"""

    def __init__(self, answer):
        self.answer, self.calls = answer, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        if isinstance(self.answer, BaseException):
            raise self.answer
        content = self.answer if isinstance(self.answer, str) else json.dumps(self.answer, ensure_ascii=False)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, refusal=None))])


def answer(*pids):
    return {"steps": [{"product_id": p, "reason": f"{p} 이유"} for p in pids], "notes": ""}


def fallback(order):
    """pick_place.order_sequence 대신 — 일부러 top_only(과자) 를 맨 앞에 둔 순서"""
    return ["snack_bag"] * order.get("snack_bag", 0) + [p for p in order for _ in range(order[p]) if p != "snack_bag"]


def plan(client, order=ORDER, **kw):
    return planner.plan_order(order, PRODUCTS, SPECS, BAG, fallback=fallback, client=client, log_file=None, **kw)


# ------------------------------------------------------------------ 정상
def test_valid_answer_kept_as_is():
    seq = ["spam_can", "cola", "cola", "snack_bag", "egg_pack"]
    client = FakeClient(answer(*seq))
    res = plan(client)
    assert res["source"] == "llm" and res["error"] is None
    assert res["sequence"] == seq
    assert [s["reason"] for s in res["steps"]] == [f"{p} 이유" for p in seq]
    # 호출 형식: temperature 0, strict 스키마, product_id 는 주문된 id 만
    kw = client.calls[0]
    assert kw["temperature"] == 0
    js = kw["response_format"]["json_schema"]
    assert js["strict"] is True
    assert js["schema"]["properties"]["steps"]["items"]["properties"]["product_id"]["enum"] == sorted(ORDER)


def test_same_product_many_times():
    res = plan(FakeClient(answer("cola", "cola", "cola")), order={"cola": 3})
    assert res["source"] == "llm" and res["sequence"] == ["cola"] * 3


def test_input_has_only_ordered_products_and_robot_fragile():
    inp = planner.build_input({"cola": 1, "egg_pack": 1, "mystery": 1, "spam_can": 0}, PRODUCTS, SPECS, BAG)
    assert set(inp["products"]) == {"cola", "egg_pack", "mystery"} and inp["order"] == {"cola": 1, "egg_pack": 1, "mystery": 1}
    assert inp["products"]["egg_pack"]["fragile"] is True                  # specs(로봇 값)에서
    assert "fragile" not in planner.PACKING_KEYS                           # packing 표에는 없음
    m = inp["products"]["mystery"]
    assert m["packing_known"] is False and m["top_only"] is True and m["stack_on_top"] == "no" and m["rigid"] is False


# ------------------------------------------------------------------ 개수 · top_only 확인 → fallback
@pytest.mark.parametrize("seq", [
    ["spam_can", "cola", "snack_bag", "egg_pack"],                          # 콜라 하나 빠짐
    ["spam_can", "cola", "cola", "cola", "snack_bag", "egg_pack"],          # 콜라 하나 더
    ["spam_can", "cola", "cola", "snack_bag"],                              # 계란 빠짐
])
def test_count_mismatch_falls_back(seq):
    res = plan(FakeClient(answer(*seq)))
    assert res["source"] == "fallback" and "개수" in res["error"]
    assert sorted(res["sequence"]) == sorted(p for p in ORDER for _ in range(ORDER[p]))


def test_top_only_before_normal_falls_back():
    res = plan(FakeClient(answer("snack_bag", "spam_can", "cola", "cola", "egg_pack")))
    assert res["source"] == "fallback" and "top_only" in res["error"]


def test_fallback_moves_top_only_last_keeping_order():
    res = plan(FakeClient(answer("cola")))                                 # 개수 틀림 → fallback
    # fallback() 은 과자를 맨 앞에 두지만, top_only 만 뒤로 (나머지 순서는 그대로)
    assert res["sequence"] == ["cola", "cola", "spam_can", "snack_bag", "egg_pack"]
    assert planner.check_sequence(res["sequence"], ORDER, {"snack_bag", "egg_pack"}) is None


# ------------------------------------------------------------------ API 오류 · 시간 초과 · 키 없음 · 형식 → fallback
@pytest.mark.parametrize("err", [RuntimeError("API 오류 500"), TimeoutError("시간 초과")])
def test_api_error_and_timeout_fall_back(err):
    res = plan(FakeClient(err))
    assert res["source"] == "fallback" and type(err).__name__ in res["error"]


def test_bad_json_falls_back():
    res = plan(FakeClient("JSON 아님"))
    assert res["source"] == "fallback" and "JSONDecodeError" in res["error"]


def test_no_key_falls_back(monkeypatch, tmp_path):
    monkeypatch.setattr(planner, "ENV_PATH", str(tmp_path / "없음.env"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    res = planner.plan_order(ORDER, PRODUCTS, SPECS, BAG, fallback=fallback, log_file=None)
    assert res["source"] == "fallback" and "키 없음" in res["error"]


def test_key_from_env_file_then_environment(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=sk-file\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    assert planner.load_api_key(str(env)) == "sk-file"
    assert planner.load_api_key(str(tmp_path / "없음.env")) == "sk-env"


# ------------------------------------------------------------------ 기록
def test_log_line_written(tmp_path):
    log = tmp_path / "plan_log.jsonl"
    seq = ["spam_can", "cola", "cola", "snack_bag", "egg_pack"]
    planner.plan_order(ORDER, PRODUCTS, SPECS, BAG, client=FakeClient(answer(*seq)), log_file=str(log))
    planner.plan_order(ORDER, PRODUCTS, SPECS, BAG, client=FakeClient(TimeoutError("x")), log_file=str(log))
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [r["source"] for r in rows] == ["llm", "fallback"]
    for key in ("time", "order", "input", "raw_response", "sequence", "source", "error", "seconds"):
        assert key in rows[0]
    assert rows[1]["raw_response"] is None and "TimeoutError" in rows[1]["error"]


def test_fallback_has_no_llm_notes():
    res = plan(FakeClient({"steps": [{"product_id": "cola", "reason": "r"}], "notes": "쓰지 않은 메모"}))
    assert res["source"] == "fallback" and res["notes"] == ""
