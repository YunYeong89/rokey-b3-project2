"""주문 → 담는 순서 → 팀원 잡기 키워드 (웹이 쓰는 logic/order_keywords.py — 로봇 · ROS · 실제 OpenAI 없이)

  cd pickplace_LLM/pickplace_sam2 && python3 -m pytest tests/test_order_keywords.py -q
"""
import json
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("cv2")
import config  # noqa: E402
from logic import order_keywords as OK  # noqa: E402
from logic import pick_place as PP  # noqa: E402
from logic import vision_labels as VL  # noqa: E402

TABLE = {"cola": "coke", "cider": "sprite", "pepsi": "pepsi", "cup_ramen": "cupnoodle", "pepero": "pepero", "snack_bag": "bag_snack"}


class FakeClient:
    """client.chat.completions.create(...) 만 흉내 — 답(문자열) 또는 예외. 부른 횟수를 셈"""

    def __init__(self, reply):
        self.reply, self.calls = reply, 0
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        msg = types.SimpleNamespace(content=self.reply, refusal=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


def answer(*pids):
    return json.dumps({"steps": [{"product_id": p, "reason": f"{p} 이유"} for p in pids], "notes": ""})


@pytest.fixture(autouse=True)
def no_real_openai(monkeypatch):
    """실제 OpenAI 클라이언트를 만들면 실패 (가짜만 씀)"""
    planner = PP._packing_planner()
    monkeypatch.setattr(planner, "make_client", lambda *a, **k: pytest.fail("실제 OpenAI 클라이언트를 만들려고 함"))
    monkeypatch.setattr(planner, "load_api_key", lambda *a, **k: "test-key")
    return planner


# ------------------------------------------------------------------ 표 · 펩시
def test_table_both_ways():
    assert VL.load() == TABLE
    for pid, kw in TABLE.items():
        assert VL.to_keyword(pid) == kw and VL.to_id(kw) == pid
    assert VL.to_keyword("pineapple") is None and VL.to_id("banana") is None


def test_table_duplicate_keyword_rejected(tmp_path):
    f = tmp_path / "labels.json"
    f.write_text(json.dumps({"labels": {"cola": "coke", "pepsi": "coke"}}), encoding="utf-8")
    with pytest.raises(ValueError):
        VL.load(str(f))


def test_pepsi_is_a_product_like_cola():
    info = {p["id"]: p for p in PP.load_products()}
    assert info["pepsi"]["name"] == "펩시" and info["pepsi"]["robot"]
    assert config.PRODUCT_SPECS["pepsi"] == config.PRODUCT_SPECS["cola"]
    assert info["pepsi"]["packing"] == info["cola"]["packing"]
    assert config.PRODUCT_ALIASES["펩시"] == "pepsi" and "pepsi" in config.FRONT_GRASP and "pepsi" in config.LAY_DOWN


# ------------------------------------------------------------------ 순서 → 키워드
def test_weight_repeats_counts_and_matches_order_sequence():
    items = {"cup_ramen": 1, "cola": 2}
    kw = OK.order_to_keywords(items, order_id=7, priority="weight")
    info = {p["id"]: p for p in PP.load_products()}
    assert kw["sequence_ids"] == PP.order_sequence(items, info) == ["cola", "cola", "cup_ramen"]
    assert kw["keywords"] == ["coke", "coke", "cupnoodle"] and kw["names_ko"] == ["콜라", "콜라", "컵라면"]
    assert kw["order_id"] == 7 and kw["source"] == "weight" and kw["skipped"] == [] and kw["reasons"] == []


def test_not_in_table_is_skipped_not_error(capsys):
    kw = OK.order_to_keywords({"cola": 1, "pineapple": 2, "cider": 0}, priority="weight")
    assert kw["keywords"] == ["coke"] and kw["pack_ids"] == ["cola", "pineapple", "pineapple"]
    assert [(s["id"], s["count"]) for s in kw["skipped"]] == [("pineapple", 2)]
    assert "pineapple 2개" in capsys.readouterr().out                    # 로그 한 줄


def test_llm_success_uses_llm_order():
    client = FakeClient(answer("cider", "cola", "cola"))           # 무게 순서(콜라 370g 먼저)와 다르게
    kw = OK.order_to_keywords({"cola": 2, "cider": 1}, priority="llm", client=client, log_file=None)
    assert client.calls == 1 and kw["source"] == "llm" and kw["keywords"] == ["sprite", "coke", "coke"]
    assert [r["id"] for r in kw["reasons"]] == ["cider", "cola", "cola"]


@pytest.mark.parametrize("reply, why", [(TimeoutError("느림"), "TimeoutError"), (RuntimeError("서버"), "RuntimeError"),
                                        (answer("cola", "cider"), "개수"), (answer("cup_ramen", "cola", "cola"), "top_only")])
def test_llm_problems_fall_back_to_weight(reply, why):
    items = {"cola": 2, "cider": 1} if why != "top_only" else {"cola": 2, "cup_ramen": 1}
    kw = OK.order_to_keywords(items, priority="llm", client=FakeClient(reply), log_file=None)
    assert kw["source"] == "weight" and why in kw["llm_error"] and kw["reasons"] == []


def test_web_plan_adjusted_after_shortage():
    """재고 부족으로 콜라 2 → 1, 대체 상품 펩시 1 → 계획에서 남는 것만 + 새 상품은 무게 순서로 뒤에"""
    plan = {"pack_ids": ["cola", "cola", "cider"], "source": "llm", "reasons": []}
    kw, robot_plan = OK.from_web_plan(plan, {"cola": 1, "cider": 1, "pepsi": 1}, order_id=3)
    assert robot_plan["sequence"] == ["cola", "cider", "pepsi"] and kw["adjusted"] is True
    assert kw["keywords"] == ["coke", "sprite", "pepsi"] and kw["origin"] == "web"
