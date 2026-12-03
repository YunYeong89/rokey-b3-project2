"""음성 끼어들기 판단 (logic/interrupt_planner.py) — 규칙 판단 · 안전 규칙 (OpenAI 없이)
  cd LLM_sam2 && python3 -m pytest tests -q"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from logic.interrupt_planner import AFTER, IMMEDIATE, InterruptPlanner, RuleInterruptPlanner, enforce, mentioned_product  # noqa: E402


def state(rs="IDLE", gs="EMPTY", cur=None):
    return {"robot_state": rs, "gripper_state": gs, "current_item": cur, "pending_tasks": []}


def actions(plan):
    return [s["action"] for s in plan["action_sequence"]]


P = InterruptPlanner(api_key=None)                     # 규칙 + 안전 규칙


def test_example1_after_current_task_inventory():
    plan = P.decide("그거 끝나고 재고 확인 해줘", state("MOVING_TO_PLACE", "HOLDING", "cola"))
    assert plan["interrupt_mode"] == AFTER and plan["priority"] == 2
    assert actions(plan) == ["FINISH_CURRENT_TASK", "CHECK_INVENTORY", "RESTOCK_FROM_WAREHOUSE"]
    assert plan["action_sequence"][0]["target"] == "cola"
    assert plan["action_sequence"][2]["condition"] == "IF_INVENTORY_LOW"
    assert [s["step"] for s in plan["action_sequence"]] == [1, 2, 3]


def test_example2_stop_then_inventory_while_holding():
    plan = P.decide("멈추고 재고 확인 해줘", state("MOVING_TO_PLACE", "HOLDING", "cola"))
    assert plan["interrupt_mode"] == IMMEDIATE and plan["priority"] == 1
    assert actions(plan) == ["STOP_MOTION", "RETURN_HELD_ITEM", "MOVE_HOME", "CHECK_INVENTORY", "RESTOCK_FROM_WAREHOUSE"]
    assert plan["action_sequence"][1] == {"step": 2, "action": "RETURN_HELD_ITEM", "target": "cola", "condition": "IF_GRIPPER_HOLDING"}


def test_example3_dont_put_it_in():
    plan = P.decide("그거 넣지마", state("PLACING", "HOLDING", "spam_can"))
    assert plan["interrupt_mode"] == IMMEDIATE and plan["priority"] == 1
    assert actions(plan) == ["STOP_MOTION", "RETURN_HELD_ITEM", "EXCLUDE_ITEM", "MOVE_HOME"]
    assert plan["action_sequence"][2]["target"] == "spam_can"


def test_stop_with_empty_gripper_has_no_return():
    plan = P.decide("멈춰", state("PICKING", "EMPTY", "tuna_can"))
    assert actions(plan) == ["STOP_MOTION", "MOVE_HOME"]


def test_named_product_is_excluded():
    plan = P.decide("펩시는 넣지 마", state("PICKING", "EMPTY", "cola"))
    assert plan["action_sequence"][1] == {"step": 2, "action": "EXCLUDE_ITEM", "target": "pepsi", "condition": None}
    assert mentioned_product("펩시콜라 빼고") == "pepsi" and mentioned_product("코카콜라") == "cola"


def test_idle_after_runs_now_without_finish():
    plan = P.decide("재고 확인해줘", state())
    assert plan["interrupt_mode"] == AFTER and actions(plan) == ["CHECK_INVENTORY", "RESTOCK_FROM_WAREHOUSE"]


def test_resume():
    plan = P.decide("계속해", state())
    assert actions(plan) == ["RESUME_DEFAULT_TASK"] and plan["priority"] == 3


def test_not_a_control_command():
    assert RuleInterruptPlanner().decide("콜라 두 개 넣어줘", state("PICKING")) is None


def test_enforce_adds_missing_return_when_holding():
    bad = {"reasoning": "x", "interrupt_mode": IMMEDIATE, "priority": 1,
           "action_sequence": [{"step": 1, "action": "STOP_MOTION"}, {"step": 2, "action": "MOVE_HOME"},
                               {"step": 3, "action": "CHECK_INVENTORY", "target": "display_shelf"}]}
    plan, fixed = enforce(bad, state("PLACING", "HOLDING", "cola"))
    assert actions(plan) == ["STOP_MOTION", "RETURN_HELD_ITEM", "MOVE_HOME", "CHECK_INVENTORY", "RESTOCK_FROM_WAREHOUSE"]
    assert fixed


def test_enforce_reorders_and_fixes_priority():
    bad = {"interrupt_mode": IMMEDIATE, "priority": 3,
           "action_sequence": [{"action": "CHECK_INVENTORY"}, {"action": "STOP_MOTION"}, {"action": "FLY"},
                               {"action": "RETURN_HELD_ITEM", "target": "tuna_can", "condition": "WHATEVER"}]}
    plan, fixed = enforce(bad, state("MOVING_TO_PLACE", "HOLDING", "tuna_can"))
    assert plan["priority"] == 1
    assert actions(plan) == ["STOP_MOTION", "RETURN_HELD_ITEM", "MOVE_HOME", "CHECK_INVENTORY", "RESTOCK_FROM_WAREHOUSE"]
    assert plan["action_sequence"][1]["condition"] == "IF_GRIPPER_HOLDING"


def test_enforce_after_mode_finishes_first_and_drops_stop():
    bad = {"interrupt_mode": AFTER, "priority": 2,
           "action_sequence": [{"action": "STOP_MOTION"}, {"action": "CHECK_INVENTORY"}]}
    plan, _ = enforce(bad, state("PICKING", "EMPTY", "cola"))
    assert actions(plan) == ["FINISH_CURRENT_TASK", "CHECK_INVENTORY", "RESTOCK_FROM_WAREHOUSE"]


# ------------------------------------------------------------------ 한 마이크: 끼어들기 / 주문 나누기 (main.py)
from logic.interrupt_planner import classify  # noqa: E402


def busy(cur="cola", items=None, rs="MOVING_TO_PLACE", gs="HOLDING"):
    return {"robot_state": rs, "gripper_state": gs, "current_item": cur,
            "pending_tasks": [{"task": "order", "order_id": 1, "items": items or {"cola": 1, "spam_can": 1}}]}


def test_classify_stop_and_orders():
    assert classify("멈춰", busy()) == "control"
    assert classify("취소해", busy()) == "control"
    assert classify("콜라 두 개 넣어줘", state()) == "order"
    assert classify("콜라 두 개 더 넣어줘", busy()) == "order"            # 일하는 중 주문 → 차례로
    assert classify("그거 끝나고 콜라 하나 넣어줘", busy()) == "order"
    assert classify("재고 확인해줘", state()) == "control"
    assert classify("계속해", dict(state(), paused=True)) == "control"


def test_classify_cancel_depends_on_pending():
    assert classify("콜라 취소해줘", state()) == "order"                  # 쉬는 중 → 봉투에서 꺼내기
    assert classify("스팸 빼줘", busy()) == "control"                     # 담는 중인 주문의 스팸 → 빼기
    assert classify("참치 빼줘", busy()) == "order"                       # 주문에 없음 → 봉투에서 꺼내기
    plan = P.decide("스팸 빼줘", busy())
    assert ("EXCLUDE_ITEM", "spam_can") in [(s["action"], s["target"]) for s in plan["action_sequence"]]
    assert actions(plan)[:2] == ["STOP_MOTION", "RETURN_HELD_ITEM"]       # (콜라를 쥐고 있으니 되돌린 뒤)
