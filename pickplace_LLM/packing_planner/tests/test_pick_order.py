"""pickplace_sam3 쪽 연결 시험 (로봇 · 카메라 없이) — 순서표 정렬과 기존 모드가 그대로인지

  cd pickplace_LLM && python3 -m pytest packing_planner/tests -q
"""
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))       # pickplace_LLM
sys.path.insert(0, os.path.join(ROOT, "pickplace_sam3"))
sys.path.append(ROOT)
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("cv2")
import config  # noqa: E402
from logic import pick_place  # noqa: E402


def cand(pid, dist, weight):
    return SimpleNamespace(pid=pid, dist=float(dist), weight=float(weight))


SHELF = [cand("cola", 300, 370), cand("cola", 420, 370), cand("spam_can", 310, 340),
         cand("egg_pack", 200, 100), cand("snack_bag", 500, 60)]


def old_rank(candidates):
    """바꾸기 전 rank_candidates 그대로"""
    rest, ranked = list(candidates), []
    while rest:
        ranked.append(pick_place.pick_first(rest))
        rest.remove(ranked[-1])
    return ranked


def test_near_heavy_rank_unchanged():
    assert pick_place.rank_candidates(SHELF) == old_rank(SHELF)
    assert [c.pid for c in pick_place.rank_candidates(SHELF)] == ["egg_pack", "cola", "spam_can", "cola", "snack_bag"]


def test_llm_rank_follows_sequence_then_distance():
    seq = ["spam_can", "cola", "cola", "snack_bag", "egg_pack"]
    ranked = pick_place.rank_candidates(SHELF, seq)
    assert [c.pid for c in ranked] == seq
    assert [c.dist for c in ranked if c.pid == "cola"] == [300, 420]          # 같은 상품은 가까운 것부터


def test_llm_rank_split_same_product_and_extra_candidates():
    seq = ["cola", "spam_can", "cola"]                                       # 같은 상품이 떨어져 있어도 그 순서대로
    shelf = SHELF + [cand("cola", 100, 370)]                                 # 주문보다 많이 보이는 콜라
    ranked = [c.pid for c in pick_place.rank_candidates(shelf, seq)]
    assert ranked[:3] == ["cola", "spam_can", "cola"]
    assert ranked.count("cola") == 3 and ranked.index("egg_pack") > 2


def test_weight_mode_order_sequence_unchanged():
    info = {p["id"]: p for p in pick_place.load_products()}
    items = {"snack_bag": 1, "cola": 2, "egg_pack": 1, "spam_can": 1}
    assert pick_place.order_sequence(items, info) == ["cola", "cola", "spam_can", "egg_pack", "snack_bag"]


def test_planner_inputs_use_robot_values():
    info = {p["id"]: p for p in pick_place.load_products()}
    products, specs, bag = pick_place.planner_inputs({"cup_ramen": 1, "cider": 1}, info)
    assert specs["cup_ramen"]["fragile"] is True                              # EXTRA_ROBOT_PRODUCTS 반영 값
    assert specs["cider"]["weight_g"] == config.PRODUCT_SPECS["cider"]["weight"]
    assert "packing" in products["cider"]                                     # config.NEW_PRODUCTS 의 packing
    assert bag["floor_mm"] == {"width": config.BASKET_SIZE[0], "depth": config.BASKET_SIZE[1]}


class _Stop(Exception):
    pass


def test_run_order_dispatch(monkeypatch):
    """모드별로 어느 함수를 부르는지 (로봇 없이 PickPlace 의 실행 함수만 바꿔 끼움)"""
    pp = pick_place.PickPlace.__new__(pick_place.PickPlace)
    pp.info = {p["id"]: p for p in pick_place.load_products()}
    calls = []
    pp.run_nearest = lambda items, sequence=None: calls.append(("nearest", sequence)) or {}
    pp.run_sequence = lambda seq: calls.append(("sequence", seq)) or {}
    fake = {"sequence": ["spam_can", "cola"], "steps": [{"product_id": "spam_can", "reason": "r"},
            {"product_id": "cola", "reason": "r"}], "notes": "", "source": "llm", "error": None, "seconds": 0.1}
    monkeypatch.setattr(pick_place, "llm_order", lambda items, info: fake)
    items = {"cola": 1, "spam_can": 1}
    for mode in ("near_heavy", "weight", "llm"):
        monkeypatch.setattr(config, "PICK_PRIORITY", mode)
        pp.run_order(items)
    assert calls == [("nearest", None), ("sequence", ["cola", "spam_can"]), ("nearest", ["spam_can", "cola"])]


def _fake_pp(monkeypatch, shelf):
    """run_nearest 를 로봇 없이 돌리는 PickPlace — 매대 사진은 shelf, 집기·놓기는 항상 성공 (집은 순서를 기록)"""
    monkeypatch.setattr(config, "CLEAR_NEIGHBORS", False)
    monkeypatch.setattr(config, "UNCOVER_HIDDEN", False)
    monkeypatch.setattr(config, "RESURVEY_EACH_PICK", False)
    monkeypatch.setattr(pick_place, "draw", lambda *a, **k: None)
    pp = pick_place.PickPlace.__new__(pick_place.PickPlace)
    pp.info = {p["id"]: p for p in pick_place.load_products()}
    pp.arm = SimpleNamespace(home=lambda: None)
    pp.skipped, picked = [], []
    full = [SimpleNamespace(pid=c.pid, shelf="upper", xyz=np.array([c.dist * 100, 0.0, 0.0]), dist=c.dist, weight=c.weight,
                            color=None, boxes=[], box=None, u=0, v=0, z=0, depth=None, intrinsics=None, posx=None)
            for c in shelf]
    pp.survey = lambda pids: [c for c in full if c.pid in pids and all(c is not q for q in picked)]
    pp.look_shelf = lambda s, pids: pp.survey(pids)
    pp.prepare_basket = lambda pid: True
    pp.move_to_view = lambda s: None
    pp.item = lambda pid: pick_place.item_spec(pid, pp.info.get(pid))
    pp._grasp = lambda pid, box, *a: picked.append(next(c for c in full if c.pid == pid and all(c is not q for q in picked))) or True
    pp.place_in_basket = lambda pid: None
    return pp, picked


def test_run_nearest_follows_llm_sequence(monkeypatch):
    pp, picked = _fake_pp(monkeypatch, SHELF)
    seq = ["spam_can", "cola", "cola", "snack_bag", "egg_pack"]
    done = pp.run_nearest({"cola": 2, "spam_can": 1, "snack_bag": 1, "egg_pack": 1}, sequence=seq)
    assert [c.pid for c in picked] == seq and done == {"spam_can": 1, "cola": 2, "snack_bag": 1, "egg_pack": 1}


def test_run_nearest_without_sequence_is_nearest_first(monkeypatch):
    pp, picked = _fake_pp(monkeypatch, SHELF)
    pp.run_nearest({"cola": 2, "spam_can": 1, "snack_bag": 1, "egg_pack": 1})
    assert [c.pid for c in picked] == ["egg_pack", "cola", "spam_can", "cola", "snack_bag"]
