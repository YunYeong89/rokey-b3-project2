"""배치 시뮬레이터 — 실제 로봇 코드(basket.py · prepare_basket · place_in_basket)로 가상 봉투에 넣기

  cd pickplace_LLM && python3 -m pytest packing_planner/tests -q
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))   # pickplace_LLM
pytest.importorskip("cv2")
pytest.importorskip("scipy")
from packing_planner.experiments import simulate as S  # noqa: E402


@pytest.fixture(scope="module")
def env():
    R = S.robot()
    info, extra = S.world(R)
    with S._patched(R, extra):
        yield R, info


def test_virtual_map_heights(env):
    R, info = env
    Placed = R.basket.Placed
    p = Placed("tuna_can", R.config.BASKET_CENTER[0], R.config.BASKET_CENTER[1], 80, 80, 0.0, 45.0, 180, False)
    bm = S.virtual_map(R, [p])
    assert len(bm.objects) == 1 and abs(bm.objects[0].top - 45.0) < 1e-6        # 가상 점으로 만든 지도에서 물건 하나로 보임
    H = bm.height_grid()
    assert H.max() == pytest.approx(45.0) and (H == 0).sum() > 0


def test_simulate_stacks_and_skips(env):
    R, info = env
    sim = S.simulate(R, ["spam_can", "tuna_can", "tuna_can"], info)
    assert sim["skipped"] == [] and len(sim["placed"]) == 3
    sc = S.score(R, sim, info)
    assert sc["n_stacked"] >= 1 and sc["max_height"] <= R.config.CONTAINER_MAX
    assert S.simulate(R, ["water_500ml"], info)["skipped"] == ["water_500ml"]   # 210mm > 최대 200mm, 눕힐 수도 없음
    assert S.never_fit(R, {"water_500ml", "tuna_can"}, info) == {"water_500ml"}


def test_flat_first_only_within_same_type(env):
    R, info = env
    seq = ["spam_can", "tuna_can", "tuna_can", "choco_box", "soap_box", "egg_pack", "snack_bag"]
    out = S.flat_first(R, seq, info)
    assert out[:3] == ["tuna_can", "tuna_can", "spam_can"]           # 무거운 유형 안: 바닥 면적 큰 참치(85×85) 먼저
    assert out[3:5] == ["choco_box", "soap_box"]                      # 가벼운 유형 안
    assert out[5:] == ["snack_bag", "egg_pack"]                       # 맨 위 전용 안 (과자 180×130 이 더 넓음)
    assert S.area_first(R, seq, info)[:2] == ["choco_box", "tuna_can"]   # 면적순: 무게 무시


def test_score_problems(env):
    R, info = env
    Placed = R.basket.Placed
    x, y = R.config.BASKET_CENTER[:2]
    sim = lambda placed, modes=None: {"placed": placed, "skipped": [], "moves": 0,
                                      "steps": [{"k": i + 1, "pid": p.pid, "placed": p, "mode": (modes or {}).get(i, "top")}
                                                for i, p in enumerate(placed)]}
    bread = Placed("bread", x, y, 120, 120, 0.0, 110.0, 400, False)
    spam_on_bread = Placed("spam_can", x, y, 110, 70, 110.0, 185.0, 340, False)
    sc = S.score(R, sim([bread, spam_on_bread]), info)
    assert [k for k, *_ in sc["problems"]] == ["top_only_buried"]        # 맨 위 전용(식빵) 위에 스팸
    egg = Placed("egg_pack", x, y, 170, 110, 0.0, 65.0, 100, True)
    snack_on_egg = Placed("snack_bag", x, y, 190, 140, 65.0, 125.0, 60, False)
    assert S.score(R, sim([egg, snack_on_egg]), info)["problems"] == []  # 맨 위 전용끼리는 상관없음
    choco = Placed("choco_box", x, y, 150, 85, 0.0, 25.0, 80, False)
    cola_on_choco = Placed("cola", x, y, 130, 80, 25.0, 91.0, 370, False)
    assert [k for k, *_ in S.score(R, sim([choco, cola_on_choco]), info)["problems"]] == ["on_light_only"]
    lunch = Placed("lunchbox", x, y, 220, 160, 0.0, 55.0, 450, False)
    bread_on_lunch = Placed("bread", x, y, 210, 120, 55.0, 165.0, 400, False)
    assert S.score(R, sim([lunch, bread_on_lunch]), info)["problems"] == []    # 도시락 위 식빵은 됨 (검수 기준)
    milk = Placed("milk_pack", x, y, 110, 65, 0.0, 55.0, 215, False, stackable=False)
    assert [k for k, *_ in S.score(R, sim([milk], {0: "lying"}), info)["problems"]] == ["upright_lying"]
    ramen = Placed("cup_ramen", x, y, 110, 110, 0.0, 98.0, 80, True, stackable=False)
    assert S.score(R, sim([ramen], {0: "lying"}), info)["problems"] == []      # 컵라면은 눕혀도 됨 (검수 기준)


def test_light_item_on_fragile_rule(env):
    """깨지는 계란 위: 과자(60g)는 FRAGILE_TOP_MAX_G 150 이면 됨, 0 이면 안 됨 (실제 basket._stack_allowed)"""
    R, info = env
    old = R.config.FRAGILE_TOP_MAX_G
    try:
        results = {}
        for limit in (0.0, 150.0):
            R.config.FRAGILE_TOP_MAX_G = limit
            sim = S.simulate(R, ["egg_pack", "snack_bag"], info)
            results[limit] = (sim["skipped"], S.score(R, sim, info)["n_stacked"])
    finally:
        R.config.FRAGILE_TOP_MAX_G = old
    # 250×150 봉투: 계란이 바닥을 차지 → 과자는 계란 위에만 가능
    assert results[0.0][0] == ["snack_bag"]
    assert results[150.0] == ([], 1)
