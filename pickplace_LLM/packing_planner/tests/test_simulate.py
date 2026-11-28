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


def test_rviz_markers(env):
    """sim_rviz 의 마커 계산 (ROS 없이) — 봉투 테두리, 넣는 순서대로 늘어나는 상자, 못 넣은 상품 글자"""
    from packing_planner.experiments import sim_rviz as V
    R, info = env
    sim = S.simulate(R, ["egg_pack", "snack_bag", "water_500ml"], info)
    sc = S.score(R, sim, info)
    bag = V.bag_markers(R)
    lines = [m for m in bag if m["type"] == "lines"]
    assert len(lines[0]["points"]) == 8 + 8 + 8 and len(lines[1]["points"]) == 8   # 바닥 · 최대 높이 테두리 + 세로 4개 / 평소 높이
    cx, cy, fz = (v / 1000 for v in R.config.BASKET_CENTER[:3])
    assert all(abs(p[2] - fz) < 1e-9 or p[2] > fz for p in lines[0]["points"])
    frames = [V.item_markers(R, sim, sc, upto=k) for k in range(4)]
    cubes = [[m for m in f if m["ns"] == "items"] for f in frames]
    assert [len(c) for c in cubes] == [0, 1, 2, 2]                    # 생수(210mm)는 못 넣음
    egg, snack = cubes[2]
    assert snack["pos"][2] > egg["pos"][2]                              # 과자가 계란 위 (FRAGILE_TOP_MAX_G)
    assert abs(egg["pos"][2] - (fz + 0.065 / 2)) < 0.002                # 계란 높이 65mm, 바닥 위
    assert snack["color"] == V.COLORS["stacked"] and egg["color"] == V.COLORS["floor"]
    skipped = [m for m in frames[3] if m["ns"] == "skipped"]
    assert skipped and "water_500ml" in skipped[0]["text"]
    assert all(m["scale"][0] < 0.3 for m in cubes[2])                   # 단위 m (mm 를 그대로 넣지 않았는지)


def test_rviz_labels_have_no_spaces(env):
    """RViz2 글자 마커는 띄어쓰기를 아주 넓게 그려서 라벨이 둘로 갈라져 보임 → 라벨에 띄어쓰기 없음"""
    from packing_planner.experiments import sim_rviz as V
    R, info = env
    sim = S.simulate(R, ["cola", "egg_pack", "snack_bag", "water_500ml"], info)
    texts = [m["text"] for m in V.item_markers(R, sim, S.score(R, sim, info)) if m["type"] == "text"]
    assert texts and all(" " not in t for t in texts)
    assert "1.cola[lying]" in texts


def test_rviz_round_items_are_cylinders(env):
    """참치캔(세움) · 콜라(눕힘)는 원통, 계란은 상자. 크기는 상품 실제 크기 (자리의 안전 여유 뺌)"""
    import math
    from packing_planner.experiments import sim_rviz as V
    R, info = env
    sim = S.simulate(R, ["tuna_can", "cola", "egg_pack"], info)
    items = {m["id"]: m for m in V.item_markers(R, sim, S.score(R, sim, info)) if m["ns"] == "items"}
    tuna, cola = items[1], items[2]
    assert tuna["type"] == "cylinder" and tuna["scale"][0] == pytest.approx(0.085) and tuna["scale"][2] == pytest.approx(0.045)
    assert tuna["quat"] == (0.0, 0.0, 0.0, 1.0)
    assert sim["steps"][1]["mode"] == "lying" and cola["type"] == "cylinder"
    assert cola["scale"][0] == pytest.approx(0.066, abs=0.002) and cola["scale"][2] > 0.11    # 지름 66, 길이 ≈ 캔 높이
    x, y, z, w = cola["quat"]
    assert abs(x * x + y * y + z * z + w * w - 1) < 1e-9 and abs(w) < 0.99                     # 눕힘 (단위 쿼터니언)
    egg_sim = S.simulate(R, ["egg_pack"], info)                                                  # (작은 봉투라 위 주문에선 계란 자리 없음)
    egg = [m for m in V.item_markers(R, egg_sim, S.score(R, egg_sim, info)) if m["ns"] == "items"][0]
    assert egg["type"] == "cube"
    # 눕힌 원통의 축(마커 z) 이 수평인지: 회전한 z 축의 z 성분 = 1 - 2(x² + y²)
    assert abs(1 - 2 * (x * x + y * y)) < 1e-9
