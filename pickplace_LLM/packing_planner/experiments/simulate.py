"""배치 시뮬레이터 — 로봇 없이, 실제 로봇 코드(pickplace_sam3 의 prepare_basket · place_in_basket · basket.py)로
담는 순서대로 가상 봉투에 넣어 보고 최종 배치를 채점한다 (API 호출 없음)

  python3 -m packing_planner.experiments.simulate packing_planner/experiments/results/baseline_<날짜>   # LLM 응답이 있는 실험
  → <실험 폴더>/sim/sim.html (바구니 × 순서 방식마다 위에서 본 배치 그림), sim.csv

어떻게: 카메라 대신, 지금까지 넣은 상품 기록(Placed)으로 칸마다 높이를 계산해 '점' 으로 만들어 진짜 BasketMap 에 넣는다.
  자리 고르기 · 쌓기 판단(깨지는 것 · 더 가벼운 것 위 금지, 받침 70%, 높이 150 → 200mm) · 눕혀 넣기 · 안의 물건 옮기기 ·
  건너뛰기는 모두 로봇 코드 그대로. 팔 동작만 가짜.
  (가정: 상품 크기 = 표의 값 그대로, 상품끼리 밀림 · 비닐 변형 없음, 상자 모양 — 실제 로봇보다 깔끔한 조건)

순서 방식:
  A / B / C        실험에서 받은 LLM 순서 (temperature 0, 원래 입력 순서, 첫 반복)
  C+평평           C 순서에서 '같은 유형' 이 이어진 구간 안만 바닥 면적 큰 것 → 낮은 것 순으로 다시 정렬
  C+면적순         맨 위 전용은 C 순서대로 마지막, 나머지는 무게와 상관없이 바닥 면적 큰 것 → 낮은 것
  무게순           로봇의 weight 모드 순서 (order_sequence: 무거운 → 큰 → 가볍고 작은)
  무게순+평평      무게순에 같은 방식 적용
  유형: 맨 위 전용(top_only) / 무거움(FLAT_GROUP_HEAVY_G 이상) / 가벼움 — 속성 · 무게로 자동 분류

로봇 코드가 보지 않는 것을 따로 채점 (packing 속성 기준):
  못 올리는 상품 위      stack_on_top = "no" 인 상품 위에 다른 상품
  가벼운 것만 위        stack_on_top = "light_only" 인 상품 위에 LIGHT_ONLY_MAX_G 넘는 상품 (맨 위 전용은 무게와 상관없이 됨 — 예: 도시락 위 식빵)
  맨 위 전용 아래       top_only 상품 위에 top_only 가 아닌 상품 (맨 위 전용끼리는 상관없음)
  세워야 하는데 눕힘     upright_only 상품을 눕혀서 넣음
"""
import argparse
import contextlib
import csv
import html
import io
import json
import os
import sys
from datetime import datetime
from types import SimpleNamespace

from . import baskets as B

LIGHT_ONLY_MAX_G = 150          # "light_only" 상품 위에 올려도 되는 무게 (과자 60 · 컵라면 80 · 김밥 110 은 됨) — 가정값
FLAT_GROUP_HEAVY_G = 150        # '평평한 것 먼저' 의 유형 나누기: 이 무게 이상 = 무거운 유형 (참치 180 · 스팸 340 / 초콜릿 80 · 비누 100)
STRATEGIES = ["A", "B", "C", "C+평평", "C+면적순", "무게순", "무게순+평평"]
COND_OF = {"A": "A_name_only", "B": "B_props_frame", "C": "C_props_rules"}
PROBLEMS = {"on_no_stack": "못 올리는 상품 위", "on_light_only": "가벼운 것만 위에 무거운 것",
            "top_only_buried": "맨 위 전용이 아래", "upright_lying": "세워야 하는데 눕힘"}


# ------------------------------------------------------------------ 로봇 코드 불러오기
def robot():
    from ..__main__ import robot_side
    config, pick_place = robot_side()
    from logic import basket, front_grasp
    return SimpleNamespace(config=config, pp=pick_place, basket=basket, front_grasp=front_grasp)


class FakeArm:
    """팔 동작은 기록만 (집기는 항상 성공)"""

    def __init__(self):
        self.log = []

    def pick(self, *a, **k):
        self.log.append("pick")
        return True

    def place(self, *a, **k):
        self.log.append("place")

    def home(self, *a, **k):
        pass

    def movej(self, *a, **k):
        pass


BAG_SIZE = (200.0, 200.0)      # 실험의 기본 봉투 (가로, 세로 mm) — 로봇의 상자 크기(config.BASKET_SIZE)와 따로


@contextlib.contextmanager
def _patched(R, extra_specs, bag=None, fragile_top_max=None):
    """실험용 상품의 무게 · 크기를 로봇 표(PRODUCT_SPECS)에 잠깐 넣고, 봉투 그림 저장은 끔. bag=(가로, 세로) 면 봉투 크기도 잠깐 바꿈"""
    old_bag, old_ft = R.config.BASKET_SIZE, getattr(R.config, "FRAGILE_TOP_MAX_G", 0.0)
    old_box = getattr(R.config, "BOX_WALL_HEIGHT", 0.0)
    R.config.BOX_WALL_HEIGHT = 0.0                     # 이 실험은 비닐봉투 기준 (단단한 상자 벽 피하기는 실제 로봇에서만)
    R.config.BASKET_SIZE = tuple(float(v) for v in (bag or BAG_SIZE))
    if fragile_top_max is not None:                    # 깨지는 상품 위에 올려도 되는 무게 (로봇 config 값 대신)
        R.config.FRAGILE_TOP_MAX_G = float(fragile_top_max)
    specs = R.config.PRODUCT_SPECS
    added = {pid: s for pid, s in extra_specs.items() if pid not in specs}
    specs.update(added)
    draw = R.basket.BasketMap.draw
    R.basket.BasketMap.draw = lambda self, *a, **k: "(시뮬레이션)"
    try:
        yield
    finally:
        for pid in added:
            specs.pop(pid, None)
        R.basket.BasketMap.draw = draw
        R.config.BASKET_SIZE = old_bag
        R.config.BOX_WALL_HEIGHT = old_box
        R.config.FRAGILE_TOP_MAX_G = old_ft


def world(R):
    """로봇 상품 + 실험용 상품 → info {pid: 상품}, extra_specs {pid: {weight, size}}"""
    info = {p["id"]: p for p in R.pp.load_products()}
    extra_specs = {}
    for pid, p in B.load_extra().items():
        info[pid] = {"id": pid, "name": p["name"], "fragile": p["fragile"], "packing": p["packing"], "robot": True}
        extra_specs[pid] = {"weight": p["weight_g"], "size": tuple(p["size_mm"])}
    return info, extra_specs


# ------------------------------------------------------------------ 가상 봉투
def virtual_map(R, placed):
    """넣은 상품 기록 → 그 높이대로 점을 만든 진짜 BasketMap (카메라 대신)"""
    import numpy as np
    empty = R.basket.BasketMap(np.zeros((0, 3)))
    H = np.zeros((empty.nu, empty.nv))
    for p in placed:
        H = np.where(empty._footprint_mask(p.x, p.y, p.du, p.dv), np.maximum(H, p.top), H)
    ii, jj = np.meshgrid(np.arange(empty.nu), np.arange(empty.nv), indexing="ij")
    x, y = empty._cell_center_xy(ii.ravel(), jj.ravel())
    pts = np.stack([x, y, empty.floor + H.ravel()], axis=1)
    return R.basket.BasketMap(pts, placed=placed)


def simulate(R, sequence, info):
    """순서대로 넣기 → {"steps": [...], "placed": [Placed], "skipped": [...], "moves": n}"""
    pp = R.pp.PickPlace.__new__(R.pp.PickPlace)
    pp.__init__(FakeArm(), None, None, list(info.values()))
    pp.scan_basket = lambda: virtual_map(R, pp.placed)
    steps, skipped, moves = [], [], 0
    for k, pid in enumerate(sequence, 1):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            spot = pp.prepare_basket(pid)
            mode = pp.reserved_mode
            if spot is not None:
                pp.held_front = R.front_grasp.is_front(pid)
                pp.held_height, pp.held_oriented = None, True
                pp.place_in_basket(pid)
        log = out.getvalue()
        n_moves = log.count("로 옮깁니다")
        moves += n_moves
        if spot is None:
            skipped.append(pid)
            steps.append({"k": k, "pid": pid, "placed": None, "mode": None, "moves": n_moves, "log": log})
            continue
        steps.append({"k": k, "pid": pid, "placed": pp.placed[-1], "mode": mode, "moves": n_moves, "log": log})
    return {"steps": steps, "placed": list(pp.placed), "skipped": skipped, "moves": moves}


# ------------------------------------------------------------------ 채점
def supports_of(R, placed):
    """각 상품 바로 아래에서 받치는 상품 {index: [index, ...]} (기록 순서 = 넣은 순서)"""
    import numpy as np
    empty = R.basket.BasketMap(np.zeros((0, 3)))
    masks = [empty._footprint_mask(p.x, p.y, p.du, p.dv) for p in placed]
    tol = R.config.SUPPORT_TOL + 10
    out = {}
    for i, p in enumerate(placed):
        out[i] = [j for j in range(i) if p.base > R.config.OCCUPIED_HEIGHT and abs(placed[j].top - p.base) <= tol
                  and (masks[i] & masks[j]).any()]
    return out


def never_fit(R, pids, info):
    """빈 봉투에 혼자 넣어도 안 들어가는 상품 (순서와 상관없이 빠짐)"""
    return {pid for pid in pids if simulate(R, [pid], info)["skipped"]}


def score(R, sim, info, light_max=LIGHT_ONLY_MAX_G, never=frozenset()):
    placed = sim["placed"]
    sup = supports_of(R, placed)
    pk = lambda pid: (info.get(pid) or {}).get("packing") or {}
    problems = []
    for i, p in enumerate(placed):
        for j in sup[i]:
            below = placed[j]
            s = pk(below.pid).get("stack_on_top")
            if pk(below.pid).get("top_only"):
                if not pk(p.pid).get("top_only"):          # 맨 위 전용끼리는 위아래 상관없음 (검수 기준)
                    problems.append(("top_only_buried", below.pid, p.pid))
            elif s == "no":
                problems.append(("on_no_stack", below.pid, p.pid))
            elif s == "light_only" and p.weight > light_max and not pk(p.pid).get("top_only"):   # 맨 위 전용(말랑 · 가벼움)은 무게와 상관없이 됨
                problems.append(("on_light_only", below.pid, p.pid))
    lying = {id(s["placed"]) for s in sim["steps"] if s["mode"] == "lying"}
    for p in placed:
        if id(p) in lying and pk(p.pid).get("upright_only"):
            problems.append(("upright_lying", p.pid, None))
    by_order = [p for p in sim["skipped"] if p not in never]
    return {"n_items": len(sim["steps"]), "n_placed": len(placed), "n_skipped": len(by_order),
            "n_never": len(sim["skipped"]) - len(by_order),
            "n_stacked": sum(1 for i in sup if sup[i]), "moves": sim["moves"],
            "max_height": max((p.top for p in placed), default=0.0), "problems": problems,
            "n_problems": len(problems), "ok": not by_order and not problems, "supports": sup}


# ------------------------------------------------------------------ 순서 방식
def group_of(R, info, pid):
    """맨 위 전용 / 무거움 / 가벼움"""
    p = (info.get(pid) or {}).get("packing") or {}
    if p.get("top_only"):
        return "top"
    return "heavy" if R.pp.item_spec(pid, info.get(pid)).weight >= FLAT_GROUP_HEAVY_G else "light"


def flat_first(R, sequence, info):
    """같은 유형이 이어진 구간 안에서만: 바닥 면적 큰 것 → 낮은 것 (같은 상품은 붙여 둠, 유형 사이 순서는 그대로)"""
    def key(pid):
        it = R.pp.item_spec(pid, info.get(pid))
        return (-it.length * it.width, it.height)
    out, run = [], []
    for pid in sequence + [None]:
        if run and (pid is None or group_of(R, info, pid) != group_of(R, info, run[0])):
            out += sorted(run, key=key)                     # sorted 는 안정 정렬 → 같은 상품끼리 붙은 채 유지
            run = []
        if pid is not None:
            run.append(pid)
    return out


def area_first(R, sequence, info):
    """맨 위 전용이 아닌 상품: 바닥 면적 큰 것 → 낮은 것 (무게 무시), 맨 위 전용은 원래 순서대로 뒤에"""
    def key(pid):
        it = R.pp.item_spec(pid, info.get(pid))
        return (-it.length * it.width, it.height)
    top = [p for p in sequence if group_of(R, info, p) == "top"]
    return sorted([p for p in sequence if group_of(R, info, p) != "top"], key=key) + top


def llm_sequences(run_dir):
    """실험 응답 → {(바구니, 조건): 순서} (temperature 0 · 원래 입력 순서 · 첫 반복 · 형식이 맞는 것)"""
    from .evaluate import load_rows, parse_row
    cfg = json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8"))
    meta, baskets = B.load(os.path.join(B.HERE, cfg["baskets_file"]) if cfg.get("baskets_file") else B.BASKETS_FILE)
    baskets = [b for b in baskets if b["id"] in set(cfg["baskets"])]
    by_id = {b["id"]: b for b in baskets}
    seqs = {}
    for r in load_rows(run_dir):
        if r["temperature"] == 0 and r["variant"] == "orig" and r["repeat"] == 0 and r["basket_id"] in by_id:
            p = parse_row(r, by_id[r["basket_id"]]["order"])
            if p["format"] is None:
                seqs[(r["basket_id"], r["condition"])] = p["seq"]
    return meta, baskets, seqs


def strategies_for(R, basket, info, seqs):
    s = {}
    for name, cond in COND_OF.items():
        if (basket["id"], cond) in seqs:
            s[name] = seqs[(basket["id"], cond)]
    if "C" in s:
        s["C+평평"] = flat_first(R, s["C"], info)
        s["C+면적순"] = area_first(R, s["C"], info)
    s["무게순"] = R.pp.order_sequence(basket["order"], info)
    s["무게순+평평"] = flat_first(R, s["무게순"], info)
    return s


# ------------------------------------------------------------------ 그림 · 보고서
def svg_bag(R, sim, sc, info, names, scale=1.6):
    """위에서 본 봉투 (넣은 순서 번호, 쌓인 것은 진하게, 문제 있는 상품은 빨간 테두리)"""
    import numpy as np
    empty = R.basket.BasketMap(np.zeros((0, 3)))
    L, W = R.config.BASKET_SIZE
    w, h = L * scale, W * scale
    bad = {x for pr in sc["problems"] for x in pr[1:] if x}
    out = [f'<svg viewBox="-4 -4 {w + 8} {h + 8}" width="{w + 8:.0f}" role="img" aria-label="봉투 배치">'
           f'<rect x="0" y="0" width="{w}" height="{h}" class="bag"/>']
    for i, p in enumerate(sim["placed"]):
        u, v = empty._to_uv(np.array([[p.x, p.y]]))[0]
        x0 = (u - p.du / 2 + L / 2) * scale
        y0 = (W / 2 - (v + p.dv / 2)) * scale          # 위쪽 = 봉투 세로 +
        layer = "l2" if sc["supports"][i] else "l1"
        cls = f"it {layer}" + (" bad" if p.pid in bad else "")
        step = next(s["k"] for s in sim["steps"] if s["placed"] is p)
        label = f"{step}. {names.get(p.pid, p.pid)}"
        out.append(f'<g><rect x="{x0:.1f}" y="{y0:.1f}" width="{p.du * scale:.1f}" height="{p.dv * scale:.1f}" rx="3" class="{cls}"/>'
                   f'<text x="{x0 + 4:.1f}" y="{y0 + 13:.1f}" class="t">{html.escape(label)}</text>'
                   f'<text x="{x0 + 4:.1f}" y="{y0 + 25:.1f}" class="s">{p.base:.0f}→{p.top:.0f}mm</text>'
                   f'<title>{html.escape(label)}: 받침 {p.base:.0f}mm, 윗면 {p.top:.0f}mm</title></g>')
    out.append("</svg>")
    return "".join(out)


def write_report(path, rows, R, info, names, meta, light_max, never=frozenset()):
    esc = html.escape
    n = lambda pid: esc(names.get(pid, pid))
    strategies = [s for s in STRATEGIES if any(r["strategy"] == s for r in rows)]
    summ = []
    for s in strategies:
        rs = [r for r in rows if r["strategy"] == s]
        summ.append((s, len(rs), sum(r["sc"]["ok"] for r in rs), sum(r["sc"]["n_skipped"] for r in rs), sum(r["sc"]["n_never"] for r in rs),
                     sum(r["sc"]["n_problems"] for r in rs), sum(r["sc"]["moves"] for r in rs),
                     sum(r["sc"]["n_stacked"] for r in rs)))
    table = "".join(f"<tr><td><b>{esc(s)}</b></td><td class=n>{nb}</td><td class=n><b>{ok}/{nb}</b></td><td class=n>{sk}</td><td class=n>{nv}</td>"
                    f"<td class=n>{pr}</td><td class=n>{mv}</td><td class=n>{st}</td></tr>" for s, nb, ok, sk, nv, pr, mv, st in summ)
    by_basket = {}
    for r in rows:
        by_basket.setdefault(r["basket"]["id"], []).append(r)
    index, sections = [], []
    for bid, rs in by_basket.items():
        b = rs[0]["basket"]
        cells = "".join(
            (lambda r: f"<td class='n {'good' if r['sc']['ok'] else 'bad'}'>{'✓' if r['sc']['ok'] else '✗'}</td>" if r else "<td class=n>—</td>")(
                next((r for r in rs if r["strategy"] == s), None)) for s in strategies)
        order = ", ".join(f"{n(p)}×{c}" if c > 1 else n(p) for p, c in b["order"].items())
        index.append(f"<tr><td><a href='#{esc(bid)}'><code>{esc(bid)}</code></a></td><td>{esc(B.DIFFICULTY.get(b['difficulty'], ''))}</td><td>{order}</td>{cells}</tr>")
        cards = []
        for r in rs:
            sc, sim = r["sc"], r["sim"]
            probs = "".join(f"<li class=bad>{esc(PROBLEMS[k])}: {n(a)}" + (f" 위에 {n(c)}" if c else "") + "</li>" for k, a, c in sc["problems"])
            skipped = "".join(f"<li class=bad>못 넣음: {n(p)}</li>" if p not in never else
                              f"<li class=sub>못 넣음: {n(p)} (빈 봉투에도 안 들어감 — 순서 탓 아님)</li>" for p in sim["skipped"])
            steps = "".join(
                f"<li>{n(s['pid'])} — " + ("<b class=bad>자리 없음</b>" if s["placed"] is None else
                 (f"{s['placed'].base:.0f}mm 높이 물건 위" if s["placed"].base > R.config.OCCUPIED_HEIGHT else "바닥")
                 + {"lying": ", 눕혀서", "upright": ", 세워서(수평 그리퍼)", "drop": ", 입구 위에서 놓음"}.get(s["mode"], "")
                 + (f", 안의 물건 {s['moves']}개 옮김" if s["moves"] else "")) + "</li>" for s in sim["steps"])
            cards.append(f"<div class='card {'okc' if sc['ok'] else 'badc'}'><div class=hd><b>{esc(r['strategy'])}</b> "
                         f"{'✓ 문제 없음' if sc['ok'] else '✗'} · 쌓음 {sc['n_stacked']} · 옮김 {sc['moves']} · 최고 {sc['max_height']:.0f}mm</div>"
                         f"<p class=seq>{' → '.join(n(p) for p in r['seq'])}</p>{svg_bag(R, sim, sc, info, names)}"
                         f"<ul class=pr>{skipped}{probs}</ul><details><summary>단계별</summary><ol>{steps}</ol></details></div>")
        must = ", ".join(f"{n(a)} → {n(c)}" for a, c in b.get("must_before", [])) or "—"
        sections.append(f"<section id='{esc(bid)}'><h2><code>{esc(bid)}</code> {esc(B.DIFFICULTY.get(b['difficulty'], ''))}</h2>"
                        f"<p class=sub>주문: {order} · 시험지 순서 쌍: {must}</p><div class=grid>{''.join(cards)}</div>"
                        f"<p><a href='#top'>↑ 목록</a></p></section>")
    cfg = R.config
    doc = f"""<!doctype html><html lang=ko><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>배치 시뮬레이션</title><style>
:root{{--bg:#fafaf8;--card:#fff;--ink:#1d1f23;--sub:#5b616b;--line:#e3e4e0;--acc:#0f766e;--bad:#b42318;--good:#e8f5ec;--badbg:#fdecea;--code:#f1f1ee;--l1:#cfe8e4;--l2:#5fb3a7}}
@media (prefers-color-scheme:dark){{:root{{--bg:#15171a;--card:#1d2024;--ink:#e8e9eb;--sub:#a0a6b0;--line:#30343a;--acc:#5eead4;--bad:#f87171;--good:#163020;--badbg:#3a1c1c;--code:#262a2f;--l1:#1f3d39;--l2:#2f7d72}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 -apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif}}
.wrap{{max-width:1180px;margin:0 auto;padding:30px 18px 80px}} h1{{font-size:24px;margin:0 0 6px}} h2{{font-size:18px;margin:34px 0 4px}}
table{{border-collapse:collapse;background:var(--card);border:1px solid var(--line);font-size:13.5px;margin:8px 0;width:100%}}
th,td{{padding:6px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}} th{{background:var(--code)}}
td.n{{text-align:right;white-space:nowrap}} td.good{{background:var(--good)}} td.bad{{background:var(--badbg)}}
.sub{{color:var(--sub)}} code{{background:var(--code);padding:1px 5px;border-radius:4px}} a{{color:var(--acc)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:12px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}} .card.badc{{border-color:var(--bad)}}
.hd{{font-size:13px}} .seq{{margin:4px 0 6px;font-size:13px}} .bad{{color:var(--bad)}} ul.pr{{margin:6px 0 0 18px;padding:0}}
svg .bag{{fill:var(--code);stroke:var(--sub);stroke-width:1.5}} svg .it{{stroke:var(--ink);stroke-width:1;fill-opacity:.85}}
svg .l1{{fill:var(--l1)}} svg .l2{{fill:var(--l2);stroke-dasharray:4 2}} svg .bad{{stroke:var(--bad);stroke-width:2.5}}
svg .t{{font-size:11px;fill:var(--ink);font-weight:600}} svg .s{{font-size:10px;fill:var(--ink)}} details summary{{cursor:pointer;color:var(--sub)}}
</style></head><body><div class=wrap id=top>
<h1>배치 시뮬레이션 — 순서대로 넣으면 봉투 안이 어떻게 되나 (봉투 {cfg.BASKET_SIZE[0]:.0f}×{cfg.BASKET_SIZE[1]:.0f}mm)</h1>
<p class=sub>실제 로봇 코드(prepare_basket · place_in_basket · basket.py)로 가상 봉투 {cfg.BASKET_SIZE[0]:.0f}×{cfg.BASKET_SIZE[1]:.0f}mm
(평소 {cfg.CONTAINER_DEPTH:.0f} · 최대 {cfg.CONTAINER_MAX:.0f}mm)에 넣은 결과. 깨지는 상품 위에는 {cfg.FRAGILE_TOP_MAX_G:.0f}g 이하만. 상품 크기는 표의 값 그대로, 밀림 · 변형 없음.
그림은 위에서 본 모습: 연한 색 = 바닥, 진한 색(점선) = 다른 상품 위, 빨간 테두리 = 문제 있는 상품.
'가벼운 것만' 기준 {light_max}g (가정). 시험지 상태: {esc(meta.get('status', '?'))}. 만든 시각 {datetime.now():%Y-%m-%d %H:%M}</p>
<h2>요약 (바구니 {len(by_basket)}개)</h2>
<table><tr><th>순서 방식</th><th>바구니</th><th>문제 없음</th><th>못 넣은 상품</th><th>(빈 봉투에도 안 들어감)</th><th>배치 문제</th><th>안의 물건 옮김</th><th>쌓은 상품</th></tr>{table}</table>
<p class=sub>빈 봉투에 혼자 넣어도 안 들어가는 상품: {', '.join(n(p) for p in sorted(never)) or '없음'} — 순서와 상관없어서 '문제 없음' 판정에서 뺌.</p>
<p class=sub>문제 없음 = 모든 상품이 들어가고, 아래 배치 문제가 하나도 없음. 배치 문제: {' · '.join(PROBLEMS.values())} (로봇 코드는 이 속성들을 보지 않음).</p>
<table><tr><th>바구니</th><th>난이도</th><th>주문</th>{''.join(f'<th>{esc(s)}</th>' for s in strategies)}</tr>{''.join(index)}</table>
{''.join(sections)}
</div></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


def run(run_dirs, out_dir, light_max=LIGHT_ONLY_MAX_G, bag=None, fragile_top_max=None):
    R = robot()
    info, extra_specs = world(R)
    names = B.product_names()
    rows, meta = [], {}
    with _patched(R, extra_specs, bag, fragile_top_max):
        loaded = [llm_sequences(d) for d in run_dirs]
        never = never_fit(R, {p for _, bs, _ in loaded for b in bs for p in b["order"]}, info)
        for meta, baskets, seqs in loaded:
            for b in baskets:
                for strategy, seq in strategies_for(R, b, info, seqs).items():
                    sim = simulate(R, seq, info)
                    rows.append({"basket": b, "strategy": strategy, "seq": seq, "sim": sim,
                                 "sc": score(R, sim, info, light_max, never)})
        os.makedirs(out_dir, exist_ok=True)
        write_report(os.path.join(out_dir, "sim.html"), rows, R, info, names, meta, light_max, never)
    with open(os.path.join(out_dir, "sim.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["basket", "difficulty", "strategy", "sequence", "ok", "n_skipped", "n_never_fit", "skipped", "n_problems", "problems",
                    "moves", "n_stacked", "max_height_mm"])
        for r in rows:
            sc = r["sc"]
            w.writerow([r["basket"]["id"], r["basket"]["difficulty"], r["strategy"], " > ".join(r["seq"]), sc["ok"],
                        sc["n_skipped"], sc["n_never"], " ".join(r["sim"]["skipped"]), sc["n_problems"],
                        "; ".join(f"{k}:{a}>{c}" for k, a, c in sc["problems"]), sc["moves"], sc["n_stacked"],
                        round(sc["max_height"], 1)])
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m packing_planner.experiments.simulate")
    ap.add_argument("run_dirs", nargs="+", help="LLM 실험 결과 폴더 (여러 개 가능)")
    ap.add_argument("--out", default=None, help="결과 폴더 (기본: 첫 실험 폴더/sim)")
    ap.add_argument("--light-max", type=float, default=LIGHT_ONLY_MAX_G)
    ap.add_argument("--bag", type=float, nargs=2, default=None, metavar=("가로", "세로"),
                    help="봉투 바닥 크기(mm)를 바꿔서 (기본: pickplace_sam3 config.BASKET_SIZE)")
    ap.add_argument("--fragile-top-max", type=float, default=None,
                    help="깨지는 상품 위에 올려도 되는 무게 g (기본: pickplace_sam3 config.FRAGILE_TOP_MAX_G, 0 = 예전 규칙)")
    args = ap.parse_args(argv)
    out = args.out or os.path.join(args.run_dirs[0], "sim")
    rows = run(args.run_dirs, out, args.light_max, args.bag, args.fragile_top_max)
    print(f"{'순서 방식':<10} {'바구니':>4} {'문제없음':>6} {'못넣음':>5} {'(안들어감)':>6} {'배치문제':>6} {'옮김':>4} {'쌓음':>4}")
    for s in STRATEGIES:
        rs = [r for r in rows if r["strategy"] == s]
        if rs:
            print(f"{s:<12} {len(rs):>5} {sum(r['sc']['ok'] for r in rs):>7} {sum(r['sc']['n_skipped'] for r in rs):>6} {sum(r['sc']['n_never'] for r in rs):>8} "
                  f"{sum(r['sc']['n_problems'] for r in rs):>7} {sum(r['sc']['moves'] for r in rs):>5} {sum(r['sc']['n_stacked'] for r in rs):>5}")
    print(f"→ {os.path.relpath(os.path.join(out, 'sim.html'))}, sim.csv")
    return rows


if __name__ == "__main__":
    main()
