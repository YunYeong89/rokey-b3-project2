#!/usr/bin/env python3
"""장바구니 R 1칸 + 새 상품 2칸 비교: REC_CART_MODE A / R+sc_new / R+newpop / R+lgbm 웹 재생 (숫자만)

    python3 analysis/scripts/compare_rec_newitem_r.py --customers 1000 --seeds 1 2 3
    → data/rec_compare/newitem_r/newitem_r.csv, newitem_r.html  (기록 폴더 data/rec_compare/newitem_r/s<seed>_<모드>/)

A = 지금 그대로 (방금 담은 S→C 2칸 + 장바구니 S→C 1칸)
R+방법 = R 1칸 (장바구니에 없고 재고 있는 산 상품 중 R 1위, 세 모드 같은 규칙) + 새 상품 후보 2칸 (방법별 순)
첫 화면은 모든 모드 R. 손님은 data/rec_compare/customers_n<N>_s<seed>.json (지난 비교와 같은 손님 · seed), --keep-gaps

지표 (slot='cart', 모드 · seed · 손님 구분별)
  전체 노출 · 클릭 · CTR, 묶음 적중 (묶음 = 상품을 담을 때마다 나오는 3개, 적중 = 1개 이상 클릭)
  칸 종류별 노출 · 클릭 · CTR: A 는 칸1 · 칸2 · 칸3, R+ 는 R 칸 (algo R) · 새 상품 칸 (algo N) · A 로 채운 칸 (새 상품이 모자랄 때)
  새 상품 클릭: 그 손님이 그 전에 산 적 없는 상품의 클릭 (모든 칸 합계)
  R 없음 → 새 상품: R 후보가 없어 R 칸을 새 상품으로 채운 묶음 수 (R 칸 노출이 없는 묶음)
  R 칸 세 모드 같음: 같은 seed · 손님 구분에서 R+ 세 모드의 R 칸 노출 · 클릭 수가 같은지 (같음 / 다름)
손님 구분: 새 손님 = 그 추천 시점에 웹 구매 이력 없음, 단골 = 있음
"""
import argparse
import csv
import os
import sqlite3
import subprocess
import sys
from html import escape

SCRIPTS = os.path.dirname(os.path.abspath(__file__))         # pickup_web/analysis/scripts/
HERE = os.path.dirname(os.path.dirname(SCRIPTS))             # pickup_web/ (data/ · pickup 패키지 기준)
MODES = ["A", "R+sc_new", "R+newpop", "R+lgbm"]
RPLUS = MODES[1:]
SEGMENTS = [("all", "전체"), ("new", "새 손님"), ("returning", "단골")]


def metrics(db_path):
    db = sqlite3.connect(db_path)
    ev = db.execute("SELECT customer_id, rec_id, algo, product_id, event, ts, rank FROM rec_events WHERE slot='cart'").fetchall()
    first_buy, any_buy = {}, {}
    for cid, pid, t in db.execute("SELECT customer_id, product_id, MIN(purchased_at) FROM purchases GROUP BY 1, 2"):
        first_buy[(cid, pid)] = t
        any_buy[cid] = min(any_buy.get(cid, t), t)
    db.close()
    rec_ts, rec_cid = {}, {}
    for cid, rid, algo, pid, e, ts, rank in ev:
        if e == "impression":
            rec_ts.setdefault(rid, ts)
            rec_cid[rid] = cid
    seg_of = {rid: ("returning" if any_buy.get(cid, float("inf")) < rec_ts[rid] else "new") for rid, cid in rec_cid.items()}

    def is_new(r):
        return first_buy.get((r[0], r[3]), float("inf")) >= rec_ts[r[1]]

    out = {}
    for seg, _ in SEGMENTS:
        rows = [r for r in ev if seg == "all" or seg_of.get(r[1]) == seg]
        imp = [r for r in rows if r[4] == "impression"]
        clk = [r for r in rows if r[4] == "click"]
        recs = {r[1] for r in imp}
        m = {"recs": len(recs), "impressions": len(imp), "clicks": len(clk),
             "ctr": len(clk) / len(imp) if imp else None,
             "basket_hit": len({r[1] for r in clk}) / len(recs) if recs else None,
             "new_item_clicks": sum(1 for r in clk if is_new(r)),
             "r_missing": len(recs - {r[1] for r in imp if r[2] == "R"})}
        kinds = {"slot1": lambda r: r[6] == 1, "slot2": lambda r: r[6] == 2, "slot3": lambda r: r[6] == 3,
                 "r": lambda r: r[2] == "R", "n": lambda r: r[2] == "N", "fill": lambda r: r[2] not in ("R", "N")}
        for k, f in kinds.items():
            i = sum(1 for r in imp if f(r))
            c = sum(1 for r in clk if f(r))
            m[f"{k}_imp"], m[f"{k}_clk"], m[f"{k}_ctr"] = i, c, (c / i if i else None)
        out[seg] = m
    return out


def run(args, seed, mode, cache):
    out = os.path.join(args.out, f"s{seed}_{mode.replace('+', '_')}")
    cmd = [sys.executable, os.path.join(SCRIPTS, "replay_instacart.py"), "--customers", str(args.customers),
           "--seed", str(seed), "--days", str(args.days), "--out", out, "--fresh", "--keep-gaps",
           "--home-model", "r", "--cart-mode", mode, "--newitem-mode", "sc", "--customers-cache", cache,
           "--basket-log", os.path.join(out + "_baskets.jsonl")]
    if args.instacart:
        cmd += ["--instacart", args.instacart]
    print(f"[compare] seed {seed} {mode} ...", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    log = p.stdout + p.stderr
    if p.returncode:
        sys.exit(f"replay 실패 (seed {seed} {mode}):\n{log[-2000:]}")
    if mode != "A" and f"R+ 새 상품 방법: {mode[2:]}" not in log:
        sys.exit(f"{mode} 를 못 켬 (seed {seed}) — 데이터 · lightgbm 확인:\n{log[-1500:]}")
    return metrics(os.path.join(out, "customer_history.db"))


PCT = lambda k: k.endswith("ctr") or k == "basket_hit"  # noqa: E731
COLS = [("recs", "묶음"), ("impressions", "노출"), ("clicks", "클릭"), ("ctr", "전체 CTR"), ("basket_hit", "묶음 적중"),
        ("new_item_clicks", "새 상품 클릭"), ("r_missing", "R 없음→새 상품"),
        ("slot1_imp", "A칸1 노출"), ("slot1_clk", "A칸1 클릭"), ("slot1_ctr", "A칸1 CTR"),
        ("slot2_imp", "A칸2 노출"), ("slot2_clk", "A칸2 클릭"), ("slot2_ctr", "A칸2 CTR"),
        ("slot3_imp", "A칸3 노출"), ("slot3_clk", "A칸3 클릭"), ("slot3_ctr", "A칸3 CTR"),
        ("r_imp", "R칸 노출"), ("r_clk", "R칸 클릭"), ("r_ctr", "R칸 CTR"),
        ("n_imp", "새 상품칸 노출"), ("n_clk", "새 상품칸 클릭"), ("n_ctr", "새 상품칸 CTR"),
        ("fill_imp", "A로 채운 칸 노출"), ("fill_clk", "A로 채운 칸 클릭")]
A_ONLY = {"slot1_imp", "slot1_clk", "slot1_ctr", "slot2_imp", "slot2_clk", "slot2_ctr", "slot3_imp", "slot3_clk", "slot3_ctr"}
R_ONLY = {"r_imp", "r_clk", "r_ctr", "n_imp", "n_clk", "n_ctr", "fill_imp", "fill_clk", "r_missing"}


def val(mode, k, m):
    if (mode == "A" and k in R_ONLY) or (mode != "A" and k in A_ONLY):
        return None
    return m[k]


def fmt(k, v):
    if v is None:
        return "-"
    return f"{v * 100:.1f}%" if PCT(k) else str(v)


def rng(k, vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    lo, hi = min(vals), max(vals)
    return fmt(k, lo) if lo == hi else f"{fmt(k, lo)} ~ {fmt(k, hi)}"


def r_context_check(args, s):
    """같은 손님 · 같은 장바구니 상태(담은 순서 그대로)에서 R+ 세 모드의 R 칸(칸1, algo R) 상품이 같은지
    -> (세 모드 모두에 있는 장바구니 상태 수, 그중 R 칸이 같은 수)"""
    import json
    first = {}
    for mode in RPLUS:
        f = os.path.join(args.out, f"s{s}_{mode.replace('+', '_')}_baskets.jsonl")
        if not os.path.exists(f):
            return None
        d = {}
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            it = r["items"][0] if r["items"] else None
            d[(r["customer_id"], tuple(r["basket"]))] = tuple(it) if it and it[1] == "R" else ("-", "N")
        first[mode] = d
    common = set.intersection(*(set(d) for d in first.values()))
    same = sum(1 for key in common if len({first[m][key] for m in RPLUS}) == 1)
    return len(common), same


def r_same(res, s, seg):
    vals = {(res[(s, m)][seg]["r_imp"], res[(s, m)][seg]["r_clk"]) for m in RPLUS if (s, m) in res}
    return "같음" if len(vals) == 1 else "다름 " + " / ".join(f"{m}: {res[(s, m)][seg]['r_imp']}·{res[(s, m)][seg]['r_clk']}"
                                                         for m in RPLUS if (s, m) in res)


def write(args, res, seeds):
    path = os.path.join(args.out, "newitem_r.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["segment", "mode", "seed", *[k for k, _ in COLS], "r_slot_same_in_rplus"])
        for seg, _ in SEGMENTS:
            for mode in MODES:
                for s in seeds:
                    m = res[(s, mode)][seg]
                    w.writerow([seg, mode, s, *["" if val(mode, k, m) is None else val(mode, k, m) for k, _ in COLS],
                                "" if mode == "A" else r_same(res, s, seg)])
    ctx = {s: r_context_check(args, s) for s in seeds}
    with open(os.path.join(args.out, "newitem_r_check.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "common_basket_states", "r_slot_same"])
        for s in seeds:
            if ctx[s]:
                w.writerow([s, *ctx[s]])
    ctx_rows = "".join(f"<tr><td>{s}</td><td>{ctx[s][0] if ctx[s] else '-'}</td><td>{ctx[s][1] if ctx[s] else '-'}</td></tr>" for s in seeds)
    parts = [f"<h2>확인: 같은 장바구니 상태에서 R 칸 상품</h2><p style='font-size:14px;margin:0 0 6px'>같은 손님 · 같은 장바구니(담은 순서 그대로)에서 "
             f"R+sc_new · R+newpop · R+lgbm 의 칸1 (R 칸, R 후보가 없으면 '없음') 이 같은지</p>"
             f"<div class=tw><table class=chk><thead><tr><th>seed</th><th>세 모드에 모두 있는 장바구니 상태</th><th>R 칸이 같은 상태</th></tr></thead>"
             f"<tbody>{ctx_rows}</tbody></table></div>"]
    for seg, label in SEGMENTS:
        head = "".join(f"<th>{escape(h)}</th>" for h in ["모드", "seed"] + [h for _, h in COLS])
        body = []
        for mode in MODES:
            ms = [res[(s, mode)][seg] for s in seeds]
            for s, m in zip(seeds, ms):
                body.append(f"<tr><td>{mode}</td><td>{s}</td>" + "".join(f"<td>{fmt(k, val(mode, k, m))}</td>" for k, _ in COLS) + "</tr>")
            body.append(f'<tr class="sum"><td>{mode}</td><td>범위</td>' +
                        "".join(f"<td>{rng(k, [val(mode, k, m) for m in ms])}</td>" for k, _ in COLS) + "</tr>")
        chk = "".join(f"<tr><td>{s}</td><td>{escape(r_same(res, s, seg))}</td></tr>" for s in seeds)
        parts.append(f"<h2>{label}</h2><div class=tw><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
                     f"<h3>확인: R+ 세 모드의 R 칸 노출 · 클릭 수 ({label})</h3>"
                     f"<div class=tw><table class=chk><thead><tr><th>seed</th><th>R+sc_new · R+newpop · R+lgbm</th></tr></thead><tbody>{chk}</tbody></table></div>")
    html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>장바구니 R 1칸 + 새 상품 2칸 웹 재생</title><style>
body{{margin:0;padding:24px;font-family:"Pretendard","Apple SD Gothic Neo",system-ui,sans-serif;background:#f6f3ee;color:#1f2a28;line-height:1.6}}
@media (prefers-color-scheme:dark){{body{{background:#141a19;color:#e7ecea}}table,.tw{{background:#1c2422!important}}th,tr.sum td{{background:#123a36!important}}}}
h1{{font-size:22px;margin:0 0 8px}}h2{{font-size:18px;margin:28px 0 8px}}h3{{font-size:15px;margin:14px 0 6px}}ul{{margin:0;padding-left:20px;font-size:14px}}
.tw{{overflow-x:auto;border:1px solid #e4ded3;border-radius:10px;background:#fffdf8}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:5px 9px;border-bottom:1px solid #e4ded3;white-space:nowrap;text-align:right}}
th{{background:#e6f4f1;text-align:center}}td:nth-child(-n+2){{text-align:left}}table.chk td{{text-align:left}}tr.sum td{{background:#e6f4f1;font-weight:600}}
td{{font-variant-numeric:tabular-nums}}</style></head><body>
<h1>장바구니 R 1칸 + 새 상품 2칸 웹 재생</h1>
<ul><li>손님 {args.customers}명 × seed {', '.join(map(str, seeds))}, 모드 {' / '.join(MODES)} (지난 비교와 같은 손님 · seed, 같은 seed 안에서는 같은 손님 · 같은 주문 시각, --keep-gaps). 첫 화면은 모든 모드 R</li>
<li>A = 방금 담은 S→C 2칸 + 장바구니 S→C 1칸 (지금 그대로)</li>
<li>R+방법 = R 1칸 (장바구니에 없고 재고 있는 산 상품 중 R 1위, 동점 인기 → 재고 → id) + 새 상품 후보 2칸 (sc_new: S×100 + C + 0.001×인기 / newpop: item_new_pop / lgbm: model_newitem)</li>
<li>새 상품 후보 = 산 적 없고, 장바구니에 없고, 재고 있고, R 칸 상품이 아닌 것 (모델 27개 상품군 + proxy cider · pepero). R 후보가 없으면 R 칸도 새 상품, 새 상품이 모자라면 A 방식으로 채움</li>
<li>클릭 = 추천 상품이 그 손님의 실제 마지막 주문에 있음. 새 상품 클릭 = 그 추천 전에 산 적 없는 상품의 클릭. 새 손님 = 추천 시점에 웹 구매 이력 없음</li>
<li>재생에서는 클릭한 상품을 그 자리에서 장바구니에 담음 → 모드마다 이후 묶음 수가 달라질 수 있음</li>
<li>웹 구매 이력에는 Instacart 과거 주문 중 우리 상품 2개 이상인 주문만 들어감</li></ul>
{''.join(parts)}
</body></html>"""
    with open(os.path.join(args.out, "newitem_r.html"), "w", encoding="utf-8") as f:
        f.write(html)
    return path


def main():
    ap = argparse.ArgumentParser(description="장바구니 A / R+sc_new / R+newpop / R+lgbm 웹 재생 비교")
    ap.add_argument("--instacart", help="Instacart CSV 폴더 (손님 캐시가 이미 있으면 없어도 됨)")
    ap.add_argument("--customers", type=int, default=1000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--cache-dir", default=os.path.join(HERE, "data", "rec_compare"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "rec_compare", "newitem_r"))
    args = ap.parse_args()
    MODES[:] = args.modes
    os.makedirs(args.out, exist_ok=True)
    res = {}
    for s in args.seeds:
        cache = os.path.join(args.cache_dir, f"customers_n{args.customers}_s{s}.json")
        for mode in MODES:
            res[(s, mode)] = run(args, s, mode, cache)
    print("표:", write(args, res, args.seeds), os.path.join(args.out, "newitem_r.html"))


if __name__ == "__main__":
    main()
