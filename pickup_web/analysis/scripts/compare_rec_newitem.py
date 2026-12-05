#!/usr/bin/env python3
"""장바구니 칸3 '새 상품 칸' 비교: NEWITEM_MODE sc / sc_new / newpop / lgbm 를 같은 Instacart 손님으로 웹 재생 (숫자만)

    python3 analysis/scripts/compare_rec_newitem.py --instacart data/instacart --customers 1000 --seeds 1 2 3
    → data/rec_compare/newitem/newitem_ab.csv, newitem_ab.html  (기록 폴더 data/rec_compare/newitem/s<seed>_<모드>/)

칸1 · 칸2 는 모든 모드가 같음 (지금 A 방식), 칸3 만 모드별. 첫 화면은 모든 모드 R. --keep-gaps
seed 별 손님은 data/rec_compare/customers_n<N>_s<seed>.json 을 같이 씀 (장바구니 A/B/C/D 비교와 같은 손님)

지표 (slot='cart', 모드 · seed · 손님 구분별)
  칸3 노출 / 클릭 / CTR     rank 3 카드
  칸3 새 상품 비율          칸3 카드가 그 손님이 그 전에 산 적 없는 상품이었던 비율
  전체 CTR, 묶음 적중       장바구니 추천 3칸 전체 (묶음 = 상품을 담을 때마다 나오는 3개, 적중 = 1개 이상 클릭)
  sc 로 채운 칸3            새 상품 후보가 0개(또는 오류)라 칸3 을 sc 로 채운 횟수 (sc 모드는 해당 없음)
손님 구분: 새 손님 = 그 추천 시점에 웹 구매 이력이 없는 손님, 단골 = 있는 손님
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
MODES = ["sc", "sc_new", "newpop", "lgbm"]
SEGMENTS = [("all", "전체"), ("new", "새 손님"), ("returning", "단골")]


def metrics(db_path, mode):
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
    out = {}
    for seg, _ in SEGMENTS:
        rows = [r for r in ev if seg == "all" or seg_of.get(r[1]) == seg]
        imp = [r for r in rows if r[4] == "impression"]
        clk = [r for r in rows if r[4] == "click"]
        s3 = [r for r in imp if r[6] == 3]
        c3 = [r for r in clk if r[6] == 3]
        new3 = sum(1 for cid, rid, _, pid, _, _, _ in s3 if first_buy.get((cid, pid), float("inf")) >= rec_ts[rid])
        recs = {r[1] for r in imp}
        hit = {r[1] for r in clk}
        out[seg] = {"recs": len(recs), "slot3_impressions": len(s3), "slot3_clicks": len(c3),
                    "slot3_ctr": len(c3) / len(s3) if s3 else None, "slot3_new_rate": new3 / len(s3) if s3 else None,
                    "impressions": len(imp), "clicks": len(clk), "ctr": len(clk) / len(imp) if imp else None,
                    "basket_hit": len(hit) / len(recs) if recs else None,
                    "slot3_sc_fill": None if mode == "sc" else sum(1 for r in s3 if r[2] != "N")}
    return out


def run(args, seed, mode, cache):
    out = os.path.join(args.out, f"s{seed}_{mode}")
    cmd = [sys.executable, os.path.join(SCRIPTS, "replay_instacart.py"), "--customers", str(args.customers),
           "--seed", str(seed), "--days", str(args.days), "--out", out, "--fresh", "--keep-gaps",
           "--home-model", "r", "--cart-mode", "A", "--newitem-mode", mode, "--customers-cache", cache]
    if args.instacart:
        cmd += ["--instacart", args.instacart]
    print(f"[compare] seed {seed} {mode} ...", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    log = p.stdout + p.stderr
    if p.returncode:
        sys.exit(f"replay 실패 (seed {seed} {mode}):\n{log[-2000:]}")
    if mode != "sc" and f"새 상품 칸: {mode}" not in log:
        sys.exit(f"새 상품 칸 {mode} 를 못 켬 (seed {seed}) — 데이터 · lightgbm 확인:\n{log[-1500:]}")
    return metrics(os.path.join(out, "customer_history.db"), mode)


COLS = [("recs", "추천 묶음"), ("slot3_impressions", "칸3 노출"), ("slot3_clicks", "칸3 클릭"), ("slot3_ctr", "칸3 CTR"),
        ("slot3_new_rate", "칸3 새 상품 비율"), ("impressions", "전체 노출"), ("clicks", "전체 클릭"), ("ctr", "전체 CTR"),
        ("basket_hit", "묶음 적중"), ("slot3_sc_fill", "sc 로 채운 칸3")]
PCT = {"slot3_ctr", "slot3_new_rate", "ctr", "basket_hit"}


def fmt(k, v):
    if v is None:
        return "-"
    return f"{v * 100:.1f}%" if k in PCT else str(v)


def rng(k, vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    lo, hi = min(vals), max(vals)
    return fmt(k, lo) if lo == hi else f"{fmt(k, lo)} ~ {fmt(k, hi)}"


def write(args, res, seeds):
    path = os.path.join(args.out, "newitem_ab.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["segment", "mode", "seed", *[k for k, _ in COLS]])
        for seg, _ in SEGMENTS:
            for mode in MODES:
                for s in seeds:
                    m = res[(s, mode)][seg]
                    w.writerow([seg, mode, s, *["" if m[k] is None else m[k] for k, _ in COLS]])
    parts = []
    for seg, label in SEGMENTS:
        head = "".join(f"<th>{escape(h)}</th>" for h in ["모드", "seed"] + [h for _, h in COLS])
        body = []
        for mode in MODES:
            ms = [res[(s, mode)][seg] for s in seeds]
            for s, m in zip(seeds, ms):
                body.append(f"<tr><td>{mode}</td><td>{s}</td>" + "".join(f"<td>{fmt(k, m[k])}</td>" for k, _ in COLS) + "</tr>")
            body.append(f'<tr class="sum"><td>{mode}</td><td>범위</td>' +
                        "".join(f"<td>{rng(k, [m[k] for m in ms])}</td>" for k, _ in COLS) + "</tr>")
        parts.append(f"<h2>{label}</h2><div class=tw><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>")
    html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>장바구니 칸3 새 상품 칸 웹 재생 A/B</title><style>
body{{margin:0;padding:24px;font-family:"Pretendard","Apple SD Gothic Neo",system-ui,sans-serif;background:#f6f3ee;color:#1f2a28;line-height:1.6}}
@media (prefers-color-scheme:dark){{body{{background:#141a19;color:#e7ecea}}table,.tw{{background:#1c2422!important}}th,tr.sum td{{background:#123a36!important}}}}
h1{{font-size:22px;margin:0 0 8px}}h2{{font-size:18px;margin:28px 0 8px}}ul{{margin:0;padding-left:20px;font-size:14px}}
.tw{{overflow-x:auto;border:1px solid #e4ded3;border-radius:10px;background:#fffdf8}}
table{{border-collapse:collapse;width:100%;font-size:13.5px}}th,td{{padding:6px 10px;border-bottom:1px solid #e4ded3;white-space:nowrap;text-align:right}}
th{{background:#e6f4f1;text-align:center}}td:nth-child(-n+2){{text-align:left}}tr.sum td{{background:#e6f4f1;font-weight:600}}
td{{font-variant-numeric:tabular-nums}}</style></head><body>
<h1>장바구니 칸3 '새 상품 칸' 웹 재생 A/B</h1>
<ul><li>손님 {args.customers}명 × seed {', '.join(map(str, seeds))}, 모드 {' / '.join(MODES)} (같은 seed 안에서는 같은 손님 · 같은 주문 시각, --keep-gaps)</li>
<li>칸1 · 칸2 는 모든 모드 같음 (방금 담은 상품 S→C), 칸3 만 다름. 첫 화면은 모든 모드 R</li>
<li>sc = 장바구니 전체 S→C (지금 그대로), sc_new = 새 상품 후보 중 S→C, newpop = 새 상품 후보 중 item_new_pop, lgbm = 새 상품 후보 중 model_newitem</li>
<li>새 상품 후보 = 산 적 없고, 장바구니에 없고, 재고 있고, 칸1 · 칸2 에 없는 상품 (모델 27개 상품군 + proxy cider · pepero)</li>
<li>클릭 = 추천 상품이 그 손님의 실제 마지막 주문에 있음. 새 손님 = 추천 시점에 웹 구매 이력 없음</li>
<li>웹 구매 이력에는 Instacart 과거 주문 중 우리 상품 2개 이상인 주문만 들어감</li></ul>
{''.join(parts)}
</body></html>"""
    with open(os.path.join(args.out, "newitem_ab.html"), "w", encoding="utf-8") as f:
        f.write(html)
    return path


def main():
    ap = argparse.ArgumentParser(description="장바구니 칸3 새 상품 칸 sc / sc_new / newpop / lgbm 웹 재생 비교")
    ap.add_argument("--instacart", help="Instacart CSV 폴더 (손님 캐시가 이미 있으면 없어도 됨)")
    ap.add_argument("--customers", type=int, default=1000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--cache-dir", default=os.path.join(HERE, "data", "rec_compare"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "rec_compare", "newitem"))
    args = ap.parse_args()
    MODES[:] = args.modes
    os.makedirs(args.out, exist_ok=True)
    res = {}
    for s in args.seeds:
        cache = os.path.join(args.cache_dir, f"customers_n{args.customers}_s{s}.json")
        for mode in MODES:
            res[(s, mode)] = run(args, s, mode, cache)
    print("표:", write(args, res, args.seeds), os.path.join(args.out, "newitem_ab.html"))


if __name__ == "__main__":
    main()
