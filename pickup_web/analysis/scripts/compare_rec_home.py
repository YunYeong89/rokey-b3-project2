#!/usr/bin/env python3
"""첫 화면 추천 비교: R / LGBM(zero) / LGBM(fill) 를 같은 Instacart 손님으로 웹 재생 (표만 만듦)

    python3 analysis/scripts/compare_rec_home.py --instacart data/instacart                       # 300명 x seed 1,2,3 x 3 방식
    python3 analysis/scripts/compare_rec_home.py --instacart DIR --customers 300 --seeds 1 2 3 --out data/rec_compare

seed 마다 손님을 한 번 고르고(--customers-cache) 세 방식 모두 같은 손님 · 같은 시각(--keep-gaps)으로 replay_instacart.py 를
따로 돌림 (방식마다 기록 폴더가 따로: <out>/s<seed>_<방식>/). 결과 표: <out>/compare.md (+ compare.json)

지표 (첫 화면 slot='home' 만, 재생한 마지막 주문의 첫 화면 한 번)
  노출 · 클릭 · CTR         추천 카드 수, 그중 그 손님이 실제로 산 상품 수 (재생에서는 실제로 산 상품 = 클릭)
  묶음 적중                 첫 화면 추천 묶음(5개) 중 1개 이상 맞은 비율 (첫 화면을 본 주문 수 대비)
  예전에 산 / 처음 사는     클릭한 상품이 그 손님의 그 이전 구매 이력에 있었는지
  단골 3자리                R 또는 L 로 나온 카드만 (인기 2자리 · 처음 온 손님 인기 3자리는 세 방식이 같음)
"""
import argparse
import json
import os
import sqlite3
import subprocess
import sys

SCRIPTS = os.path.dirname(os.path.abspath(__file__))         # pickup_web/analysis/scripts/
HERE = os.path.dirname(os.path.dirname(SCRIPTS))             # pickup_web/ (data/ · pickup 패키지 기준)
VARIANTS = [("R", "r", "zero"), ("LGBM(zero)", "lgbm", "zero"), ("LGBM(fill)", "lgbm", "fill")]


def metrics(db_path, slot="home"):
    db = sqlite3.connect(db_path)
    ev = db.execute("SELECT customer_id, rec_id, algo, product_id, event, ts FROM rec_events WHERE slot=?", (slot,)).fetchall()
    bought = {}
    for cid, pid, t in db.execute("SELECT customer_id, product_id, MIN(purchased_at) FROM purchases GROUP BY 1, 2"):
        bought[(cid, pid)] = t
    db.close()
    rec_ts = {}
    for cid, rid, algo, pid, e, ts in ev:
        if e == "impression":
            rec_ts.setdefault(rid, ts)

    def block(rows):
        imp = [r for r in rows if r[4] == "impression"]
        clk = [r for r in rows if r[4] == "click"]
        recs = {r[1] for r in imp}
        hit = {r[1] for r in clk}
        prev = sum(1 for cid, rid, _, pid, _, _ in clk if bought.get((cid, pid), float("inf")) < rec_ts[rid])
        imp_prev = sum(1 for cid, rid, _, pid, _, _ in imp if bought.get((cid, pid), float("inf")) < rec_ts[rid])
        return {"recs": len(recs), "impressions": len(imp), "clicks": len(clk),
                "ctr": len(clk) / len(imp) if imp else None, "basket_hit": len(hit) / len(recs) if recs else None,
                "imp_prev": imp_prev, "imp_new": len(imp) - imp_prev,
                "hit_prev": prev, "hit_new": len(clk) - prev}
    return {"all": block(ev), "personal": block([r for r in ev if r[2] in ("R", "L")]),
            "algos": sorted({r[2] for r in ev})}


def run(args, seed, name, model, empty, cache, extra=(), slot="home"):
    out = os.path.join(args.out, f"s{seed}_{name.replace('(', '_').replace(')', '')}")
    cmd = [sys.executable, os.path.join(SCRIPTS, "replay_instacart.py"), "--customers", str(args.customers),
           "--seed", str(seed), "--days", str(args.days), "--out", out, "--fresh", "--keep-gaps",
           "--home-model", model, "--empty-basket", empty, "--customers-cache", cache, *extra]
    if args.instacart:
        cmd += ["--instacart", args.instacart]
    print(f"[compare] seed {seed} {name} ...", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    log = p.stdout + p.stderr
    if p.returncode:
        sys.exit(f"replay 실패 (seed {seed} {name}):\n{log[-2000:]}")
    if (model == "lgbm" or "D" in extra) and "LightGBM" not in log:
        sys.exit(f"LGBM 을 못 켬 (seed {seed} {name}) — lightgbm 설치 · 모델 파일 확인:\n{log[-1500:]}")
    return metrics(os.path.join(out, "customer_history.db"), slot)


def pct(x):
    return "-" if x is None else f"{x * 100:.1f}%"


def rng(vals, f):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    return f"{f(min(vals))} ~ {f(max(vals))}"


def table(res, seeds, part):
    cols = ["방식", "seed", "첫 화면 수", "노출", "클릭", "CTR", "묶음 적중", "노출(예전에 산)", "노출(처음)",
            "적중(예전에 산)", "적중(처음)"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, _, _ in VARIANTS:
        rows = [res[(s, name)][part] for s in seeds]
        for s, m in zip(seeds, rows):
            lines.append(f"| {name} | {s} | {m['recs']} | {m['impressions']} | {m['clicks']} | {pct(m['ctr'])} | "
                         f"{pct(m['basket_hit'])} | {m['imp_prev']} | {m['imp_new']} | {m['hit_prev']} | {m['hit_new']} |")
        n = lambda k: rng([m[k] for m in rows], str)
        lines.append(f"| **{name}** | 범위 | {n('recs')} | {n('impressions')} | {n('clicks')} | "
                     f"{rng([m['ctr'] for m in rows], pct)} | {rng([m['basket_hit'] for m in rows], pct)} | "
                     f"{n('imp_prev')} | {n('imp_new')} | {n('hit_prev')} | {n('hit_new')} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="첫 화면 R / LGBM(zero) / LGBM(fill) 웹 재생 비교")
    ap.add_argument("--instacart", help="Instacart CSV 폴더 (seed 별 손님 캐시가 이미 있으면 없어도 됨)")
    ap.add_argument("--customers", type=int, default=300)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(HERE, "data", "rec_compare"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = {}
    for s in args.seeds:
        cache = os.path.join(args.out, f"customers_n{args.customers}_s{s}.json")
        for name, model, empty in VARIANTS:
            res[(s, name)] = run(args, s, name, model, empty, cache)
    md = [f"# 첫 화면 추천 웹 재생 비교 (손님 {args.customers}명 x seed {', '.join(map(str, args.seeds))}, --keep-gaps)", "",
          "## 첫 화면 전체 (5자리: 단골 3 + 인기 2, 처음 온 손님은 인기 3)", "", table(res, args.seeds, "all"), "",
          "## 단골 3자리만 (algo R / L)", "", table(res, args.seeds, "personal"), ""]
    text = "\n".join(md)
    with open(os.path.join(args.out, "compare.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(args.out, "compare.json"), "w", encoding="utf-8") as f:
        json.dump({f"s{s}|{n}": v for (s, n), v in res.items()}, f, ensure_ascii=False, indent=1)
    print(text)


if __name__ == "__main__":
    main()
