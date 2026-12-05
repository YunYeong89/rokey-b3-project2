#!/usr/bin/env python3
"""장바구니 추천 3칸 비교: A / B / C / D 를 같은 Instacart 손님으로 웹 재생 (표만 만듦)

    python3 analysis/scripts/compare_rec_cart.py --instacart data/instacart --customers 1000 --seeds 1 2 3
    → <out>/compare_cart.md (+ compare_cart.json),  기록 폴더 <out>/s<seed>_cart_<방식>/

  A 지금 (방금 담은 상품 S→C 2칸 + 장바구니 전체 1칸)
  B 예전에 산 상품(R 순) 무조건 먼저, 남는 칸은 A
  C 1칸 최근에 산 상품 + 1칸 S→C + 1칸 안 사 본 인기 상품
  D 1칸 LGBM 상위 예전 구매 (장바구니 특징은 실제 장바구니) + 1칸 S→C + 1칸 안 사 본 인기 상품
첫 화면은 네 방식 모두 R (REC_HOME_MODEL 기본값). 재생 조건은 compare_rec_home.py 와 같음 (--keep-gaps, seed 별 같은 손님)

지표 (slot='cart')
  전체 CTR      클릭 / 노출 (재생에서 클릭 = 그 손님이 실제로 산 상품)
  새 상품 CTR   그 추천 전에 산 적 없는 상품만: 클릭 / 노출
  묶음 적중     장바구니 추천 묶음(상품을 담을 때마다 3개) 중 1개 이상 맞은 비율
"""
import argparse
import json
import os

from compare_rec_home import HERE, pct, rng, run

MODES = ["A", "B", "C", "D"]


def cart_metrics(m):
    a = m["all"]
    return {"recs": a["recs"], "impressions": a["impressions"], "clicks": a["clicks"], "ctr": a["ctr"],
            "imp_new": a["imp_new"], "hit_new": a["hit_new"],
            "ctr_new": a["hit_new"] / a["imp_new"] if a["imp_new"] else None, "basket_hit": a["basket_hit"]}


def table(res, seeds):
    cols = ["방식", "seed", "추천 묶음", "노출", "클릭", "전체 CTR", "새 상품 노출", "새 상품 클릭", "새 상품 CTR", "묶음 적중"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for mode in MODES:
        rows = [res[(s, mode)] for s in seeds]
        for s, m in zip(seeds, rows):
            lines.append(f"| {mode} | {s} | {m['recs']} | {m['impressions']} | {m['clicks']} | {pct(m['ctr'])} | "
                         f"{m['imp_new']} | {m['hit_new']} | {pct(m['ctr_new'])} | {pct(m['basket_hit'])} |")
        n = lambda k: rng([m[k] for m in rows], str)
        p = lambda k: rng([m[k] for m in rows], pct)
        lines.append(f"| **{mode}** | 범위 | {n('recs')} | {n('impressions')} | {n('clicks')} | {p('ctr')} | "
                     f"{n('imp_new')} | {n('hit_new')} | {p('ctr_new')} | {p('basket_hit')} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="장바구니 추천 A / B / C / D 웹 재생 비교")
    ap.add_argument("--instacart", help="Instacart CSV 폴더 (seed 별 손님 캐시가 이미 있으면 없어도 됨)")
    ap.add_argument("--customers", type=int, default=1000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(HERE, "data", "rec_compare"))
    args = ap.parse_args()
    MODES[:] = args.modes
    os.makedirs(args.out, exist_ok=True)
    res = {}
    for s in args.seeds:
        cache = os.path.join(args.out, f"customers_n{args.customers}_s{s}.json")
        for mode in MODES:
            m = run(args, s, f"cart_{mode}", "r", "zero", cache, extra=("--cart-mode", mode), slot="cart")
            res[(s, mode)] = cart_metrics(m)
    text = "\n".join([f"# 장바구니 추천 3칸 웹 재생 비교 (손님 {args.customers}명 x seed {', '.join(map(str, args.seeds))})", "",
                      "## 재생 조건",
                      f"- 손님 {args.customers}명, seed {', '.join(map(str, args.seeds))} (seed 마다 같은 손님 · 같은 시각으로 방식별 재생, --keep-gaps)",
                      "- 첫 화면은 모든 방식 R",
                      "- 웹 구매 이력에는 Instacart 과거 주문 중 우리 상품 2개 이상인 주문만 들어감",
                      "", table(res, args.seeds), ""])
    with open(os.path.join(args.out, "compare_cart.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(args.out, "compare_cart.json"), "w", encoding="utf-8") as f:
        json.dump({f"s{s}|{m}": v for (s, m), v in res.items()}, f, ensure_ascii=False, indent=1)
    print(text)


if __name__ == "__main__":
    main()
