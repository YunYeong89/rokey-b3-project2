#!/usr/bin/env python3
"""추천 방식 밴딧 재생 평가 (1단계: 시뮬레이션만, 웹 API 연결 없음)

    .venv-rec/bin/python analysis/scripts/bandit_replay.py --instacart data/instacart --customers 10000 --seeds 1-10
    .venv-rec/bin/python analysis/scripts/bandit_replay.py --customers 0 ...      # 0 = 쓸 수 있는 손님 전체
    python3 analysis/scripts/bandit_replay.py ... --no-lgbm                       # lightgbm 없이 (LGBM · D 팔 빠짐)
    .venv-rec/bin/python analysis/scripts/bandit_replay.py --plot-only data/rec_compare/bandit_full   # 저장된 CSV 로 그림 · 요약만 다시
    → data/rec_compare/bandit/ (git 제외): report.md, summary.csv, runs.csv, curves.csv, arm_share.csv, groups.csv,
      hindsight.csv, *.png, 손님 캐시 customers_n<N>_s<표본 seed>.json

PYTHONHASHSEED 는 HASH_SEED(0) 로 고정 (다르면 스스로 고정해서 다시 실행). 추천 코드에서 점수가 같은 후보의 순서가
Python set 순서를 따르므로, 고정하지 않으면 같은 명령도 실행마다 클릭 수가 조금 달라짐 (특히 장바구니 C)

방법 · 보상 정의는 pickup/analytics/bandit_sim.py 맨 위 설명
- 표본: Instacart 마지막 주문에 우리 상품 2개 이상인 손님. Thompson 시작 분포를 만든 손님
  (data/rec_compare/customers_n1000_s1~3.json, 기존 웹 재생 비교 손님)은 표본에서 뺌
- 시작 분포(기존 결과): 그 손님들을 같은 메모리 재생으로 돌린 CTR → Beta(1 + 100·CTR, 1 + 100·(1-CTR))
  (메모리 재생은 기존 웹 재생과 같은 클릭 수를 냄: 장바구니 A 217/4563, B 273/4395 — seed 1 손님 1000명)
OpenAI 등 외부 호출 없음
"""
import argparse
import csv
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict

SCRIPTS = os.path.dirname(os.path.abspath(__file__))         # pickup_web/analysis/scripts/
HERE = os.path.dirname(os.path.dirname(SCRIPTS))             # pickup_web/ (data/ · pickup 패키지 기준)
HASH_SEED = "0"
if __name__ == "__main__" and "--plot-only" not in sys.argv and os.environ.get("PYTHONHASHSEED") != HASH_SEED:
    os.environ["PYTHONHASHSEED"] = HASH_SEED                       # 실행마다 같은 결과 (위 설명)
    os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), *sys.argv[1:]])
sys.path.insert(0, HERE)
os.environ.setdefault("PICKUP_RUNTIME_DIR", os.path.join(HERE, "data", "rec_compare", "bandit", "_runtime"))

from pickup.analytics import bandit_sim as bs  # noqa: E402
from pickup.analytics.replay import load_customers  # noqa: E402

PRIOR_NAMES = [f"customers_n1000_s{s}.json" for s in (1, 2, 3)]    # 기존 웹 재생 비교 손님 (시작 분포용)
EXP_TITLE = {"home": "첫 화면 (보상 = 카드 클릭)", "cart_click": "장바구니 (보상 = 클릭)",
             "cart_new": "장바구니 (보상 = 새 상품 클릭)"}
# 팔 색 (팔마다 고정, dataviz 기본 팔레트 순서)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ARM_COLOR = {"R": PALETTE[0], "LGBM": PALETTE[1], "POP": PALETTE[2],
             "A": PALETTE[0], "B": PALETTE[1], "C": PALETTE[2], "D": PALETTE[3], "A+newpop": PALETTE[4],
             "R+newpop": PALETTE[5]}


def parse_seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sample(args, log):
    """표본 손님 (캐시) + 시작 분포 손님 + 겹쳐서 뺀 수"""
    prior_c, prior_ids = [], set()
    for p in (os.path.join(args.prior_dir, n) for n in PRIOR_NAMES):
        if os.path.exists(p):
            for c in load_json(p):
                if c["user_id"] not in prior_ids:
                    prior_ids.add(c["user_id"])
                    prior_c.append(c)
    n = args.customers
    cache = os.path.join(args.out, f"customers_n{n or 'all'}_s{args.sample_seed}.json")
    if os.path.exists(cache):
        d = load_json(cache)
        log(f"[bandit] 손님 캐시 {cache}")
        return d["customers"], prior_c, d["overlap"]
    if not args.instacart:
        sys.exit("--instacart 폴더가 필요해요 (처음 한 번, 그다음은 캐시)")
    want = (n + len(prior_ids)) if n else 10 ** 6                   # 겹치는 손님을 빼고도 n 명이 남게 넉넉히
    got = load_customers(args.instacart, n=want, seed=args.sample_seed, log=log)
    overlap = sum(c["user_id"] in prior_ids for c in got[: n or len(got)])
    kept = [c for c in got if c["user_id"] not in prior_ids]
    kept = kept[:n] if n else kept
    bs.save_json(cache, {"customers": kept, "overlap": overlap, "sample_seed": args.sample_seed})
    return kept, prior_c, overlap


def mean_ci(vals):
    m = statistics.mean(vals)
    h = 1.96 * statistics.stdev(vals) / len(vals) ** 0.5 if len(vals) > 1 else 0.0
    return m, h


def pct(x):
    return "-" if x is None else f"{x * 100:.2f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instacart", help="Instacart CSV 폴더 (처음 한 번)")
    ap.add_argument("--customers", type=int, default=10000, help="표본 손님 수 (0 = 전체)")
    ap.add_argument("--sample-seed", type=int, default=7, help="표본 고르는 seed")
    ap.add_argument("--seeds", default="1-10", help="시뮬레이션 seed (주문 순서 · 정책 무작위), 예: 1-10")
    ap.add_argument("--exps", nargs="+", default=list(bs.EXPS), choices=list(bs.EXPS))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "rec_compare", "bandit"))
    ap.add_argument("--prior-dir", default=os.path.join(HERE, "data", "rec_compare"),
                    help="기존 비교 손님 캐시 폴더 (customers_n1000_s1~3.json, 시작 분포 · 표본 제외용)")
    ap.add_argument("--no-lgbm", action="store_true", help="LGBM · D 팔 빼기")
    ap.add_argument("--prior-strength", type=float, default=100, help="기존 결과 시작 분포의 무게 (노출 수)")
    ap.add_argument("--plot-only", metavar="DIR", help="실행 없이 DIR 의 CSV 로 그림만 다시 그림")
    args = ap.parse_args()
    if args.plot_only:
        files = plots(args.plot_only)
        write_headline(args.plot_only)
        print(f"[bandit] 그림 {len(files)}장 · report.md 맨 위 요약 → {args.plot_only}: {', '.join(files)}")
        return
    seeds = parse_seeds(args.seeds)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    log = lambda m: print(m, flush=True)  # noqa: E731

    customers, prior_c, overlap = sample(args, log)
    log(f"[bandit] 표본 {len(customers)}명 (시작 분포 손님 {len(prior_c)}명과 겹친 {overlap}명은 뺌"
        f"{', 남은 손님 전부' if not args.customers else ', 다른 손님으로 채움'}) · {time.time() - t0:.0f}초")
    arms = bs.ArmSet(use_lgbm=not args.no_lgbm, log=log)
    table = bs.build_table(customers, arms, log)
    ptable = bs.build_table(prior_c, arms, log) if prior_c else None
    log(f"[bandit] 보상표 완료 (팔: 첫 화면 {list(arms.home)}, 장바구니 {list(arms.cart)}) · {time.time() - t0:.0f}초")

    summary, curves, shares, groups, hind_rows, res_all, run_rows = [], [], [], [], [], {}, []
    for exp in args.exps:
        part, key, lam = bs.EXPS[exp]
        hs = bs.hindsight(table, exp)
        prior = bs.prior_from_table(ptable, part, key, args.prior_strength) if ptable and not lam else None
        arm_names = list(table[part])
        for a, v in hs["all"].items():
            hind_rows.append({"exp": exp, "group": "전체", "arm": a, "orders": len(table["ctx"]), "imp": v["imp"],
                              "reward": v["reward"], "ctr": v["ctr"], "clk": v["clk"], "new_clk": v["new_clk"],
                              "prior_ctr": (prior[a][0] - 1) / args.prior_strength if prior else None})
        for g, by in sorted(hs["groups"].items()):
            for a, v in by.items():
                hind_rows.append({"exp": exp, "group": g, "arm": a, "orders": v["n"], "imp": v["imp"],
                                  "reward": v["reward"], "ctr": v["ctr"], "prior_ctr": None})
        res_all[exp] = {"hind": hs, "prior": prior, "arms": arm_names, "pol": {}}
        for name, make in bs.policy_specs(arm_names, exp, prior):
            runs = []
            for s in seeds:
                order = bs.order_sequence(customers, s)
                r = bs.simulate(table, exp, make(table["ctx"]), order, s)
                runs.append(r)
                run_rows.append({"exp": exp, "policy": name, "seed": s, "reward": r["reward"], "regret": r["regret"],
                                 **{m: r["totals"][m] for m in bs.METRICS}})
                for k, cum, reg, imp in r["curve"]:
                    curves.append({"exp": exp, "policy": name, "seed": s, "orders": k, "reward": cum,
                                   "regret": reg, "imp": imp})
                for k, sh in r["share"]:
                    shares.append({"exp": exp, "policy": name, "seed": s, "orders": k,
                                   **{a: round(sh.get(a, 0), 4) for a in arm_names}})
                for g, cnt in r["groups"].items():
                    tot = sum(cnt.values())
                    groups.append({"exp": exp, "policy": name, "seed": s, "group": g, "last_quarter_orders": tot,
                                   **{a: round(cnt.get(a, 0) / tot, 4) for a in arm_names}})
            res_all[exp]["pol"][name] = runs
            row = {"exp": exp, "policy": name, "seeds": len(runs)}
            for m in ("reward", "regret"):
                row[f"{m}_mean"], row[f"{m}_ci95"] = mean_ci([r[m] for r in runs])
                row[f"{m}_min"], row[f"{m}_max"] = min(r[m] for r in runs), max(r[m] for r in runs)
            for m in ("imp", "clk", "new_imp", "new_clk", "p_imp", "p_clk"):
                row[m] = statistics.mean(r["totals"][m] for r in runs)
            row["ctr"] = row["clk"] / row["imp"] if row["imp"] else None
            row["new_ctr"] = row["new_clk"] / row["imp"] if row["imp"] else None
            row["personal_ctr"] = row["p_clk"] / row["p_imp"] if row["p_imp"] else None
            picks = Counter()
            for r in runs:
                picks.update(r["picks"])
            tot = sum(picks.values())
            row.update({f"pick_{a}": round(picks[a] / tot, 4) for a in arm_names})
            row["best_arm"] = runs[0]["best_arm"]
            # seed 마다 비율 → 평균 · 구간, 그룹별 사후 최고 대비, 단일 최고보다 많이 얻은 seed 수
            for m, f in (("ctr", lambda t: t["clk"] / t["imp"]), ("new_ctr", lambda t: t["new_clk"] / t["imp"])):
                vals = [f(r["totals"]) for r in runs]
                row[f"{m}_mean"], row[f"{m}_ci95"] = mean_ci(vals)
                row[f"{m}_min"], row[f"{m}_max"] = min(vals), max(vals)
            row["group_oracle"] = hs["group_oracle"]
            row["regret_group_mean"], row["regret_group_ci95"] = mean_ci([hs["group_oracle"] - r["reward"] for r in runs])
            row["seeds_beat_best"] = sum(r["regret"] < 0 for r in runs)
            summary.append(row)
        log(f"[bandit] {exp} 정책 {len(res_all[exp]['pol'])}개 × seed {len(seeds)} · {time.time() - t0:.0f}초")

    write_csv(os.path.join(args.out, "summary.csv"), summary)
    write_csv(os.path.join(args.out, "runs.csv"), run_rows)
    write_csv(os.path.join(args.out, "curves.csv"), curves)
    write_csv(os.path.join(args.out, "arm_share.csv"), shares)
    write_csv(os.path.join(args.out, "groups.csv"), groups)
    write_csv(os.path.join(args.out, "hindsight.csv"), hind_rows)
    pngs = plots(args.out)
    report(args, customers, prior_c, overlap, arms, table, summary, res_all, seeds, pngs)
    write_headline(args.out)
    log(f"[bandit] 끝 · {time.time() - t0:.0f}초 → {args.out}")


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ 그림 (저장된 CSV 만 읽음: --plot-only 로 따로 다시 그림)
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in ("AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic") if f in have]
    plt.rcParams.update({"font.family": fonts + ["DejaVu Sans"], "axes.unicode_minus": False,
                         "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "grid.color": "#e6e6e6",
                         "axes.grid": True, "grid.linewidth": 0.8, "lines.linewidth": 2})
    return plt


BANDIT_ORDER = ["무작위", "ε-greedy 0.1", "ε-greedy 0.05", "Thompson", "Thompson(기존 결과 시작)",
                "그룹 Thompson", "그룹 Thompson(기존 결과 시작)", "LinUCB"]
GROUP_NAME = {"new": "처음 손님", "short|small": "이력 짧음 · 조금 사는", "short|big": "이력 짧음 · 많이 사는",
              "long|small": "이력 김 · 조금 사는", "long|big": "이력 김 · 많이 사는"}


MIXED_FONT = ["DejaVu Sans", "AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic"]  # λ · × 는 DejaVu, 한글은 대체


def _read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_results(out):
    """결과 폴더의 CSV → 그림용 dict (실행 없이)"""
    D = {"arms": {}, "hind": defaultdict(lambda: {"all": {}, "groups": defaultdict(dict)}), "orders": 0,
         "curves": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
         "share": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
         "groups": defaultdict(lambda: defaultdict(lambda: defaultdict(dict))),
         "runs": defaultdict(lambda: defaultdict(list))}
    for r in _read_csv(os.path.join(out, "hindsight.csv")):
        e, g, a = r["exp"], r["group"], r["arm"]
        v = {k: _num(r.get(k)) for k in ("orders", "imp", "reward", "clk", "new_clk")}
        if g == "전체":
            D["arms"].setdefault(e, []).append(a)
            D["hind"][e]["all"][a] = v
            D["orders"] = int(v["orders"])
        else:
            D["hind"][e]["groups"][g][a] = v
    for r in _read_csv(os.path.join(out, "curves.csv")):
        D["curves"][r["exp"]][r["policy"]][int(r["seed"])].append((int(r["orders"]), _num(r["reward"]), _num(r["regret"])))
    for r in _read_csv(os.path.join(out, "arm_share.csv")):
        arms = D["arms"].get(r["exp"], [])
        D["share"][r["exp"]][r["policy"]][int(r["seed"])].append((int(r["orders"]), {a: _num(r.get(a)) or 0 for a in arms}))
    for r in _read_csv(os.path.join(out, "groups.csv")):
        arms = D["arms"].get(r["exp"], [])
        D["groups"][r["exp"]][r["policy"]][int(r["seed"])][r["group"]] = {a: _num(r.get(a)) or 0 for a in arms}
    for r in _read_csv(os.path.join(out, "runs.csv")):
        D["runs"][r["exp"]][r["policy"]].append({k: _num(r[k]) for k in ("reward", "regret", "imp", "clk", "new_clk")})
    return D


def _mean_curve(per_seed, idx):
    series = list(per_seed.values())
    n = min(len(s) for s in series)
    xs = [series[0][i][0] for i in range(n)]
    ys = [statistics.mean(s[i][idx] for s in series) for i in range(n)]
    lo = [min(s[i][idx] for s in series) for i in range(n)]
    hi = [max(s[i][idx] for s in series) for i in range(n)]
    return xs, ys, lo, hi


def plots(out):
    """결과 폴더의 CSV 로 그림 전부 다시 그림 → 파일 이름 목록"""
    plt = _plt()
    D = load_results(out)
    files = []
    exps = [e for e in bs.MAIN_EXPS if e in D["curves"]]
    # 1) 누적 보상 / 2) regret — 실험별 한 칸씩
    for idx, label, fname in ((1, "누적 보상", "cumulative_reward.png"),
                              (2, "사후 최고 단일 팔 대비 regret (놓친 보상)", "regret.png")):
        fig, axes = plt.subplots(1, len(exps), figsize=(6.2 * len(exps), 4.6), squeeze=False)
        for ax, exp in zip(axes[0], exps):
            pol = D["curves"][exp]
            fixed = [n for n in pol if n.startswith("항상")]
            names = fixed + [n for n in BANDIT_ORDER if n in pol]
            for k, name in enumerate(names):
                xs, ys, lo, hi = _mean_curve(pol[name], idx)
                is_fixed = name in fixed
                color = "#666666" if is_fixed else PALETTE[(k - len(fixed)) % 8]
                ax.plot(xs, ys, color=color, lw=1.5 if is_fixed else 2, ls=(0, (4, 3)) if is_fixed else "-", label=name)
                if not is_fixed:
                    ax.fill_between(xs, lo, hi, color=color, alpha=0.12, lw=0)
            ax.set_title(EXP_TITLE[exp], fontsize=11, loc="left")
            ax.set_xlabel("주문 수 (재생 순서)")
            ax.set_ylabel(label)
        h, lab = axes[0][0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        fig.savefig(os.path.join(out, fname), dpi=130)
        plt.close(fig)
        files.append(fname)
    # 3) 팔 선택 비율 (시간별, seed 평균)
    pols = ["Thompson", "그룹 Thompson", "LinUCB"]
    fig, axes = plt.subplots(len(exps), len(pols), figsize=(5.2 * len(pols), 3.4 * len(exps)), squeeze=False)
    for i, exp in enumerate(exps):
        arms = D["arms"][exp]
        for j, name in enumerate(pols):
            series = list(D["share"][exp][name].values())
            n = min(len(s) for s in series)
            xs = [series[0][t][0] for t in range(n)]
            ys = [[statistics.mean(s[t][1].get(a, 0) for s in series) for t in range(n)] for a in arms]
            ax = axes[i][j]
            ax.stackplot(xs, ys, colors=[ARM_COLOR[a] for a in arms], labels=arms, edgecolor="white", lw=0.6)
            ax.set_ylim(0, 1)
            ax.set_xlim(xs[0], xs[-1])
            ax.grid(False)
            ax.set_title(f"{EXP_TITLE[exp]} · {name}", fontsize=10, loc="left")
            if j == 0:
                ax.set_ylabel("팔 선택 비율")
            if i == len(exps) - 1:
                ax.set_xlabel("주문 수")
            if j == len(pols) - 1:
                ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "arm_share.png"), dpi=130)
    plt.close(fig)
    files.append("arm_share.png")
    # 4) 그룹별 수렴 (★ = 그 그룹 사후 최고)
    fig, axes = plt.subplots(1, len(exps), figsize=(6.4 * len(exps), 4.6), squeeze=False)
    for ax, exp in zip(axes[0], exps):
        _group_panel(ax, exp, D)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "groups.png"), dpi=130)
    plt.close(fig)
    files.append("groups.png")
    if "cart_click" in exps:                                     # 발표용: 장바구니(클릭) 한 칸만 크게
        fig, ax = plt.subplots(figsize=(9.6, 4.9))
        _group_panel(ax, "cart_click", D, big=True)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "slide_groups_cart.png"), dpi=160)
        plt.close(fig)
        files.append("slide_groups_cart.png")
    # 5) 장바구니 trade-off
    if "cart_click" in D["runs"]:
        for fname, slide in (("cart_tradeoff.png", False), ("slide_cart_tradeoff.png", True)):
            fig, ax = plt.subplots(figsize=(9.6, 6.0) if slide else (8.6, 5.8))
            _tradeoff_panel(ax, D, slide)
            fig.tight_layout()
            fig.savefig(os.path.join(out, fname), dpi=160 if slide else 130)
            plt.close(fig)
            files.append(fname)
    return files


def _group_panel(ax, exp, D, big=False):
    arms = D["arms"][exp]
    per_seed = D["groups"][exp]["그룹 Thompson"]
    hg = D["hind"][exp]["groups"]
    gs = sorted(hg, key=_group_order)
    left = [0.0] * len(gs)
    for a in arms:
        vals = [statistics.mean(s.get(g, {}).get(a, 0) for s in per_seed.values()) for g in gs]
        ax.barh(range(len(gs)), vals, left=left, color=ARM_COLOR[a], label=a, edgecolor="white", lw=1.5, height=0.62)
        left = [x + v for x, v in zip(left, vals)]
    labels = []
    for g in gs:
        by = hg[g]
        best = max(by, key=lambda a: by[a]["reward"])
        same = len({by[a]["reward"] for a in by}) == 1
        n = int(next(iter(by.values()))["orders"])
        labels.append(f"{GROUP_NAME.get(g, g) if big else g} ({n:,}명) ★{'모두 같음' if same else best}")
    ax.set_yticks(range(len(gs)), labels, fontsize=10 if big else 9)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
    ax.set_xlabel("그룹 Thompson 이 고른 팔 비율\n(그룹 안 마지막 1/4 주문, seed 평균 · ★ = 그 그룹 사후 최고)", fontsize=9)
    ax.set_title(("장바구니 추천: 손님 그룹마다 다른 방식을 고름 (보상 = 클릭)" if big else EXP_TITLE[exp]),
                 fontsize=12 if big else 11, loc="left")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=len(arms) if big else min(len(arms), 3),
              frameon=False, fontsize=9)


def _lam_points(D):
    out = []
    for e in D["runs"]:
        lam = bs.EXPS.get(e, (None, None, 0))[2]
        if (lam or e == "cart_click") and "LinUCB" in D["runs"][e]:
            rs = D["runs"][e]["LinUCB"]
            out.append((lam, statistics.mean(r["clk"] / r["imp"] for r in rs),
                        statistics.mean(r["new_clk"] / r["imp"] for r in rs)))
    return sorted(out)


def _tradeoff_panel(ax, D, slide=False):
    fixed = {}
    for a, v in D["hind"]["cart_click"]["all"].items():
        fixed[a] = (v["clk"] / v["imp"], v["new_clk"] / v["imp"])
        # 이름표: 겹치는 곳은 왼쪽 / 아래로
        off, ha = {"C": ((6, -12), "left"), "D": ((6, 6), "left"), "A+newpop": ((-8, 4), "right"),
                   "B": ((-14, 8), "right")}.get(a, ((6, 4), "left"))
        ax.scatter(*fixed[a], s=70, color=ARM_COLOR[a], edgecolor="white", lw=2, zorder=3)
        ax.annotate(f"항상 {a}", fixed[a], xytext=off, textcoords="offset points", fontsize=9, color="#191919", ha=ha)
    pols = ("그룹 Thompson", "LinUCB") if slide else ("Thompson", "그룹 Thompson", "LinUCB")
    for exp, marker in (("cart_click", "o"), ("cart_new", "s")):
        for name in pols:
            rs = D["runs"].get(exp, {}).get(name)
            if not rs:
                continue
            xs = [r["clk"] / r["imp"] for r in rs]
            ys = [r["new_clk"] / r["imp"] for r in rs]
            if not slide:
                ax.scatter(xs, ys, s=12, marker=marker, color="#999999", alpha=0.5, zorder=2, lw=0)
            mx, my = statistics.mean(xs), statistics.mean(ys)
            ax.scatter(mx, my, s=60, marker=marker, facecolor="white", edgecolor="#191919", lw=1.5, zorder=4)
            new = exp == "cart_new"           # 새 상품 보상 점은 이름표를 왼쪽 아래로 (항상 A · A+newpop 과 안 겹치게)
            ax.annotate(f"{name} · {'새 상품' if new else '클릭'} 보상", (mx, my),
                        xytext=(-8, -26 if name == "Thompson" else -12) if new else (6, -12),
                        textcoords="offset points", fontsize=8,
                        color="#666666", ha="right" if new else "left")
    pts = _lam_points(D)
    if len(pts) > 1:
        ax.plot([p[1] for p in pts], [p[2] for p in pts], color=PALETTE[6], lw=1.5, zorder=3)
        for lam, x, y in pts:
            ax.scatter(x, y, s=60, marker="D", color=PALETTE[6], edgecolor="white", lw=1.5, zorder=5)
            ax.annotate(f"λ={lam:g}", (x, y), xytext=(8, 0), textcoords="offset points", fontsize=9,
                        color="#191919", ha="left", va="center", fontfamily="DejaVu Sans")
        p3 = next((p for p in pts if p[0] == 3), None)
        if p3 and "B" in fixed:
            bx, by = fixed["B"]
            d = (p3[1] - bx) * 100
            ctr = "B와 같은 수준" if abs(d) < 0.1 else f"B보다 {d:+.1f}%p"
            ax.annotate(f"λ=3: CTR {p3[1] * 100:.2f}% ({ctr}),\n새 상품 클릭 비율은 B의 {p3[2] / by:.1f}배",
                        (p3[1], p3[2]), xytext=(105, 58), textcoords="offset points", fontsize=9,
                        color="#191919", ha="right", va="bottom", fontfamily=MIXED_FONT,
                        arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 1})
        ax.text(0.01, 0.02, "◆ LinUCB, 보상 = 클릭 + λ × 새 상품 클릭", transform=ax.transAxes, ha="left",
                fontsize=9, color="#666666", fontfamily=MIXED_FONT)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v * 100:.1f}%")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.1f}%")
    ax.set_xlabel("장바구니 추천 CTR (클릭 / 노출)")
    ax.set_ylabel("새 상품 클릭 / 노출")
    n = D["orders"]
    t = (f"장바구니: 클릭과 새 상품 클릭은 서로 맞바꿈 (손님 {n:,}명, seed 평균)" if slide else
         f"장바구니: 클릭 대 새 상품 클릭 (손님 {n:,}명, 작은 점 = seed 하나)")
    ax.set_title(t, fontsize=12 if slide else 11, loc="left")


def _group_order(g):
    h, _, s = g.partition("|")
    return ({"new": 0, "short": 1, "long": 2}.get(h, 3), s)


# ------------------------------------------------------------------ 보고서
def report(args, customers, prior_c, overlap, arms, table, summary, res_all, seeds, pngs):
    L = ["# 추천 방식 밴딧 재생 평가 (1단계, 시뮬레이션)", "",
         f"- 표본: Instacart 손님 {len(customers)}명 (마지막 주문에 우리 상품 2개 이상, 표본 seed {args.sample_seed})",
         (f"- **전체 실행**: 쓸 수 있는 손님 중 Thompson 시작 분포(기존 결과)를 만든 손님 {len(prior_c):,}명"
          f" (customers_n1000_s1~3) 을 빼고 **남은 {len(customers):,}명 전부** (채워 넣기 없음, 뺀 손님 {overlap:,}명)"
          if not args.customers else
          f"- Thompson 시작 분포(기존 결과)를 만든 손님 {len(prior_c):,}명 (customers_n1000_s1~3) 과 겹친 손님"
          f" **{overlap:,}명은 표본에서 빼고** 다른 손님으로 채워 {len(customers):,}명"),
         f"- 시뮬레이션 seed {seeds[0]}~{seeds[-1]} ({len(seeds)}개): seed 마다 주문 순서와 정책의 무작위만 바뀜."
         " 값 = seed 평균, ± = 95% 구간 (1.96·표준편차/√n), [최소 ~ 최대]."
         " **± 구간은 같은 손님 · 같은 보상표에서 seed 만 바꾼 값** — 다른 손님 표본이었을 때의 차이는 들어 있지 않음",
         f"- 실행: `PYTHONHASHSEED={HASH_SEED} .venv-rec/bin/python analysis/scripts/bandit_replay.py {' '.join(sys.argv[1:])}`"
         f" (PYTHONHASHSEED={HASH_SEED} 고정 — 아래 '동점 순서')",
         f"- 팔: 첫 화면 {', '.join(arms.home)} / 장바구니 {', '.join(arms.cart)}"
         + (f" (LightGBM 없음 → {', '.join(arms.missing)} 빠짐)" if arms.missing else ""),
         "- 보상: **실제 사람의 클릭이 아님.** 추천 카드가 그 손님의 실제 다음(마지막) 장바구니에 있고 아직 안 담겼으면"
         " 클릭으로 본 시뮬레이션 (웹 재생 CTR 과 같은 정의). 밴딧은 고른 팔의 (클릭, 노출 - 클릭) 만 보고 배움",
         "- 장바구니 실험의 첫 화면은 R 고정 (기존 compare_rec_cart.py 와 같음). POP = 인기 상품만"
         " (이력 있으면 5장, 처음 손님 3장 — R 과 같은 장수)",
         "- 사후 최고 = 이 표본 전체에서 보상 합이 가장 큰 단일 팔 (미리 알 수 없는 값). regret = 그 팔 보상 합 - 정책 보상 합",
         "", "## 꼭 알아 둘 점", "",
         "- **Instacart 에는 실제 날짜가 없음.** 재생 주문 시각은 손님 주문의 요일 · 시간에 맞춰 최근 30일 중 하루를"
         " seed 로 고른 것이라 **주문 순서는 사실상 섞은 순서**. 시간이 지나며 취향이 바뀌는 일이 없으므로"
         " `pickup/bandit.py` 의 discount(오래된 기록 할인) 효과는 이 시뮬레이션에서 보이지 않음 (그래서 이번에는 끔)",
         "- 손님마다 재생 주문은 1건 (마지막 주문). 같은 손님이 다시 오는 반복 학습은 없음",
         "- **이력 0 그룹 (new)**: 첫 화면에서 R · LGBM · POP 모두 인기 상품 3장이라 팔이 사실상 같음 → 그 그룹의"
         " 선택은 의미 없음 (표 · 그림에 '모두 같음' 표시)",
         "- 재고는 늘 있다고 봄 (웹 재생도 모자라면 채움). 웹 기록 · 분석 DB 는 쓰지 않음 (메모리 재생)",
         "- **동점 순서 (원인만, 이번에는 고치지 않음)**: `pickup/recommender.py` `Recommender._basket_history`"
         " (장바구니 B · C · D) 가 과거 주문의 상품 set 을 돌며 `counts` 를 만들고, 점수(재구매율 · 마지막 구매 시각 ·"
         " 인기도)가 같은 상품은 `sorted` 가 그 set 순서를 그대로 둠. set 순서는 문자열 해시를 따르므로"
         " PYTHONHASHSEED 가 실행마다 바뀌면 고르는 상품이 조금 달라짐 (손님 3천 명에서 C 클릭 612~617)."
         f" 기존 웹 재생과 C 만 조금 달랐던 이유도 이것. 이 실험은 PYTHONHASHSEED={HASH_SEED} 로 고정",
         ""]
    for exp in (e for e in bs.MAIN_EXPS if e in res_all):
        hs = res_all[exp]["hind"]
        prior = res_all[exp]["prior"]
        L += [f"## {EXP_TITLE[exp]}", "", "### 팔 (사후, 표본 전체)", "",
              "| 팔 | 노출 | 보상 | 보상 / 노출 | 시작 분포 CTR (기존 손님) |", "|---|---|---|---|---|"]
        best = max(hs["all"], key=lambda a: hs["all"][a]["reward"])
        for a, v in hs["all"].items():
            pc = f"{(prior[a][0] - 1) / args.prior_strength * 100:.2f}%" if prior else "-"
            L.append(f"| {'**' + a + '**' if a == best else a} | {v['imp']} | {v['reward']} | {pct(v['ctr'])} | {pc} |")
        if exp == "home":
            L += ["", "보조: 단골 자리(R · L 카드)만 CTR", "", "| 팔 | 단골 자리 노출 | 클릭 | CTR |", "|---|---|---|---|"]
            for a, v in hs["all"].items():
                L.append(f"| {a} | {v['p_imp']} | {v['p_clk']} | {pct(v['p_clk'] / v['p_imp'] if v['p_imp'] else None)} |")
        L += ["", "### 정책", "",
              f"그룹별 사후 최고 = 그룹마다 사후 최고 팔을 쓴 보상 합 **{hs['group_oracle']:.0f}**"
              f" ({', '.join(f'{g} {a}' for g, a in sorted(hs['group_oracle_arms'].items(), key=lambda x: _group_order(x[0])))})."
              " '최고 넘은 seed' = 단일 사후 최고보다 보상이 많았던 seed 수 (regret < 0)", "",
              "| 정책 | 보상 | regret (단일 최고) | regret (그룹별 최고) | 최고 넘은 seed | CTR | 새 상품 클릭/노출 | 팔 선택 비율 (전체 주문) |",
              "|---|---|---|---|---|---|---|---|"]
        for r in (x for x in summary if x["exp"] == exp):
            picks = " · ".join(f"{a} {r['pick_' + a] * 100:.0f}%" for a in res_all[exp]["arms"] if r['pick_' + a] >= 0.005)
            L.append(f"| {r['policy']} | {r['reward_mean']:.0f} ± {r['reward_ci95']:.0f} [{r['reward_min']}~{r['reward_max']}]"
                     f" | {r['regret_mean']:.0f} ± {r['regret_ci95']:.0f} [{r['regret_min']:.0f}~{r['regret_max']:.0f}]"
                     f" | {r['regret_group_mean']:.0f} ± {r['regret_group_ci95']:.0f} | {r['seeds_beat_best']}/{r['seeds']}"
                     f" | {pct(r['ctr'])} | {pct(r['new_ctr'])} | {picks} |")
        L += ["", "### 그룹별 (사후 보상 / 노출, ★ = 그 그룹 보상 합 최고 — 팔마다 카드 수가 달라 CTR 최고와 다를 수 있음)", "",
              "| 그룹 | 손님 | " + " | ".join(res_all[exp]["arms"]) + " | 그룹 Thompson 마지막 1/4 선택 |",
              "|---|---|" + "---|" * len(res_all[exp]["arms"]) + "---|"]
        gruns = res_all[exp]["pol"]["그룹 Thompson"]
        for g in sorted(hs["groups"], key=_group_order):
            by = hs["groups"][g]
            same = len({by[a]["reward"] for a in by}) == 1
            gb = max(by, key=lambda a: by[a]["reward"])
            cells = [("모두 같음 " if same and a == gb else "") + ("★" if a == gb and not same else "") + pct(by[a]["ctr"])
                     for a in res_all[exp]["arms"]]
            pick = Counter()
            for r in gruns:
                pick.update(r["groups"].get(g, Counter()))
            tot = sum(pick.values()) or 1
            ps = " · ".join(f"{a} {pick[a] / tot * 100:.0f}%" for a in res_all[exp]["arms"] if pick[a] / tot >= 0.05)
            L.append(f"| {g}{' (팔 같음)' if same else ''} | {next(iter(by.values()))['n']} | " + " | ".join(cells) + f" | {ps} |")
        L.append("")
    L += cart_tables(table, summary, res_all)
    L += ["## 그룹 기준", "",
          "- 첫 화면: new (이력 0) / short (구매 이력 주문 1~3건) / long (4건 이상). 이력 = 우리 상품 2개 이상 과거 주문",
          "- 장바구니: 위 그룹 × 평소 장바구니 크기 (과거 주문 평균 상품 수 small ≤ 2 / big > 2). 고르는 시점에는 이번 장바구니 크기를 모르므로",
          "- LinUCB 특징: 1, 이력 있음, log(1 + 주문 수)/3, 평균 장바구니 크기/5, 최고 재구매율, 지난 주문 뒤 날짜/30 (alpha 0.5)",
          "", "## 그림", ""] + [f"![{p}]({p})" for p in pngs] + [
          "", "## 파일", "",
          "- summary.csv 정책별 합계 (seed 평균 · 구간), curves.csv 누적 보상 · regret 곡선, arm_share.csv 시간별 팔 비율,"
          " groups.csv 그룹별 마지막 1/4 선택, hindsight.csv 팔 · 그룹별 사후 값",
          f"- 다시 돌리기: `.venv-rec/bin/python analysis/scripts/bandit_replay.py --customers {args.customers} --seeds {args.seeds}`"]
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def _ci(r, m):
    return f"{r[m + '_mean'] * 100:.2f}% ± {r[m + '_ci95'] * 100:.2f} [{r[m + '_min'] * 100:.2f}~{r[m + '_max'] * 100:.2f}]"


def cart_tables(table, summary, res_all):
    """장바구니 정리: 정책별 CTR · 새 상품 비율 (seed 평균 ± 95% 구간 [최소~최대]) + LinUCB λ"""
    if "cart_click" not in res_all:
        return []
    L = ["## 장바구니 정리: CTR 과 새 상품 클릭 / 노출", "",
         "고정 팔은 seed 와 상관없이 같은 값 (구간 없음). 밴딧은 seed 평균 ± 95% 구간 [최소~최대]", "",
         "| 정책 | 보상 | CTR | 새 상품 클릭 / 노출 |", "|---|---|---|---|"]
    for a in ("B", "A", "A+newpop"):
        rows = table["cart"].get(a)
        if rows:
            imp = sum(r["imp"] for r in rows)
            L.append(f"| 항상 {a} | - | {pct(sum(r['clk'] for r in rows) / imp)} | {pct(sum(r['new_clk'] for r in rows) / imp)} |")
    for exp, lab in (("cart_click", "클릭"), ("cart_new", "새 상품 클릭")):
        for name in ("Thompson", "그룹 Thompson", "LinUCB"):
            r = next((x for x in summary if x["exp"] == exp and x["policy"] == name), None)
            if r:
                L.append(f"| {name} | {lab} | {_ci(r, 'ctr')} | {_ci(r, 'new_ctr')} |")
    lam = [x for x in summary if bs.EXPS[x["exp"]][2] or (x["exp"] == "cart_click" and x["policy"] == "LinUCB")]
    if len(lam) > 1:
        L += ["", "### LinUCB 보상 = 클릭 + λ × 새 상품 클릭", "",
              "| λ | CTR | 새 상품 클릭 / 노출 | 사후 최고 단일 팔 | 팔 선택 비율 |", "|---|---|---|---|---|"]
        for r in sorted(lam, key=lambda x: bs.EXPS[x["exp"]][2]):
            arms = res_all[r["exp"]]["arms"]
            picks = " · ".join(f"{a} {r['pick_' + a] * 100:.0f}%" for a in arms if r["pick_" + a] >= 0.005)
            L.append(f"| {bs.EXPS[r['exp']][2]} | {_ci(r, 'ctr')} | {_ci(r, 'new_ctr')} | {r['best_arm']} | {picks} |")
    return L + [""]


# ------------------------------------------------------------------ 발표용 요약 (report.md 맨 위, CSV 에서 계산)
HEAD_START, HEAD_END = "<!-- 발표용 요약 시작 -->", "<!-- 발표용 요약 끝 -->"


def headline(out):
    """summary.csv · hindsight.csv → 발표용 요약 줄 (없는 실험은 건너뜀)"""
    S = {(r["exp"], r["policy"]): r for r in _read_csv(os.path.join(out, "summary.csv"))}
    H = {}
    for r in _read_csv(os.path.join(out, "hindsight.csv")):
        if r["group"] == "전체":
            H[(r["exp"], r["arm"])] = {k: _num(r.get(k)) for k in ("imp", "reward", "clk", "new_clk")}
    f = lambda r, k: float(r[k])  # noqa: E731
    lines = []
    lin, b = S.get(("cart_click", "LinUCB")), H.get(("cart_click", "B"))
    if lin and b:
        lines.append(f"장바구니 LinUCB (보상 = 클릭): 항상 B보다 클릭 {-f(lin, 'regret_mean'):+,.0f}"
                     f" (시드 {lin['seeds_beat_best']}/{lin['seeds']}), 그룹별 사후 최고보다도 {-f(lin, 'regret_group_mean'):+,.0f}")
        b_new, l_new = b["new_clk"] / b["imp"], f(lin, "new_ctr_mean")
        lines.append(f"새 상품 클릭 비율: 항상 B {b_new * 100:.2f}% → LinUCB {l_new * 100:.2f}% (약 {l_new / b_new:.0f}배),"
                     f" CTR 은 {b['clk'] / b['imp'] * 100:.2f}% → {f(lin, 'ctr_mean') * 100:.2f}%")
        l3 = S.get(("cart_lam3", "LinUCB"))
        if l3:
            d = (f(l3, "ctr_mean") - b["clk"] / b["imp"]) * 100
            same = "B와 같은 수준" if abs(d) < 0.1 else f"B보다 {d:+.2f}%p"
            lines.append(f"λ=3 (보상 = 클릭 + 3 × 새 상품 클릭): CTR {f(l3, 'ctr_mean') * 100:.2f}%로 {same},"
                         f" 새 상품 클릭 비율은 B의 {f(l3, 'new_ctr_mean') / b_new:.1f}배")
    th = S.get(("cart_click", "Thompson"))
    if th and lin and "pick_B" in th:
        lines.append(f"손님 특징 없는 Thompson 은 B 를 거의 고정 선택 ({f(th, 'pick_B') * 100:.0f}%, CTR {f(th, 'ctr_mean') * 100:.2f}%)"
                     f" → 그룹 · 손님 특징이 핵심 (그룹 Thompson {f(S[('cart_click', '그룹 Thompson')], 'ctr_mean') * 100:.2f}%,"
                     f" LinUCB {f(lin, 'ctr_mean') * 100:.2f}%)" if ("cart_click", "그룹 Thompson") in S else "")
    hr, hl = H.get(("home", "R")), H.get(("home", "LGBM"))
    if hr and hl:
        bandits = [r for (e, p), r in S.items() if e == "home" and not p.startswith("항상")]
        best = max(bandits, key=lambda r: f(r, "reward_mean")) if bandits else None
        fixed = max(hr["reward"], hl["reward"])
        gain = "밴딧 이득 없음" if best and f(best, "reward_mean") <= fixed else "밴딧이 조금 나음"
        lines.append(f"첫 화면: R {hr['reward'] / hr['imp'] * 100:.2f}% ≈ LGBM {hl['reward'] / hl['imp'] * 100:.2f}% (CTR),"
                     f" {gain}" + (f" (가장 나은 밴딧 {best['policy']} 도 항상 {'LGBM' if hl['reward'] >= hr['reward'] else 'R'}보다"
                                   f" {fixed - f(best, 'reward_mean'):,.0f} 클릭 적음)" if best and gain == "밴딧 이득 없음" else ""))
    return [x for x in lines if x]


def _n_seeds(out):
    return len({r["seed"] for r in _read_csv(os.path.join(out, "runs.csv"))})


def write_headline(out):
    path = os.path.join(out, "report.md")
    if not os.path.exists(path):
        return
    text = open(path, encoding="utf-8").read()
    if HEAD_START in text:                                       # 예전 요약은 바꿔 끼움
        a, b = text.index(HEAD_START), text.index(HEAD_END) + len(HEAD_END)
        text = (text[:a] + text[b:]).lstrip("\n")
    title, _, rest = text.partition("\n")
    block = [HEAD_START, "", "## 발표용 요약", "", *[f"- {x}" for x in headline(out)], "",
             "(클릭 = 추천 카드가 실제 다음 장바구니에 있으면 클릭으로 본 시뮬레이션."
             f" 숫자는 시드 {_n_seeds(out)}개 평균, 같은 손님)",
             "", HEAD_END]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(title + "\n\n" + "\n".join(block) + "\n" + rest)


if __name__ == "__main__":
    main()
