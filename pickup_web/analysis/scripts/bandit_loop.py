#!/usr/bin/env python3
"""장바구니 문맥 밴딧 반복 실험 (실험 전용 — 웹 추천 API 는 바꾸지 않음)

    .venv-rec/bin/python analysis/scripts/bandit_loop.py prepare            # 한 번: 개발 70% / 최종 확인 30% 나누기 + 보상표 캐시
    .venv-rec/bin/python analysis/scripts/bandit_loop.py run 1 --stage quick   # 개발용 1만 명 × seed 1-3
    .venv-rec/bin/python analysis/scripts/bandit_loop.py run 1 --stage full    # 개발용 전체 × seed 1-10
    .venv-rec/bin/python analysis/scripts/bandit_loop.py final SPEC [SPEC]  # 최종 확인용 30% × seed 1-10 (맨 끝에 한 번)
    .venv-rec/bin/python analysis/scripts/bandit_loop.py list
→ data/rec_compare/bandit_loop/ (git 제외): split.json, table.npz, raw.json, results/<stage>/<설정>.json, exp<N>_<stage>.csv

PYTHONHASHSEED=0 고정 (bandit_replay.py 와 같은 이유: 추천 코드의 동점 순서). 이미 돈 설정은 results/ 캐시에서 읽음
(중간에 멈춰도 다시 돌리지 않음). 정책 · 특징: pickup/analytics/bandit_loop.py
"""
import argparse
import csv
import json
import os
import random
import statistics
import sys
import time

SCRIPTS = os.path.dirname(os.path.abspath(__file__))         # pickup_web/analysis/scripts/
HERE = os.path.dirname(os.path.dirname(SCRIPTS))             # pickup_web/ (data/ · pickup 패키지 기준)
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), *sys.argv[1:]])
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "data", "rec_compare", "bandit_loop")
os.environ.setdefault("PICKUP_RUNTIME_DIR", os.path.join(OUT, "_runtime"))

import numpy as np  # noqa: E402

from pickup.analytics import bandit_loop as bl  # noqa: E402

CUSTOMERS = os.path.join(HERE, "data", "rec_compare", "bandit_full", "customers_nall_s7.json")
SPLIT_SEED, DEV_FRAC, QUICK_N = 2026, 0.7, 10000
STAGES = {"quick": ("dev10k", "1-3"), "full": ("dev", "1-10"), "final": ("test", "1-10")}
BASELINES = ["fixed:A", "fixed:B", "linucb:feat=base,alpha=0.5,lam=0", "linucb:feat=base,alpha=0.5,lam=3"]


def lin(feat, lams=(0, 2, 3, 4), alpha=0.5, kind="linucb", extra=""):
    key = "alpha" if kind == "linucb" else "v"
    return [f"{kind}:feat={feat},{key}={alpha},lam={lam}{extra}" for lam in lams]


# 실험 번호 → (가설, 설정들). 기준선(BASELINES)은 모든 실험 표에 같이 나옴
EXPERIMENTS = {
    0: ("기준선: 지금 LinUCB(특징 5개) λ=0 · λ=3, 항상 A · B", []),
    1: ("요일·시간대(시간 sin/cos, 주말, 요일 sin/cos, 표준화)를 더하면 같은 λ에서 CTR·새 상품 비율이 함께 오른다",
        lin("base") + lin("time") + lin("time_std")),
    2: ("보상 크기(≈0.06)에 비해 α=0.5 는 탐색이 너무 많다 → α를 줄이면 CTR이 오르고, 특징이 많은 time 도 손해가 줄어든다",
        [s for a in (0, 0.02, 0.05, 0.1, 0.2, 1.0) for f in ("base", "time_std") for s in lin(f, (0, 3), alpha=a)]),
    3: ("[전체 확인] α=0.1·0.2 가 개발 전체에서도 α=0.5 보다 같은 λ에서 CTR이 높고, λ를 세분화(0~5)하면 CTR ≥ B 안에서 새 상품 비율을 더 올릴 수 있다",
        [s for a in (0.1, 0.2) for s in lin("base", (0, 1, 2, 3, 4, 5), alpha=a)] + lin("base", (1, 2, 4, 5))),
    4: ("Thompson 계열(선형 TS, 로지스틱 TS)은 불확실성에 비례해 탐색해서 LinUCB α=0.2 보다 짧은 기간에도 덜 손해 본다",
        ["linucb:feat=base,alpha=0.2,lam=0", "linucb:feat=base,alpha=0.2,lam=3"]
        + [s for v in (0.05, 0.1, 0.2) for s in lin("base", (0, 3), alpha=v, kind="lints")]
        + [s for v in (0.5, 1.0) for s in lin("base", (0, 3), alpha=v, kind="logts")]),
    5: ("CTR ≥ B 경계는 λ 3~4 사이에 있다 → λ 3.25·3.5·3.75 로 경계 바로 안쪽에서 새 상품 비율을 더 올린다",
        lin("base", (3, 3.25, 3.5, 3.75, 4), alpha=0.2) + lin("base", (3, 3.25, 3.5, 3.75, 4), alpha=0.1, kind="lints")),
    6: ("시간 단독은 신호가 약했지만 조합(주말×장바구니 크기, 저녁×이력 길이 등)이나 이력끼리 조합은 팔 차이를 가른다",
        [s for f in ("base", "hist_cross", "cross", "cross_std") for s in lin(f, (0, 3), alpha=0.2)]),
    7: ("처음 탐색에서 잃는 클릭이 CTR 손해의 큰 몫 → 기존 재생 손님 2,962명(모든 팔 결과)으로 미리 학습하면 같은 λ에서 CTR이 오르고 λ를 더 올릴 수 있다",
        [s for lam in (3, 3.5, 4) for s in (f"linucb:feat=base,alpha=0.2,lam={lam}", f"linucb:feat=base,alpha=0.2,lam={lam},warm=1",
                                           f"lints:feat=base,v=0.1,lam={lam},warm=1")]),
    8: ("C · D · R+newpop 은 거의 안 뽑히는데(각 1~3%) 탐색 비용만 듦 → 팔을 A · B · A+newpop 3개로 줄이면 같은 λ에서 CTR이 오른다",
        [s for lam in (3.5, 3.75, 4) for s in (f"linucb:feat=base,alpha=0.2,lam={lam},warm=1",
                                               f"linucb:feat=base,alpha=0.2,lam={lam},warm=1,arms=A/B/A+newpop",
                                               f"linucb:feat=base,alpha=0.2,lam={lam},arms=A/B/A+newpop")]),
}


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_json(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(p + ".tmp", p)


def parse_seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


# ------------------------------------------------------------------ 준비 (한 번)
def prepare(args):
    split_p, table_p, raw_p = (os.path.join(OUT, n) for n in ("split.json", "table.npz", "raw.json"))
    customers = load_json(CUSTOMERS)["customers"]
    uids = [c["user_id"] for c in customers]
    if not os.path.exists(split_p):
        order = sorted(uids)
        random.Random(SPLIT_SEED).shuffle(order)
        n_dev = round(len(order) * DEV_FRAC)
        dev, test = order[:n_dev], order[n_dev:]
        save_json(split_p, {"seed": SPLIT_SEED, "dev_frac": DEV_FRAC, "n": len(order), "dev": dev, "test": test,
                            "dev10k": dev[:QUICK_N], "source": os.path.relpath(CUSTOMERS, HERE)})
        print(f"[loop] 나누기: 개발 {len(dev)} / 최종 확인 {len(test)} (seed {SPLIT_SEED}) → {split_p}")
    else:
        print(f"[loop] 나누기 있음: {split_p}")
    if os.path.exists(table_p) and os.path.exists(raw_p):
        print(f"[loop] 보상표 있음: {table_p}")
        return
    from pickup.analytics import bandit_sim as bs
    arms = bs.ArmSet(use_lgbm=True)
    if arms.missing:
        sys.exit("LightGBM 이 필요해요 (.venv-rec/bin/python 으로 실행)")
    names = list(arms.cart)
    K, N = len(names), len(customers)
    R = {m: np.zeros((K, N), dtype=np.int32) for m in ("clk", "new", "imp")}
    raw, t0 = [], time.time()
    for i, c in enumerate(customers):
        cx = bs.context(c)
        rows = bs.order_rows(arms, c, cx)["cart"]
        for k, a in enumerate(names):
            R["clk"][k, i], R["new"][k, i], R["imp"][k, i] = rows[a]["clk"], rows[a]["new_clk"], rows[a]["imp"]
        raw.append(bl.raw_context(c, cx))
        if (i + 1) % 5000 == 0:
            print(f"[loop] 보상표 {i + 1}/{N} · {time.time() - t0:.0f}초", flush=True)
    np.savez_compressed(table_p, arms=np.array(names), uids=np.array(uids), **R)
    save_json(raw_p, raw)
    print(f"[loop] 보상표 완료 {N}명 × 팔 {names} · {time.time() - t0:.0f}초")


PRIOR_DIR = os.path.join(HERE, "data", "rec_compare")   # 기존 웹 재생 비교 손님


def prepare_prior(args):
    """기존 재생 손님 (customers_n1000_s1~3, 표본에서 이미 뺀 2,962명) 보상표 → prior_table.npz (시작 학습용)"""
    p = os.path.join(OUT, "prior_table.npz")
    if os.path.exists(p):
        print(f"[loop] 시작 보상표 있음: {p}")
        return
    seen, cs = set(), []
    for n in (1, 2, 3):
        for c in load_json(os.path.join(args.prior_dir, f"customers_n1000_s{n}.json")):
            if c["user_id"] not in seen:
                seen.add(c["user_id"])
                cs.append(c)
    main = set(int(u) for u in np.load(os.path.join(OUT, "table.npz"))["uids"])
    assert not (seen & main), "시작 손님이 표본과 겹침"
    from pickup.analytics import bandit_sim as bs
    arms = bs.ArmSet(use_lgbm=True)
    names = list(arms.cart)
    R = {m: np.zeros((len(names), len(cs)), dtype=np.int32) for m in ("clk", "new", "imp")}
    raw = []
    for i, c in enumerate(cs):
        cx = bs.context(c)
        rows = bs.order_rows(arms, c, cx)["cart"]
        for k, a in enumerate(names):
            R["clk"][k, i], R["new"][k, i], R["imp"][k, i] = rows[a]["clk"], rows[a]["new_clk"], rows[a]["imp"]
        raw.append(bl.raw_context(c, cx))
    np.savez_compressed(p, arms=np.array(names), **R)
    save_json(os.path.join(OUT, "prior_raw.json"), raw)
    print(f"[loop] 시작 보상표 {len(cs)}명 → {p}")


class Data:
    def __init__(self):
        z = np.load(os.path.join(OUT, "table.npz"))
        self.arms = [str(a) for a in z["arms"]]
        self.R = {m: z[m] for m in ("clk", "new", "imp")}
        uids = [int(u) for u in z["uids"]]
        self.raw = load_json(os.path.join(OUT, "raw.json"))
        sp = load_json(os.path.join(OUT, "split.json"))
        pos = {u: i for i, u in enumerate(uids)}
        self.sets = {k: sorted(pos[u] for u in sp[k]) for k in ("dev", "test", "dev10k")}
        self._X = {}
        pp = os.path.join(OUT, "prior_table.npz")
        if os.path.exists(pp):
            z = np.load(pp)
            assert [str(a) for a in z["arms"]] == self.arms
            self.prior_R = {m: z[m] for m in ("clk", "new", "imp")}
            self.prior_raw = load_json(os.path.join(OUT, "prior_raw.json"))

    def X(self, feat):
        """표본 손님 N 줄 + (있으면) 시작 손님 줄 (인덱스 N 부터). 표준화는 개발용 손님 기준"""
        if feat not in self._X:
            raw = self.raw + getattr(self, "prior_raw", [])
            self._X[feat] = bl.feature_matrix(raw, feat, np.array(self.sets["dev"]))
        return self._X[feat]


def run_spec(data, spec, subset, seeds, stage):
    path = os.path.join(OUT, "results", stage, spec.replace(":", "__").replace(",", "_").replace("=", "-").replace("/", "~") + ".json")
    if os.path.exists(path):
        return load_json(path)
    kind, kw = bl.parse_spec(spec)
    X = data.X(kw.pop("feat", "base"))
    warm = float(kw.pop("warm", 0))                 # 시작 손님으로 모든 팔을 미리 학습 (횟수 = warm 배)
    names, R, prior_R = data.arms, data.R, getattr(data, "prior_R", None)
    if "arms" in kw:                                 # 팔 줄이기: arms=A/B/A+newpop
        keep = kw.pop("arms").split("/")
        ks = [data.arms.index(a) for a in keep]
        names, R = keep, {m: v[ks] for m, v in data.R.items()}
        prior_R = {m: v[ks] for m, v in prior_R.items()} if prior_R else None
    idx = data.sets[subset]
    runs = []
    t0 = time.time()
    for s in (seeds if kind != "fixed" else seeds[:1]):          # 고정 팔은 순서와 상관없음
        pol = bl.POLICIES[kind](names, X, **kw)
        if warm:
            n0 = len(data.raw)
            for _ in range(int(warm)):
                for j in range(prior_R["imp"].shape[1]):
                    for k in range(len(names)):
                        pol.update(n0 + j, k, int(prior_R["clk"][k, j]), int(prior_R["new"][k, j]),
                                   int(prior_R["imp"][k, j]))
        r = bl.simulate(R, names, pol, bl.order_sequence(data.raw, idx, s), s)
        r["seed"] = s
        runs.append(r)
    out = {"spec": spec, "subset": subset, "n": len(idx), "runs": runs, "sec": round(time.time() - t0, 1)}
    save_json(path, out)
    return out


def summarize(res, b_clk):
    runs = res["runs"]

    def mc(vals):
        m = statistics.mean(vals)
        h = 1.96 * statistics.stdev(vals) / len(vals) ** 0.5 if len(vals) > 1 else 0.0
        return m, h
    ctr = mc([r["clk"] / r["imp"] for r in runs])
    new = mc([r["new"] / r["imp"] for r in runs])
    dclk = mc([r["clk"] - b_clk for r in runs])
    share = statistics.mean(r["new"] / r["clk"] for r in runs if r["clk"])
    picks = {a: round(statistics.mean(r["picks"][a] for r in runs), 3) for a in runs[0]["picks"]}
    return {"spec": res["spec"], "n": res["n"], "seeds": len(runs), "ctr": ctr[0], "ctr_ci": ctr[1],
            "new_rate": new[0], "new_ci": new[1], "d_clk_B": dclk[0], "d_clk_ci": dclk[1],
            "new_share_of_clk": share, "clk": statistics.mean(r["clk"] for r in runs),
            "new_clk": statistics.mean(r["new"] for r in runs), "imp": statistics.mean(r["imp"] for r in runs),
            "picks": " ".join(f"{a}:{v:.2f}" for a, v in picks.items() if v >= 0.01), "sec": res["sec"]}


_DATA = None


def _run_job(job):
    return run_spec(_DATA, *job)


def run(args):
    data = Data()
    subset, seeds = STAGES[args.stage]
    seeds = parse_seeds(args.seeds or seeds)
    specs = list(dict.fromkeys(BASELINES + (args.specs or [s for n in args.exp for s in EXPERIMENTS[n][1]])))
    if args.jobs > 1:                     # 캐시에 없는 설정을 프로세스 여러 개로 (결과는 설정마다 같은 파일)
        import multiprocessing as mp
        global _DATA
        _DATA = data
        todo = [(sp, subset, seeds, args.stage) for sp in specs]
        with mp.get_context("fork").Pool(args.jobs) as pool:
            for res in pool.imap_unordered(_run_job, todo):
                print(f"[loop] {res['spec']} · {res['sec']}초", flush=True)
    results = []
    for sp in specs:
        res = run_spec(data, sp, subset, seeds, args.stage)
        results.append(res)
    b_clk = next(r for r in results if r["spec"] == "fixed:B")["runs"][0]["clk"]
    b_ctr = b_clk / next(r for r in results if r["spec"] == "fixed:B")["runs"][0]["imp"]
    rows = [summarize(r, b_clk) for r in results]
    name = args.name or f"exp{'_'.join(map(str, args.exp)) if args.exp else 'custom'}_{args.stage}"
    with open(os.path.join(OUT, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{subset} {rows[0]['n']}명 · seed {seeds[0]}~{seeds[-1]} · 항상 B CTR {b_ctr * 100:.3f}%  → {name}.csv")
    print("| 설정 | CTR | 새 상품 비율 | B 대비 클릭 | 새 상품/클릭 | 팔 |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        ok = "✓" if r["ctr"] >= b_ctr else " "
        print(f"| {r['spec']} | {r['ctr'] * 100:.3f}±{r['ctr_ci'] * 100:.3f}% {ok} | {r['new_rate'] * 100:.3f}±"
              f"{r['new_ci'] * 100:.3f}% | {r['d_clk_B']:+.0f}±{r['d_clk_ci']:.0f} | {r['new_share_of_clk'] * 100:.1f}% "
              f"| {r['picks']} |")


# ------------------------------------------------------------------ 발표용 그림 (results/ 캐시만 읽음)
BEST = "linucb:feat=base,alpha=0.2,lam=3.5,warm=1"
BASE3 = "linucb:feat=base,alpha=0.5,lam=3"
COLORS = ["#257de0", "#f47230", "#00b894"]          # bandit_replay.py 와 같은 팔레트 순서


def _res(stage, spec):
    return load_json(os.path.join(OUT, "results", stage, spec.replace(":", "__").replace(",", "_").replace("=", "-")
                                  .replace("/", "~") + ".json"))


def _rates(res):
    runs = res["runs"]
    return (statistics.mean(r["clk"] / r["imp"] for r in runs) * 100,
            statistics.mean(r["new"] / r["imp"] for r in runs) * 100)


def plot(args):
    import bandit_replay as br
    plt = br._plt()
    b_ctr, b_new = _rates(_res("full", "fixed:B"))
    curves = [("기준선 LinUCB (α 0.5)", "linucb:feat=base,alpha=0.5,lam={}", (0, 1, 2, 3, 4, 5)),
              ("α 0.2", "linucb:feat=base,alpha=0.2,lam={}", (0, 1, 2, 3, 3.25, 3.5, 3.75, 4, 5)),
              ("α 0.2 + 기존 손님으로 미리 학습", "linucb:feat=base,alpha=0.2,lam={},warm=1",
               (0, 1, 2, 3, 3.25, 3.5, 3.75, 4, 4.5))]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(b_ctr, color="#999999", lw=1.2, ls="--", zorder=1)
    ax.text(0.76, b_ctr + 0.01, f"항상 B  CTR {b_ctr:.2f}% (새 상품 {b_new:.2f}%)", color="#666666", fontsize=9)
    for (name, fmt, lams), col in zip(curves, COLORS):
        pts = [(lam, *_rates(_res("full", fmt.format(lam)))) for lam in lams]
        ax.plot([p[2] for p in pts], [p[1] for p in pts], color=col, label=name, zorder=3,
                marker="o", ms=5, mec="white", mew=1.5)
        for lam, ctr, new in pts:
            if lam in (0, 3, 5) or (col == COLORS[2] and lam in (3.5, 4.5)):
                ax.annotate(f"λ{lam:g}", (new, ctr), xytext=(5, 4), textcoords="offset points", fontsize=8,
                            color="#444444")
    ctr, new = _rates(_res("full", BEST))
    ax.scatter([new], [ctr], s=180, facecolors="none", edgecolors="#191919", lw=1.6, zorder=4)
    ax.annotate(f"추천: λ3.5 + 미리 학습\nCTR {ctr:.2f}% ≥ B, 새 상품 {new:.2f}%", (new, ctr), xytext=(0.93, 6.63),
                textcoords="data",
                fontsize=9, arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.8})
    ctr0, new0 = _rates(_res("full", BASE3))
    ax.annotate(f"지금: α0.5 λ3\nCTR {ctr0:.2f}%, 새 상품 {new0:.2f}%", (new0, ctr0), xytext=(0.93, 6.44),
                textcoords="data", fontsize=9,
                arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.8})
    ax.set_xlabel("새 상품 클릭 비율 (새 상품 클릭 / 노출, %)")
    ax.set_ylabel("CTR (클릭 / 노출, %)")
    ax.set_title("장바구니 밴딧: 오른쪽 위로 갈수록 좋음 (개발용 51,673명 × seed 10)", loc="left", fontsize=11)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    f1 = os.path.join(OUT, "slide_frontier.png")
    fig.savefig(f1, dpi=160)
    plt.close(fig)

    # 개발 vs 최종 확인: B 대비 CTR 차이 · 새 상품 비율
    sets = [("개발용 51,673명", "full"), ("최종 확인용 22,146명", "final")]
    pols = [("항상 B", "fixed:B"), ("지금 LinUCB λ3", BASE3), ("추천 (α0.2 · λ3.5 · 미리 학습)", BEST)]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    w = 0.26
    for j, (title, ylab, f) in enumerate([("B 대비 CTR 차이 (%p)", "%p", lambda c, n, bc: c - bc),
                                          ("새 상품 클릭 비율 (%)", "%", lambda c, n, bc: n)]):
        ax = axes[j]
        for k, ((pname, spec), col) in enumerate(zip(pols, COLORS)):
            vals = []
            for _, stage in sets:
                bc, _ = _rates(_res(stage, "fixed:B"))
                c, n = _rates(_res(stage, spec))
                vals.append(f(c, n, bc))
            xs = [i + (k - 1) * w for i in range(len(sets))]
            ax.bar(xs, vals, width=w - 0.03, color=col, label=pname, zorder=3)
            for x, v in zip(xs, vals):
                neg = v < 0                      # 음수는 막대 안쪽 끝에 흰 글씨 (축 밖으로 안 나가게)
                ax.text(x, v + 0.006 if neg else v + (0.004 if j == 0 else 0.02),
                        f"{v:+.2f}" if j == 0 else f"{v:.2f}", ha="center", fontsize=8,
                        color="white" if neg else "#191919")
        ax.axhline(0, color="#999999", lw=1)
        ax.set_xticks(range(len(sets)))
        ax.set_xticklabels([s for s, _ in sets])
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("최종 확인: 추천 설정은 처음 보는 손님에서도 CTR ≥ B, 새 상품은 B 의 4.7배", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    f2 = os.path.join(OUT, "slide_final.png")
    fig.savefig(f2, dpi=160)
    plt.close(fig)
    print(f"[loop] 그림 → {f1}, {f2}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    pr = sub.add_parser("prepare-prior")
    pr.add_argument("--prior-dir", default=PRIOR_DIR)
    sub.add_parser("list")
    sub.add_parser("plot")
    r = sub.add_parser("run")
    r.add_argument("exp", nargs="*", type=int)
    r.add_argument("--stage", choices=["quick", "full"], default="quick")
    r.add_argument("--specs", nargs="+", help="실험 번호 대신 설정 직접")
    r.add_argument("--seeds")
    r.add_argument("--name")
    r.add_argument("--jobs", type=int, default=1, help="프로세스 수 (설정 단위로 나눔)")
    f = sub.add_parser("final")
    f.add_argument("specs", nargs="+")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(args)
    elif args.cmd == "prepare-prior":
        prepare_prior(args)
    elif args.cmd == "plot":
        plot(args)
    elif args.cmd == "list":
        for n, (h, specs) in EXPERIMENTS.items():
            print(f"{n}: {h} ({len(specs)}개 설정)")
    elif args.cmd == "final":
        args.stage, args.exp, args.seeds, args.name, args.jobs = "final", [], None, "final_test", 4
        run(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
