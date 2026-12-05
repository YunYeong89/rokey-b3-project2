#!/usr/bin/env python3
"""장바구니 밴딧 반복 실험(bandit_loop.py) 결과를 작은 집계 CSV 로 → analysis/recommender/bandit_v1/

    cd pickup_web
    python3 analysis/scripts/bandit_summary.py --src data/rec_compare/bandit_loop     # 기본값

입력 (git 제외, bandit_loop.py 가 만든 것): exp*_{quick,full}.csv · final_dev.csv · final_test.csv (설정별 seed 평균),
  table.npz (손님 × 팔 노출 · 클릭 · 새 상품 클릭), split.json (개발 70% / 최종 확인 30% 손님 목록)
내보내는 것 (손님 ID · 손님별 행 없음, 합계 · 평균만):
  configs.csv     설정별 CTR · 새 상품 비율 · B 대비 클릭 (95% 구간 = 1.96 × seed 간 표준편차 / √seed 수), 단계 · 구간
  arm_share.csv   설정별 팔 선택 비율 (긴 형식)
  arms_fixed.csv  팔 하나만 계속 쓸 때 팔별 CTR · 새 상품 비율 (개발 / 최종 확인 / 전체, 손님 합계)
  metadata.json   표본 크기 · 나누기 · 지표 정의 · 입력 파일
  stage1_summary.csv  1단계 bandit_replay.py 전체 실행(같은 73,819명, seed 10) 정책별 합계 — --stage1 파일을 그대로 복사
                      (첫 화면 R · LGBM, 장바구니 고정 팔 · Thompson · LinUCB 등. 행 = 실험 × 정책, 손님 행 없음)
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.dirname(os.path.dirname(HERE))                     # pickup_web/
STAGE_SPLIT = {"quick": "dev10k", "full": "dev", "final": "test"}  # bandit_loop.STAGES
SPLIT_KO = {"dev10k": "개발 앞 1만 명", "dev": "개발 70%", "test": "최종 확인 30%"}


def read(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.join(WEB, "data", "rec_compare", "bandit_loop"))
    ap.add_argument("--out", default=os.path.join(WEB, "analysis", "recommender", "bandit_v1"))
    ap.add_argument("--stage1", default=os.path.join(WEB, "data", "rec_compare", "bandit_full", "summary.csv"),
                    help="1단계 bandit_replay.py 결과 summary.csv (없으면 건너뜀)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # 1) 설정별 (실험 번호 · 단계 · 구간)
    files = sorted(glob.glob(os.path.join(a.src, "exp*_*.csv"))) + [os.path.join(a.src, f"final_{s}.csv") for s in ("dev", "test")]
    rows, shares = [], []
    for p in files:
        name = os.path.basename(p)[:-4]
        if name.startswith("final_"):
            exp, stage = "final", "full" if name == "final_dev" else "final"
        else:
            m = re.fullmatch(r"exp([\d_]+)_(quick|full)", name)
            exp, stage = m.group(1).replace("_", "+"), m.group(2)
        split = STAGE_SPLIT[stage]
        for r in read(p):
            rows.append({"experiment": exp, "stage": stage, "split": split, "spec": r["spec"],
                         "customers": int(r["n"]), "seeds": int(r["seeds"]),
                         "ctr": float(r["ctr"]), "ctr_ci95": float(r["ctr_ci"]),
                         "new_rate": float(r["new_rate"]), "new_rate_ci95": float(r["new_ci"]),
                         "d_clk_vs_B": float(r["d_clk_B"]), "d_clk_vs_B_ci95": float(r["d_clk_ci"]),
                         "new_share_of_clk": float(r["new_share_of_clk"]),
                         "imp_mean": float(r["imp"]), "clk_mean": float(r["clk"]), "new_clk_mean": float(r["new_clk"]),
                         "source": name})
            for part in r["picks"].split():
                arm, v = part.rsplit(":", 1)
                shares.append({"experiment": exp, "stage": stage, "split": split, "spec": r["spec"], "arm": arm, "share": float(v)})
    cols = list(rows[0])
    with open(os.path.join(a.out, "configs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, "arm_share.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(shares[0])); w.writeheader(); w.writerows(shares)

    # 2) 팔 하나만 계속 쓸 때 (손님 합계, 손님 ID 는 쓰지 않음)
    z = np.load(os.path.join(a.src, "table.npz"))
    sp = json.load(open(os.path.join(a.src, "split.json"), encoding="utf-8"))
    pos = {int(u): i for i, u in enumerate(z["uids"])}
    arms = [str(x) for x in z["arms"]]
    fixed = []
    for split in ("dev", "test", "all"):              # all = 개발 + 최종 확인 (표본 전체 73,819명, 큰 재생)
        ids = sp["dev"] + sp["test"] if split == "all" else sp[split]
        idx = np.array(sorted(pos[int(u)] for u in ids))
        for k, arm in enumerate(arms):
            imp, clk, new = (int(z[c][k, idx].sum()) for c in ("imp", "clk", "new"))
            fixed.append({"split": split, "arm": arm, "customers": len(idx), "imp": imp, "clk": clk, "new_clk": new,
                          "ctr": clk / imp if imp else None, "new_rate": new / imp if imp else None})
    with open(os.path.join(a.out, "arms_fixed.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(fixed[0])); w.writeheader(); w.writerows(fixed)

    meta = {"source": "bandit_loop.py (analysis/scripts) — 결과 원본 data/rec_compare/bandit_loop 는 git 제외",
            "customers": {"all": int(sp["n"]), "dev": len(sp["dev"]), "test": len(sp["test"]), "dev10k": len(sp["dev10k"])},
            "split": {"seed": sp["seed"], "dev_frac": sp["dev_frac"], "names": SPLIT_KO},
            "stages": {"quick": "개발 앞 1만 명 × seed 1~3", "full": "개발 70% × seed 1~10", "final": "최종 확인 30% × seed 1~10 (한 번만)"},
            "metrics": {"ctr": "클릭 / 노출 (클릭 = 추천 카드가 실제 다음 장바구니에 있음, 시뮬레이션)",
                        "new_rate": "새 상품 클릭 / 노출 (새 상품 = 그 손님이 산 적 없는 상품)",
                        "d_clk_vs_B": "같은 손님에서 항상 B 를 쓸 때보다 많은 클릭 수 (seed 평균)",
                        "ci95": "1.96 × seed 간 표준편차 / √seed 수 (seed 1개면 0)",
                        "new_share_of_clk": "새 상품 클릭 / 클릭"},
            "arms": arms, "files": [os.path.basename(p) for p in files],
            "note": "손님 ID · 손님별 행 없음. 숫자는 위 입력 CSV · table.npz 합계 그대로"}
    if os.path.exists(a.stage1):
        head = open(a.stage1, encoding="utf-8-sig").readline().lower()
        assert not any(k in head for k in ("user", "uid", "customer")), head   # 손님 열이 있으면 복사하지 않음
        shutil.copyfile(a.stage1, os.path.join(a.out, "stage1_summary.csv"))
        meta["stage1"] = {"file": "stage1_summary.csv", "source": "bandit_replay.py --customers 0 --seeds 1-10 (data/rec_compare/bandit_full/summary.csv)",
                          "rows": "실험(home / cart_click / cart_new / cart_lam*) × 정책, seed 10개 평균 · 95% 구간"}
    with open(os.path.join(a.out, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"저장 {a.out}: configs {len(rows)}줄 · arm_share {len(shares)}줄 · arms_fixed {len(fixed)}줄")


if __name__ == "__main__":
    main()
