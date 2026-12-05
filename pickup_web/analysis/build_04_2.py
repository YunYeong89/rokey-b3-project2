#!/usr/bin/env python3
"""04_2_Weight_Robustness.ipynb 만들기 (출력 없는 깨끗한 노트북)

    python3 analysis/build_04_2.py                 # → analysis/04_2_Weight_Robustness.ipynb
    python3 analysis/build_04_2.py --run OUT.ipynb  # 만들고 바로 실행해서 OUT.ipynb 로 (로컬 점검용, nbclient 필요)

로컬 실행 환경 변수 (Colab 에서는 쓰지 않음, 기존 Drive 경로 그대로):
  ROKEY_ROOT (instacart/, recommender/ 가 있는 폴더) 또는 ROKEY_DATA · ROKEY_BASE 따로,
  ROKEY_OUT (결과 폴더, 기본 recommender/evaluation_v3_2), ROKEY_MAX_CASES (빠른 점검)
"""
import argparse
import os
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "04_2_Weight_Robustness.ipynb")

CELLS = []


def md(s):
    CELLS.append(new_markdown_cell(s.strip("\n")))


def code(s):
    CELLS.append(new_code_cell(s.strip("\n")))


md("""
# 04_2. 가중치 근거 보완 — LIFT_WEIGHT 민감도 · 로지스틱 가중치 · 신뢰구간
**목표:** 04번에서 사람이 정한 두 값을 실험으로 점검한다.
1. S·C 점수 안의 `LIFT_WEIGHT = 0.5` — 값을 바꿔도 결과가 같은가 (실험 A)
2. R·S·C 가중치 그리드 최적 `(R=1, S=0, C=0)` — 데이터로 학습한 가중치(로지스틱)도 같은 방향인가 (실험 B)

규칙: 04번과 같은 평가 데이터·나누기(SEED=42, 고객 단위 validation/test). 선택은 validation 에서만, test 는 고른 설정을 한 번 평가.
04번 결과(`evaluation_v3/`)와 웹이 쓰는 파일(`hybrid_weights.json`, `hybrid_scores_optimized.json`)은 읽기만 하고 덮어쓰지 않는다. 결과는 `evaluation_v3_2/`.

실행: Colab CPU, 위에서부터. 기존 Drive 경로(BASE, DATA, SRC) 그대로. 27개 대리 상품군 · 미국 Instacart 데이터 평가이며 실제 한국 편의점 구매 성과가 아니다.
""")

code("""
from pathlib import Path
import os, json, time, importlib.util
import numpy as np
import pandas as pd
from scipy import sparse
import matplotlib.pyplot as plt
from IPython.display import display

try:                                 # 'google' 패키지가 없으면 find_spec('google.colab') 자체가 오류
    IN_COLAB = importlib.util.find_spec('google.colab') is not None
except ModuleNotFoundError:
    IN_COLAB = False
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    ROOT = Path('/content/drive/MyDrive/2026_02_ROKEY/07_cobot2')
    DATA = ROOT/'instacart'; BASE = ROOT/'recommender'
else:   # 로컬: ROKEY_ROOT 아래 instacart/ · recommender/ (05번과 같음). 따로 있으면 ROKEY_DATA · ROKEY_BASE
    ROOT = Path(os.environ.get('ROKEY_ROOT', '.'))
    DATA = Path(os.environ.get('ROKEY_DATA', ROOT/'instacart')); BASE = Path(os.environ.get('ROKEY_BASE', ROOT/'recommender'))
VERSION = 'pattern_analysis_v3'; SRC = BASE/VERSION
EVAL = BASE/'evaluation_v3'          # 04번 결과: 읽기만 (일치 확인용)
LGBM = BASE/'lgbm_v1'                # 05번 결과: 읽기만 (비교 표)
OUT = Path(os.environ.get('ROKEY_OUT', BASE/'evaluation_v3_2'))
assert OUT.name != 'evaluation_v3' and OUT.resolve() != EVAL.resolve(), '04번 결과 폴더에는 쓰지 않음'
OUT.mkdir(parents=True, exist_ok=True)
PROTECTED = {'hybrid_weights.json', 'hybrid_scores_optimized.json', 'weight_search_results.csv', 'experiment_results.csv'}
def out_path(name):
    assert name not in PROTECTED, name
    return OUT/name

SEED = 42
MAX_CASES = int(os.environ['ROKEY_MAX_CASES']) if os.environ.get('ROKEY_MAX_CASES') else None   # None = 전체
LIFTS = [0, .25, .5, .75, 1.0]
BASE_LIFT = .5                       # 04번 값
N_BOOT = 1000; BOOT_SEED = 2026      # 케이스 단위 paired bootstrap
C_GRID = [0.001, 0.01, 0.1, 1, 10, 100]   # 로지스틱 정규화 강도 후보
print('ROOT:', ROOT, '| OUT:', OUT, '| MAX_CASES:', MAX_CASES)
""")

md("""
## 1. 03/04번 엔진 그대로 로드
입력 · 점수 · 정렬 코드는 04번 그대로다. 달라진 점: `LIFT_WEIGHT` 를 인자로 받아 `s_pairs · c_pairs · sm · cm` 을 다시 만들 수 있게 했고,
`prepare()` 가 후보 단위 근거(`s_ev`, `c_ev`: 그 후보에 S/C 근거가 있음)를 함께 돌려준다. `active` 는 04번과 같다 (`s_ev.any(1)`).
""")

code("""
meta = json.loads((SRC/'pattern_metadata.json').read_text())
ids = meta['item_ids']; idx = {x: i for i, x in enumerate(ids)}
aisle = meta['item_aisle']; names = pd.read_csv(SRC/'mapping_coverage.csv').set_index('id')['name'].to_dict()
R = sparse.load_npz(SRC/'repurchase_R.npz').tocsr()
users = np.load(SRC/'user_ids.npy', allow_pickle=False)
user_index = {int(u): i for i, u in enumerate(users)}
S = pd.read_csv(SRC/'same_aisle_scores.csv'); C = pd.read_csv(SRC/'cross_aisle_scores.csv')
assert R.shape == (len(users), len(ids)) and len(user_index) == len(users)
assert set(ids) == set(aisle) == set(names)
assert np.isfinite(R.data).all() and ((R.data >= 0) & (R.data <= 1)).all()
print('R shape:', R.shape, 'S pairs:', len(S), 'C pairs:', len(C))

MIN_COUNT = 200; S_SCOPE = 'aisles_1_5'; C_SCOPE = 'aisles_2_5'; WEIGHTS = (.4, .3, .3)
def pair_scores(df, scope, lift_weight):
    t = df[df.scope.eq(scope)].copy()
    assert not t.duplicated(['source', 'target']).any()
    t['valid'] = t.observed & t['count'].ge(MIN_COUNT)
    t['lift_scaled'] = 1 - 1/t.lift.clip(lower=1)
    t['score'] = (1 - lift_weight)*t.confidence + lift_weight*t.lift_scaled
    return {(r.source, r.target): float(r.score) for r in t.itertuples() if r.valid}

counts = np.load(SRC/'user_order_counts.npy', allow_pickle=False)
assert len(counts) == len(users) and counts.sum() > 0
pop = np.asarray(R.T @ counts).ravel()/counts.sum()
m = len(ids); id_order = np.argsort(np.array(ids)); tie_order = id_order[np.argsort(-pop[id_order], kind='stable')]

def build_mats(lift_weight):
    s_pairs = pair_scores(S, S_SCOPE, lift_weight); c_pairs = pair_scores(C, C_SCOPE, lift_weight)
    sm = np.zeros((m, m)); cm = sm.copy(); se = sm.copy(); ce = sm.copy()
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            if a == b: continue
            if aisle[a] == aisle[b] and (a, b) in s_pairs: sm[i, j] = s_pairs[a, b]; se[i, j] = 1
            if aisle[a] != aisle[b] and (aisle[a], aisle[b]) in c_pairs: cm[i, j] = c_pairs[aisle[a], aisle[b]]; ce[i, j] = 1
    return dict(sm=sm, cm=cm, se=se, ce=ce, n_s=len(s_pairs), n_c=len(c_pairs))

def prepare(frame, M):
    b = np.zeros((len(frame), m), bool)
    for i, items in enumerate(frame.basket): b[i, [idx[x] for x in items]] = True
    den = b.sum(1)[:, None]
    r = R[[user_index[int(u)] for u in frame.user_id]].toarray()
    s = (b @ M['sm'])/den; c = (b @ M['cm'])/den
    s_ev = ((b @ M['se']) > 0) & ~b; c_ev = ((b @ M['ce']) > 0) & ~b          # 후보 단위 근거
    active = np.column_stack([np.ones(len(b), bool), s_ev.any(1), c_ev.any(1)])   # 04번과 같은 요청 단위
    target = np.array([idx[x] for x in frame.target])
    return dict(b=b, r=r, s=s, c=c, s_ev=s_ev, c_ev=c_ev, active=active, target=target,
                repeat=r[np.arange(len(b)), target] > 0)

def scores(d, w, cold=False):
    a = d['active'].copy()
    if cold: a[:, 0] = False
    e = a*np.asarray(w); den = e.sum(1)
    e = np.divide(e, den[:, None], out=np.zeros_like(e, dtype=float), where=den[:, None] > 0)
    sc = d['r']*e[:, 0, None] + d['s']*e[:, 1, None] + d['c']*e[:, 2, None]
    sc[den == 0] = pop
    return sc

def top3(d, sc):
    sc = np.where(d['b'], -np.inf, sc)
    ranked = tie_order[np.argsort(-sc[:, tie_order], axis=1, kind='stable')[:, :3]]
    return np.where(np.take_along_axis(d['b'], ranked, axis=1), -1, ranked)

def top3_random_tie(d, sc, seed):
    # 같은 점수는 무작위 순서 (인기순 tie-break 를 뺀 참고용)
    sc = np.where(d['b'], -np.inf, sc)
    key = np.random.default_rng(seed).random(sc.shape)
    ranked = np.lexsort((key, -sc), axis=1)[:, :3]
    return np.where(np.take_along_axis(d['b'], ranked, axis=1), -1, ranked)

def metrics(d, pred, mask=None):
    if mask is None: mask = np.ones(len(pred), bool)
    pred = pred[mask]; target = d['target'][mask]
    if not len(pred): return dict(n=0, Hit1=np.nan, Hit3=np.nan, MRR3=np.nan, Coverage=np.nan)
    match = pred == target[:, None]
    return dict(n=len(pred), Hit1=match[:, 0].mean(), Hit3=match.any(1).mean(),
                MRR3=(match/np.arange(1, 4)).sum(1).mean(), Coverage=np.unique(pred[pred >= 0]).size/m)

def case_hits(d, pred):
    # 케이스마다 (Hit1, Hit3, RR3) — bootstrap 용
    match = pred == d['target'][:, None]
    return np.column_stack([match[:, 0], match.any(1), (match/np.arange(1, 4)).sum(1)]).astype(float)

GRID = [(a/10, b/10, (10 - a - b)/10) for a in range(11) for b in range(11 - a)]
def grid_search(d, cold=False):
    rows = [dict(R=w[0], S=w[1], C=w[2], **metrics(d, top3(d, scores(d, w, cold)))) for w in GRID]
    t = pd.DataFrame(rows).sort_values(['Hit3', 'MRR3', 'Hit1', 'R', 'S', 'C'], ascending=[False]*6).reset_index(drop=True)
    return t, tuple(float(x) for x in t.loc[0, ['R', 'S', 'C']])

def effective(w, cold):
    # cold 에서는 R 이 꺼지므로 실제로 쓰이는 S:C 비율로 표시 (S=C=0 이면 인기순)
    if not cold: return f'R{w[0]:g} S{w[1]:g} C{w[2]:g}'
    s, c = w[1], w[2]
    return '인기순 (S=C=0)' if s + c == 0 else f'S:C = {s/(s+c):.2f}:{c/(s+c):.2f}'

def boot_diff(h_a, h_b):
    # 케이스 단위 paired bootstrap: (a - b) 평균과 95% 구간, 열 = Hit1, Hit3, MRR3. seed 고정 → 모든 비교가 같은 재표본
    d = h_a - h_b; n = len(d); rng = np.random.default_rng(BOOT_SEED)
    means = np.empty((N_BOOT, d.shape[1]))
    for i in range(N_BOOT): means[i] = d[rng.integers(0, n, n)].mean(0)
    lo, hi = np.percentile(means, [2.5, 97.5], axis=0)
    return d.mean(0), lo, hi
""")

md("""
## 2. 평가 데이터 (04번과 같음)
마지막 주문에서 매핑된 상품군이 2개 이상인 주문, 상품군 하나를 무작위로 숨김 (SEED=42), 섞은 뒤 반으로 validation / test (고객당 주문 1건 → 고객 단위).
""")

code("""
mapping = pd.read_csv(SRC/'product_mapping.csv', usecols=['product_id', 'id'])
assert mapping.product_id.is_unique and mapping.id.isin(ids).all()
orders = pd.read_csv(DATA/'orders.csv', usecols=['order_id', 'user_id', 'eval_set'])
last = orders.loc[orders.eval_set.eq('train'), ['order_id', 'user_id']].copy()
assert last.user_id.is_unique and last.order_id.is_unique
train = pd.read_csv(DATA/'order_products__train.csv', usecols=['order_id', 'product_id'])
assert train.order_id.isin(last.order_id).all()
mapped = train.merge(mapping, on='product_id', validate='many_to_one').drop_duplicates(['order_id', 'id'])
groups = mapped.groupby('order_id').id.agg(lambda x: sorted(x))
eligible = last.merge(groups.rename('items'), left_on='order_id', right_index=True)
eligible = eligible[eligible['items'].map(len) >= 2].sort_values('user_id').reset_index(drop=True)
assert eligible.user_id.isin(users).all()
rng = np.random.default_rng(SEED)
eligible['target'] = [x[rng.integers(len(x))] for x in eligible['items']]
eligible['basket'] = [[i for i in x if i != t] for x, t in zip(eligible['items'], eligible.target)]
eligible = eligible.iloc[rng.permutation(len(eligible))].reset_index(drop=True)
if MAX_CASES is not None: eligible = eligible.head(MAX_CASES).copy()
assert len(eligible) >= 4
mid = len(eligible)//2
val = eligible.iloc[:mid].copy(); test = eligible.iloc[mid:].copy()
assert not set(val.user_id) & set(test.user_id)
print('eligible', len(eligible), '| validation', len(val), '| test', len(test))
""")

md("""
## 3. 04번과 일치 확인 (LIFT_WEIGHT = 0.5)
66개 그리드(validation)와 test 방식별 결과를 04번 저장 파일과 비교한다. 전체 실행(MAX_CASES=None)일 때만 비교하며, 다르면 멈춘다.
Lift-only proxy 는 이 노트북에서 쓰지 않아 비교에서 뺀다.
""")

code("""
M05 = build_mats(BASE_LIFT)
V = prepare(val, M05); T = prepare(test, M05)
search05, best05 = grid_search(V)
print('LIFT 0.5 validation 최적 (known):', best05, '| 유효 S:', M05['n_s'], '유효 C:', M05['n_c'])

methods04 = {'Random': None, 'Popularity': None, 'R': (1, 0, 0), 'S': (0, 1, 0), 'C': (0, 0, 1), 'R+S': (.5, .5, 0),
             'R+C': (.5, 0, .5), 'S+C': (0, .5, .5), 'R+S+C': WEIGHTS, 'Optimized Hybrid': best05}
rows = []
for cold in [False, True]:
    for name, w in methods04.items():
        if name == 'Random': sc = np.random.default_rng(SEED + 1).random(T['b'].shape)
        elif name == 'Popularity': sc = np.broadcast_to(pop, T['b'].shape)
        else: sc = scores(T, w, cold)
        rows.append(dict(scenario='cold_simulated' if cold else 'known', method=name, **metrics(T, top3(T, sc))))
now04 = pd.DataFrame(rows)

check = {'compared': False}
ws, er = EVAL/'weight_search_results.csv', EVAL/'experiment_results.csv'
if MAX_CASES is None and ws.exists() and er.exists():
    old = pd.read_csv(ws)
    j = old.merge(search05, on=['R', 'S', 'C'], suffixes=('_04', '_now'))
    g_diff = max(float((j[f'{k}_04'] - j[f'{k}_now']).abs().max()) for k in ['Hit1', 'Hit3', 'MRR3'])
    same_order = old[['R', 'S', 'C']].round(9).reset_index(drop=True).equals(search05[['R', 'S', 'C']].round(9))
    e = pd.read_csv(er).merge(now04, on=['scenario', 'method'], suffixes=('_04', '_now'))
    e_diff = max(float((e[f'{k}_04'] - e[f'{k}_now']).abs().max()) for k in ['Hit1', 'Hit3', 'MRR3'])
    check = dict(compared=True, weight_search_rows=len(j), weight_search_max_abs_diff=g_diff,
                 weight_search_same_order=bool(same_order), experiment_rows=len(e), experiment_max_abs_diff=e_diff,
                 n_val=len(val), n_test=len(test))
    print(json.dumps(check, ensure_ascii=False, indent=1))
    display(e[['scenario', 'method', 'Hit3_04', 'Hit3_now', 'MRR3_04', 'MRR3_now']].round(6))
    assert len(j) == 66 and g_diff < 1e-12 and same_order, '04번 weight_search_results 와 다름'
    assert len(e) == 2*len(methods04) and e_diff < 1e-12, '04번 experiment_results 와 다름'
    print('04번과 일치 ✓')
else:
    print('04번 비교 건너뜀 (MAX_CASES 지정 또는 04번 결과 파일 없음)')
""")

md("""
## 4. 실험 A — LIFT_WEIGHT 민감도
값마다 `s_pairs · c_pairs · sm · cm` 을 다시 만들고 66개 R/S/C 그리드를 validation 에서 다시 고른다. test 는 고른 조합만 한 번.
- **known**: known validation 으로 고름
- **cold (주 결과)**: R 을 숨긴 validation 으로 따로 고름 (R 가중치는 쓰이지 않으므로 `effective` 에 실제 S:C 비율 표시)
- **cold 기존 방식**: known 에서 고른 가중치를 그대로 쓰고 R 만 끔 (04번 방식. R=1 이면 모든 요청이 인기순)

Δ = LIFT 0.5 대비 test 차이, [ ] = 케이스 단위 paired bootstrap 95% 구간 (같은 test 케이스).
""")

code("""
A_rows, A_hits, A_search = [], {}, []
t0 = time.time()
for lw in LIFTS:
    M = M05 if lw == BASE_LIFT else build_mats(lw)
    Vl = V if lw == BASE_LIFT else prepare(val, M); Tl = T if lw == BASE_LIFT else prepare(test, M)
    sk, bk = (search05, best05) if lw == BASE_LIFT else grid_search(Vl)
    sc_, bc = grid_search(Vl, cold=True)
    reuse_val = metrics(Vl, top3(Vl, scores(Vl, bk, True)))
    for scen, cold, w, val_m in [('known', False, bk, sk.loc[0]), ('cold', True, bc, sc_.loc[0]), ('cold_reuse', True, bk, reuse_val)]:
        pred = top3(Tl, scores(Tl, w, cold)); A_hits[(lw, scen)] = case_hits(Tl, pred); tm = metrics(Tl, pred)
        A_rows.append(dict(LIFT_WEIGHT=lw, scenario=scen, R=w[0], S=w[1], C=w[2], effective=effective(w, cold),
                           val_Hit3=float(val_m['Hit3']), val_MRR3=float(val_m['MRR3']),
                           test_Hit1=tm['Hit1'], test_Hit3=tm['Hit3'], test_MRR3=tm['MRR3'], n_S=M['n_s'], n_C=M['n_c']))
    A_search += [sk.assign(LIFT_WEIGHT=lw, scenario='known'), sc_.assign(LIFT_WEIGHT=lw, scenario='cold')]
A = pd.DataFrame(A_rows)
for k in ['Hit1', 'Hit3', 'MRR3']: A[f'd_{k}'] = np.nan; A[f'd_{k}_lo'] = np.nan; A[f'd_{k}_hi'] = np.nan
for i, r in A.iterrows():
    mean, lo, hi = boot_diff(A_hits[(r.LIFT_WEIGHT, r.scenario)], A_hits[(BASE_LIFT, r.scenario)])
    for j, k in enumerate(['Hit1', 'Hit3', 'MRR3']): A.loc[i, [f'd_{k}', f'd_{k}_lo', f'd_{k}_hi']] = mean[j], lo[j], hi[j]
A['Hit3_구간이_0_밖'] = (A.d_Hit3_lo > 0) | (A.d_Hit3_hi < 0)
print(f'실험 A {time.time() - t0:.0f}초')

def ci(m_, lo, hi, scale=100):
    return f'{m_*scale:+.2f} [{lo*scale:+.2f}, {hi*scale:+.2f}]'
SCEN_NAME = {'known': 'known', 'cold': 'cold (cold 전용 그리드, 주 결과)', 'cold_reuse': 'cold 기존 방식 (known 가중치 재사용)'}
for scen, g in A.groupby('scenario', sort=False):
    print(SCEN_NAME[scen])
    display(pd.DataFrame({'LIFT_WEIGHT': g.LIFT_WEIGHT, '고른 (R, S, C)': [f'({r.R:g}, {r.S:g}, {r.C:g})' for r in g.itertuples()],
                          '실제 쓰인 가중치': g.effective, 'val Hit@3': (g.val_Hit3*100).round(2),
                          'test Hit1': (g.test_Hit1*100).round(2), 'test Hit3': (g.test_Hit3*100).round(2),
                          'test MRR3': (g.test_MRR3*100).round(2),
                          'ΔHit3 vs 0.5 (%p)': [ci(r.d_Hit3, r.d_Hit3_lo, r.d_Hit3_hi) for r in g.itertuples()]}).reset_index(drop=True))

# 실험 A 최고 LIFT: 시나리오마다 validation Hit@3 → MRR@3 (동률이면 지금 값 0.5 유지)
A_best = {}
for scen in ['known', 'cold']:
    g = A[A.scenario.eq(scen)].assign(is_base=lambda x: x.LIFT_WEIGHT.eq(BASE_LIFT))
    A_best[scen] = float(g.sort_values(['val_Hit3', 'val_MRR3', 'is_base'], ascending=False).iloc[0].LIFT_WEIGHT)
print('validation 기준 최고 LIFT_WEIGHT:', A_best)
""")

md("""
## 5. 실험 B — 로지스틱 회귀로 가중치 학습
후보 단위 데이터: 케이스마다 장바구니에 없는 상품군이 후보, 숨긴 정답이면 1. LIFT_WEIGHT 는 04번 값 0.5 (지금 엔진).
- 모델 1: `r, s, c` / 모델 2: `+ s_ev, c_ev (후보 단위 근거 플래그), popularity`
- cold 모델은 R 이 없으므로 `r` 을 빼고 따로 학습 (R 을 숨긴 validation)
- 특징 표준화. 정규화 강도 C 는 validation 을 고객 단위 80/20 으로 나눠 20% 의 Hit@3 → MRR@3 로 고르고, validation 전체로 다시 학습
- test: 점수(확률과 순서가 같은 결정 함수) 순 Top3, 동점은 04번처럼 인기순
""")

code("""
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LOGIT = {'logit_rsc': ['r', 's', 'c'], 'logit_plus': ['r', 's', 'c', 's_ev', 'c_ev', 'pop']}
LOGIT_NAME = {'logit_rsc': '로지스틱 (r, s, c)', 'logit_plus': '로지스틱 (+ 근거 플래그, 인기도)'}

def feats_for(name, cold):
    return [f for f in LOGIT[name] if not (cold and f == 'r')]

def cand_table(d, feats):
    mask = ~d['b']                                        # 후보 = 장바구니에 없는 상품군
    cols = {'r': d['r'], 's': d['s'], 'c': d['c'], 's_ev': d['s_ev'], 'c_ev': d['c_ev'], 'pop': np.broadcast_to(pop, d['b'].shape)}
    X = np.column_stack([np.asarray(cols[f], dtype=float)[mask] for f in feats])
    y = (np.arange(m)[None, :] == d['target'][:, None])[mask].astype(int)
    return X, y, mask

def fit_logit(d, feats, c_val):
    X, y, _ = cand_table(d, feats)
    scaler = StandardScaler().fit(X)
    lr = LogisticRegression(C=c_val, max_iter=2000).fit(scaler.transform(X), y)
    return scaler, lr

def logit_scores(d, feats, model):
    scaler, lr = model
    X, _, mask = cand_table(d, feats)
    out = np.full(d['b'].shape, -np.inf); out[mask] = lr.decision_function(scaler.transform(X))
    return out

def subset(d, rows):
    return {k: v[rows] for k, v in d.items()}

# validation 을 고객 단위 80/20 (고객당 케이스 1건)
perm = np.random.default_rng(SEED + 7).permutation(len(val))
fit_rows, sel_rows = np.sort(perm[:int(len(val)*.8)]), np.sort(perm[int(len(val)*.8):])
assert not set(val.user_id.iloc[fit_rows]) & set(val.user_id.iloc[sel_rows])
V_fit, V_sel = subset(V, fit_rows), subset(V, sel_rows)

B_sel, B_coef, B_hits, B_test, B_models = [], [], {}, [], {}
t0 = time.time()
for scen, cold in [('known', False), ('cold', True)]:
    for name in LOGIT:
        feats = feats_for(name, cold)
        for c_val in C_GRID:
            mtr = metrics(V_sel, top3(V_sel, logit_scores(V_sel, feats, fit_logit(V_fit, feats, c_val))))
            B_sel.append(dict(scenario=scen, model=name, C=c_val, **{f'val20_{k}': mtr[k] for k in ['Hit1', 'Hit3', 'MRR3']}))
        sel = pd.DataFrame([r for r in B_sel if r['scenario'] == scen and r['model'] == name])
        c_best = float(sel.sort_values(['val20_Hit3', 'val20_MRR3', 'C'], ascending=[False, False, True]).iloc[0].C)
        model = fit_logit(V, feats, c_best); B_models[(scen, name)] = (feats, model)
        pred = top3(T, logit_scores(T, feats, model)); B_hits[(scen, name)] = case_hits(T, pred)
        B_test.append(dict(scenario=scen, model=name, C=c_best, **metrics(T, pred)))
        scaler, lr = model
        raw = lr.coef_[0]/scaler.scale_                      # 원래 단위 계수 (그리드 가중치와 같은 단위)
        rsc = [f for f in ['r', 's', 'c'] if f in feats]
        tot = sum(abs(raw[feats.index(f)]) for f in rsc)
        for k, f in enumerate(feats):
            B_coef.append(dict(scenario=scen, model=name, C=c_best, feature=f, coef_std=lr.coef_[0][k], coef_raw=raw[k],
                               rsc_weight=(raw[k]/tot if f in rsc and tot > 0 else np.nan)))
B_sel, B_coef, B_test = pd.DataFrame(B_sel), pd.DataFrame(B_coef), pd.DataFrame(B_test)
print(f'실험 B {time.time() - t0:.0f}초')
print('C 선택 (validation 20%):'); display(B_sel.round(4))
print('학습된 계수 — coef_std: 표준화 특징 1 표준편차당, rsc_weight: 원래 단위 r·s·c 계수를 절댓값 합 1로 (그리드 (R, S, C) 와 비교)')
display(B_coef.round(4))
print('그리드 최적 (LIFT 0.5): known', best05, '| cold', A.loc[A.scenario.eq('cold') & A.LIFT_WEIGHT.eq(BASE_LIFT), 'effective'].iloc[0])
""")

md("""
## 6. 비교 (test, 한 번) — 그리드 최적 (LIFT 0.5) 대비 차이와 95% 구간
- **R만 (인기순 tie-break 포함)**: 04번 'R' — R 이 같은(대부분 0) 후보는 인기순. **R만 (순수)**: 같은 R 을 무작위 순서로 (참고: 인기도 기여 확인)
- cold 의 기준은 cold 전용 그리드 (LIFT 0.5). 기존 방식(known 가중치 재사용 = 인기순)은 옆에 같이
- LightGBM 은 05번 `lgbm_results.csv` 숫자만 가져옴 (케이스별 예측이 없어 구간 없음). 같은 test 인지 n · 인기순 · R 숫자로 확인
""")

code("""
REF = {'known': A_hits[(BASE_LIFT, 'known')], 'cold': A_hits[(BASE_LIFT, 'cold')]}
pop_sc = np.broadcast_to(pop, T['b'].shape)
def from_hits(h):
    return dict(n=len(h), Hit1=h[:, 0].mean(), Hit3=h[:, 1].mean(), MRR3=h[:, 2].mean())

entries = {'known': [], 'cold': []}
for scen, cold in [('known', False), ('cold', True)]:
    E = entries[scen]
    E.append(('인기순', case_hits(T, top3(T, pop_sc))))
    E.append(('R만 (인기순 tie-break 포함)' + (' — cold 에선 R 이 없어 = 인기순' if cold else ''), case_hits(T, top3(T, scores(T, (1, 0, 0), cold)))))
    if not cold:
        E.append(('R만 (순수, 무작위 tie-break) — 참고', case_hits(T, top3_random_tie(T, T['r'], SEED + 2))))
    E.append((f'그리드 최적 (LIFT 0.5{", cold 전용" if cold else ""}) — 기준', REF[scen]))
    if cold:
        E.append(('그리드 (LIFT 0.5, 기존 방식: known 가중치 재사용)', A_hits[(BASE_LIFT, 'cold_reuse')]))
    E.append((f'그리드 최적 (실험 A 최고: LIFT {A_best[scen]:g})', A_hits[(A_best[scen], scen)]))
    for name in LOGIT: E.append((LOGIT_NAME[name], B_hits[(scen, name)]))

rows = []
for scen, E in entries.items():
    for method, h in E:
        mean, lo, hi = boot_diff(h, REF[scen])
        row = dict(scenario=scen, method=method, **from_hits(h))
        for j, k in enumerate(['Hit1', 'Hit3', 'MRR3']): row.update({f'd_{k}': mean[j], f'd_{k}_lo': lo[j], f'd_{k}_hi': hi[j]})
        row['구간이_0_밖'] = bool((lo[1] > 0) or (hi[1] < 0) or (lo[2] > 0) or (hi[2] < 0)) and '기준' not in method
        rows.append(row)

# LightGBM (05번): 같은 test 인지 확인
lg_path = LGBM/'lgbm_results.csv'; lgbm_same = None
if lg_path.exists():
    lg = pd.read_csv(lg_path)
    def lg_val(scen, method):
        x = lg[lg.scenario.eq(scen) & lg.method.eq(method)]
        return None if x.empty else x.iloc[0]
    mine = {(r['scenario'], r['method']): r for r in rows}
    p_k, r_k = lg_val('known', 'Popularity'), lg_val('known', 'R')
    lgbm_same = bool(p_k is not None and r_k is not None and int(p_k.n) == len(test)
                     and abs(p_k.Hit3 - mine[('known', '인기순')]['Hit3']) < 1e-9
                     and abs(r_k.Hit3 - mine[('known', 'R만 (인기순 tie-break 포함)')]['Hit3']) < 1e-9)
    tag = '같은 test' if lgbm_same else '다른 test'
    for scen, lg_scen, methods in [('known', 'known', ['LGBM full', 'LGBM no-time']), ('cold', 'cold_simulated', ['LGBM cold'])]:
        for meth in methods:
            x = lg_val(lg_scen, meth)
            if x is not None:
                rows.append(dict(scenario=scen, method=f'LightGBM {meth[5:]} (05번, {tag}, 구간 없음)', n=int(x.n),
                                 Hit1=x.Hit1, Hit3=x.Hit3, MRR3=x.MRR3, 구간이_0_밖=False))
comp = pd.DataFrame(rows)

def show(scen):
    g = comp[comp.scenario.eq(scen)]
    return pd.DataFrame({'방식': g.method, 'Hit@1': (g.Hit1*100).round(2), 'Hit@3': (g.Hit3*100).round(2), 'MRR@3': (g.MRR3*100).round(2),
                         'ΔHit@1 %p [95%]': [ci(r.d_Hit1, r.d_Hit1_lo, r.d_Hit1_hi) if pd.notna(r.get('d_Hit1')) else '-' for _, r in g.iterrows()],
                         'ΔHit@3 %p [95%]': [ci(r.d_Hit3, r.d_Hit3_lo, r.d_Hit3_hi) if pd.notna(r.get('d_Hit3')) else '-' for _, r in g.iterrows()],
                         'ΔMRR@3 %p [95%]': [ci(r.d_MRR3, r.d_MRR3_lo, r.d_MRR3_hi) if pd.notna(r.get('d_MRR3')) else '-' for _, r in g.iterrows()]}).reset_index(drop=True)
print(f'test {len(test)}건 · bootstrap {N_BOOT}회 (케이스 단위 paired) · Δ = 방식 − 그리드 최적 (LIFT 0.5)')
print('known'); display(show('known'))
print('cold (R 숨김)'); display(show('cold'))
""")

md("""
## 7. 저장 · 그림
`evaluation_v3_2/` 에만 저장. 04번 파일과 웹 파일은 건드리지 않는다.
""")

code("""
A.to_csv(out_path('lift_sensitivity.csv'), index=False)
pd.concat(A_search).to_csv(out_path('lift_grid_search.csv'), index=False)
B_sel.to_csv(out_path('logit_C_selection.csv'), index=False)
B_coef.to_csv(out_path('logit_coefficients.csv'), index=False)
B_test.to_csv(out_path('logit_test_results.csv'), index=False)
comp.to_csv(out_path('comparison_test.csv'), index=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, scen, title in [(axes[0], 'known', 'known'), (axes[1], 'cold', 'cold (cold-only grid)')]:   # 그림 글자는 영어 (Colab 기본 글꼴에 한글 없음)
    g = A[A.scenario.eq(scen)]
    ax.errorbar(g.LIFT_WEIGHT, g.test_Hit3*100, yerr=[(g.d_Hit3 - g.d_Hit3_lo)*100, (g.d_Hit3_hi - g.d_Hit3)*100],
                marker='o', capsize=4, color='#257de0')
    ax.set_xlabel('LIFT_WEIGHT'); ax.set_ylabel('test Hit@3 (%)'); ax.set_title(f'{title}: bars = 95% CI of difference vs LIFT 0.5', fontsize=10)
    ax.set_xticks(LIFTS); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(out_path('lift_sensitivity.png'), dpi=150); plt.show()

meta_out = dict(seed=SEED, max_cases=MAX_CASES, n_val=len(val), n_test=len(test), lifts=LIFTS, base_lift=BASE_LIFT,
                n_boot=N_BOOT, boot_seed=BOOT_SEED, c_grid=C_GRID, check_vs_04=check, best_lift_by_val=A_best,
                lgbm_same_test=lgbm_same, logit_lift_weight=BASE_LIFT,
                note='27개 대리 상품군 · 미국 Instacart 데이터. 실제 한국 편의점 구매 성과 아님')
out_path('metadata_04_2.json').write_text(json.dumps(meta_out, ensure_ascii=False, indent=2, default=float))
print('저장:', OUT); print(sorted(x.name for x in OUT.iterdir()))
""")

md("""
## 8. 결론 (자동)
규칙: 구간 = 케이스 단위 paired bootstrap 95%. Hit@3 또는 MRR@3 구간이 0 을 넘으면(0 을 포함하지 않으면) 차이 있음.
""")

code("""
lines = []
def crossed(r):
    # Hit@3 · MRR@3 중 95% 구간이 0 을 포함하지 않는 지표 → ['MRR@3 +0.26%p [+0.15, +0.38]', ...]
    out = []
    for k, label in [('Hit3', 'Hit@3'), ('MRR3', 'MRR@3')]:
        mean, lo, hi = r[f'd_{k}'], r[f'd_{k}_lo'], r[f'd_{k}_hi']
        if pd.notna(mean) and (lo > 0 or hi < 0):
            out.append(f"{label} {mean*100:+.2f}%p [{lo*100:+.2f}, {hi*100:+.2f}]")
    return out

# (1) LIFT_WEIGHT 민감도 (LIFT 0.5 대비, 고른 가중치로 test)
parts = []
for scen in ['known', 'cold']:
    g = A[A.scenario.eq(scen) & A.LIFT_WEIGHT.ne(BASE_LIFT)]
    hits = [(r.LIFT_WEIGHT, crossed(r)) for _, r in g.iterrows()]
    hits = [(lw, c) for lw, c in hits if c]
    ga = A[A.scenario.eq(scen)]
    rng_txt = f'test Hit@3 {ga.test_Hit3.min()*100:.2f}~{ga.test_Hit3.max()*100:.2f}%'
    changed = ga.effective.nunique() > 1
    parts.append(f"{scen}: " + (('구간이 갈림 — ' + ', '.join(f"LIFT {lw:g}: {'; '.join(c)}" for lw, c in hits)) if hits
                                else f"민감하지 않음 ({rng_txt}, Hit@3 · MRR@3 구간 모두 0 포함)")
                 + (', 고른 가중치는 LIFT 마다 다름' if changed else ', 고른 가중치는 모든 LIFT 에서 같음'))
lines.append('(1) LIFT_WEIGHT 민감도 — ' + ' / '.join(parts))

# (2) 로지스틱 가중치 방향 (known 모델 1: r, s, c 원래 단위 계수, 절댓값 합 1). 규칙: r 이 가장 크면 그리드와 같은 방향
cf = B_coef[B_coef.scenario.eq('known') & B_coef.model.eq('logit_rsc')].set_index('feature')
w_ = cf.rsc_weight
g_txt = f'그리드 (R={best05[0]:g}, S={best05[1]:g}, C={best05[2]:g})'
grid_top = ['r', 's', 'c'][int(np.argmax(best05))]
same_dir = bool(w_.idxmax() == grid_top and w_[grid_top] > 0)
lr_row = comp[comp.scenario.eq('known') & comp.method.eq(LOGIT_NAME['logit_rsc'])].iloc[0]
lines.append(f"(2) 로지스틱 가중치 — r {w_['r']:+.2f}, s {w_['s']:+.2f}, c {w_['c']:+.2f} (원래 단위, |합| 1): "
             + (f"{g_txt} 과 같은 방향 ({grid_top} 이 가장 큼)" if same_dir else f"{g_txt} 과 다른 방향 (가장 큰 계수가 {w_.idxmax()})")
             + (f", 다만 s+c 가 {w_['s'] + w_['c']:+.2f} 로 0 이 아님" if same_dir and grid_top == 'r' and w_['s'] + w_['c'] > .1 else '')
             + f". 이 가중치의 test ΔHit@3 {lr_row.d_Hit3*100:+.2f}%p [{lr_row.d_Hit3_lo*100:+.2f}, {lr_row.d_Hit3_hi*100:+.2f}]")

# (3) 그리드 최적 (LIFT 0.5) 대비 차이 (실험 A 최고 · 로지스틱 2개만. 인기순 · R만 · 기존 방식은 참고)
cand = comp[comp.d_Hit3.notna() & (comp.method.str.startswith('그리드 최적 (실험 A') | comp.method.str.startswith('로지스틱'))]
found = [(r, crossed(r)) for _, r in cand.iterrows()]
found = [(r, c) for r, c in found if c]
if found:
    lines.append('(3) 그리드 최적 (LIFT 0.5) 대비 구간을 넘은 것: ' + '; '.join(
        f"{r.scenario} {r.method} — {', '.join(c)}" for r, c in found)
        + '. 나머지는 차이 없음 (LightGBM 은 구간 없음이라 판단에서 뺌)')
else:
    lines.append('(3) 차이 없음 — 실험 A 최고 LIFT · 로지스틱 두 모델 모두 그리드 최적 (LIFT 0.5) 대비 Hit@3 · MRR@3 95% 구간이 0 을 포함 (LightGBM 은 구간 없음이라 판단에서 뺌)')
lines.append('한계: 27개 대리 상품군 · 미국 Instacart 마지막 주문으로 만든 오프라인 평가이며, 실제 한국 편의점 손님 구매 성과가 아님'
             + (f' (빠른 점검: MAX_CASES={MAX_CASES})' if MAX_CASES else ''))
print('\\n'.join(lines))
_ = out_path('conclusions.txt').write_text('\\n'.join(lines) + '\\n')
""")


def build():
    nb = new_notebook(cells=CELLS, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                             "language_info": {"name": "python"}})
    nbformat.write(nb, NB)
    return nb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", metavar="OUT_IPYNB", help="만든 뒤 실행해서 결과 노트북을 이 경로로 저장")
    args = ap.parse_args()
    nb = build()
    print("만듦:", NB, f"({len(CELLS)}칸)")
    if args.run:
        from nbclient import NotebookClient
        # 커널은 지금 python 과 같은 venv 를 쓰도록 PATH 앞에
        os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
        NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": HERE}}).execute()
        nbformat.write(nb, args.run)
        print("실행 결과:", args.run)


if __name__ == "__main__":
    main()
