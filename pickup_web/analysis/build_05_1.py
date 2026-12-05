#!/usr/bin/env python3
"""05_1_Feature_Direction.ipynb 만들기 (출력 없는 깨끗한 노트북)

    python3 analysis/build_05_1.py                 # → analysis/05_1_Feature_Direction.ipynb
    python3 analysis/build_05_1.py --run OUT.ipynb  # 만들고 바로 실행해서 OUT.ipynb 로 (로컬 점검용, nbclient · lightgbm 필요)

로컬 실행 환경 변수 (Colab 에서는 쓰지 않음, 기존 Drive 경로 그대로):
  ROKEY_ROOT (instacart/, recommender/ 가 있는 폴더) 또는 ROKEY_DATA · ROKEY_BASE 따로,
  ROKEY_OUT (결과 폴더, 기본 recommender/lgbm_v1_direction), ROKEY_MAX_CASES (빠른 점검),
  ROKEY_SHAP_FULL=1 (참고: test 전체로도 SHAP 순위를 계산해 5,000 표본과 비교)
"""
import argparse
import os
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "05_1_Feature_Direction.ipynb")

CELLS = []


def md(s):
    CELLS.append(new_markdown_cell(s.strip("\n")))


def code(s):
    CELLS.append(new_code_cell(s.strip("\n")))


md(r"""
# 05_1. LightGBM 특징 방향 — last_gap · R · days_since · due_ratio 는 점수를 어느 쪽으로 움직이나
**배경:** 05번 `LGBM full` 의 gain 중요도는 last_gap 37.3%, R 28.3%, days_since 9.0% 순이었다. gain 은 "얼마나 많이 쓰였나"만 알려주고 방향은 알려주지 않는다.
이 노트북은 대상 특징이 **클수록 점수를 올리는지 / 작을수록 올리는지 / 중간에서 꺾이는지**를 세 가지로 본다.

1. **데이터에서 직접** (모델 없이): test 후보 줄에서 특징 구간별 정답(y=1) 비율
2. **부분 의존도(PDP) + ICE**: 특징 값만 바꿔 가며 모델 점수 변화
3. **SHAP** (`pred_contrib=True`, LightGBM 내장 TreeSHAP): 줄별 · 특징별 기여도

대상: `last_gap`, `R`, `days_since`, `due_ratio` (+ 참고 `mean_interval`, `popularity`). 모델은 05번이 저장한 `lgbm_v1/model_full.txt` 를 **읽기만** 한다 (없으면 같은 SEED · PARAMS 로 다시 학습).
평가 데이터 · 나누기는 05번과 같다 (SEED=42, test 38,391건). 먼저 05번 test Hit@3 · MRR@3 이 재현되는지 확인한다.
결과는 `recommender/lgbm_v1_direction/` (05번 `lgbm_v1/` 파일은 덮어쓰지 않음). 그래프 글자는 영어.

실행: Colab CPU, 위에서부터. Drive 경로는 04 · 05번과 같다. prior 3,200만 줄 읽기가 대부분이라 약 5~15분.
""")

code(r"""
# LightGBM 이 없으면 설치 (Colab 에는 보통 있음). 05번은 4.6.0 으로 학습
import importlib.util, subprocess, sys
if importlib.util.find_spec('lightgbm') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'lightgbm'], check=True)
import lightgbm as lgb
print('lightgbm', lgb.__version__)
""")

code(r"""
from pathlib import Path
import os, json, time
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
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
else:   # 로컬: ROKEY_ROOT 아래 instacart/ · recommender/. 따로 있으면 ROKEY_DATA · ROKEY_BASE
    ROOT = Path(os.environ.get('ROKEY_ROOT', '.'))
    DATA = Path(os.environ.get('ROKEY_DATA', ROOT/'instacart')); BASE = Path(os.environ.get('ROKEY_BASE', ROOT/'recommender'))
VERSION = 'pattern_analysis_v3'; SRC = BASE/VERSION
EVAL = BASE/'evaluation_v3'          # 04번 결과: 읽기만
LGBM = BASE/'lgbm_v1'                # 05번 결과 · 모델: 읽기만
OUT = Path(os.environ.get('ROKEY_OUT', BASE/'lgbm_v1_direction'))
assert OUT.resolve() not in (LGBM.resolve(), EVAL.resolve()), '05 · 04번 결과 폴더에는 쓰지 않음'
OUT.mkdir(parents=True, exist_ok=True)
def out_path(name):
    assert not name.startswith('model_') and not name.startswith('lgbm_'), name   # 05번 파일 이름과 겹치지 않게
    return OUT/name

SEED = 42                            # 05번과 같음 (target 고르기 · 나누기)
MAX_CASES = int(os.environ['ROKEY_MAX_CASES']) if os.environ.get('ROKEY_MAX_CASES') else None   # None = 전체
SAMPLE_SEED = 2026; N_SAMPLE = 5000; N_ICE = 50     # PDP · ICE · SHAP 표본 (test 사례 단위)
SHAP_FULL = os.environ.get('ROKEY_SHAP_FULL') == '1' # 참고용: test 전체 SHAP 순위 (Colab 기본 끔)
TARGETS = ['last_gap', 'R', 'days_since', 'due_ratio', 'mean_interval', 'popularity']
COLOR_BY = dict(last_gap='mean_interval', R='n_prior_orders', days_since='last_gap',
                due_ratio='mean_interval', mean_interval='cnt', popularity='R')
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': .6, 'axes.axisbelow': True})
INK, MARK, NAN_C = '#2b2b2b', '#2a6fdb', '#9a9a9a'
print('ROOT:', ROOT, '| OUT:', OUT, '| MAX_CASES:', MAX_CASES, '| SHAP_FULL:', SHAP_FULL)
""")

md(r"""
## 1. 03 · 04 · 05번 엔진 그대로
아래 세 칸(행렬 · 평가 데이터 · 이력 특징)은 05번 코드와 같다. test 특징만 만든다 (모델은 이미 학습돼 있음).
""")

code(r"""
meta = json.loads((SRC/'pattern_metadata.json').read_text())
ids = meta['item_ids']; idx = {x: i for i, x in enumerate(ids)}; m = len(ids)
aisle = meta['item_aisle']; names = pd.read_csv(SRC/'mapping_coverage.csv').set_index('id')['name'].to_dict()
R = sparse.load_npz(SRC/'repurchase_R.npz').tocsr()
users = np.load(SRC/'user_ids.npy', allow_pickle=False)
user_index = {int(u): i for i, u in enumerate(users)}
S = pd.read_csv(SRC/'same_aisle_scores.csv'); C = pd.read_csv(SRC/'cross_aisle_scores.csv')
assert R.shape == (len(users), m)

MIN_COUNT = 200; S_SCOPE = 'aisles_1_5'; C_SCOPE = 'aisles_2_5'; LIFT_WEIGHT = .5
def pair_scores(df, scope):
    t = df[df.scope.eq(scope)].copy()
    t['valid'] = t.observed & t['count'].ge(MIN_COUNT)
    t['lift_scaled'] = 1 - 1/t.lift.clip(lower=1)
    t['score'] = (1-LIFT_WEIGHT)*t.confidence + LIFT_WEIGHT*t.lift_scaled
    return {(r.source, r.target): float(r.score) for r in t.itertuples() if r.valid}
s_pairs = pair_scores(S, S_SCOPE); c_pairs = pair_scores(C, C_SCOPE)
counts = np.load(SRC/'user_order_counts.npy', allow_pickle=False)
pop = np.asarray(R.T @ counts).ravel()/counts.sum()

id_order = np.argsort(np.array(ids)); tie_order = id_order[np.argsort(-pop[id_order], kind='stable')]
sm = np.zeros((m, m)); cm = sm.copy(); se = sm.copy(); ce = sm.copy(); lv = sm.copy(); same = sm.copy()
lift_lookup = {(r.source, r.target): r.lift for r in C[C.scope.eq(C_SCOPE) & C.observed & C['count'].ge(MIN_COUNT)].itertuples()}
for i, a in enumerate(ids):
    for j, b in enumerate(ids):
        if a == b: continue
        if aisle[a] == aisle[b]:
            same[i, j] = 1
            if (a, b) in s_pairs: sm[i, j] = s_pairs[a, b]; se[i, j] = 1
        else:
            if (aisle[a], aisle[b]) in c_pairs: cm[i, j] = c_pairs[aisle[a], aisle[b]]; ce[i, j] = 1
            lv[i, j] = lift_lookup.get((aisle[a], aisle[b]), 0)
print('상품군', m, '| 유효 S', len(s_pairs), '| 유효 C', len(c_pairs))
""")

code(r"""
mapping = pd.read_csv(SRC/'product_mapping.csv', usecols=['product_id', 'id'])
orders = pd.read_csv(DATA/'orders.csv', usecols=['order_id', 'user_id', 'eval_set', 'order_number',
                                                 'order_dow', 'order_hour_of_day', 'days_since_prior_order'])
last = orders.loc[orders.eval_set.eq('train'), ['order_id', 'user_id']].copy()
train = pd.read_csv(DATA/'order_products__train.csv', usecols=['order_id', 'product_id'])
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
mid = len(eligible)//2
val = eligible.iloc[:mid].copy(); test = eligible.iloc[mid:].copy()
assert not set(val.user_id) & set(test.user_id)
print('eligible', len(eligible), '| validation', len(val), '| test', len(test))

def prepare(frame):
    b = np.zeros((len(frame), m), bool)
    for i, items in enumerate(frame.basket): b[i, [idx[x] for x in items]] = True
    den = b.sum(1)[:, None]
    r = R[[user_index[int(u)] for u in frame.user_id]].toarray()
    s = (b @ sm)/den; c = (b @ cm)/den
    target = np.array([idx[x] for x in frame.target])
    return dict(b=b, r=r, s=s, c=c, target=target, repeat=r[np.arange(len(b)), target] > 0)

def top3(d, sc):
    sc = np.where(d['b'], -np.inf, sc)
    ranked = tie_order[np.argsort(-sc[:, tie_order], axis=1, kind='stable')[:, :3]]
    return np.where(np.take_along_axis(d['b'], ranked, axis=1), -1, ranked)

def metrics(d, pred):
    match = pred == d['target'][:, None]
    return dict(n=len(pred), Hit1=match[:, 0].mean(), Hit3=match.any(1).mean(), MRR3=(match/np.arange(1, 4)).sum(1).mean())

T = prepare(test)
""")

code(r"""
t0 = time.time()
need = set(eligible.user_id.astype(int))
o = orders[orders.user_id.isin(need)].sort_values(['user_id', 'order_number']).copy()
o['dsp'] = o.days_since_prior_order.fillna(0)
o['cum_days'] = o.groupby('user_id').dsp.cumsum()
prior_orders = o[o.eval_set.eq('prior')][['order_id', 'user_id', 'order_number', 'cum_days']]
tr = o[o.eval_set.eq('train')].set_index('user_id')[['order_number', 'cum_days', 'order_dow',
                                                    'order_hour_of_day', 'days_since_prior_order']]
prior_ids = set(prior_orders.order_id)
parts = []
for ch in pd.read_csv(DATA/'order_products__prior.csv', usecols=['order_id', 'product_id'],
                      dtype={'order_id': 'int32', 'product_id': 'int32'}, chunksize=5_000_000):
    ch = ch[ch.order_id.isin(prior_ids)].merge(mapping, on='product_id')
    parts.append(ch[['order_id', 'id']])
lines = pd.concat(parts, ignore_index=True).drop_duplicates()
lines = lines.merge(prior_orders, on='order_id')
lines['j'] = lines.id.map(idx).astype('int16')
agg = lines.groupby(['user_id', 'j']).agg(cnt=('order_id', 'size'), first_no=('order_number', 'min'),
                                          last_no=('order_number', 'max'), first_day=('cum_days', 'min'),
                                          last_day=('cum_days', 'max')).reset_index()
user_mapped = lines.groupby('user_id').size()
print(f'prior 매핑 줄 {len(lines):,} | 고객 x 상품군 {len(agg):,} | {time.time()-t0:.0f}초')

HISTORY = ['R', 'cnt', 'n_prior_orders', 'user_mapped_per_order']
TIME = ['last_gap', 'days_since', 'mean_interval', 'due_ratio', 'days_since_prior_order', 'dow', 'hour']
BASKET = ['S', 'C', 'S_evidence', 'C_evidence', 'lift_max', 'same_aisle_in_basket', 'basket_size']
ITEM = ['item', 'popularity']
FEATURES = ITEM + HISTORY + TIME + BASKET

def history_arrays(frame):
    uid = frame.user_id.astype(int).to_numpy(); n = len(uid)
    pos = pd.Series(np.arange(n), index=uid)
    a = agg[agg.user_id.isin(pos.index)]
    r = pos.loc[a.user_id].to_numpy(); c = a.j.to_numpy()
    t = tr.loc[uid]
    H = {k: np.full((n, m), np.nan, dtype='float32') for k in ['cnt', 'last_gap', 'days_since', 'mean_interval']}
    H['cnt'][:] = 0
    H['cnt'][r, c] = a.cnt.to_numpy()
    H['last_gap'][r, c] = t.order_number.to_numpy()[r] - a.last_no.to_numpy()
    H['days_since'][r, c] = t.cum_days.to_numpy()[r] - a.last_day.to_numpy()
    k = a.cnt.to_numpy() > 1
    H['mean_interval'][r[k], c[k]] = (a.last_day.to_numpy()[k] - a.first_day.to_numpy()[k])/(a.cnt.to_numpy()[k] - 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        H['due_ratio'] = np.where(H['mean_interval'] > 0, H['days_since']/H['mean_interval'], np.nan).astype('float32')
    n_prior = t.order_number.to_numpy() - 1
    U = dict(n_prior_orders=n_prior.astype('float32'),
             user_mapped_per_order=(user_mapped.reindex(uid).fillna(0).to_numpy()/np.maximum(n_prior, 1)).astype('float32'),
             days_since_prior_order=t.days_since_prior_order.to_numpy().astype('float32'),
             dow=t.order_dow.to_numpy().astype('float32'), hour=t.order_hour_of_day.to_numpy().astype('float32'))
    return H, U

def build(frame, d, cold=False):
    n = len(frame); H, U = history_arrays(frame)
    lift_max = np.zeros((n, m))
    for i in range(m): lift_max = np.maximum(lift_max, np.where(d['b'][:, i, None], lv[i], 0))
    full = lambda v: np.broadcast_to(np.asarray(v, dtype='float32')[:, None], (n, m))
    F = dict(item=np.broadcast_to(np.arange(m), (n, m)), popularity=np.broadcast_to(pop, (n, m)),
             R=d['r'], cnt=H['cnt'], n_prior_orders=full(U['n_prior_orders']),
             user_mapped_per_order=full(U['user_mapped_per_order']),
             last_gap=H['last_gap'], days_since=H['days_since'], mean_interval=H['mean_interval'], due_ratio=H['due_ratio'],
             days_since_prior_order=full(U['days_since_prior_order']), dow=full(U['dow']), hour=full(U['hour']),
             S=d['s'], C=d['c'], S_evidence=d['b'] @ se, C_evidence=d['b'] @ ce, lift_max=lift_max,
             same_aisle_in_basket=d['b'] @ same, basket_size=full(d['b'].sum(1)))
    mask = ~d['b']; rows = np.nonzero(mask)
    X = pd.DataFrame({k: np.asarray(F[k])[mask] for k in FEATURES})
    X['item'] = X['item'].astype('int16')
    for k in X.columns.drop('item'): X[k] = X[k].astype('float32')
    if cold: X[HISTORY + TIME] = np.nan
    y = (rows[1] == d['target'][rows[0]]).astype('int8')
    return X, y, rows, mask.sum(1)

X, y, rows, gsize = build(test, T)
case = rows[0]                                  # 줄 → test 사례 번호
print(f'test {len(test):,}건 → 후보 {len(X):,}줄 | 정답 비율 {y.mean():.4f}')
""")

md(r"""
## 2. 05번 모델 불러오기 · 재현 확인
`lgbm_v1/model_full.txt` (05번이 `best_iteration` 까지만 저장)를 읽는다. 파일이 없을 때만 05번과 같은 SEED · PARAMS 로 다시 학습한다 (저장하지 않음).
전체 실행이면 test Hit@3 · MRR@3 이 05번 `lgbm_results.csv` 의 `LGBM full` 과 같아야 한다.
""")

code(r"""
PARAMS = dict(objective='lambdarank', metric='ndcg', eval_at=[1, 3], learning_rate=0.05, num_leaves=63,
              min_child_samples=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambdarank_truncation_level=10, seed=SEED, deterministic=True, num_threads=0, verbose=-1)
MODEL = LGBM/'model_full.txt'
if MODEL.exists():
    bst = lgb.Booster(model_file=str(MODEL)); source = 'saved'
else:                                               # 05번과 같은 학습 (validation 80% 학습 / 20% early stopping)
    perm = np.random.default_rng(SEED + 7).permutation(len(val)); cut = int(.8*len(val))
    fit, es = val.iloc[perm[:cut]].copy(), val.iloc[perm[cut:]].copy()
    (Xa, ya, _, ga), (Xb, yb, _, gb) = build(fit, prepare(fit)), build(es, prepare(es))
    dtr = lgb.Dataset(Xa, ya, group=ga, categorical_feature=['item'], free_raw_data=False)
    dva = lgb.Dataset(Xb, yb, group=gb, categorical_feature=['item'], reference=dtr, free_raw_data=False)
    bst = lgb.train(PARAMS, dtr, num_boost_round=3000, valid_sets=[dva], valid_names=['es'],
                    callbacks=[lgb.early_stopping(100, verbose=False)])
    bst = lgb.Booster(model_str=bst.model_to_string(num_iteration=bst.best_iteration)); source = 'retrained'
assert bst.feature_name() == FEATURES, bst.feature_name()
print('모델:', source, '| 나무', bst.num_trees())

def case_scores(p):
    sc = np.full(T['b'].shape, -np.inf); sc[rows] = p; return sc
p_test = bst.predict(X)
rep = metrics(T, top3(T, case_scores(p_test)))
print(f"test Hit@1 {rep['Hit1']:.4f} | Hit@3 {rep['Hit3']:.4f} | MRR@3 {rep['MRR3']:.4f}  (05번: Hit@3 0.6491, MRR@3 0.5054)")
old = LGBM/'lgbm_results.csv'
if old.exists() and MAX_CASES is None:
    o5 = pd.read_csv(old).set_index('method').loc['LGBM full']
    diff = max(abs(o5.Hit3 - rep['Hit3']), abs(o5.MRR3 - rep['MRR3']), abs(o5.Hit1 - rep['Hit1']))
    print('05번 lgbm_results.csv 와 최대 차이:', diff)
    assert diff < 1e-9, '05번 결과가 재현되지 않음'

# 특징 사이 일관성 (NaN 이 '안 사 봄'을 뜻하는지)
nan_lg = X.last_gap.isna()
print(f"last_gap NaN(안 사 봄) {nan_lg.mean():.1%} | R>0 인데 last_gap NaN {int(((X.R > 0) & nan_lg).sum()):,}줄 "
      f"| R=0 인데 last_gap 있음 {int(((X.R == 0) & ~nan_lg).sum()):,}줄 | cnt=0 ↔ last_gap NaN 일치 {bool(((X.cnt == 0) == nan_lg).all())}")
print('NaN 비율:', {f: f'{X[f].isna().mean():.1%}' for f in TARGETS})
""")

md(r"""
## 3. 분석 1 — 데이터에서 직접 (모델 없이)
test 후보 줄 전체(장바구니에 이미 있는 상품군 제외)에서 특징 구간별 **정답(y=1) 비율**과 줄 수. `lift` = 구간 비율 / 전체 비율.
- `last_gap`: 1 / 2 / 3 / 4~5 / 6~10 / 11~20 / 21+ / NaN(안 사 봄). 나머지: 분위수 10구간(같은 값이 많으면 구간이 합쳐짐) + NaN.
- `last_gap` 은 R 구간(0~0.2 / 0.2~0.5 / 0.5~1)별로 한 번 더 (R 과 섞인 효과 분리).
- 2차원 표: last_gap × mean_interval(평균 재구매 간격, 3분위: short / mid / long, NaN = 한 번만 산 상품). "자주 사는 상품은 last_gap 이 작을 때, 가끔 사는 상품은 last_gap 이 클 때 정답 비율이 높은가"를 본다.
""")

code(r"""
BASE_RATE = y.mean()
LG_EDGES = [.5, 1.5, 2.5, 3.5, 5.5, 10.5, 20.5, np.inf]; LG_LABELS = ['1', '2', '3', '4-5', '6-10', '11-20', '21+']

def fmt(v):
    return f'{v:.3g}' if abs(v) < 1000 else f'{v:.0f}'

def bucketize(x, f):
    # 구간 이름(순서 있음)을 돌려준다. NaN 은 'NaN'
    x = pd.Series(np.asarray(x, dtype='float64'))
    if f == 'last_gap':
        b = pd.cut(x, LG_EDGES, labels=LG_LABELS)
    else:
        q = pd.qcut(x, 10, duplicates='drop')
        lefts = [x.min()] + [c.left for c in q.cat.categories[1:]]          # 첫 구간 왼쪽은 실제 최솟값 (qcut 의 -0.001 대신)
        b = q.cat.rename_categories([f'[{fmt(l)}, {fmt(c.right)}]' for l, c in zip(lefts, q.cat.categories)])
    return b.cat.add_categories('NaN').fillna('NaN')

def rate_table(f, mask=None):
    mask = np.ones(len(X), bool) if mask is None else mask
    b = bucketize(X[f].to_numpy()[mask], f)
    t = pd.DataFrame({'bucket': b, 'y': y[mask], 'x': X[f].to_numpy()[mask]}).groupby('bucket', observed=False)
    t = t.agg(n=('y', 'size'), pos_rate=('y', 'mean'), x_median=('x', 'median')).reset_index()
    t.insert(0, 'feature', f); t['order'] = np.arange(len(t)); t['lift'] = t.pos_rate/BASE_RATE
    return t

rates = pd.concat([rate_table(f) for f in TARGETS], ignore_index=True)
print(f'전체 정답 비율 {BASE_RATE:.4f} ({len(X):,}줄)')
for f, g in rates.groupby('feature', sort=False):
    print(f); display(g[['bucket', 'n', 'pos_rate', 'lift', 'x_median']].round(4).set_index('bucket').T)

R_BUCKETS = pd.cut(X.R, [-1e-9, .2, .5, 1.0], labels=['R 0-0.2', 'R 0.2-0.5', 'R 0.5-1'])
by_r = pd.concat([rate_table('last_gap', (R_BUCKETS == rb).to_numpy()).assign(R_bucket=rb) for rb in R_BUCKETS.cat.categories],
                 ignore_index=True)
print('last_gap × R 구간: 정답 비율 (줄 수)')
display(by_r.assign(cell=[f'{r:.3f} ({n:,})' for r, n in zip(by_r.pos_rate, by_r.n)])
          .pivot(index='bucket', columns='R_bucket', values='cell').loc[LG_LABELS + ['NaN']])
""")

code(r"""
# 2차원: last_gap × mean_interval 3분위 (mean_interval 이 있으면 last_gap 도 있음: 2번 이상 산 상품)
LG2_EDGES = [.5, 1.5, 2.5, 3.5, 5.5, 10.5, np.inf]; LG2_LABELS = ['1', '2', '3', '4-5', '6-10', '11+']
bought = X.last_gap.notna().to_numpy()
mi = X.mean_interval.to_numpy()[bought]
mi_q = pd.qcut(pd.Series(mi), 3)
mi_left = [np.nanmin(mi)] + [c.left for c in mi_q.cat.categories[1:]]
mi_lab = mi_q.cat.rename_categories([f'{n} ({fmt(l)}-{fmt(c.right)}d)' for n, l, c in zip(['short', 'mid', 'long'], mi_left, mi_q.cat.categories)])
mi_lab = mi_lab.cat.add_categories('NaN (bought once)').fillna('NaN (bought once)')
lg_lab = pd.cut(pd.Series(X.last_gap.to_numpy()[bought]), LG2_EDGES, labels=LG2_LABELS)
two = (pd.DataFrame({'last_gap': lg_lab, 'mean_interval': mi_lab, 'y': y[bought]})
       .groupby(['last_gap', 'mean_interval'], observed=False).y.agg(n='size', pos_rate='mean').reset_index())
print(f'산 적 있는 후보 {bought.sum():,}줄 (안 사 본 {(~bought).sum():,}줄 제외) · mean_interval 3분위 경계(일):',
      [fmt(c.right) for c in mi_q.cat.categories[:-1]])
display(two.assign(cell=[f'{r:.3f} ({n:,})' if n else '-' for r, n in zip(two.pos_rate, two.n)])
           .pivot(index='last_gap', columns='mean_interval', values='cell'))
two_peak = {c: str(g.loc[g.pos_rate.idxmax(), 'last_gap']) for c, g in two[two.n >= 100].groupby('mean_interval', observed=True)}
print('열마다 정답 비율이 가장 높은 last_gap 구간 (100줄 이상 칸):', two_peak)
r1 = two[two.last_gap.eq('1')].set_index('mean_interval').pos_rate; r6 = two[two.last_gap.eq('6-10')].set_index('mean_interval').pos_rate
two_decay = (r1/r6).round(1).to_dict()       # 1 → 6-10 으로 갈 때 몇 배 떨어지나 (가끔 사는 상품이면 덜 떨어질 것)
print('정답 비율 last_gap 1 ÷ 6-10:', two_decay)
""")

code(r"""
fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
for ax, f in zip(axes.flat, TARGETS):
    g = rates[rates.feature.eq(f) & rates.n.gt(0)]
    col = [NAN_C if b == 'NaN' else MARK for b in g.bucket]
    ax.bar(np.arange(len(g)), g.pos_rate*100, color=col, width=.72)
    ax.axhline(BASE_RATE*100, color=INK, lw=1, ls='--'); ax.text(len(g) - .5, BASE_RATE*100, ' all rows', va='bottom', ha='right', fontsize=8, color=INK)
    ax.set_xticks(np.arange(len(g))); ax.set_xticklabels(g.bucket, rotation=45, ha='right', fontsize=7.5)
    ax.set_title(f, fontsize=11); ax.set_ylabel('positive rate (%)')
fig.suptitle('Analysis 1 - share of candidate rows that are the hidden item, by feature bucket (test; grey = NaN)', fontsize=11)
plt.tight_layout(); plt.savefig(out_path('bucket_rates.png'), dpi=150); plt.show()
""")

md(r"""
## 4. 분석 2 — 부분 의존도(PDP) + ICE
test 에서 무작위 5,000 사례(고정 seed)의 후보 줄을 쓴다. 특징 하나만 격자 값으로 바꾸고 나머지는 그대로 둔 채 모델 점수(raw score)를 다시 계산한다.
- 격자: last_gap 1~30, R 0~1 (21점), popularity 실제 27개 값, 나머지(days_since · due_ratio · mean_interval)는 값 있는 줄의 **분위수 25점**(0~99%).
  같은 간격 격자는 due_ratio 처럼 0~2 에 몰린 특징에서 중요한 구간에 점이 2개뿐이라 모양을 놓친다.
- 해당 특징이 NaN 인 줄(안 사 본 후보 등)은 제외하고, 제외 비율을 함께 적는다.
- **(a) raw**: 점수 평균. **(b) relative**: 그 줄의 점수 − 그 사례 후보들의 원래 점수 평균. lambdarank 점수는 사례 안에서만 의미가 있어서 (b)를 주로 본다.
  사례 평균은 격자와 상관없는 상수라 **평균 곡선 모양은 (a)와 같고 높이만 다르다**. 차이는 ICE(무작위 50줄, 옅은 선)에서 사례 간 높이 차가 줄어드는 것.
- **주의:** `last_gap` · `days_since` · `n_prior_orders` 는 서로 얽혀 있다 (last_gap ≤ n_prior_orders, days_since 는 last_gap 과 함께 커짐). PDP 는 "주문 5번 한 손님의 last_gap=30" 처럼 현실에 없는 조합을 만들 수 있다. `R` 격자도 안 사 본 후보(last_gap NaN)에 R>0 을 넣는 조합을 포함한다. `popularity` 는 상품군마다 값이 하나라 `item` 과 완전히 겹친다 — PDP 는 참고만.
""")

code(r"""
srng = np.random.default_rng(SAMPLE_SEED)
n_cases = len(test)
chosen = np.sort(srng.choice(n_cases, size=min(N_SAMPLE, n_cases), replace=False))
smask = np.isin(case, chosen)
Xs = X[smask].reset_index(drop=True); ys = y[smask]; cs = case[smask]
ps = p_test[smask]
case_mean = pd.Series(ps).groupby(cs).transform('mean').to_numpy()   # 사례 안 원래 점수 평균
print(f'표본 {len(chosen):,}사례 → {len(Xs):,}줄')

def grid_for(f):
    v = Xs[f].dropna().to_numpy()
    if f == 'last_gap': return np.arange(1, 31, dtype=float)
    if f == 'R': return np.linspace(0, 1, 21)
    if f == 'popularity': return np.sort(np.unique(pop))
    return np.unique(np.quantile(v, np.linspace(0, .99, 25)))   # 분위수 격자: 데이터가 몰린 곳에 점이 많게

t0 = time.time(); pdp_rows = []; ice = {}
for f in TARGETS:
    keep = Xs[f].notna().to_numpy(); Xg = Xs[keep].copy(); base = case_mean[keep]
    ice_idx = np.random.default_rng(SAMPLE_SEED + 1).choice(keep.sum(), size=min(N_ICE, keep.sum()), replace=False)
    grid = grid_for(f); curves = []
    for v in grid:
        Xg[f] = np.float32(v); p = bst.predict(Xg)
        pdp_rows.append(dict(feature=f, value=float(v), pdp_raw=p.mean(), pdp_rel=(p - base).mean(),
                             n_rows=int(keep.sum()), excluded_nan=float(1 - keep.mean())))
        curves.append(p[ice_idx] - base[ice_idx])
    ice[f] = (grid, np.array(curves).T)
    print(f'{f:14s} 격자 {len(grid):2d}개 | NaN 제외 {1 - keep.mean():6.1%} ({(~keep).sum():,}줄)')
pdp = pd.DataFrame(pdp_rows)
print(f'{time.time()-t0:.0f}초')
""")

code(r"""
fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
for ax, f in zip(axes.flat, TARGETS):
    grid, curves = ice[f]; g = pdp[pdp.feature.eq(f)]
    for c in curves: ax.plot(grid, c, color=MARK, alpha=.12, lw=.8)
    ax.plot(g.value, g.pdp_rel, color=INK, lw=2.2, label='PDP (mean)')
    ax.axhline(0, color=NAN_C, lw=.8)
    ax.set_title(f"{f}  (NaN rows excluded: {g.excluded_nan.iloc[0]:.0%})", fontsize=10.5)
    ax.set_xlabel(f); ax.set_ylabel('score - case mean')
    if f == 'due_ratio': ax.set_xscale('symlog', linthresh=1); ax.set_xlim(left=0); ax.set_xlabel(f + ' (symlog: linear below 1)')
    lo, hi = np.quantile(curves, [.02, .98]); pad = .1*(hi - lo)
    ax.set_ylim(min(lo, g.pdp_rel.min()) - pad, max(hi, g.pdp_rel.max()) + pad)
axes.flat[0].legend(loc='upper right', fontsize=8, frameon=False)
fig.suptitle(f'Analysis 2 - partial dependence (black) and ICE of {N_ICE} random rows (blue), relative to case mean score; {len(chosen):,} test cases', fontsize=11)
plt.tight_layout(); plt.savefig(out_path('pdp_ice_relative.png'), dpi=150); plt.show()

fig, axes = plt.subplots(1, 6, figsize=(18, 3.2))
for ax, f in zip(axes, TARGETS):
    g = pdp[pdp.feature.eq(f)]; ax.plot(g.value, g.pdp_raw, color=INK, lw=2); ax.set_title(f, fontsize=10); ax.set_xlabel(f)
axes[0].set_ylabel('mean raw score')
fig.suptitle('Analysis 2 - partial dependence on raw model score (same shape, different level)', fontsize=11)
plt.tight_layout(); plt.savefig(out_path('pdp_raw.png'), dpi=150); plt.show()
""")

md(r"""
## 5. 분석 3 — SHAP (TreeSHAP, LightGBM 내장)
`bst.predict(X, pred_contrib=True)` → 줄별 · 특징별 기여도 (마지막 열은 기준값). 같은 5,000 사례 표본.
- dependence plot: x = 특징 값, y = 그 특징의 SHAP. 색 = 상호작용 후보 특징 (last_gap→mean_interval, R→n_prior_orders, days_since→last_gap, due_ratio→mean_interval, mean_interval→cnt, popularity→R).
  NaN 인 줄은 왼쪽 회색 띠로 따로.
- 평균 |SHAP| 순위를 05번 gain 순위와 나란히.
""")

code(r"""
t0 = time.time()
contrib = bst.predict(Xs, pred_contrib=True)
shap = pd.DataFrame(contrib[:, :-1], columns=FEATURES)
assert np.allclose(contrib.sum(1), ps, atol=1e-6)            # 기여도 합 = 점수
print(f'SHAP {len(Xs):,}줄 {time.time()-t0:.0f}초')

gain = pd.Series(bst.feature_importance('gain'), index=bst.feature_name()); gain = gain/gain.sum()
imp = pd.DataFrame({'mean_abs_shap': shap.abs().mean(), 'gain_share': gain})
imp['shap_rank'] = imp.mean_abs_shap.rank(ascending=False, method='min').astype(int)
imp['gain_rank'] = imp.gain_share.rank(ascending=False, method='min').astype(int)
imp = imp.sort_values('shap_rank')

if SHAP_FULL:      # 참고: test 전체로 같은 순위가 나오는지
    t0 = time.time()
    full_abs = np.zeros(len(FEATURES))
    for s in range(0, len(X), 200_000):
        full_abs += np.abs(bst.predict(X.iloc[s:s+200_000], pred_contrib=True)[:, :-1]).sum(0)
    imp['mean_abs_shap_full_test'] = pd.Series(full_abs/len(X), index=FEATURES)
    imp['full_rank'] = imp.mean_abs_shap_full_test.rank(ascending=False, method='min').astype(int)
    rho = spearmanr(imp.shap_rank, imp.full_rank).correlation
    print(f'test 전체 SHAP {len(X):,}줄 {time.time()-t0:.0f}초 | 표본과 순위 같음: {bool((imp.shap_rank == imp.full_rank).all())} | Spearman {rho:.3f}')
display(imp.round(4))
""")

code(r"""
def nan_strip_x(v):
    lo, hi = np.nanmin(v), np.nanmax(v); return lo - .08*(hi - lo or 1)

prng = np.random.default_rng(SAMPLE_SEED + 2)
pick = prng.choice(len(Xs), size=min(30_000, len(Xs)), replace=False)   # 그림 점 수만 줄임
fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
for ax, f in zip(axes.flat, TARGETS):
    x = Xs[f].to_numpy()[pick]; s = shap[f].to_numpy()[pick]; cby = COLOR_BY[f]; c = Xs[cby].to_numpy()[pick]
    ok = ~np.isnan(x); xn = nan_strip_x(Xs[f].to_numpy())
    if (~ok).any():
        ax.scatter(xn + prng.normal(0, .01*(np.nanmax(x) - np.nanmin(x) or 1), (~ok).sum()), s[~ok], s=3, color=NAN_C, alpha=.4, lw=0)
        ax.annotate('NaN', (xn, np.quantile(s[~ok], .98)), ha='center', va='bottom', fontsize=8, color=INK)
    hasc = ok & ~np.isnan(c)
    ax.scatter(x[ok & np.isnan(c)], s[ok & np.isnan(c)], s=3, color=NAN_C, alpha=.4, lw=0)
    vmax = np.nanquantile(Xs[cby].to_numpy(), .95)
    sc_ = ax.scatter(x[hasc], s[hasc], c=c[hasc], cmap='viridis', vmin=np.nanmin(c), vmax=vmax, s=3, alpha=.5, lw=0)
    cb = fig.colorbar(sc_, ax=ax, pad=.01); cb.set_label(cby + ' (95th pct cap)', fontsize=8); cb.ax.tick_params(labelsize=7)
    ax.axhline(0, color=INK, lw=.7); ax.set_xlabel(f); ax.set_ylabel(f'SHAP of {f}'); ax.set_title(f, fontsize=11)
    if f in ('days_since', 'due_ratio', 'mean_interval'):
        ax.set_xlim(xn - .04*(np.nanmax(x) - np.nanmin(x)), np.nanquantile(Xs[f].to_numpy(), .995))
fig.suptitle(f'Analysis 3 - SHAP dependence ({len(pick):,} of {len(Xs):,} sampled rows drawn; grey strip on the left = feature is NaN)', fontsize=11)
plt.tight_layout(); plt.savefig(out_path('shap_dependence.png'), dpi=150); plt.show()

# 요약용: 특징 값 10분위별 평균 SHAP (+ NaN)
shap_bins = []
for f in TARGETS:
    b = bucketize(Xs[f].to_numpy(), f)
    t = pd.DataFrame({'bucket': b, 'shap': shap[f].to_numpy()}).groupby('bucket', observed=False).shap.agg(n='size', mean_shap='mean').reset_index()
    t.insert(0, 'feature', f); t['order'] = np.arange(len(t)); shap_bins.append(t)
shap_bins = pd.concat(shap_bins, ignore_index=True)
""")

md(r"""
## 6. 저장 · 특징별 방향 자동 요약
세 분석의 곡선에 **같은 규칙**을 적용한다 (NaN 구간은 빼고, 값 순서대로).
- **평평**: 곡선의 폭(최대−최소)이 같은 분석 안 6개 특징 중 가장 큰 폭의 5% 미만
- **꺾임**: 안쪽(양 끝이 아닌) 최고점(또는 최저점)이 양 끝보다 폭의 25% 이상 튀어나옴 → "구간 X 에서 꺾임"
- 그 외: 순서와 값의 Spearman 부호로 "클수록 ↑" / "작을수록 ↑"

분석 1 = 구간별 정답 비율, 분석 2 = PDP(relative), 분석 3 = 10분위별 평균 SHAP. 세 결과가 같으면 "일치", 다르면 각각 적는다.
""")

code(r"""
rates.to_csv(out_path('bucket_rates.csv'), index=False)
by_r.to_csv(out_path('bucket_rates_by_R.csv'), index=False)
two.to_csv(out_path('last_gap_x_mean_interval.csv'), index=False)
pdp.to_csv(out_path('pdp.csv'), index=False)
pd.DataFrame([dict(feature=f, row=i, value=float(v), rel_score=float(c[i, k]))
              for f, (grid, c) in ice.items() for i in range(len(c)) for k, v in enumerate(grid)]).to_csv(out_path('ice.csv'), index=False)
imp.rename_axis('feature').reset_index().to_csv(out_path('shap_importance.csv'), index=False)
shap_bins.to_csv(out_path('shap_by_bucket.csv'), index=False)

def curves_of(f):
    a1 = rates[rates.feature.eq(f) & rates.bucket.ne('NaN') & rates.n.gt(0)]
    a2 = pdp[pdp.feature.eq(f)]
    a3 = shap_bins[shap_bins.feature.eq(f) & shap_bins.bucket.ne('NaN') & shap_bins.n.gt(0)]
    return {'1': (list(a1.bucket.astype(str)), a1.pos_rate.to_numpy()),
            '2': ([fmt(v) for v in a2.value], a2.pdp_rel.to_numpy()),
            '3': (list(a3.bucket.astype(str)), a3.mean_shap.to_numpy())}
CUR = {f: curves_of(f) for f in TARGETS}
SPAN = {k: max(np.ptp(CUR[f][k][1]) for f in TARGETS) for k in '123'}

def direction(labels, v, span):
    width = np.ptp(v)
    if len(v) < 2 or width < .05*span: return 'flat', '평평'
    k, j = int(np.argmax(v)), int(np.argmin(v))
    if 0 < k < len(v) - 1 and v[k] - max(v[0], v[-1]) >= .25*width: return 'peak', f'{labels[k]} 에서 꺾임(최고)'
    if 0 < j < len(v) - 1 and min(v[0], v[-1]) - v[j] >= .25*width: return 'valley', f'{labels[j]} 에서 꺾임(최저)'
    rho = spearmanr(np.arange(len(v)), v).correlation
    top = f', 최고 {labels[k]}' if abs(rho) < .8 else ''          # 단조가 약하면 최고 위치도 적음 (규칙은 그대로)
    return ('up', f'클수록 ↑ (ρ={rho:+.2f}{top})') if rho > 0 else ('down', f'작을수록 ↑ (ρ={rho:+.2f}{top})')

NAME = {'1': '데이터', '2': 'PDP', '3': 'SHAP'}
KO = {'up': '클수록 점수 ↑', 'down': '작을수록 점수 ↑', 'flat': '거의 평평', 'peak': '중간에서 꺾임(최고)', 'valley': '중간에서 꺾임(최저)'}
summary, sum_rows = [], []
for f in TARGETS:
    res = {k: direction(*CUR[f][k], SPAN[k]) for k in '123'}
    kinds = {r[0] for r in res.values()}
    detail = ' · '.join(f'{NAME[k]}: {res[k][1]}' for k in '123')
    if len(kinds) == 1:
        head = f"{KO[res['1'][0]]} (분석 1·2·3 일치)"
    else:
        head = '세 분석 방향이 다름'
    nan_r = rates[rates.feature.eq(f) & rates.bucket.eq('NaN')]
    nan_s = shap_bins[shap_bins.feature.eq(f) & shap_bins.bucket.eq('NaN')]
    nan_txt = ''
    if len(nan_r) and nan_r.n.iloc[0] > 0:
        nn = rates[rates.feature.eq(f) & rates.bucket.ne('NaN')]
        nn_rate = (nn.pos_rate*nn.n).sum()/nn.n.sum()
        nn_shap = shap[f][Xs[f].notna().to_numpy()].mean()
        nan_txt = (f" | NaN {nan_r.n.iloc[0]/len(X):.0%}: 정답 비율 {nan_r.pos_rate.iloc[0]:.3f} vs 값 있음 {nn_rate:.3f}, "
                   f"평균 SHAP {nan_s.mean_shap.iloc[0]:+.3f} vs {nn_shap:+.3f}")
    note = ' (참고: item 과 완전히 겹침)' if f == 'popularity' else ''
    line = f'{f}: {head} — {detail}{nan_txt}{note}'
    summary.append(line); sum_rows.append(dict(feature=f, agree=len(kinds) == 1, **{f'a{k}': res[k][1] for k in '123'}))

top_shap = list(imp.index[:3]); top_gain = list(imp.sort_values('gain_rank').index[:3])
summary.append(f"중요도: 평균 |SHAP| 상위 3 = {', '.join(top_shap)} / gain 상위 3 = {', '.join(top_gain)}")
summary.append('last_gap × mean_interval: 열마다 정답 비율이 가장 높은 last_gap 구간 = '
               + ', '.join(f'{k}: {v}' for k, v in two_peak.items())
               + ' | 1 ÷ 6-10 배율 = ' + ', '.join(f'{k.split()[0]}: {v}' for k, v in two_decay.items()))
summary.append('한계: 27개 대리 상품군, 미국 데이터, 모델이 배운 연관이지 인과가 아님'
               + (f' (빠른 점검: MAX_CASES={MAX_CASES})' if MAX_CASES else ''))
pd.DataFrame(sum_rows).to_csv(out_path('direction_summary.csv'), index=False)
_ = out_path('direction_summary.txt').write_text('\n'.join(summary) + '\n')
_ = out_path('metadata_05_1.json').write_text(json.dumps(dict(
    model=str(MODEL.name), model_source=source, n_trees=bst.num_trees(), lightgbm=lgb.__version__,
    test_cases=len(test), test_rows=len(X), max_cases=MAX_CASES, sample_cases=int(len(chosen)), sample_rows=len(Xs),
    sample_seed=SAMPLE_SEED, n_ice=N_ICE, shap_full=SHAP_FULL,
    test_metrics={k: float(v) for k, v in rep.items()}, base_rate=float(BASE_RATE),
    note='27개 대리 상품군, 미국 Instacart. 05번 LGBM full 모델의 방향 분석 (연관, 인과 아님)'), ensure_ascii=False, indent=2))
print('\n'.join(summary))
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
