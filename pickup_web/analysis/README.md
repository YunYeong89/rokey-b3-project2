# 추천 시스템 실험 모음 (`pickup_web/analysis/`)

**한 줄 요약**: 미국 Instacart 주문으로 "다음에 살 상품"을 맞히는 오프라인 실험을 하고, 결과로 웹 추천의 기본값(첫 화면 R, 장바구니 A)과 선택 옵션(LightGBM, 새 상품 칸, 밴딧)을 정했다.

- **데이터**: Kaggle Instacart (주문 약 321만 건, 상품 49,688개, 진열 코너 134개 — 노트북 01). 우리 편의점 상품을 Instacart 코너(aisle)에 연결한 **대리 상품군 27개** (`recommender/pattern_analysis_v3/product_mapping.csv`, `pattern_metadata.json`). 한국 SKU 와 1:1 이 아니다.
  점수(R · S · C · lift)는 과거(prior) 주문으로만 계산하고, 평가는 손님의 마지막(train) 주문으로 한다. 원본 CSV 는 git 에 없다 (Colab Drive 또는 로컬 `data/instacart/`).
- **평가 방법 (04 · 04_2 · 05 · 06 공통)**: 마지막 주문에서 우리 상품군이 2개 이상인 주문(76,781건, 전체 train 주문의 58.5%)에서 **한 상품군을 숨기고**, 나머지를 장바구니로 줘서 27개 후보 중 **Top 3** 에 숨긴 상품이 있는지 본다 (Hit@1 · Hit@3 · MRR@3).
  손님 단위로 validation 38,390건 / test 38,391건으로 나누고, 가중치 · 모델은 validation 으로만 고른 뒤 test 는 마지막에 한 번 본다 (`recommender/evaluation_v3/evaluation_metadata.json`).
  `known` = 이력 있는 손님, `cold` = 이력(R)을 숨긴 모의 신규 손님.
- **웹 재생 · 밴딧 실험 (4 · 5)**: 같은 Instacart 손님을 웹 서버(`pickup` 패키지)에 그대로 재생해서, 추천 카드가 실제 다음 장바구니에 있으면 클릭으로 센다 (시뮬레이션 클릭).

```
analysis/
├── 01 ~ 06 *.ipynb, 04_2 · 05_1   노트북 (Colab, 04_2 · 05_1 은 build_*.py 로 만듦)
├── build_04_2.py · build_05_1.py  노트북 생성 스크립트 (로컬 실행 가능)
├── scripts/                       웹 재생 · 비교 · 밴딧 실험 스크립트 (pickup_web 에서 실행)
└── recommender/                   결과 (노트북이 이 경로를 그대로 씀 — 폴더 이름 바꾸지 말 것)
```
- 결과 중 웹이 실행 중에 읽는 것: `recommender/evaluation_v3/experiment_results.csv` (관리자 '실험' 탭), `recommender/pattern_analysis_v3/product_mapping.csv` (재생 · 테스트). 웹 추천이 읽는 점수 · 모델은 `../data/recommend/` 에 따로 복사돼 있다.
- LightGBM 상세 보고서: [`../docs/rec_lgbm_report.html`](../docs/rec_lgbm_report.html)

---

## 1. 기본 알고리즘 + 가중치 탐색 (01 ~ 04)

- **질문**: 재구매(R) · 같은 코너 연관(S) · 다른 코너 연관(C)을 어떻게 섞어야 다음 상품을 가장 잘 맞히나? 기존 lift 방식보다 나은가?
- **방법**: 01 lift 계산(코너 2~5개 주문만) → 02 · 02_1 R · S · C 계산과 상품 매핑 보완(v3) → 03 하이브리드 엔진 → 04 가중치 66개 격자(R+S+C=1, 0.1 간격)를 validation Hit@3 → MRR@3 → Hit@1 순으로 고르고 test 에서 비교. 최소 동시 구매 200건, LIFT 비중 0.5.
- **파일**: 노트북 `01_Instacart_추천_분석` · `02_Purchase_Pattern_Analysis` · `02_1_Product_Mapping_Refinement` · `03_Hybrid_Recommendation` · `04_Evaluation_Optimization` / 결과 `recommender/pattern_analysis_v3/`, `hybrid_pattern_analysis_v3/`, `evaluation_v3/`
- **결과** (`evaluation_v3/experiment_results.csv`, test 38,391건. 구간 없음 — 구간은 1-보완 참고)

| 방법 | known Hit@1 | known Hit@3 | known MRR@3 | cold Hit@3 |
|---|---|---|---|---|
| Random | 4.30% | 12.52% | 0.0774 | 12.52% |
| 인기순 | 13.76% | 35.92% | 0.2310 | 35.92% |
| Lift-only (기존 방식 재구성) | 6.49% | 18.83% | 0.1165 | 18.83% |
| S | 10.90% | 32.70% | 0.2005 | 32.70% |
| C | 10.80% | 23.04% | 0.1581 | 23.04% |
| R+S+C | 37.14% | 61.92% | 0.4795 | 23.80% |
| **R (= 최적 하이브리드 R=1, S=0, C=0)** | **37.18%** | **62.94%** | **0.4841** | 35.92% (R 없음 → 인기순) |

  validation 최적 가중치 R=1.0, S=0, C=0 (val Hit@3 63.47%, `evaluation_v3/weight_search_results.csv` · `hybrid_weights.json`)
- **결론 (웹 반영)**: 첫 화면 단골 추천 = **R(재구매율)** 순위 (`pickup/recommender.py`, 기본값). 장바구니 추천은 R 을 쓸 수 없는 상황(방금 담은 상품과 어울리는 것)이라 S → C 연관을 그대로 씀 (장바구니 A). 신규 손님은 인기순.
- **다시 돌리는 법**: Colab 에서 01 → 02 → 02_1 → 03 → 04 순서로 위에서부터 실행 (Drive `MyDrive/2026_02_ROKEY/07_cobot2`, 원본 CSV 필요). 결과를 `recommender/` 에 두고, 웹용 점수는 `../data/recommend/` 로 복사.

### 1-보완. 04_2 가중치 민감도 · 로지스틱 비교

- **질문**: R=1 이라는 결론이 LIFT 비중(0.5) 선택에 따라 바뀌나? 손으로 정한 격자 대신 로지스틱 회귀로 가중치를 배우면 더 나은가? 차이가 우연인가?
- **방법**: LIFT 0 · 0.25 · 0.5 · 0.75 · 1 마다 66개 격자를 다시 고름. 로지스틱(r, s, c / + 근거 플래그 · 인기도, C 는 validation 20% 로 선택). test 차이는 손님 부트스트랩 1,000번의 95% 구간. LIFT 0.5 에서 04 결과를 그대로 재현함을 확인 (`metadata_04_2.json` `check_vs_04`: 66줄 · 20줄 차이 0).
- **파일**: 노트북 `04_2_Weight_Robustness.ipynb` (생성: `build_04_2.py`) / 결과 `recommender/evaluation_v3_2/` (`comparison_test.csv`, `lift_sensitivity.csv`, `logit_*.csv`, `conclusions.txt`)
- **결과** (`evaluation_v3_2/comparison_test.csv`, 기준 = 04 그리드 최적 LIFT 0.5, test)

| 비교 (known) | Hit@3 | ΔHit@3 [95% 구간] | ΔMRR@3 [95% 구간] |
|---|---|---|---|
| 기준: 그리드 최적 LIFT 0.5 (R=1) | 62.94% | — | — |
| 그리드 최적 LIFT 0 (R 0.4 · S 0.4 · C 0.2) | 63.00% | +0.06%p [−0.13, +0.25] | +0.26%p [+0.15, +0.38] |
| 로지스틱 (r, s, c) | 62.01% | −0.93%p [−1.22, −0.66] | −0.34%p [−0.51, −0.17] |
| 로지스틱 (+ 근거 플래그, 인기도) | 61.49% | −1.45%p [−1.74, −1.15] | −0.93%p [−1.14, −0.75] |
| 참고: LightGBM full (05) | 64.91% | (구간 없음) | (구간 없음) |

  cold: 고른 가중치가 모든 LIFT 에서 같음 (= 인기순 35.92%). 로지스틱(+ 근거 플래그, 인기도)만 MRR@3 +0.94%p [+0.81, +1.06], Hit@3 +0.18%p [−0.06, +0.40].
  로지스틱 계수 (원래 단위, |합| 1): r +0.42, s +0.22, c +0.36 (`conclusions.txt`)
- **결론 (웹 반영)**: 바꾸지 않음. LIFT 0 이 MRR@3 을 조금 올리지만 Hit@3 차이는 구간 안이고, 로지스틱은 known 에서 확실히 낮음 → 웹은 R=1 그대로.
- **다시 돌리는 법**: Colab 은 노트북 그대로. 로컬: `python3 analysis/build_04_2.py --run OUT.ipynb` (환경 변수 `ROKEY_DATA` = Instacart CSV 폴더, `ROKEY_BASE` = `analysis/recommender`, 빠른 점검은 `ROKEY_MAX_CASES`. nbclient 필요)

## 2. LightGBM 순위 학습 (05) + 특징 방향 (05_1)

- **질문**: 사람이 정한 점수식 대신 LightGBM 이 점수를 배우면 얼마나 나아지나? 모델은 어떤 특징을 어느 방향으로 쓰나?
- **방법**: 04 와 같은 사례 · 같은 test. LambdaRank(NDCG@3), validation 고객만 학습(80% 학습 / 20% early stopping). 특징 20개(R · 인기 · last_gap · days_since · mean_interval · due_ratio · S · C · 장바구니 · 시간 …, 모두 prior 에서). 변형: full / no-time / cold.
  05_1: 같은 모델(`lgbm_v1/model_full.txt`)을 다시 학습하지 않고 ① 특징 구간별 실제 정답 비율 ② PDP · ICE (5,000건, 분위 격자) ③ SHAP (`pred_contrib`, 전체 test 로 순위 확인).
- **파일**: 노트북 `05_LightGBM_Ranking.ipynb` · `05_1_Feature_Direction.ipynb` (생성: `build_05_1.py`) / 결과 `recommender/lgbm_v1/` · `lgbm_v1_direction/` / 보고서 `../docs/rec_lgbm_report.html`
- **결과** (`lgbm_v1/lgbm_results.csv`, test 38,391건. 구간 없음)

| 방법 | Hit@1 | Hit@3 | MRR@3 |
|---|---|---|---|
| R (지금 웹) | 37.18% | 62.94% | 0.4841 |
| LGBM full | 39.32% | **64.91%** | **0.5054** |
| LGBM no-time | 37.54% | 63.39% | 0.4879 |
| cold: 인기순 / LGBM cold | 13.76% / 16.17% | 35.92% / 36.55% | 0.2310 / 0.2484 |

  중요도 (gain 비율, `lgbm_importance.csv`): last_gap 37.3%, R 28.3%, days_since 9.0%, item 6.6%, user_mapped_per_order 5.2%
  특징 방향 (`lgbm_v1_direction/direction_summary.txt`, 세 분석 일치 여부):
  - last_gap · days_since: **작을수록** 점수 ↑ (세 분석 일치) / R · popularity: **클수록** ↑ (일치)
  - due_ratio: 데이터 · SHAP 은 0.83~1.1 근처에서 가장 높음, PDP 는 작을수록 ↑ (불일치) / mean_interval: 데이터 · SHAP 은 작을수록 ↑, PDP 는 7일에서 꺾임
  - last_gap × mean_interval (`last_gap_x_mean_interval.csv`): 모든 mean_interval 열에서 last_gap 1 이 가장 높음. last_gap 1 ÷ 6~10 배율 short 5.2 · mid 4.6 · long 3.5
- **결론 (웹 반영)**: 첫 화면 **선택 옵션** `PICKUP_REC_HOME_MODEL=lgbm` (`pickup/rec_lgbm.py`, 모델 `../data/recommend/lgbm_v1/`). 웹 재생(4번)에서 R 과 CTR 범위가 겹쳐 **기본값은 R 유지**.
  05_1 은 모델이 "최근에 산 것 · 자주 산 것"을 올린다는 방향 확인용이며 웹은 바꾸지 않음 (연관이지 인과가 아님).
- **다시 돌리는 법**: 05 는 Colab (CPU, 10~20분). 05_1 로컬: `python3 analysis/build_05_1.py --run OUT.ipynb` (`ROKEY_DATA` · `ROKEY_BASE` · `ROKEY_MAX_CASES`, `ROKEY_SHAP_FULL=1` 이면 전체 test SHAP 순위도. nbclient · lightgbm 필요)

## 3. 새 상품: item2vec · 새 상품 LightGBM (06)

- **질문**: 손님이 **한 번도 안 산 상품**을 얼마나 맞힐 수 있나? 지금 장바구니 3칸째(S→C)보다 나은 방법이 있나?
- **방법**: 04 · 05 와 같은 test 중 숨긴 상품이 처음 사는 상품인 6,928건만. 후보 = 산 적 없고 장바구니에 없는 상품. item2vec (Instacart 상품 단위 word2vec → 상품군 평균), 새 상품 인기(처음 살 때 많이 고르는 것), 이력 연관, 새 상품 전용 LightGBM. Hit@3 차이는 부트스트랩 1,000번 95% 구간.
  손님 KNN: **결과 파일 없음** (06 에 없는 방법).
- **파일**: 노트북 `06_NewItem_Embedding_LightGBM.ipynb` / 결과 `recommender/newitem_v1/` (`newitem_results.csv`, `newitem_bootstrap.csv`) / 웹용 `../data/recommend/newitem_v1/`
- **결과** (`newitem_v1/newitem_results.csv` · `newitem_bootstrap.csv`, 6,928건)

| 방법 | Hit@3 | MRR@3 | 새 상품 LGBM 과의 Hit@3 차이 [95% 구간] |
|---|---|---|---|
| **새 상품 LGBM** | **36.04%** | 0.2321 | — |
| LGBM 임베딩 없이 | 34.89% | 0.2253 | +1.15%p [+0.13, +2.27] |
| LGBM 이력 · 임베딩 없이 | 35.44% | 0.2284 | +0.61%p [−0.39, +1.62] |
| 새 상품 인기 | 33.85% | 0.2094 | +2.19%p [+1.02, +3.33] |
| 인기순 | 33.08% | 0.2069 | +2.96%p [+1.75, +4.16] |
| item2vec 장바구니 | 29.86% | 0.1894 | +6.18%p [+4.92, +7.46] |
| S→C (지금 웹 장바구니 3칸째) | 25.03% | 0.1614 | +11.01%p [+9.71, +12.34] |
| Random | 15.29% | 0.0919 | +20.76%p [+19.34, +22.14] |

- **결론 (웹 반영)**: 장바구니 3칸째 '새 상품 칸' **선택 옵션** `PICKUP_NEWITEM_MODE` = `sc_new` / `newpop` / `lgbm` (`pickup/rec_newitem.py`). 웹 재생(4번)에서는 3칸째 클릭이 지금 방식(sc)보다 낮아 **기본값은 sc 유지**. item2vec 단독은 인기보다 낮음.
- **다시 돌리는 법**: Colab 에서 위에서부터 (04 · 05 와 같은 Drive 경로). 웹용 `model_newitem.txt` · `item_vectors.json` · `item_new_pop.json` · `newitem_features.json` 을 `../data/recommend/newitem_v1/` 로 복사.

## 4. 웹 재생 시뮬레이션 (`scripts/replay_instacart.py`, `compare_rec_*`)

- **질문**: 오프라인 점수가 아니라 **실제 웹 화면 규칙**(재고, 중복 제거, 코너 1개, 칸 배치)으로 돌렸을 때 방식별 클릭은?
- **방법**: Instacart 손님을 웹 서버에 그대로 재생 (`--keep-gaps`: 과거 주문 간격 유지). 과거 주문 중 우리 상품 2개 이상인 주문만 웹 구매 이력에 들어감. seed 1 · 2 · 3 마다 다른 손님, 같은 seed 안에서는 모든 방식이 같은 손님 · 같은 시각. 클릭 = 추천 상품이 실제 마지막 주문에 있음. 구간 대신 seed 3개의 **범위**.
- **파일**: 스크립트 `scripts/replay_instacart.py` (재생), `compare_rec_home.py` (첫 화면), `compare_rec_cart.py` (장바구니 A/B/C/D), `compare_rec_newitem.py` (새 상품 칸), `compare_rec_newitem_r.py` (R 1칸 + 새 상품 2칸) / 결과 `recommender/lgbm_v1/replay_compare.md`, `recommender/replay_newitem_v1/` (`newitem_ab.csv`, `newitem_r.csv` — 손님 × 방식이 아닌 seed 합계), 큰 재생 `recommender/bandit_v1/arms_fixed.csv`
- **결과 ① 작은 재생** (웹 서버를 그대로 재생, seed 1 · 2 · 3 마다 다른 손님. 구간이 아니라 seed 3개의 **범위**)

| 비교 | 손님 × seed | 방식: CTR (seed 1~3 범위) | 파일 |
|---|---|---|---|
| 첫 화면 5자리 | 300 × 3 | R 35.1~36.6% · LGBM(zero) 34.5~37.6% · LGBM(fill) 34.5~37.9% | `lgbm_v1/replay_compare.md` |
| 장바구니 3칸 | 1,000 × 3 | A 4.8~5.7% · **B 6.2~7.6%** · C 3.5~4.3% · D 3.9~4.4% (새 상품 CTR = 새 상품 클릭 / 새 상품 노출: A 2.0~2.7%, B 2.7~5.1%) | `lgbm_v1/replay_compare.md` |
| 3칸째 새 상품 칸 | 1,000 × 3 | 3칸째 CTR: sc 3.68~4.39% (3칸째 중 새 상품 비율 60~65%) · sc_new 0.71~1.20% · newpop 1.16~1.39% · lgbm 1.51~1.85% | `replay_newitem_v1/newitem_ab.csv` |
| R 1칸 + 새 상품 2칸 | 1,000 × 3 | 전체 CTR: A 4.76~5.75% · R+sc_new 1.97~2.42% · R+newpop 2.01~2.49% · R+lgbm 2.47~2.57% | `replay_newitem_v1/newitem_r.csv` |

- **결과 ② 큰 재생** (밴딧 보상표와 같은 손님 **73,819명** 전체, 손님마다 팔 하나를 계속 쓸 때. `bandit_v1/arms_fixed.csv` split=all = 개발 51,673 + 최종 확인 22,146)

| 장바구니 팔 (항상 이것만) | 노출 | 클릭 | CTR | 새 상품 클릭 / 노출 |
|---|---|---|---|---|
| A (지금 기본) | 348,489 | 18,620 | 5.34% | 1.39% |
| **B** | 337,710 | 22,213 | **6.58%** | 0.26% |
| C | 361,713 | 14,212 | 3.93% | 0.70% |
| D | 361,638 | 14,237 | 3.94% | 0.71% |
| A+newpop | 355,974 | 16,125 | 4.53% | **1.44%** |
| R+newpop | 380,892 | 7,819 | 2.05% | 0.88% |

  ⚠️ '새 상품' 비율의 분모가 다름: ① 은 새 상품 **노출** 대비, ② 는 **전체 노출** 대비.

| 첫 화면 (항상 이것만, 같은 73,819명 · seed 10) | 노출 | 클릭 | CTR |
|---|---|---|---|
| R (지금 기본) | 362,558 | 127,083 | 35.05% |
| LightGBM | 365,373 | 129,260 | 35.38% |

  첫 화면 출처: 1단계 `bandit_replay.py` 전체 실행 `bandit_v1/stage1_summary.csv` (exp=home, 정책 '항상 R' · '항상 LGBM'). 고정 정책이라 seed 10개 값이 같음 (구간 0).

- **결론 (웹 반영)**: 기본값 그대로 (첫 화면 R, 장바구니 A, 새 상품 칸 sc). B 는 클릭이 많지만 예전에 산 상품만 보여 새 상품이 거의 없음 → 둘을 손님마다 고르는 밴딧(5번)으로. 나머지 방식은 비교용 선택 옵션 (`PICKUP_REC_CART_MODE`, `PICKUP_NEWITEM_MODE`).
- **다시 돌리는 법** (`pickup_web` 에서, Instacart CSV 폴더 필요. 결과 `data/rec_compare/` · `data/replay_runtime/` 는 git 제외):
  ```bash
  python3 analysis/scripts/replay_instacart.py --instacart data/instacart --keep-gaps --fresh    # 분석 화면용: python3 web_server.py --replay
  python3 analysis/scripts/compare_rec_home.py --instacart data/instacart --customers 300 --seeds 1 2 3
  python3 analysis/scripts/compare_rec_cart.py --instacart data/instacart --customers 1000 --seeds 1 2 3
  python3 analysis/scripts/compare_rec_newitem.py --instacart data/instacart --customers 1000 --seeds 1 2 3
  python3 analysis/scripts/compare_rec_newitem_r.py --customers 1000 --seeds 1 2 3
  ```
  예전 명령 (`python3 replay_instacart.py`, `python3 compare_rec_*.py`) 은 파일을 옮겨서 안 됨.

## 5. 장바구니 밴딧 (`scripts/bandit_loop.py`) + 웹 연결

- **질문**: 장바구니 방식을 손님마다 고르면, 클릭률은 항상 B 만큼 지키면서 새 상품 클릭을 늘릴 수 있나?
- **방법**: 팔 6개 = 장바구니 방식 A · B · C · D · A+newpop · R+newpop (웹 `Recommender` 그대로). 손님 × 팔 보상표를 웹 재생으로 한 번 만들고 (`bandit_replay.py` → `bandit_loop.py prepare`), 그 위에서 정책만 바꿔 반복.
  문맥 = 상수 + 특징 5개 (이력 있음, log 주문 수, 평균 장바구니, 최고 재구매율, 지난 주문 뒤 날짜), 보상 = (클릭 + λ × 새 상품 클릭) / 노출.
  손님 73,819명을 **개발 70% (51,673명) / 최종 확인 30% (22,146명)** 로 나누고 (seed 2026), 실험 8번은 개발용만, 최종 확인용은 마지막에 한 번. 95% 구간 = 1.96 × seed 10개 표준편차 / √10.
  실험 순서와 판단: 시간 특징 ✗ → α 줄이기 ✓ → α 0.2 × λ 세분 ✓ → Thompson 계열 ≈ → λ 3~3.75 ✓(작음) → 조합 특징 ✗ → **기존 재생 손님 2,962명으로 미리 학습 ✓✓** → 팔 줄이기 △
- **파일**: 스크립트 `scripts/bandit_replay.py` (1단계 재생 평가 · 보상표 원본), `scripts/bandit_loop.py` (반복 실험), `scripts/bandit_summary.py` (집계 CSV), `scripts/bandit_export_warm.py` (웹 사전 학습 값) / 모듈 `../pickup/bandit.py`, `../pickup/analytics/bandit_sim.py`, `../pickup/analytics/bandit_loop.py` / 결과 `recommender/bandit_v1/` (`configs.csv` 설정 194개, `arm_share.csv`, `arms_fixed.csv` 개발 · 최종 확인 · 전체, `stage1_summary.csv` 1단계 정책별 합계, `metadata.json` — 손님 ID · 손님별 행 없음)
- **결과** (`bandit_v1/configs.csv` experiment=final, seed 10개 평균 ± 95% 구간)

| 설정 | 개발 CTR | 개발 새 상품 | 개발 B 대비 클릭 | **최종 CTR** | **최종 새 상품** | **최종 B 대비 클릭** |
|---|---|---|---|---|---|---|
| 항상 A | 5.304% | 1.384% | −2,519 | 5.435% | 1.416% | −1,074 |
| 항상 B | 6.539% | 0.247% | 0 | 6.668% | 0.280% | 0 |
| LinUCB α0.5 λ3 (처음 설정) | 6.554 ±0.018% | 1.173 ±0.021% | +29 ±37 | 6.498 ±0.054% | 1.242 ±0.016% | **−144 ±46** |
| **LinUCB α0.2 λ3.5 + 미리 학습 (6팔, 웹 적용)** | 6.590 ±0.013% | 1.255 ±0.009% | +101 ±26 | **6.677 ±0.017%** | **1.309 ±0.005%** | **+8 ±14** |
| LinTS v0.1 λ3.75 + 미리 학습 (3팔) | 6.572 ±0.014% | 1.269 ±0.009% | +67 ±28 | 6.636 ±0.012% | 1.322 ±0.012% | −27 ±10 |

  새 상품 = 새 상품 클릭 / 노출. 최종 확인에서 웹 적용 설정이 고른 팔 비율: A 0.25 · B 0.33 · C 0.01 · D 0.01 · A+newpop 0.40 (`arm_share.csv`)
  팔 하나만 계속 쓸 때 최종 확인 CTR / 새 상품 (`arms_fixed.csv`): A 5.44% / 1.42% · B 6.67% / 0.28% · C 4.03% / 0.72% · D 4.05% / 0.73% · A+newpop 4.66% / 1.50% · R+newpop 2.17% / 0.96%
- **결론 (웹 반영)**: `PICKUP_REC_CART_MODE=bandit` (`../pickup/rec_bandit.py`) — 로그인 손님마다 LinUCB(α 0.2, λ 3.5)가 팔을 골라 장바구니 세션 동안 고정, 주문 · 30분 미사용 때 한 번 학습. 시작값 = 미리 학습한 팔별 합계 행렬 (`../data/recommend/bandit_v1/warm_start.json`). 비회원 · 기본값은 A.
  최종 확인에서 CTR 은 B 와 같은 수준(구간이 0 근처)이고 새 상품 비율은 B 보다 높음 → 기본값은 A 그대로, 시연 · 비교용 옵션.
- **다시 돌리는 법** (`pickup_web` 에서, `PYTHONHASHSEED` 는 스크립트가 0 으로 고정. 결과 `data/rec_compare/bandit*` 는 git 제외, lightgbm · matplotlib 필요):
  ```bash
  python3 analysis/scripts/bandit_replay.py --instacart data/instacart --customers 0 --seeds 1-10 --out data/rec_compare/bandit_full   # 1단계 · 손님 표본 (0 = 전체)
  python3 analysis/scripts/bandit_loop.py prepare            # 보상표 (table.npz) · 개발/최종 나누기 (split.json)
  python3 analysis/scripts/bandit_loop.py prepare-prior      # 미리 학습용 기존 재생 손님 (data/rec_compare/customers_n1000_s*.json 필요)
  python3 analysis/scripts/bandit_loop.py list               # 실험 목록
  python3 analysis/scripts/bandit_loop.py run 7 --stage full --jobs 8
  python3 analysis/scripts/bandit_loop.py final "fixed:A" "fixed:B" "linucb:feat=base,alpha=0.2,lam=3.5,warm=1"   # 최종 확인 (한 번만, 설정 직접)
  python3 analysis/scripts/bandit_summary.py                 # → analysis/recommender/bandit_v1/*.csv (+ bandit_full/summary.csv → stage1_summary.csv)
  python3 analysis/scripts/bandit_export_warm.py             # → data/recommend/bandit_v1/warm_start.json
  ```
  1단계 `bandit_replay.py` 결과(첫 화면 · 장바구니에서 Thompson · 그룹 Thompson · LinUCB 첫 비교, 정책별 합계): `bandit_v1/stage1_summary.csv` (원본 `data/rec_compare/bandit_full/`, git 제외).

---

## 한계

- **가짜 클릭**: 웹 재생 · 밴딧의 클릭은 "추천 상품이 그 손님의 실제 다음 장바구니에 있었나"로 만든 시뮬레이션이다. 추천을 보고 마음이 바뀌는 효과는 없다. 실제 손님 클릭은 웹 `rec_events` 로 따로 모아야 한다.
- **27개 상품군**: 우리 상품을 Instacart 코너에 연결한 대리 상품군이다. 같은 코너의 여러 상품이 한 상품군이 되고, 한국 편의점 SKU 와 맞지 않는다.
- **미국 데이터**: 미국 식료품 온라인 장보기 주문이다. 편의점 · 한국 손님의 장바구니 크기 · 재구매 주기와 다르다.
- **연관이지 인과가 아님**: LightGBM · SHAP 방향은 모델이 배운 연관이다.
- 오프라인 지표의 신뢰구간은 1-보완 · 3 · 5 에만 있다. 1 · 2 의 표와 4 의 seed 범위는 구간이 아니다.

## 다음 단계

- 시연 · 실제 운영의 `rec_events` (밴딧이면 `bandit_episodes` 의 선택 확률 포함) 로 오프라인 정책 평가 — 가짜 클릭 대신 실제 클릭으로 A · B · 밴딧 비교
- 밴딧: 최종 확인 여유가 작음 (B 대비 +8 ±14). λ 3.25 + 미리 학습은 개발용에서 여유가 더 컸지만 최종 확인용에서는 안 돌려 봄 (같은 표본을 다시 쓰면 '한 번만' 규칙을 깸 → 새 표본 필요)
- 상품 매핑: 대리 상품군을 실제 판매 상품 기준으로 다시 검토
- 첫 화면 LightGBM: 웹 재생에서 R 과 겹침 → 실제 손님 기록이 쌓이면 다시 비교

## 웹 추천 구성 요약 (어떤 환경 변수로 무엇이 켜지나)

| 환경 변수 | 기본 | 값 | 무엇이 바뀌나 | 근거 실험 |
|---|---|---|---|---|
| (없음) | — | — | 첫 화면 단골 = R, 처음 온 손님 = 인기순, 장바구니 = A (방금 담은 상품 S→C 2칸 + 장바구니 전체 1칸) | 1 |
| `PICKUP_REC_HOME_MODEL` | `r` | `lgbm` | 첫 화면 단골 3자리를 LightGBM 순위로 (lightgbm · 모델 없으면 r) | 2 |
| `PICKUP_REC_LGBM_EMPTY_BASKET` | `zero` | `fill` | LGBM 첫 화면에서 빈 장바구니 특징 처리 | 2 · 4 |
| `PICKUP_REC_CART_MODE` | `A` | `B` · `C` · `D` · `R+sc_new` · `R+newpop` · `R+lgbm` · `bandit` | 장바구니 3칸 방식 (비교용), `bandit` = 손님마다 LinUCB 가 고름 | 4 · 5 |
| `PICKUP_NEWITEM_MODE` | `sc` | `sc_new` · `newpop` · `lgbm` | 장바구니 A 의 3칸째 '새 상품 칸' | 3 · 4 |
| `PICKUP_BANDIT_LEARN` · `_EPS` · `_ALPHA` · `_LAMBDA` · `_IDLE_MIN` | `1` · `0.05` · `0.2` · `3.5` · `30` | | 밴딧 학습 여부 · 무작위 팔 확률 · 탐색 폭 · 새 상품 가중치 · 세션 마감(분). 시연: `LEARN=0 EPS=0` | 5 |

자세한 사용법과 시연 순서는 [`../README.md`](../README.md) 의 추천 절.
