# 🚢 Titanic 생존자 예측으로 배우는 Gradient Boosting 3종

타이타닉 데이터셋으로 **Gradient Boosting → XGBoost → CatBoost**를 차례로 공부하는 Colab 노트북 모음입니다.
원리를 직접 구현해 보는 것부터 시작해서, 각 라이브러리의 특징(결측치 처리, 조기 종료, 범주형 변수 처리, 모델 해석)을 실습합니다.

| 노트북 | 핵심 주제 | Colab |
|---|---|---|
| [`GradientBoosting.ipynb`](GradientBoosting.ipynb) | 부스팅 원리를 numpy로 직접 구현하고 sklearn 결과와 비교 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/A-I-eXplorers/Wooujung/blob/main/GradientBoosting.ipynb) |
| [`XGBoost.ipynb`](XGBoost.ipynb) | 결측치 자동 처리, 조기 종료, 정규화 파라미터, SHAP | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/A-I-eXplorers/Wooujung/blob/main/XGBoost.ipynb) |
| [`CatBoost.ipynb`](CatBoost.ipynb) | 원-핫 없이 범주형 변수 그대로 사용, Ordered Boosting, 대칭 트리 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/A-I-eXplorers/Wooujung/blob/main/CatBoost.ipynb) |

> 📚 **추천 학습 순서:** GradientBoosting → XGBoost → CatBoost
> 기본 원리를 먼저 이해한 뒤, 각 라이브러리가 무엇을 개선했는지 비교하며 보면 좋습니다.

---

## 📂 노트북별 내용

### 1. GradientBoosting.ipynb — 원리 이해

**목표:** Gradient Boosting이 어떻게 동작하는지 수식과 코드로 직접 확인하기

$$F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x), \qquad h_m \approx y - p \;\;(\text{log-loss 기준})$$

- **데이터:** `sklearn.datasets.fetch_openml('titanic')` (1,309명)
  - `boat`, `body` 컬럼은 생존 결과를 알려주는 정보(누수)라서 제거
  - `cabin` 첫 글자로 `deck`을 만들고, `has_deck`, `age_missing`, `family_type` 피처 추가
  - 중앙값 등 결측치 대체값은 **train 세트에서만** 계산해 test 정보 누수 방지
- **원리 구현:** numpy와 회귀 트리로 부스팅을 직접 구현
  - 초기값은 생존율의 log-odds, 잔차 $r = y - p$에 트리를 학습, 리프 값은 뉴턴 스텝으로 보정
  - 직접 구현한 결과가 sklearn `GradientBoostingClassifier`와 정확도까지 일치함을 확인
- **하이퍼파라미터 탐색**
  - `staged_predict_proba`로 `learning_rate`별 최적 트리 개수 곡선 비교
  - `GridSearchCV`로 `max_depth`, `subsample`, `min_samples_leaf` 탐색
- **평가 & 비교:** Dummy, 로지스틱 회귀, 단일 트리, 랜덤 포레스트, 과적합된 GB와 비교
- **해석:** Impurity 중요도와 Permutation 중요도 비교, 부분 의존도(PDP)로 변수의 영향 방향 확인
- 그래프에 한글이 나오도록 나눔고딕 폰트를 설치해서 사용

### 2. XGBoost.ipynb — 실전 부스팅

**목표:** XGBoost의 주요 기능과 하이퍼파라미터를 익히기

- **데이터:** `seaborn.load_dataset('titanic')` (891명)
  - `alive` 컬럼은 정답을 문자로 적은 것(누수)이라 제거
  - `family_size`, `is_alone` 피처 추가, 범주형은 원-핫 인코딩
  - `age` 결측치는 **채우지 않음** — XGBoost가 분기마다 결측치를 보낼 방향을 스스로 학습
- **조기 종료:** `early_stopping_rounds`로 검증 손실이 더 줄지 않으면 학습 중단, 학습 곡선으로 과적합 시점 확인
  (XGBoost 2.0 이상에서는 생성자에 넣어야 함)
- **하이퍼파라미터:** `max_depth`, `min_child_weight`, `gamma`, `subsample`, `colsample_bytree`, `reg_alpha`/`reg_lambda` 정리표와 `max_depth` 실험
- **튜닝:** `RandomizedSearchCV` (60개 조합 × 5-Fold)
- **해석:** 내장 중요도 3종(weight / gain / cover)과 SHAP (summary plot, 개별 승객 waterfall)

### 3. CatBoost.ipynb — 범주형 변수에 강한 부스팅

**목표:** XGBoost와 같은 흐름으로 CatBoost를 실습하고 차이점 이해하기

- **데이터:** XGBoost 노트북과 동일 (seaborn, 891명)
  - **원-핫 인코딩 없이** 문자열 컬럼을 그대로 넣고 `cat_features`로 지정 (피처 수 18~19개 → 11개)
  - 숫자 결측치는 CatBoost가 처리하지만, 범주형 결측치는 허용되지 않아 `'Unknown'`으로 채움
- **CatBoost 고유 개념:** Ordered Target Statistics, Ordered Boosting, 대칭 트리(Oblivious Tree)
- **CatBoost 고유 기능:** `Pool`, `use_best_model`, `get_feature_importance` (PredictionValuesChange / LossFunctionChange)
- **XGBoost ↔ CatBoost 파라미터 대응표** (`iterations` ↔ `n_estimators`, `depth` ↔ `max_depth`, `l2_leaf_reg` ↔ `reg_lambda` 등)
- **비교 실험:** 같은 설정에서 범주형을 그대로 넣은 경우와 원-핫 인코딩한 경우의 CV 점수 비교

---

## 📊 실행 결과 요약

| 모델 | 데이터 (test 크기) | CV Accuracy | Test Accuracy | Test ROC-AUC |
|---|---|---|---|---|
| Gradient Boosting (GridSearch 최적) | OpenML 1,309명 (262명) | — ¹ | **0.847** | **0.891** |
| XGBoost 베이스라인 | seaborn 891명 (179명) | 0.823 | 0.799 | 0.845 |
| XGBoost 튜닝 | seaborn 891명 (179명) | **0.837** | 0.821 | 0.849 |
| CatBoost 베이스라인 | seaborn 891명 (179명) | 0.827 | 0.810 | 0.856 |
| CatBoost 튜닝 | seaborn 891명 (179명) | 0.824 | 0.810 | 0.856 |

¹ GradientBoosting 노트북은 정확도 대신 log-loss로 튜닝했습니다 (CV log-loss 0.437).

> ⚠️ **Gradient Boosting은 데이터셋이 달라서 직접 비교하면 안 됩니다.** OpenML 버전은 승객 수가 더 많고 전처리도 다릅니다.
> XGBoost와 CatBoost는 같은 데이터, 같은 분할(`random_state=42`)이라 비교할 수 있습니다.
> 다만 test 세트가 179명뿐이라 1~2%p 차이는 우연일 수 있으니 CV 점수를 함께 보세요.

**주요 관찰**
- 세 모델 모두 **성별(`sex`/`who`)과 객실 등급(`pclass`)** 이 가장 중요한 변수로 나타났습니다.
- `max_depth`를 키우면 train 정확도는 계속 오르지만 CV 정확도는 떨어집니다 → 부스팅은 얕은 트리(2~4)가 유리합니다.
- `learning_rate`를 낮추면 필요한 트리 수가 늘어납니다 (0.3 → 12개, 0.1 → 46개, 0.03 → 137개).
- CatBoost는 **기본값만으로도 성능이 좋아서** 튜닝 효과가 거의 없었습니다.
- CatBoost에서 범주형을 그대로 넣었을 때(0.827)가 원-핫 인코딩했을 때(0.809)보다 높았습니다.

---

## 🔍 세 모델 한눈에 비교

| 항목 | Gradient Boosting (sklearn) | XGBoost | CatBoost |
|---|---|---|---|
| 결측치 | 직접 채워야 함 | 자동 처리 (분기 방향 학습) | 숫자형은 자동, 범주형은 문자열로 채워야 함 |
| 범주형 변수 | 원-핫 등 인코딩 필요 | 인코딩 필요 (`enable_categorical`도 가능) | **그대로 사용** (`cat_features`) |
| 정규화 | `subsample`, `min_samples_leaf` | L1/L2, `gamma`, `min_child_weight` | `l2_leaf_reg`, `random_strength` |
| 트리 구조 | 일반 트리 | 일반 트리 (depth-wise) | 대칭 트리 (Oblivious) |
| 조기 종료 | `n_iter_no_change` | `early_stopping_rounds` | `early_stopping_rounds` + `use_best_model` |
| 기본값 성능 | 보통 | 좋음 | 매우 좋음 |
| 속도 | 느림 | 빠름 | 학습은 다소 느림, 예측은 빠름 |

---

## ▶️ 실행 방법

1. 위 표의 **Open in Colab** 배지를 누르거나, 노트북 파일을 Colab에 업로드합니다.
2. **런타임 → 모두 실행**을 누릅니다.

| 노트북 | 추가 설치 | 소요 시간 (Colab CPU 기준) |
|---|---|---|
| GradientBoosting | 나눔 폰트 (`apt-get`) | GridSearch 포함 수 분 |
| XGBoost | `shap` | 튜닝 포함 1~2분 |
| CatBoost | `catboost`, `shap` | 튜닝 포함 수 분 |

데이터는 seaborn / OpenML에서 자동으로 불러오므로 따로 다운로드할 필요가 없습니다.

## 🛠 사용 라이브러리

`numpy` · `pandas` · `matplotlib` · `seaborn` · `scikit-learn` · `xgboost` · `catboost` · `shap`

## 💡 참고 사항

- **CatBoost + 최신 scikit-learn:** `cat_features`를 리스트로 넘기면 교차검증이나 튜닝 중 `clone()` 오류가 날 수 있습니다.
  노트북에서는 **튜플**(`('sex', 'embarked', 'who', 'deck')`)로 넘겨서 해결했습니다.
- XGBoost와 CatBoost 노트북은 한글 폰트 설정 없이도 보이도록 그래프 라벨을 영어로 썼습니다.

## 🚀 다음 단계

- `HistGradientBoostingClassifier` (sklearn의 빠른 부스팅, 결측치·범주형 직접 처리)
- LightGBM과 비교
- 같은 데이터와 같은 분할로 세 모델을 다시 돌려 공정하게 비교하기
