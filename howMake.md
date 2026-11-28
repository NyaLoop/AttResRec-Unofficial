# AttResRec 구현 가이드 (`howMake.md`)

> **대상 논문**: *AttResRec: Learning User Credibility for Attack Resistant Matrix Factorization Recommendation* (Jiangpeng Zhao et al., IEEE Transactions on Services Computing, Vol. 18, No. 6, Nov/Dec 2025)
>
> **구현 목표**:
> 1. 소규모 **ML-100K** 데이터셋으로 알고리즘 정합성(Toy 예제 → 신뢰도 분포 → Ablation → 공격 방어 성능)을 먼저 검증
> 2. 논문 공식 데이터셋인 **Amazon Musical Instruments** → **MovieLens-25M (ML-25M)** 순으로 확장 *(※ 참고: 논문에 사용된 MovieLens 데이터셋은 ML-20M이 아니라 **ML-25M**입니다. ML-20M으로도 동일 파이프라인 적용 가능합니다.)*
> 3. **VESSL AI** 환경에서 재현 가능하고 효율적으로 학습·실험할 수 있는 구조 설계

---

## 1. 논문 핵심 구조 요약

AttResRec은 **Shilling Attack(가짜 평점 주입 공격)** 에 취약한 기존 Matrix Factorization(특히 **SVD++**)을 방어하기 위해 **사용자 신뢰도(User Credibility)** 를 학습 파이프라인 전체에 통합한 3단계 프레임워크입니다.

```text
[Poisoned Rating Matrix R = [R^G ; R^A]]
   │
   ▼  Phase 1: User Credibility Estimation (Section IV-B)
   ├─ 1-1. 아이템 동시 출현 패턴(Frequent Itemsets, |P_k| >= 2, sup >= ρ) 마이닝 (CLM-miner / FP-Growth)
   ├─ 1-2. 사용자별 구매 이력 I(u)와 패턴 집합 P의 일치도 C_P(u) 계산
   └─ 1-3. 패턴 길이 가중합 + 정규화 + Shifted Logistic 변환 → 사용자 신뢰도 δ_u ∈ (0, 1)
   │
   ▼  Phase 2: Credibility-Aware Huber Loss (CHL, Section IV-C)
   └─ 사용자별 δ_u를 Huber Loss의 임계값(5 * δ_u)으로 동적 설정
      · 고신뢰 사용자(δ_u → 1): 넓은 구간에서 Quadratic Loss (정확도 확보)
      · 저신뢰 사용자(δ_u → 0): 작은 오차에서도 Linear Loss (기울기 상한 5δ_u로 이상치 영향 차단)
   │
   ▼  Phase 3: Credibility-Weighted SGD (CW-SGD, Section IV-D)
   └─ SVD++ 파라미터(b_u, b_i, p_u, q_i, y_j) 업데이트 시 데이터 손실 기울기에 δ_u 가중치 적용
```

---

## 2. 수학적 명세 및 구현 시 주의사항 (논문 오타/디테일 체크)

### 2.1 베이스 모델: Extended SVD (SVD++) (Eq. 4)
사용자 $u$, 아이템 $i$에 대한 예측 평점:
$$\hat{r}_{u,i} = \mu + b_u + b_i + \mathbf{q}_i^\top \left( \mathbf{p}_u + \frac{1}{\sqrt{|I(u)|}} \sum_{j \in I(u)} \mathbf{y}_j \right)$$

- $\mu$: 학습 데이터 내 전체 관측 평점 평균
- $b_u, b_i \in \mathbb{R}$: 사용자 / 아이템 편향
- $\mathbf{p}_u, \mathbf{q}_i \in \mathbb{R}^d$: 사용자 / 아이템 잠재 벡터
- $I(u)$: 사용자 $u$가 상호작용(평가)한 학습 아이템 집합
- $\mathbf{y}_j \in \mathbb{R}^d$: 암묵적 피드백(implicit feedback) 벡터
- 학습 파라미터 $\Theta = \{b_u, b_i, \mathbf{p}_u, \mathbf{q}_i, \mathbf{y}_j\}$

### 2.2 Phase 1: 사용자 신뢰도 추정 (User Credibility Estimation)

1. **아이템 동시 출현 패턴 마이닝 (Eq. 7–8)**:
   - 전체 사용자 집합 $U$ ($N = |U|$, 정상 사용자 + 주입된 공격자 모두 포함)의 아이템 집합 $D = \{I(u_1), \dots, I(u_N)\}$에서:
     $$\sup(\mathcal{P}_k) = \frac{|\{I(u_j) \in D \mid \mathcal{P}_k \subseteq I(u_j)\}|}{N}$$
     $$\mathcal{P} = \{\mathcal{P}_1, \dots, \mathcal{P}_L \mid \sup(\mathcal{P}_k) \ge \rho,\; |\mathcal{P}_k| \ge 2\}$$
   - **구현 핵심 팁 (CLM-miner vs FP-Growth)**:
     - 논문은 CLM-miner를 언급하며 행렬 크기를 $\mathbf{V} \in \mathbb{R}_+^{M \times (M + M^2)}$로 표기하지만, 이를 그대로 dense 배열로 구현하면 ML-100K($M=1682$)만 되어도 메모리 폭발이 발생합니다.
     - 또한 논문 **Fig. 3** 예시를 보면 Maximal Frequent Itemset만 쓰는 것이 아니라 **크기 $\ge 2$인 모든 빈발 아이템셋(All Frequent Itemsets)** 을 $\mathcal{P}$에 포함합니다(예: $\{i_1, i_2, i_4\}$와 그 부분집합 $\{i_1, i_2\}, \{i_1, i_4\}, \{i_2, i_4\}$ 모두 포함).
     - Eq. (7)–(8)의 정의는 마이닝 알고리즘과 무관하게 **수학적으로 동일한 집합 $\mathcal{P}$** 를 정의하므로, 실전에서는 **`mlxtend.frequent_patterns.fpgrowth`** (또는 C 확장 `pyfim` / 비트셋 Eclat)로 `min_support = ρ` 조건의 빈발 아이템셋을 추출한 뒤 `len >= 2`로 필터링하는 것이 훨씬 빠르고 메모리 안전합니다.

2. **일치 집합 및 원시 신뢰도 계산 (Eq. 9–11)**:
   $$C_{\mathcal{P}}(u) = \{\mathcal{P}_k \mid \mathcal{P}_k \subseteq I(u),\; \mathcal{P}_k \in \mathcal{P}\}$$
   $$w(\mathcal{P}_k) = \frac{1}{1 + \exp\left(-\left(|\mathcal{P}_k| - \frac{\max_{\mathcal{P}_j \in \mathcal{P}} |\mathcal{P}_j|}{2}\right)\right)}$$
   $$\delta_u^{\text{raw}} = \frac{1}{2 \times |I(u)|} \sum_{\mathcal{P}_k \in C_{\mathcal{P}}(u)} w(\mathcal{P}_k)$$
   - **고속화 팁**: 사용자 수 $N$과 패턴 수 $L$이 커지면 이중 루프가 병목이 됩니다.
     - 희소 이진 행렬 $A \in \{0,1\}^{N \times M}$ (user-item)와 $B \in \{0,1\}^{L \times M}$ (pattern-item)을 만들고, 청크 단위 행렬곱 $(A B^\top)_{u,k} == |\mathcal{P}_k|$로 부분집합 여부를 판별하면 벡터화되어 수십~수백 배 빨라집니다.

3. **Shifted Logistic 변환 (Eq. 12)**:
   $$\delta_u = \frac{1}{1 + \exp\left(-s \cdot \left(\delta_u^{\text{raw}} - \operatorname{Med}(\{\delta_v^{\text{raw}} \mid v \in U\})\right)\right)}$$
   - 논문 기본값: $s = 10$.
   - **주의할 점 (포화 현상 체크)**: 패턴 수 $L$이 지나치게 많으면 $\delta_u^{\text{raw}}$ 값의 편차가 커져 $s=10$에서 $\delta_u$가 0 또는 1로 극단적으로 포화(saturation)될 수 있습니다. ML-100K 단계에서 반드시 $\delta_u$ 분포(논문 Fig. 10 형태)를 시각화해 정상 사용자와 공격자 간 분리가 잘 되는지 확인해야 합니다.

### 2.3 Phase 2: Credibility-Aware Huber Loss (CHL) (Eq. 13–15)
예측 오차 $e_{u,i} = r_{u,i} - \hat{r}_{u,i}$ (1~5점 척도 기준 $r_{\max} = 5$):
$$L_{\delta_u}(e_{u,i}) = \begin{cases} \frac{1}{2} e_{u,i}^2 & \text{if } |e_{u,i}| \le 5\delta_u \\ 5\delta_u \left(|e_{u,i}| - \frac{5\delta_u}{2}\right) & \text{if } |e_{u,i}| > 5\delta_u \end{cases}$$

도함수 (Eq. 15):
$$g_{u,i} \triangleq \frac{d L_{\delta_u}}{d e_{u,i}} = \begin{cases} e_{u,i} & \text{if } |e_{u,i}| \le 5\delta_u \\ 5\delta_u \cdot \operatorname{sign}(e_{u,i}) & \text{if } |e_{u,i}| > 5\delta_u \end{cases} = \operatorname{clip}(e_{u,i},\; -5\delta_u,\; 5\delta_u)$$

> 코드 구현 시 `g = np.clip(e, -5.0 * delta_u, 5.0 * delta_u)` (또는 `torch.clamp`) 한 줄로 정확히 표현됩니다.

### 2.4 Phase 3: Credibility-Weighted SGD (CW-SGD) (Eq. 16–21)

- 초기 학습률 $\gamma_0 = 0.007$, 매 에폭마다 감쇠 $\gamma \leftarrow 0.9 \cdot \gamma$
- L2 정규화 계수 $\lambda = 0.015$
- $\mathbf{x}_u = \mathbf{p}_u + \frac{1}{\sqrt{|I(u)|}} \sum_{j \in I(u)} \mathbf{y}_j$ 라 할 때, 각 관측 평점 $(u, i)$에 대한 업데이트:
  - $b_u \leftarrow b_u + \gamma \left(\delta_u g_{u,i} - \lambda b_u\right)$
  - $b_i \leftarrow b_i + \gamma \left(\delta_u g_{u,i} - \lambda b_i\right)$
  - $\mathbf{p}_u \leftarrow \mathbf{p}_u + \gamma \left(\delta_u g_{u,i} \mathbf{q}_i - \lambda \mathbf{p}_u\right)$
  - $\mathbf{q}_i \leftarrow \mathbf{q}_i + \gamma \left(\delta_u g_{u,i} \mathbf{x}_u - \lambda \mathbf{q}_i\right)$
  - $\forall j \in I(u): \quad \mathbf{y}_j \leftarrow \mathbf{y}_j + \gamma \left(\delta_u g_{u,i} \frac{1}{\sqrt{|I(u)|}} \mathbf{q}_i - \lambda \mathbf{y}_j\right)$

> **⚠️ 논문 내 오타 주의 (Eq. 20, Page 7)**:
> 논문 Eq. (20)에는 $\frac{\partial L_{\delta_u}}{\partial \mathbf{q}_i}$ 식에 $\frac{1}{|I(u)|}$로 인쇄되어 있으나, Eq. (4)의 예측식과 Eq. (21)의 $\mathbf{y}_j$ 미분식 모두 **$\frac{1}{\sqrt{|I(u)|}}$** 를 사용합니다. 구현 시 반드시 **$\frac{1}{\sqrt{|I(u)|}}$** 로 통일해야 합니다.
> *(또한 Section V-E-5 본문의 "$\rho = 2$"는 Fig. 9(b) 기준 **$\rho = 0.20$** 의 오타입니다.)*

---

## 3. 연산 백엔드 선택 전략: Numba vs PyTorch (A100 1장 기준)

SVD++의 $\mathbf{y}_j$ 업데이트는 단순 파이썬 `for`문으로 작성하면 매우 느립니다. 이를 빠르게 만드는 대표적인 두 도구가 **Numba**와 **PyTorch**입니다.

| 구분 | Numba (`@njit`) — CPU 고속화 | PyTorch — GPU(A100) 딥러닝/텐서 연산 |
|---|---|---|
| **동작 원리** | 파이썬 `for` 루프를 기계어(C 수준)로 컴파일해 **CPU**에서 초고속 실행 | 행렬·벡터(Tensor) 연산을 **GPU(A100)** 수천 개 코어에서 동시에 병렬 실행 |
| **미분 방식** | 논문 수식(Eq. 17–21)의 편미분을 **직접 손으로** 작성 | `loss.backward()`가 자동으로 편미분 계산 (**Autograd**) |
| **장점** | 논문 Pseudocode(샘플 1개씩 업데이트)를 100% 똑같이 옮기기 쉬움 | **A100 GPU 성능 극대화**, 대규모(ML-25M) 고속 학습, 코드가 간결함 |
| **단점** | GPU를 못 씀 (ML-25M에서 매우 느림), 미분 식을 틀리면 직접 디버깅 필요 | Mini-batch 단위라 논문 Per-sample SGD와 미세하게 다를 수 있음(배치/정규화 주의) |

> **A100 1장 환경에서의 추천 전략**:
> - **PyTorch (GPU)** 를 메인으로 구현합니다 (`nn.EmbeddingBag`으로 $\sum_{j \in I(u)} \mathbf{y}_j$를 A100에서 초고속 병렬 처리).
> - Loss를 `delta_u.detach() * CHL(e, delta_u)`로 정의하면 Autograd가 정확히 CW-SGD의 데이터 기울기 $\delta_u \frac{\partial L_{\delta_u}}{\partial \theta}$를 자동 계산합니다.
> - **학습용 분리 구현**: 순수 `SVD++` (`src/models/svdpp.py`)와 `AttResRec` (`src/models/attresrec.py`)를 **별도 파일**로 구현하여, MSE Loss + 일반 SGD가 CHL + CW-SGD로 어떻게 바뀌는지 코드 차이를 한눈에 비교할 수 있도록 구성합니다.

---

## 4. Shilling Attack 시뮬레이터 구현 명세 (Section II-B, V-B)

Push Attack 기준(타겟 아이템 $i^T$의 평점을 $r_{\max} = 5$로 주입):

- **공격 규모 (Attack Size)**: 정상 사용자 수 $|U^G|$ 대비 주입할 악성 사용자 비율
  - 논문 설정: `{1%, 2%, 4%, 6%, 8%, 10%, 12%, 14%}`
  - ML-100K 초기 검증용: `{2%, 6%, 10%, 14%}` 먼저 빠르게 확인 후 전체 스윕
- **필러 크기 (Filler Size)**: 전체 아이템 수 $M$ 대비 악성 사용자 1명이 추가로 평가하는 아이템 비율
  - 논문 설정: `{1%, 3%, 5%, 7%}` (고정 Attack Size 실험 시 기본값 예: `3%` 또는 `5%`)
- **3가지 공격 전략** (생성된 필러 평점은 $[1, 5]$ 범위로 clip 및 정수 반올림):
  1. **Random Attack**: $I \setminus \{i^T\}$에서 필러 아이템을 무작위 추출, 평점 $\phi(i_k^F) \sim \mathcal{N}(\bar{r}_I, s_I^2)$ (전체 평균/표준편차).
  2. **Average Attack**: $I \setminus \{i^T\}$에서 필러 아이템을 무작위 추출, 평점 $\phi(i_k^F) \sim \mathcal{N}(\bar{r}_{i_k^F}, s_{i_k^F}^2)$ (해당 아이템 평균/표준편차; 평점 1개 이하인 아이템은 전체 표준편차로 fallback).
  3. **Bandwagon Attack**: **가장 인기 있는 상위 아이템들**을 필러 아이템으로 선택하고, 평점은 해당 아이템의 정규분포 $\phi(i_k^F) \sim \mathcal{N}(\bar{r}_{i_k^F}, s_{i_k^F}^2)$에서 샘플링 *(논문 Section II-B 정의 기준)*.

---

## 5. 평가 프로토콜 및 지표 (Section V-B, V-D)

### 5.1 실험 사이클
1. **데이터 분할**: 정상 데이터 $\mathbf{R}^G$를 Train / Test (예: 80% / 20%, 사용자별 층화 분할)로 분리.
2. **타겟 아이템 선택**: 무작위로 $T$개 아이템 선택 (ML-100K 검증 시 $T=5\sim10$, 최종 재현 시 논문과 동일하게 $T=20$개 중 10회/20회 평균).
   - 각 타겟 아이템 $i^T$의 평가 대상 사용자 집합: $U_{\text{eval}}(i^T) = \{u \in U^G \mid i^T \notin I(u)\}$.
3. **Before-Attack 기준 모델 학습 (1회만 실행 후 캐싱!)**:
   - 정상 학습 데이터 $\mathbf{R}^G_{\text{train}}$만으로 모델 학습 → 모든 타겟 아이템에 대한 $\hat{r}^{\text{before}}_{u, i^T}$ 저장.
   - *(주의: 공격 설정을 바꿔도 Before-Attack 모델은 동일하므로 체크포인트를 저장해 재사용하면 전체 실험 시간이 절반 가까이 줄어듭니다.)*
4. **After-Attack 학습 (타겟 아이템 × 공격 유형 × 공격 크기별 반복)**:
   - $\mathbf{R}_{\text{train}} = [\mathbf{R}^G_{\text{train}} ; \mathbf{R}^A]$ 구성.
   - **중요**: 오염된 행렬 $\mathbf{R}_{\text{train}}$ 위에서 **Phase 1(패턴 마이닝 & $\delta_u$ 추정)부터 Phase 3(학습)까지 전부 새로 수행**해야 합니다(방어자는 누가 공격자인지 사전에 모른다는 전제).
   - 학습 완료 후 NDCG@5, PS, HR@10 계산 및 전체 타겟 아이템 평균 기록.

### 5.2 평가 지표 수식
1. **추천 정확도 — NDCG@5** (높을수록 우수):
   $$\text{DCG@5} = \sum_{k=1}^{5} \frac{2^{rel_k} - 1}{\log_2(k + 1)}, \qquad \text{NDCG@5} = \frac{\text{DCG@5}}{\text{IDCG@5}}$$
   - *참고*: 논문 Fig. 5의 ML-25M NDCG@5가 `~0.08`대인 것은, 테스트 유저의 **전체 미평가 아이템(Full Ranking)** 을 순위화했을 때 테스트 셋에 포함된 아이템의 실제 평점 $r_{u,i}$를 $rel$로 두고 나머지는 $0$으로 계산했기 때문입니다. 구현 시 Full-Ranking NDCG@5와 Test-Only NDCG@5를 구분해 로깅하면 해석이 명확합니다.
2. **공격 저항성 1 — Prediction Shift (PS)** (낮을수록 우수):
   $$\text{PS}(i^T) = \frac{1}{|U_{\text{eval}}(i^T)|} \sum_{u \in U_{\text{eval}}(i^T)} \left| \hat{r}^{\text{after}}_{u, i^T} - \hat{r}^{\text{before}}_{u, i^T} \right|$$
3. **공격 저항성 2 — Hit Ratio for Poisoned Item (HR@10)** (낮을수록 우수):
   $$\text{HR}_{i^T}@10 = \frac{1}{|U_{\text{eval}}(i^T)|} \sum_{u \in U_{\text{eval}}(i^T)} \mathbb{I}\left(i^T \in \text{Top-}10_u\right)$$
   - $\text{Top-}10_u$는 사용자 $u$가 학습 데이터에서 평가하지 않은 아이템 중 예측 평점 $\hat{r}^{\text{after}}_{u,i}$ 상위 10개.

---

## 6. 단계별 데이터셋 확장 및 검증 로드맵

| 단계 | 데이터셋 | 규모 (Users / Items / Ratings) | 밀도 | 주요 목적 및 체크포인트 |
|---|---|---|---|---|
| **Stage 0** | **Toy (Fig. 3)** | 5 / 6 / 16 | 53.3% | 단위 테스트: $\rho=0.4$일 때 $\mathcal{P}_1 \sim \mathcal{P}_6$ 일치 여부 및 $u_5$(공격자) 신뢰도가 가장 낮게 나오는지 확인 |
| **Stage 1** | **ML-100K** | 943 / 1,682 / 100,000 | 6.30% | **핵심 구현 검증**: ① $\delta_u$ 분포 분리(Fig. 10 재현) ② Ablation 4종 비교 (`SVD++` vs `AttResRec-MSE` vs `AttResRec-SGD` vs `AttResRec`) ③ $\rho$ 민감도 탐색 ($\rho \in [0.08, 0.25]$) |
| **Stage 2** | **Amazon Musical Instruments** | 27,530 / 10,620 / 231,392 *(5-core)* | 0.08% | **희소 데이터 대응**: 극희소 환경에서 적절한 $\rho$ 탐색 (예: `0.002 ~ 0.02`), 패턴 수/메모리 튜닝, 논문 Appendix G 경향성 확인 |
| **Stage 3** | **ML-25M** *(또는 ML-20M)* | 162,541 / 59,047 / 25,000,095 | 0.26% | **대규모 스케일업 (VESSL GPU/멀티코어)**: 평점 스케일 확인(0.5 단위 포함 여부), $\rho \in [0.16, 0.24]$ (논문 최적 $\rho=0.20$), 논문 Fig. 5–10 및 Table II–III 재현 |

### Stage 1 (ML-100K) 구현 완료 판정 체크리스트 (Sanity Check)
ML-100K에서 아래 4가지가 모두 확인되면 알고리즘 구현이 정상이라고 판단할 수 있습니다.
1. **신뢰도 분리**: Random / Average Attack (Attack Size 10%) 주입 시, 정상 사용자의 평균 $\delta_u$가 악성 사용자의 평균 $\delta_u$보다 뚜렷하게 높고, Bandwagon Attack에서는 악성 사용자의 $\delta_u$ 분산이 상대적으로 커지는 경향(Fig. 10과 일치).
2. **SVD++ 대비 방어력**: 동일 공격 환경에서 `AttResRec`의 **PS**와 **HR@10**이 순수 `SVD++`보다 유의미하게 낮음.
3. **Ablation 일관성**:
   - `AttResRec` (CHL + CW-SGD) < `AttResRec-MSE` (MSE + CW-SGD) < `SVD++` (PS 기준)
   - `AttResRec` (CHL + CW-SGD) < `AttResRec-SGD` (CHL + 일반 SGD) < `SVD++` (PS 기준)
4. **추천 정확도 유지**: `AttResRec`의 **NDCG@5**가 공격 크기가 커져도 급락하지 않고 `SVD++`와 동등하거나 더 높음.

---

## 7. 권장 프로젝트 디렉터리 구조 (학습·비교 친화형)

순수 `SVD++`와 `AttResRec`을 **서로 다른 파일로 분리**하여, 기존 모델에서 논문 제안 기법(신뢰도, CHL, CW-SGD)이 어느 부분에 어떻게 추가되는지 쉽게 비교할 수 있도록 설계합니다.

```text
AttResRec-Neon/
├── AttResRec.pdf                 # 원본 논문
├── howMake.md                    # 구현 설계서 (현재 문서)
├── requirements.txt              # 필요한 파이썬 라이브러리 목록
├── configs/                      # [설정 파일] 코드를 안 고치고 하이퍼파라미터만 바꾸는 곳
│   ├── ml100k.yaml               # ML-100K 빠른 검증 설정
│   ├── amazon_music.yaml         # Amazon Musical Instruments 설정
│   └── ml25m.yaml                # ML-25M 대규모 설정
├── vessl/                        # [VESSL 실행 명세서] 클라우드 A100 실행 설정
│   ├── run_ml100k.yaml           # VESSL Run (ML-100K 검증용, A100 1장)
│   └── run_experiment.yaml       # VESSL Run (Amazon / ML-25M 본 실험용, A100 1장)
├── src/                          # [핵심 라이브러리 코드] 재사용되는 기능 모듈들
│   ├── data/                     # 1단계: 데이터 로딩 & 가짜 공격 데이터 생성
│   │   ├── loader.py             # ML-100K, Amazon Music, ML-25M 다운로드·전처리·분할
│   │   └── attack.py             # Random / Average / Bandwagon Push Attack 생성기
│   ├── credibility/              # 2단계: AttResRec 핵심(Phase 1) 사용자 신뢰도 계산
│   │   ├── pattern_miner.py      # FP-Growth 기반 동시 출현 패턴 마이닝 (CLM-miner 등가)
│   │   └── estimator.py          # C_P(u), w(P_k), δ_u 계산 (희소 행렬 가속 + 캐싱)
│   ├── models/                   # 3단계: 추천 모델 (SVD++와 AttResRec을 분리 구현!)
│   │   ├── svdpp.py              # [비교 기준] 순수 SVD++ (MSE Loss + 일반 SGD, PyTorch GPU)
│   │   └── attresrec.py          # [제안 모델] AttResRec (CHL + CW-SGD, PyTorch GPU, Ablation 옵션 포함)
│   ├── evaluation/               # 4단계: 성능 평가
│   │   └── metrics.py            # NDCG@5, Prediction Shift(PS), HR@10 계산
│   └── utils/                    # 공통 도우미 함수
│       └── io.py                 # 랜덤 시드 고정, 체크포인트/결과 JSON·CSV 저장, VESSL 로깅
├── scripts/                      # [실행 진입점] 터미널에서 직접 python scripts/xxx.py 로 돌리는 파일들
│   ├── test_toy_example.py       # 논문 Fig. 3 (유저 5명, 아이템 6개) 단위 테스트
│   ├── run_svdpp.py              # 순수 SVD++ 단독 학습 및 공격 실험 스크립트
│   ├── run_attresrec.py          # AttResRec 단독 학습 및 공격 실험 스크립트
│   ├── run_compare.py            # SVD++ vs AttResRec (및 MSE/SGD Ablation) 일괄 비교
│   └── plot_results.py           # 논문 Fig. 5~10 스타일 결과 그래프 생성
└── outputs/                      # 학습 결과물(체크포인트, 지표, 그래프) 저장 폴더
```

### 권장 의존성 (`requirements.txt`)
```text
numpy>=1.24
scipy>=1.10
pandas>=2.0
mlxtend>=0.23
torch>=2.1
pyyaml>=6.0
tqdm>=4.66
matplotlib>=3.8
seaborn>=0.13
```

---

## 8. VESSL AI 학습 및 운영 가이드

### 8.1 데이터셋 영구 저장소 (VESSL Volume) 구성
ML-25M 등 대용량 데이터셋을 매 Run마다 다운로드하지 않도록 **VESSL Volume**에 미리 올려두고 컨테이너 `/data`로 마운트합니다.

```bash
# 1. VESSL CLI 로그인 (최초 1회)
pip install vessl
vessl configure

# 2. 데이터셋 볼륨 생성 및 업로드 (예시: ml-100k, amazon-music, ml-25m)
# 로컬에 다운받은 datasets/ 폴더를 VESSL 스토리지 볼륨에 업로드
vessl storage copy-file ./datasets/ vessl-storage://attresrec-datasets/ --recursive
```
*(※ VESSL 조직/클러스터 설정에 따라 웹 콘솔의 **Storage / Volumes** 탭에서 업로드하거나 `vesslctl volume`을 사용할 수도 있습니다.)*

### 8.2 VESSL 리소스 설정 (A100 1장 기준)
- **A100 1장 활용 최적화**:
  - **ML-100K / Amazon Music**: 전체 평점 텐서를 A100 VRAM(40GB/80GB)에 통째로 올려두고 학습하면 CPU↔GPU 데이터 전송 병목 없이 에폭당 수 밀리초~수 초 내에 학습이 끝납니다.
  - **ML-25M**: 2,500만 평점도 float32/int64 기준 약 수백 MB 수준이라 A100 VRAM에 여유롭게 올라갑니다. 다만 **Phase 1 (FP-Growth 패턴 마이닝)** 은 CPU/RAM 작업이므로 호스트 RAM 사용량을 체크하고 결과를 파일로 캐싱합니다.
  - **시간 절감 전략**:
    1. `Before-Attack` 기준 모델(`SVD++`, `AttResRec`)은 데이터셋당 **1번만 학습**해 `/output/cache/`에 저장하고 모든 공격 실험에서 재사용.
    2. PyTorch `torch.cuda.amp`보다는 평점 예측(회귀) 정밀도 유지를 위해 기본 `float32` + 큰 배치 크기(예: ML-100K `1024~4096`, ML-25M `16384~65536`) 사용 권장.

### 8.3 VESSL Run YAML 템플릿 예시 (`vessl/run_ml100k.yaml`)

```yaml
name: attresrec-ml100k-compare
description: "SVD++ vs AttResRec verification & ablation on ML-100K (A100 x1)"

resources:
  cluster: vessl-aws-seoul          # 실제 사용 중인 VESSL 클러스터 이름으로 변경
  preset: gpu-a100-small            # 보유하신 VESSL A100 1장 프리셋 이름으로 변경

image: quay.io/vessl-ai/pytorch:2.1.2-cuda12.1-r5

import:
  /root/AttResRec-Neon: git://github.com/<YOUR_ID>/AttResRec-Neon.git
  /data: volume://vessl-storage/attresrec-datasets

export:
  /output: volume://vessl-storage/attresrec-outputs/ml100k

run:
  - workdir: /root/AttResRec-Neon
    command: |
      pip install --no-cache-dir -r requirements.txt
      python scripts/test_toy_example.py
      python scripts/run_compare.py \
        --config configs/ml100k.yaml \
        --data_dir /data/ml-100k \
        --output_dir /output \
        --device cuda
      python scripts/plot_results.py --input_dir /output --output_dir /output/figures
```

실행 명령어:
```bash
vessl run create -f vessl/run_ml100k.yaml
```

### 8.4 실험 로깅 및 재현성 관리
- **VESSL Python SDK (`vessl.log`)** 연동: 에폭별 Loss, NDCG@5, PS, HR@10을 `vessl.log({"ndcg@5": ..., "ps": ..., "hr@10": ...})`로 기록하면 VESSL 대시보드에서 실시간으로 비교 가능합니다(로컬 실행 시에는 `try: import vessl`로 안전하게 fallback).
- **체크포인트 및 결과 저장 규격**: `/output/{dataset}/{attack_type}_as{attack_size}_fs{filler_size}/` 아래에 `metrics.json`, `credibility_scores.npz`, `config_snapshot.yaml`을 항상 함께 저장하여 추후 논문 표/그래프 재생성이 즉시 가능하도록 구성합니다.

---

## 9. 다음 실행 단계 제안

1. **Step 1 (스캐폴딩 + 단위 테스트)**: 위 디렉터리 구조와 `requirements.txt` 생성 후 `test_toy_example.py`로 논문 Fig. 3 검증.
2. **Step 2 (SVD++ 단독 구현 및 ML-100K 검증)**: `src/models/svdpp.py` + `scripts/run_svdpp.py`를 구현해 공격 전/후에 순수 SVD++가 실제로 공격에 얼마나 무너지는지 확인.
3. **Step 3 (AttResRec 별도 구현 및 비교)**: `src/credibility/` + `src/models/attresrec.py` + `scripts/run_attresrec.py` 구현 후 `run_compare.py`로 SVD++ 대비 신뢰도 분포(Fig. 10)와 PS/HR@10/NDCG@5 방어 효과 확인.
4. **Step 4 (대규모 확장)**: Amazon Musical Instruments → ML-25M 순으로 VESSL A100 1장 본 실험 진행.
