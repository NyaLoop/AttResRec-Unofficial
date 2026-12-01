"""
================================================================================
src/credibility/pattern_miner.py — 아이템 동시 출현 패턴 마이닝 (Phase 1-1)
--------------------------------------------------------------------------------
논문 Section IV-B (Eq. 7, Eq. 8) 구현:
  sup(P_k) = |{ u ∈ U | P_k ⊆ I(u) }| / N
  P = { P_k | sup(P_k) >= ρ,  |P_k| >= 2 }

[학부생 참고 - 왜 CLM-miner 대신 FP-Growth를 쓰나요?]
1. 논문은 빈발 아이템셋을 찾기 위해 CLM-miner를 언급하지만, Eq. (7)-(8)과 Fig. 3이
   정의하는 패턴 집합 P는 "지지도 >= ρ이고 크기가 2 이상인 모든 빈발 아이템셋"입니다.
2. 즉, 어떤 정확한 빈발 아이템셋 마이닝(Frequent Itemset Mining) 알고리즘을 써도
   결과 집합 P는 수학적으로 100% 동일합니다.
3. 파이썬 표준 라이브러리인 mlxtend의 FP-Growth에 "Apriori 사전 필터링"
   (혼자서도 지지도가 ρ 미만인 아이템은 미리 제거)을 결합하면,
   메모리를 거의 쓰지 않으면서 ML-25M에서도 매우 빠르게 동일한 P를 추출할 수 있습니다.
================================================================================
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth
from scipy.sparse import csr_matrix


def mine_cooccurrence_patterns(
    user_items: List[np.ndarray],
    num_items: int,
    min_support: float,
    max_pattern_len: Optional[int] = 4,
    verbose: bool = False,
) -> Tuple[List[Tuple[int, ...]], np.ndarray]:
    """
    전체 유저의 상호작용 기록 D = {I(u_1), ..., I(u_N)}에서
    동시 출현 패턴 집합 P = {P_1, ..., P_L}을 추출합니다.

    매개변수:
      - user_items      : 유저별 구매(평가) 아이템 ID 배열 리스트 (길이 = N)
      - num_items       : 전체 아이템 개수 M
      - min_support     : 최소 지지도 임계값 ρ ∈ (0, 1) (예: ML-100K 0.15, ML-25M 0.20)
      - max_pattern_len : 탐색할 패턴의 최대 길이 (None이면 제한 없음. 조합 폭발 방지용 기본 4)
      - verbose         : 추출된 패턴 수와 소요 통계 출력 여부

    반환값:
      - patterns : 패턴 튜플 리스트, 각 원소는 정렬된 아이템 ID 튜플 (예: [(0, 3), (0, 1, 3), ...])
      - supports : 각 패턴의 지지도 sup(P_k) 배열 (float64, 길이 = L)
    """
    num_users = len(user_items)
    if num_users == 0:
        return [], np.array([], dtype=np.float64)

    # ------------------------------------------------------------------
    # Step 1: Apriori 성질을 이용한 사전 필터링 (핵심 속도/메모리 최적화!)
    # ------------------------------------------------------------------
    # 어떤 아이템 i 혼자서 나타난 비율이 ρ 미만이면, i를 포함한 어떤 조합도
    # 절대로 지지도가 ρ 이상이 될 수 없습니다.
    # 따라서 개별 빈도가 min_count = ceil(ρ * N) 이상인 아이템만 남깁니다.
    min_count = math.ceil(min_support * num_users - 1e-12)
    item_counts = np.zeros(num_items, dtype=np.int64)
    for items in user_items:
        if len(items) > 0:
            # 유저 1명 안에서 혹시 중복 아이템이 있더라도 집합(unique) 기준으로 1회만 카운트
            uniq = np.unique(items)
            item_counts[uniq] += 1

    # 빈발 단일 아이템(frequent 1-itemsets) ID 목록
    freq_items = np.where(item_counts >= min_count)[0]
    if len(freq_items) < 2:
        if verbose:
            print(
                f"[PatternMiner] 지지도 ρ={min_support} 이상인 단일 아이템이 "
                f"{len(freq_items)}개뿐이라 크기 >= 2 패턴이 없습니다."
            )
        return [], np.array([], dtype=np.float64)

    # 원래 아이템 ID → 축소된 열 번호(0 ~ len(freq_items)-1) 매핑 배열
    orig_to_compact = np.full(num_items, -1, dtype=np.int64)
    orig_to_compact[freq_items] = np.arange(len(freq_items), dtype=np.int64)

    # ------------------------------------------------------------------
    # Step 2: 희소 이진 행렬(CSR Matrix) → Pandas Sparse DataFrame 변환
    # ------------------------------------------------------------------
    # [학부생 참고 - scipy.sparse.csr_matrix]
    # 추천 행렬은 대부분이 0(미평가)이므로, 1(평가함)이 있는 위치(row, col)만
    # 저장하는 희소 행렬(CSR)을 쓰면 메모리를 수백 배 아낄 수 있습니다.
    row_indices: List[np.ndarray] = []
    col_indices: List[np.ndarray] = []
    for u, items in enumerate(user_items):
        if len(items) == 0:
            continue
        mapped = orig_to_compact[np.unique(items)]
        valid = mapped[mapped >= 0]
        if len(valid) > 0:
            row_indices.append(np.full(len(valid), u, dtype=np.int64))
            col_indices.append(valid)

    if not row_indices:
        return [], np.array([], dtype=np.float64)

    rows = np.concatenate(row_indices)
    cols = np.concatenate(col_indices)
    data = np.ones(len(rows), dtype=bool)

    # 크기: (전체 유저 수 N) × (빈발 단일 아이템 수 M_freq)
    sparse_mat = csr_matrix((data, (rows, cols)), shape=(num_users, len(freq_items)), dtype=bool)

    # mlxtend의 fpgrowth는 bool 타입의 Pandas Sparse DataFrame에서 정수 컬럼명이 0부터 시작해야 합니다.
    # (희소 데이터셋에서 0번 아이템이 필터링되면 기존 item_id 컬럼명이 0으로 시작하지 않아 ValueError 발생)
    # 따라서 기본 RangeIndex(0 ~ len(freq_items)-1)로 fpgrowth를 실행한 뒤 원래 아이템 ID(freq_items[idx])로 복원합니다.
    df_sparse = pd.DataFrame.sparse.from_spmatrix(sparse_mat)

    # ------------------------------------------------------------------
    # Step 3: FP-Growth 실행 및 크기 >= 2 패턴만 필터링 (Eq. 8)
    # ------------------------------------------------------------------
    freq_df = fpgrowth(
        df_sparse,
        min_support=min_support,
        use_colnames=False,
        max_len=max_pattern_len,
    )

    if freq_df.empty:
        return [], np.array([], dtype=np.float64)

    # 논문 Eq. (7) 위 정의: |P_k| >= 2 인 패턴만 동시 출현 패턴으로 인정
    patterns: List[Tuple[int, ...]] = []
    supports: List[float] = []
    for sup, itemset in zip(freq_df["support"].to_numpy(), freq_df["itemsets"]):
        if len(itemset) >= 2:
            patterns.append(tuple(sorted(int(freq_items[idx]) for idx in itemset)))
            supports.append(float(sup))

    if verbose:
        max_len_found = max((len(p) for p in patterns), default=0)
        print(
            f"[PatternMiner] ρ={min_support} → 빈발 단일 아이템 {len(freq_items)}개, "
            f"추출된 동시 출현 패턴(|P_k|>=2) {len(patterns):,}개 (최대 길이={max_len_found})"
        )

    return patterns, np.array(supports, dtype=np.float64)
