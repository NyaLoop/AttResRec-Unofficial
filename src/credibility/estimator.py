"""
================================================================================
src/credibility/estimator.py — 사용자 신뢰도 점수(δ_u) 계산 모듈 (Phase 1-2)
--------------------------------------------------------------------------------
논문 Section IV-B의 핵심 수식 Eq. (9) ~ Eq. (12)를 그대로 구현합니다.

1. 일치 집합 (Consistency Set, Eq. 9):
     C_P(u) = { P_k ∈ P | P_k ⊆ I(u) }
   → 글로벌 동시 출현 패턴 중, 유저 u의 구매 이력 I(u) 안에 "완전히 포함"된 패턴들

2. 패턴 가중치 (Pattern Weight, Eq. 11):
     w(P_k) = 1 / (1 + exp( -(|P_k| - max_{P_j ∈ P} |P_j| / 2) ))
   → 구성 아이템 수가 많은 긴 패턴일수록 우연히 일치하기 어려우므로 더 높은 가중치 부여

3. 원시 신뢰도 점수 (Raw Credibility Score, Eq. 10):
     δ_u^raw = (1 / (2 * |I(u)|)) * sum_{P_k ∈ C_P(u)} w(P_k)
   → 1 / (2 * |I(u)|)로 나누어 구매 횟수가 많다는 이유만으로 점수가 커지는 편향을 방지

4. 최종 신뢰도 점수 (Shifted Logistic Normalization, Eq. 12):
     δ_u = 1 / (1 + exp( -s * (δ_u^raw - Median(δ^raw)) ))    (논문 기본값 s = 10)
   → (0, 1) 구간으로 매핑하여 CHL 임계값(5 * δ_u)과 CW-SGD 가중치로 바로 사용
================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix

from src.credibility.pattern_miner import mine_cooccurrence_patterns


@dataclass
class CredibilityResult:
    """Phase 1 사용자 신뢰도 추정 결과를 한곳에 묶어 반환하는 구조체."""

    credibility: np.ndarray         # 최종 δ_u ∈ (0, 1), shape=(N,), float32
    raw_credibility: np.ndarray     # 정규화 전 δ_u^raw, shape=(N,), float64
    matched_counts: np.ndarray      # 유저별 일치 패턴 개수 |C_P(u)|, shape=(N,), int64
    patterns: List[Tuple[int, ...]] # 추출된 패턴 목록 P
    pattern_weights: np.ndarray     # 각 패턴의 가중치 w(P_k), shape=(L,), float64


def compute_pattern_weights(patterns: List[Tuple[int, ...]]) -> np.ndarray:
    """
    논문 Eq. (11)에 따라 각 동시 출현 패턴 P_k의 가중치 w(P_k)를 계산합니다.
      w(P_k) = 1 / (1 + exp( -(|P_k| - max_len / 2) ))
    """
    if not patterns:
        return np.array([], dtype=np.float64)

    lengths = np.array([len(p) for p in patterns], dtype=np.float64)
    max_len = float(np.max(lengths))
    exponent = -(lengths - max_len / 2.0)
    weights = 1.0 / (1.0 + np.exp(exponent))
    return weights


def estimate_user_credibility(
    user_items: List[np.ndarray],
    num_items: int,
    min_support: float = 0.15,
    max_pattern_len: Optional[int] = None,
    sigmoid_scale: float = 10.0,
    chunk_size: int = 1024,
    verbose: bool = False,
) -> CredibilityResult:
    """
    전체 유저의 상호작용 이력(정상 + 악성 유저 모두 포함)으로부터
    각 유저의 신뢰도 점수 δ_u ∈ (0, 1)를 계산합니다.

    [학부생 참고 - 희소 행렬 곱을 이용한 고속 부분집합 판별]
    유저가 N명이고 패턴이 L개일 때 파이썬 이중 for문으로 `set(P_k).issubset(I(u))`를
    검사하면 매우 느립니다. 대신 아래와 같이 행렬 곱으로 바꾸면 수십~수백 배 빨라집니다!
      - 행렬 A (N × M_active): 유저 u가 아이템 i를 샀으면 1, 아니면 0
      - 행렬 B (L × M_active): 패턴 k에 아이템 i가 들어있으면 1, 아니면 0
      - (A @ B.T)[u, k] == |I(u) ∩ P_k|  (유저 u와 패턴 k가 공유하는 아이템 개수!)
      - 따라서 (A @ B.T)[u, k] == |P_k| 이면, P_k ⊆ I(u) (완전 포함!) 입니다.
    """
    num_users = len(user_items)

    # 1. 동시 출현 패턴 P 마이닝 (Eq. 7, 8)
    patterns, _ = mine_cooccurrence_patterns(
        user_items=user_items,
        num_items=num_items,
        min_support=min_support,
        max_pattern_len=max_pattern_len,
        verbose=verbose,
    )

    # 예외 처리: ρ가 너무 높아서 패턴이 하나도 안 뽑힌 경우
    if len(patterns) == 0:
        print(
            f"[경고] min_support={min_support}에서 추출된 동시 출현 패턴이 0개입니다! "
            "모든 유저의 신뢰도를 중립값 0.5로 설정합니다. (min_support를 낮춰주세요.)"
        )
        return CredibilityResult(
            credibility=np.full(num_users, 0.5, dtype=np.float32),
            raw_credibility=np.zeros(num_users, dtype=np.float64),
            matched_counts=np.zeros(num_users, dtype=np.int64),
            patterns=[],
            pattern_weights=np.array([], dtype=np.float64),
        )

    # 2. 패턴 가중치 w(P_k) 계산 (Eq. 11)
    num_patterns = len(patterns)
    pattern_lens = np.array([len(p) for p in patterns], dtype=np.int32)
    pattern_weights = compute_pattern_weights(patterns)

    # 패턴에 실제로 등장하는 아이템들만 추려 행렬 열 크기를 최소화
    active_items = sorted({item for p in patterns for item in p})
    item_to_col: Dict[int, int] = {item: idx for idx, item in enumerate(active_items)}
    num_active = len(active_items)

    # 패턴-아이템 희소 이진 행렬 B: shape = (L, num_active)
    b_rows: List[int] = []
    b_cols: List[int] = []
    for k, pat in enumerate(patterns):
        for item in pat:
            b_rows.append(k)
            b_cols.append(item_to_col[item])
    B = csr_matrix(
        (np.ones(len(b_rows), dtype=np.int32), (b_rows, b_cols)),
        shape=(num_patterns, num_active),
    )
    B_T = B.T.tocsc()  # (num_active, L) — 행렬곱 A_chunk @ B_T 효율화

    # 유저-아이템 희소 이진 행렬 A: shape = (N, num_active) — 벡터화 구축 (파이썬 루프 제거!)
    # 동시에 각 유저의 원래 구매 이력 크기 |I(u)|도 기록합니다 (Eq. 10 분모에 필요).
    lengths = np.fromiter((len(items) for items in user_items), dtype=np.int64, count=num_users)
    total_nnz = int(lengths.sum())
    if total_nnz == 0:
        user_lens = np.zeros(num_users, dtype=np.int64)
        A = csr_matrix((num_users, num_active), dtype=np.int32)
    else:
        all_rows = np.repeat(np.arange(num_users, dtype=np.int64), lengths)
        all_cols = np.concatenate([items for items in user_items if len(items) > 0]).astype(
            np.int64, copy=False
        )
        full_csr = csr_matrix(
            (np.ones(total_nnz, dtype=np.int32), (all_rows, all_cols)),
            shape=(num_users, num_items),
        )
        full_csr.sum_duplicates()
        full_csr.data[:] = 1
        user_lens = np.diff(full_csr.indptr).astype(np.int64)
        A = full_csr[:, active_items].tocsr()

    # 3. 청크(chunk) 단위로 A @ B_T를 계산하여 메모리 폭발 없이 C_P(u) 및 δ_u^raw 산출 (Eq. 9, 10)
    raw_cred = np.zeros(num_users, dtype=np.float64)
    matched_counts = np.zeros(num_users, dtype=np.int64)

    for start in range(0, num_users, chunk_size):
        end = min(start + chunk_size, num_users)
        # overlaps[u_local, k] = |I(u) ∩ P_k|
        overlaps = (A[start:end] @ B_T).toarray()
        # 일치 여부 마스크: 교집합 크기가 패턴 길이 |P_k|와 같으면 P_k ⊆ I(u)
        matched_mask = overlaps == pattern_lens[None, :]

        matched_counts[start:end] = matched_mask.sum(axis=1)
        # Eq. (10) 분자: sum_{P_k ∈ C_P(u)} w(P_k)
        weighted_sum = matched_mask.astype(np.float64) @ pattern_weights

        # Eq. (10) 분모: 2 * |I(u)| (0으로 나누는 오류 방지를 위해 max(|I(u)|, 1))
        denom = 2.0 * np.maximum(user_lens[start:end], 1)
        raw_cred[start:end] = np.where(user_lens[start:end] > 0, weighted_sum / denom, 0.0)

    # 4. Shifted Logistic 변환으로 최종 δ_u ∈ (0, 1) 산출 (Eq. 12)
    median_raw = float(np.median(raw_cred))
    # exp() 오버플로우 방지를 위해 지수 인자를 [-500, 500]으로 안전하게 제한
    z = np.clip(-sigmoid_scale * (raw_cred - median_raw), -500.0, 500.0)
    credibility = (1.0 / (1.0 + np.exp(z))).astype(np.float32)

    if verbose:
        print(
            f"[Credibility] δ_u 통계: min={credibility.min():.4f}, "
            f"median={np.median(credibility):.4f}, mean={credibility.mean():.4f}, "
            f"max={credibility.max():.4f}"
        )

    return CredibilityResult(
        credibility=credibility,
        raw_credibility=raw_cred,
        matched_counts=matched_counts,
        patterns=patterns,
        pattern_weights=pattern_weights,
    )


def summarize_credibility_by_group(
    credibility: np.ndarray,
    num_genuine_users: int,
) -> Dict[str, Dict[str, float]]:
    """
    정상 유저(0 ~ num_genuine_users-1)와 악성 유저(num_genuine_users ~)의
    신뢰도 분포 통계를 요약합니다. (논문 Fig. 10 검증용)
    """
    genuine = credibility[:num_genuine_users]
    malicious = credibility[num_genuine_users:]

    def _stats(arr: np.ndarray) -> Dict[str, float]:
        if len(arr) == 0:
            return {"count": 0, "mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
        return {
            "count": int(len(arr)),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    return {"genuine": _stats(genuine), "malicious": _stats(malicious)}
