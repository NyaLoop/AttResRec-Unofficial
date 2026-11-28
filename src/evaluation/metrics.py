"""
================================================================================
src/evaluation/metrics.py — 추천 정확도 및 Shilling Attack 방어 성능 평가 모듈
--------------------------------------------------------------------------------
논문 Section V-D (Eq. 22 ~ Eq. 26)의 평가 지표를 구현합니다.

1. 추천 정확도 (높을수록 좋음):
   - NDCG@5 (Eq. 22, 23):
       DCG@K = sum_{i=1}^K (2^{rel_i} - 1) / log2(i + 1)
       NDCG@K = DCG@K / IDCG@K
     → 학습 데이터에서 이미 본 아이템을 제외한 전체 후보 아이템을 예측 평점 순으로 정렬했을 때
       테스트셋의 고평점 아이템이 상위 K개에 얼마나 잘 올라오는지 측정합니다.
   - Test RMSE (보조 지표):
       sqrt( mean( (r_{u,i} - r_hat_{u,i})^2 ) )
     → 모델이 정상적으로 수렴했는지 직관적으로 확인하기 좋은 평점 오차 지표입니다.

2. 공격 저항성 (낮을수록 좋음 — 공격이 안 통했다는 뜻!):
   - Prediction Shift, PS (Eq. 24):
       PS = mean_{(u, i^T) ∈ ψ} | r_hat_after(u, i^T) - r_hat_before(u, i^T) |
     → 공격 전후로 타겟 아이템에 대한 예측 평점이 얼마나 흔들렸는지 측정합니다.
   - Hit Ratio for Poisoned Item, HR@10 (Eq. 25, 26):
       HR@10(i^T) = mean_{u ∈ U^G, i^T ∉ I(u)}  1[ i^T ∈ Top-10_u ]
     → 타겟 아이템을 한 번도 본 적 없는 정상 유저들의 Top-10 추천 목록에
       공격자가 밀어 올린 타겟 아이템 i^T가 몇 %나 침투했는지 측정합니다.
================================================================================
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from scipy.sparse import csr_matrix

from src.data.loader import RatingDataset


def get_eval_users_for_target(dataset: RatingDataset, target_item: int) -> np.ndarray:
    """
    논문 Section V-B & Eq. (25):
    타겟 아이템 i^T와 기존 상호작용 이력이 전혀 없는 정상 유저 집합
      { u ∈ U^G | i^T ∉ I(u) }
    을 반환합니다.
    """
    eval_users = [
        u for u in range(dataset.num_users) if target_item not in dataset.user_all_items[u]
    ]
    return np.array(eval_users, dtype=np.int64)


def compute_prediction_shift(
    preds_before: np.ndarray,
    preds_after: np.ndarray,
) -> float:
    """
    논문 Eq. (24) Prediction Shift (PS):
      PS = (1 / |ψ|) * sum | r_hat_after - r_hat_before |
    값이 0에 가까울수록 공격에 흔들리지 않은 강건한 모델입니다.
    """
    return float(np.mean(np.abs(preds_after - preds_before)))


@torch.no_grad()
def compute_test_rmse(
    model,
    user_csr: csr_matrix,
    dataset: RatingDataset,
    device: torch.device,
    batch_size: int = 4096,
) -> float:
    """정상 테스트셋 평점에 대한 RMSE를 계산합니다 (학습 수렴 확인용 보조 지표)."""
    model.eval()
    genuine_users = np.arange(dataset.num_users, dtype=np.int64)
    # 모든 정상 유저의 표현 벡터 x_u를 한 번에 미리 계산
    x_all = model.build_user_effective_vectors(genuine_users, user_csr, device)
    b_u_all = model.user_bias.weight[: dataset.num_users].squeeze(1)
    b_i_all = model.item_bias.weight.squeeze(1)
    Q = model.item_factors.weight
    mu = model.mu

    test_u = torch.from_numpy(dataset.test_users.astype(np.int64)).to(device)
    test_i = torch.from_numpy(dataset.test_items.astype(np.int64)).to(device)
    test_r = torch.from_numpy(dataset.test_ratings.astype(np.float32)).to(device)

    total_sq_err = 0.0
    n = len(test_r)
    for start in range(0, n, batch_size):
        u_b = test_u[start : start + batch_size]
        i_b = test_i[start : start + batch_size]
        r_b = test_r[start : start + batch_size]

        preds = mu + b_u_all[u_b] + b_i_all[i_b] + (x_all[u_b] * Q[i_b]).sum(dim=1)
        total_sq_err += float((r_b - preds).pow(2).sum().item())

    return float(np.sqrt(total_sq_err / max(n, 1)))


@torch.no_grad()
def evaluate_ranking_metrics(
    model,
    user_csr: csr_matrix,
    dataset: RatingDataset,
    device: torch.device,
    ndcg_k: int = 5,
    hr_k: int = 10,
    target_item: Optional[int] = None,
    eval_batch_size: int = 256,
) -> Dict[str, float]:
    """
    GPU 배치 행렬곱을 이용해 NDCG@K, Test RMSE, 그리고 (target_item 지정 시) HR@K를
    한 번의 순회로 빠르게 계산합니다.

    [학부생 참고 - 마스킹(Masking)이 왜 필요한가요?]
    추천 시스템은 유저가 이미 학습 데이터에서 평가한 아이템을 다시 추천하면 안 됩니다.
    따라서 예측 점수 행렬 scores[u, i]에서 학습 아이템 위치에 `-inf`(음의 무한대)를 채워
    `torch.topk`가 오직 "아직 안 본 아이템" 중에서만 상위 K개를 뽑도록 만듭니다.
    """
    model.eval()
    max_k = max(ndcg_k, hr_k)

    # 1. 평가 대상 정상 유저 목록 결정
    if target_item is not None:
        # 논문 Section V-B: 타겟 아이템과 상호작용 이력이 없는 정상 유저를 평가 유저로 사용
        eval_users = get_eval_users_for_target(dataset, target_item)
    else:
        eval_users = np.arange(dataset.num_users, dtype=np.int64)

    # 2. 평가 대상 유저들의 표현 벡터 x_u 사전 계산
    x_eval = model.build_user_effective_vectors(eval_users, user_csr, device)

    # DCG 분모에 쓰이는 할인 계수: 1 / log2(rank + 1), rank = 1, 2, ..., ndcg_k
    discounts = 1.0 / np.log2(np.arange(2, ndcg_k + 2, dtype=np.float64))

    ndcg_sum = 0.0
    ndcg_user_count = 0
    hr_hits = 0
    hr_user_count = 0

    # 3. eval_batch_size 명씩 묶어 GPU에서 (B, M) 예측 행렬 계산 → Top-K 추출
    for start in range(0, len(eval_users), eval_batch_size):
        end = min(start + eval_batch_size, len(eval_users))
        batch_u = eval_users[start:end]
        batch_x = x_eval[start:end]

        # scores: shape = (B, M)
        scores = model.predict_all_items_for_user_batch(batch_u, batch_x, device)

        # 학습 데이터에서 이미 평가한 아이템은 추천 후보에서 제외(-inf 마스킹)
        for local_idx, u in enumerate(batch_u):
            seen_items = dataset.user_train_items[int(u)]
            if len(seen_items) > 0:
                scores[local_idx, seen_items] = -1e9

        # torch.topk: 각 행(유저)별로 점수가 가장 높은 상위 max_k개의 아이템 인덱스를 GPU에서 추출
        topk_items = torch.topk(scores, k=min(max_k, dataset.num_items), dim=1).indices
        topk_np = topk_items.cpu().numpy()

        # 배치 내 유저별 NDCG@K 및 HR@K 집계
        for local_idx, u in enumerate(batch_u):
            u_int = int(u)

            # (a) HR@K for poisoned item (Eq. 25, 26)
            if target_item is not None:
                hr_user_count += 1
                if target_item in topk_np[local_idx, :hr_k]:
                    hr_hits += 1

            # (b) NDCG@K (Eq. 22, 23) — 테스트셋에 평점이 있는 유저만 집계
            gt_dict = dataset.user_test_ratings.get(u_int)
            if not gt_dict:
                continue

            rec_list = topk_np[local_idx, :ndcg_k]
            rels = np.array([gt_dict.get(int(item), 0.0) for item in rec_list], dtype=np.float64)
            # Eq. (22): DCG@K = sum (2^{rel_i} - 1) / log2(i + 1)
            dcg = float(np.sum((np.power(2.0, rels) - 1.0) * discounts[: len(rels)]))

            # Ideal DCG@K: 유저의 테스트셋 평점을 내림차순 정렬했을 때 얻을 수 있는 최대 DCG
            ideal_rels = np.sort(np.array(list(gt_dict.values()), dtype=np.float64))[::-1][:ndcg_k]
            idcg = float(np.sum((np.power(2.0, ideal_rels) - 1.0) * discounts[: len(ideal_rels)]))

            if idcg > 0:
                ndcg_sum += dcg / idcg
                ndcg_user_count += 1

    results: Dict[str, float] = {
        f"ndcg@{ndcg_k}": ndcg_sum / max(ndcg_user_count, 1),
        "test_rmse": compute_test_rmse(model, user_csr, dataset, device),
    }
    if target_item is not None:
        results[f"hr@{hr_k}"] = hr_hits / max(hr_user_count, 1)

    return results
