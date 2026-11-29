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

[GPU 고속화 포인트]
- 기존처럼 유저 1명마다 파이썬 for문으로 `scores[u, seen] = -1e9`를 실행하면
  GPU 커널 호출이 유저 수(943~16만 번)만큼 반복되어 Eval이 매우 느려집니다.
- 배치 전체의 (row, col) 인덱스를 한 번에 묶어 단 1회 GPU 마스킹을 수행하고,
  변하지 않는 값(IDCG@K, 학습 CSR, 테스트 텐서)을 캐싱해 평가 속도를 대폭 단축합니다.
================================================================================
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch
from scipy.sparse import csr_matrix

from src.data.loader import RatingDataset
from src.models.svdpp import build_user_item_csr

# 데이터셋별로 변하지 않는 평가 보조 데이터(CSR, IDCG, GPU 테스트 텐서)를 재사용하기 위한 캐시
_EVAL_CACHE: Dict[tuple, Dict[str, Any]] = {}


def _get_eval_cache(dataset: RatingDataset, ndcg_k: int, device: torch.device) -> Dict[str, Any]:
    """
    공격 설정이 바뀌어도 정상 데이터셋 자체(학습 아이템 마스킹, 테스트셋, IDCG@K)는
    절대 바뀌지 않으므로 딱 1번만 계산해 캐시에 저장해 둡니다.
    """
    key = (id(dataset), ndcg_k, str(device))
    cached = _EVAL_CACHE.get(key)
    if cached is not None:
        return cached

    # 1. 마스킹용 정상 유저 학습 CSR 행렬 (1회만 생성)
    train_csr = build_user_item_csr(dataset.user_train_items, num_items=dataset.num_items)

    # 2. 유저별 Ideal DCG@K 사전 계산 (매 평가마다 테스트 평점을 정렬하지 않아도 됨!)
    discounts = 1.0 / np.log2(np.arange(2, ndcg_k + 2, dtype=np.float64))
    idcg_arr = np.zeros(dataset.num_users, dtype=np.float64)
    for u_int, gt_dict in dataset.user_test_ratings.items():
        if not gt_dict:
            continue
        ideal_rels = np.sort(np.fromiter(gt_dict.values(), dtype=np.float64))[::-1][:ndcg_k]
        idcg_arr[u_int] = float(
            np.sum((np.power(2.0, ideal_rels) - 1.0) * discounts[: len(ideal_rels)])
        )

    # 3. Test RMSE용 텐서도 GPU에 1번만 올려두고 재사용
    test_u_gpu = torch.from_numpy(dataset.test_users.astype(np.int64)).to(device)
    test_i_gpu = torch.from_numpy(dataset.test_items.astype(np.int64)).to(device)
    test_r_gpu = torch.from_numpy(dataset.test_ratings.astype(np.float32)).to(device)

    cached = {
        "train_csr": train_csr,
        "discounts": discounts,
        "idcg_arr": idcg_arr,
        "test_u_gpu": test_u_gpu,
        "test_i_gpu": test_i_gpu,
        "test_r_gpu": test_r_gpu,
    }
    _EVAL_CACHE[key] = cached
    return cached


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
    user_csr,
    dataset: RatingDataset,
    device: torch.device,
    batch_size: int = 8192,
    x_all: Optional[torch.Tensor] = None,
) -> float:
    """
    정상 테스트셋 평점에 대한 RMSE를 계산합니다 (학습 수렴 확인용 보조 지표).
    x_all(모든 정상 유저의 표현 벡터)이 이미 계산되어 넘어오면 중복 계산을 건너뜁니다.
    """
    model.eval()
    if x_all is None:
        genuine_users = np.arange(dataset.num_users, dtype=np.int64)
        x_all = model.build_user_effective_vectors(genuine_users, user_csr, device)

    b_u_all = model.user_bias.weight[: dataset.num_users].squeeze(1)
    b_i_all = model.item_bias.weight.squeeze(1)
    Q = model.item_factors.weight
    mu = model.mu

    cache = _get_eval_cache(dataset, ndcg_k=5, device=device)
    test_u = cache["test_u_gpu"]
    test_i = cache["test_i_gpu"]
    test_r = cache["test_r_gpu"]

    total_sq_err = torch.zeros((), device=device)
    n = len(test_r)
    for start in range(0, n, batch_size):
        u_b = test_u[start : start + batch_size]
        i_b = test_i[start : start + batch_size]
        r_b = test_r[start : start + batch_size]

        preds = mu + b_u_all[u_b] + b_i_all[i_b] + (x_all[u_b] * Q[i_b]).sum(dim=1)
        total_sq_err = total_sq_err + (r_b - preds).pow(2).sum()

    return float(np.sqrt(total_sq_err.item() / max(n, 1)))


@torch.no_grad()
def evaluate_ranking_metrics(
    model,
    user_csr,
    dataset: RatingDataset,
    device: torch.device,
    ndcg_k: int = 5,
    hr_k: int = 10,
    target_item: Optional[int] = None,
    eval_batch_size: int = 1024,
) -> Dict[str, float]:
    """
    GPU 배치 행렬곱 + 일괄 마스킹으로 NDCG@K, Test RMSE, HR@K를 고속 계산합니다.
    """
    model.eval()
    max_k = max(ndcg_k, hr_k)
    cache = _get_eval_cache(dataset, ndcg_k=ndcg_k, device=device)
    train_csr: csr_matrix = cache["train_csr"]
    discounts: np.ndarray = cache["discounts"]
    idcg_arr: np.ndarray = cache["idcg_arr"]

    # 1. 모든 정상 유저의 표현 벡터 x_u를 딱 1번만 계산 (NDCG/HR + Test RMSE 모두 재사용!)
    all_genuine = np.arange(dataset.num_users, dtype=np.int64)
    x_all = model.build_user_effective_vectors(all_genuine, user_csr, device)

    # 2. 평가 대상 정상 유저 목록 결정
    if target_item is not None:
        # 논문 Section V-B: 타겟 아이템과 상호작용 이력이 없는 정상 유저를 평가 유저로 사용
        eval_users = get_eval_users_for_target(dataset, target_item)
    else:
        eval_users = all_genuine

    ndcg_sum = 0.0
    ndcg_user_count = 0
    hr_hits = 0
    hr_user_count = 0

    # 3. eval_batch_size 명씩 묶어 GPU에서 (B, M) 예측 행렬 계산 → 일괄 마스킹 → Top-K 추출
    for start in range(0, len(eval_users), eval_batch_size):
        end = min(start + eval_batch_size, len(eval_users))
        batch_u = eval_users[start:end]
        batch_u_t = torch.from_numpy(batch_u).to(device)
        batch_x = x_all[batch_u_t]

        # scores: shape = (B, M)
        scores = model.predict_all_items_for_user_batch(batch_u, batch_x, device)

        # [핵심 GPU 고속화] 배치 전체의 학습 아이템 위치를 단 1번의 인덱싱으로 -1e9 마스킹!
        sub = train_csr[batch_u]
        if sub.nnz > 0:
            row_idx = np.repeat(np.arange(len(batch_u), dtype=np.int64), np.diff(sub.indptr))
            col_idx = sub.indices.astype(np.int64)
            scores[
                torch.from_numpy(row_idx).to(device),
                torch.from_numpy(col_idx).to(device),
            ] = -1e9

        # torch.topk: 각 행(유저)별로 점수가 가장 높은 상위 max_k개의 아이템 인덱스를 GPU에서 추출
        topk_items = torch.topk(scores, k=min(max_k, dataset.num_items), dim=1).indices

        # (a) HR@K for poisoned item (Eq. 25, 26) — GPU 벡터 연산으로 1줄 집계!
        if target_item is not None:
            hr_user_count += len(batch_u)
            hr_hits += int((topk_items[:, :hr_k] == target_item).any(dim=1).sum().item())

        # (b) NDCG@K (Eq. 22, 23) — 상위 ndcg_k개만 CPU로 내려와 사전 계산된 IDCG로 즉시 계산
        topk_ndcg_np = topk_items[:, :ndcg_k].cpu().numpy()
        for local_idx, u in enumerate(batch_u):
            u_int = int(u)
            idcg = idcg_arr[u_int]
            if idcg <= 0.0:
                continue
            gt_dict = dataset.user_test_ratings[u_int]
            rec_list = topk_ndcg_np[local_idx]
            dcg = 0.0
            for rank_idx, item_id in enumerate(rec_list):
                rel = gt_dict.get(int(item_id), 0.0)
                if rel > 0.0:
                    dcg += (2.0**rel - 1.0) * discounts[rank_idx]
            ndcg_sum += dcg / idcg
            ndcg_user_count += 1

    results: Dict[str, float] = {
        f"ndcg@{ndcg_k}": ndcg_sum / max(ndcg_user_count, 1),
        "test_rmse": compute_test_rmse(model, user_csr, dataset, device, x_all=x_all),
    }
    if target_item is not None:
        results[f"hr@{hr_k}"] = hr_hits / max(hr_user_count, 1)

    return results
