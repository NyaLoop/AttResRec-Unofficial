"""
================================================================================
src/models/svdpp.py — 순수 Extended SVD (SVD++) 모델 (PyTorch GPU 구현)
--------------------------------------------------------------------------------
논문 Section II-A (Eq. 4, Eq. 5)에 해당하는 베이스라인 모델입니다.
AttResRec(src/models/attresrec.py)과 나란히 놓고 비교할 수 있도록
"신뢰도(δ_u), CHL, CW-SGD가 전혀 없는" 순수 SVD++만 독립적으로 구현했습니다.

[예측 수식 — 논문 Eq. 4]
  r_hat(u, i) = μ + b_u + b_i + q_i^T * ( p_u + (1 / sqrt(|I(u)|)) * sum_{j ∈ I(u)} y_j )

[목적 함수 — 논문 Eq. 5]
  min  sum_{(u,i)} 0.5 * (r_{u,i} - r_hat_{u,i})^2  +  (λ / 2) * ||Θ||_2^2

[학부생 참고 — 여기서 쓰인 핵심 PyTorch 개념]
1. nn.Embedding(N, d):
   - 크기 (N, d)짜리 학습 가능한 가중치 표(Lookup Table)입니다.
   - 유저 ID u를 넣으면 u번째 행 벡터 p_u (길이 d)를 꺼내줍니다.
2. F.embedding_bag(indices, weight, offsets, mode='sum'):
   - 여러 아이템 ID들의 임베딩 벡터를 꺼낸 뒤 "한 번에 더해 주는(sum)" GPU 전용 고속 연산입니다.
   - SVD++의 `sum_{j ∈ I(u)} y_j` 항을 for문 없이 GPU에서 병렬 계산할 때 사용합니다.
3. loss.backward() & optimizer.step():
   - loss.backward(): 파이토치 Autograd가 모든 파라미터(b_u, b_i, p_u, q_i, y_j)의 기울기를 자동 계산.
   - optimizer.step(): 계산된 기울기 방향으로 파라미터를 lr만큼 이동(SGD 업데이트).
================================================================================
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix

from src.models.triton_koren import (
    TritonKorenScratch,
    is_triton_koren_usable,
    triton_koren_minibatch_step,
)


def build_user_item_csr(user_items: List[np.ndarray], num_items: int) -> csr_matrix:
    """
    유저별 학습 아이템 리스트 [I(u_0), I(u_1), ...]를
    SciPy 희소 행렬(CSR)로 벡터화하여 고속 변환합니다.
    """
    num_users = len(user_items)
    if num_users == 0:
        return csr_matrix((0, num_items), dtype=np.int8)

    lengths = np.fromiter((len(items) for items in user_items), dtype=np.int64, count=num_users)
    total = int(lengths.sum())
    if total == 0:
        return csr_matrix((num_users, num_items), dtype=np.int8)

    rows = np.repeat(np.arange(num_users, dtype=np.int64), lengths)
    non_empty = [items for items in user_items if len(items) > 0]
    cols = np.concatenate(non_empty).astype(np.int64, copy=False)
    mat = csr_matrix((np.ones(total, dtype=np.int8), (rows, cols)), shape=(num_users, num_items))
    mat.sum_duplicates()
    mat.data[:] = 1
    return mat


def _make_sgd_optimizer(params, lr: float, device: torch.device) -> torch.optim.SGD:
    """CUDA 환경에서는 fused=True 커널 융합 SGD를 우선 사용해 커널 런치 오버헤드를 줄입니다."""
    if device.type == "cuda":
        try:
            return torch.optim.SGD(params, lr=lr, weight_decay=0.0, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.SGD(params, lr=lr, weight_decay=0.0)


def _clip_grad_value_fast(params: List[nn.Parameter], clip_value: float) -> None:
    """파이썬 파라미터별 루프 대신 _foreach_clamp_ 단일 융합 커널로 gradient clipping을 수행합니다."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    if hasattr(torch, "_foreach_clamp_"):
        torch._foreach_clamp_(grads, -clip_value, clip_value)
    else:
        for g in grads:
            g.clamp_(-clip_value, clip_value)


class GPUUserItemCSR:
    """
    유저별 학습 아이템 목록 I(u)를 GPU(VRAM)에 통째로 올려두고 관리하는 고속 구조체.

    [학부생 참고 — 왜 이걸 따로 만들었나요?]
    기존처럼 매 미니배치마다 `unique_u.cpu().numpy()` → `SciPy CSR 슬라이싱` → `.to(device)`를
    반복하면 GPU가 매 배치마다 CPU를 기다리느라 멈추고(CPU 100%, GPU 30% 병목),
    A100의 속도를 제대로 쓰지 못합니다.
    이 클래스는 학습 시작 전에 CSR 배열을 GPU에 딱 1번만 올려두어
    학습 루프 안에서 CPU↔GPU 통신을 완전히 제거합니다!
    """

    # CUDA(A100 등 2TB/s HBM)에서는 nnz <= 30만까지 full-bag 경로 지원.
    # 기본 학습 경로는 Koren (2008) 유저 그룹 분할 고속 알고리즘(에폭당 1× NNZ)을 사용합니다.
    CUDA_FULL_BAG_NNZ_LIMIT = 300_000
    CPU_FULL_BAG_NNZ_LIMIT  = 200_000
    CPU_FULL_BAG_MAX_USERS  = 4_096

    def __init__(self, user_csr: csr_matrix, device: torch.device) -> None:
        self.num_users = user_csr.shape[0]
        self.num_items = user_csr.shape[1]
        self.nnz = int(user_csr.nnz)
        self.device = device
        if device.type == "cuda":
            self.use_full_bag = self.nnz <= self.CUDA_FULL_BAG_NNZ_LIMIT
        else:
            self.use_full_bag = (
                self.nnz <= self.CPU_FULL_BAG_NNZ_LIMIT
                and self.num_users <= self.CPU_FULL_BAG_MAX_USERS
            )

        indptr_np = user_csr.indptr.astype(np.int64)
        indices_np = user_csr.indices.astype(np.int64)
        lengths_np = np.diff(indptr_np).astype(np.float32)
        inv_sqrt_np = np.where(lengths_np > 0, 1.0 / np.sqrt(np.maximum(lengths_np, 1.0)), 0.0)

        self.indptr = torch.from_numpy(indptr_np).to(device)        # (N + 1,)
        self.offsets = self.indptr[:-1]                              # (N,)
        self.indices = torch.from_numpy(indices_np).to(device)      # (nnz,)
        self.inv_sqrt_len = torch.from_numpy(inv_sqrt_np).to(device)  # (N,)

    def gather_sub_bag_gpu(self, user_ids: torch.Tensor):
        """
        대규모 데이터셋(ML-25M 등)용 순수 GPU CSR 슬라이싱.
        SciPy(CPU)를 전혀 거치지 않고 GPU 텐서 연산만으로 (bag_indices, bag_offsets, inv_sqrt)를 추출합니다.
        """
        starts = self.indptr[user_ids]
        ends = self.indptr[user_ids + 1]
        lens = ends - starts
        bag_offsets = torch.zeros_like(lens)
        if len(lens) > 1:
            bag_offsets[1:] = torch.cumsum(lens[:-1], dim=0)

        total = int(lens.sum().item())
        if total == 0:
            empty_idx = torch.empty(0, dtype=torch.long, device=self.device)
            return empty_idx, bag_offsets, self.inv_sqrt_len[user_ids]

        # output_size=total을 명시해 repeat_interleave 내부의 중복 CUDA 동기화(.item())를 제거합니다.
        group_ids = torch.repeat_interleave(
            torch.arange(len(user_ids), device=self.device), lens, output_size=total
        )
        within_pos = torch.arange(total, device=self.device) - bag_offsets[group_ids]
        flat_pos = starts[group_ids] + within_pos
        bag_indices = self.indices[flat_pos]
        return bag_indices, bag_offsets, self.inv_sqrt_len[user_ids]


class SVDPlusPlus(nn.Module):
    """
    순수 SVD++ 모델 (MSE Loss + 일반 SGD).
    Shilling Attack에 대한 방어 메커니즘이 없으므로 공격 시 Prediction Shift와 HR@10이 크게 상승합니다.
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        latent_dim: int = 32,
        global_mean: float = 3.5,
    ) -> None:
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.latent_dim = latent_dim

        # register_buffer: 학습(미분) 대상은 아니지만 모델과 함께 GPU로 이동(.to(device))되는 상수 텐서
        self.register_buffer("mu", torch.tensor(float(global_mean), dtype=torch.float32))

        # 1. 사용자 편향 b_u, 아이템 편향 b_i (스칼라 값 → 차원 1)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)

        # 2. 사용자 잠재 벡터 p_u, 아이템 잠재 벡터 q_i, 암묵적 피드백 벡터 y_j (차원 d)
        self.user_factors = nn.Embedding(num_users, latent_dim)
        self.item_factors = nn.Embedding(num_items, latent_dim)
        self.item_implicit = nn.Embedding(num_items, latent_dim)

        self._init_parameters()

    def _init_parameters(self) -> None:
        """
        파라미터 초기화:
        - 편향(b_u, b_i)은 0으로 초기화 (처음엔 전체 평균 μ 근처로 예측)
        - 잠재 벡터(p_u, q_i, y_j)는 작은 정규분포 N(0, 0.05^2)로 초기화해 초기 발산 방지
        """
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)
        nn.init.normal_(self.user_factors.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.item_factors.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.item_implicit.weight, mean=0.0, std=0.05)

    def _compute_implicit_for_batch(
        self,
        batch_u: torch.Tensor,
        user_csr: csr_matrix | GPUUserItemCSR,
    ):
        """
        미니배치 유저들(batch_u)의 암묵적 피드백 항
          (1 / sqrt(|I(u)|)) * sum_{j ∈ I(u)} y_j
        과 L2 정규화 항 sum_{j ∈ I(u)} ||y_j||_2^2 를 100% GPU에서 계산합니다.
        """
        device = batch_u.device
        gpu_csr = (
            user_csr
            if isinstance(user_csr, GPUUserItemCSR)
            else GPUUserItemCSR(user_csr, device)
        )

        y_weight = self.item_implicit.weight
        # [Y, ||Y||^2] 를 한 행렬(M, d+1)로 묶어 F.embedding_bag 호출 횟수와 인덱스 메모리 읽기를 절반으로 단축!
        y_sq_col = y_weight.pow(2).sum(dim=1, keepdim=True)
        y_aug = torch.cat([y_weight, y_sq_col], dim=1)

        if gpu_csr.use_full_bag:
            if gpu_csr.nnz == 0:
                z_imp = torch.zeros((batch_u.shape[0], self.latent_dim), dtype=y_weight.dtype, device=device)
                z_reg = torch.zeros((batch_u.shape[0],), dtype=y_weight.dtype, device=device)
                return z_imp, z_reg
            # [소규모 데이터셋 초고속 경로] CPU 동기화(.item/.cpu) 0회!
            all_bag = F.embedding_bag(
                gpu_csr.indices,
                y_aug,
                gpu_csr.offsets,
                mode="sum",
            )
            bag_u = all_bag[batch_u]
            implicit_u = bag_u[:, :-1] * gpu_csr.inv_sqrt_len[batch_u].unsqueeze(1)
            return implicit_u, bag_u[:, -1]

        # [중·대규모 데이터셋 경로: Amazon Music, ML-25M 등] 배치 내 unique 유저만 순수 GPU에서 추출
        unique_u, inverse_idx = torch.unique(batch_u, return_inverse=True)
        bag_indices, bag_offsets, inv_sqrt = gpu_csr.gather_sub_bag_gpu(unique_u)
        if bag_indices.numel() == 0:
            z_imp = torch.zeros((batch_u.shape[0], self.latent_dim), dtype=y_weight.dtype, device=device)
            z_reg = torch.zeros((batch_u.shape[0],), dtype=y_weight.dtype, device=device)
            return z_imp, z_reg

        sub_bag = F.embedding_bag(bag_indices, y_aug, bag_offsets, mode="sum")
        implicit_unique = sub_bag[:, :-1] * inv_sqrt.unsqueeze(1)
        y_reg_unique = sub_bag[:, -1]
        return implicit_unique[inverse_idx], y_reg_unique[inverse_idx]

    def forward_batch(
        self,
        batch_u: torch.Tensor,
        batch_i: torch.Tensor,
        user_csr: csr_matrix | GPUUserItemCSR,
    ):
        """
        미니배치 (batch_u, batch_i)에 대해 예측 평점 r_hat과 샘플별 L2 정규화 항을 계산합니다.
        """
        implicit_u, y_reg_u = self._compute_implicit_for_batch(batch_u, user_csr)

        # 임베딩 조회
        b_u = self.user_bias(batch_u).squeeze(1)       # (B,)
        b_i = self.item_bias(batch_i).squeeze(1)       # (B,)
        p_u = self.user_factors(batch_u)               # (B, d)
        q_i = self.item_factors(batch_i)               # (B, d)

        # Eq. (4): r_hat = μ + b_u + b_i + q_i · (p_u + implicit_u)
        user_repr = p_u + implicit_u                   # (B, d)
        dot = (q_i * user_repr).sum(dim=1)             # (B,) — 내적(dot product)
        preds = self.mu + b_u + b_i + dot              # (B,)

        # 샘플별 활성 파라미터의 L2 제곱합: b_u^2 + b_i^2 + ||p_u||^2 + ||q_i||^2 + sum ||y_j||^2
        reg_per_sample = (
            b_u.pow(2)
            + b_i.pow(2)
            + p_u.pow(2).sum(dim=1)
            + q_i.pow(2).sum(dim=1)
            + y_reg_u
        )
        return preds, reg_per_sample

    @torch.no_grad()
    def build_user_effective_vectors(
        self,
        user_ids: np.ndarray | torch.Tensor,
        user_csr: csr_matrix | GPUUserItemCSR,
        device: torch.device,
        chunk_size: int = 8192,
    ) -> torch.Tensor:
        """
        평가/추론 시 사용할 사용자 최종 표현 벡터 x_u = p_u + (1/sqrt(|I(u)|)) * sum y_j를
        단 1회의 F.embedding_bag 호출로 한 번에 계산합니다.
        """
        self.eval()
        gpu_csr = (
            user_csr
            if isinstance(user_csr, GPUUserItemCSR)
            else GPUUserItemCSR(user_csr, device)
        )
        u_t = (
            user_ids.to(device=device, dtype=torch.long)
            if isinstance(user_ids, torch.Tensor)
            else torch.from_numpy(np.asarray(user_ids, dtype=np.int64)).to(device)
        )
        if gpu_csr.nnz == 0:
            return self.user_factors(u_t)

        all_y_sum = F.embedding_bag(
            gpu_csr.indices,
            self.item_implicit.weight,
            gpu_csr.offsets,
            mode="sum",
        )
        implicit_u = all_y_sum[u_t] * gpu_csr.inv_sqrt_len[u_t].unsqueeze(1)
        return self.user_factors(u_t) + implicit_u

    @torch.no_grad()
    def predict_item_for_users(
        self,
        user_ids: np.ndarray | torch.Tensor,
        item_id: int,
        user_csr: csr_matrix | GPUUserItemCSR,
        device: torch.device,
        x_u: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """특정 타겟 아이템(item_id)에 대한 여러 유저(user_ids)의 예측 평점을 계산합니다. (PS 계산용)"""
        self.eval()
        u_t = (
            user_ids.to(device=device, dtype=torch.long)
            if isinstance(user_ids, torch.Tensor)
            else torch.from_numpy(np.asarray(user_ids, dtype=np.int64)).to(device)
        )
        if x_u is None:
            x_u = self.build_user_effective_vectors(u_t, user_csr, device)
        i_t = torch.tensor(item_id, dtype=torch.long, device=device)

        b_u = self.user_bias(u_t).squeeze(1)
        b_i = self.item_bias(i_t).squeeze(0)
        q_i = self.item_factors(i_t)  # (d,)

        preds = self.mu + b_u + b_i + (x_u @ q_i)
        return preds.cpu().numpy()

    @torch.no_grad()
    def predict_all_items_for_user_batch(
        self,
        user_ids: np.ndarray | torch.Tensor,
        user_eff_vecs: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """
        유저 배치에 대해 전체 아이템 M개의 예측 평점 행렬 (B, M)을 GPU 행렬곱 1번으로 계산합니다.
        (NDCG@5 및 HR@10 계산용)
        """
        self.eval()
        u_t = (
            user_ids.to(device=device, dtype=torch.long)
            if isinstance(user_ids, torch.Tensor)
            else torch.from_numpy(np.asarray(user_ids, dtype=np.int64)).to(device)
        )
        b_u = self.user_bias(u_t)                              # (B, 1)
        b_i = self.item_bias.weight.squeeze(1).unsqueeze(0)    # (1, M)
        Q = self.item_factors.weight                           # (M, d)

        # (B, d) @ (d, M) → (B, M)
        scores = self.mu + b_u + b_i + (user_eff_vecs @ Q.T)
        return scores


def _resolve_koren_num_groups(
    requested: Optional[int],
    num_users: int,
    num_samples: int,
    batch_size: int,
    do_clip: bool,
    device: torch.device,
    nnz: int,
) -> int:
    """
    Koren (2008) 유저 그룹 고속 알고리즘의 에폭당 분할 그룹 수(G)를 결정합니다.
    - requested == 0 또는 do_clip == True: 기존 배치별 Autograd 경로 사용
    - requested is None (기본값):
      · CUDA + nnz <= 30만 (ML-100K, Amazon 소규모): 0-sync full_bag 경로가 빠르므로 0 반환
      · CUDA + nnz > 30만 (ML-1M, ML-25M, Amazon 대형 공격) 또는 CPU: Koren 유저 그룹 고속 경로 자동 활성화 (1× NNZ)
    """
    if do_clip or num_users <= 0 or num_samples <= 0:
        return 0
    if requested is not None:
        return max(0, min(int(requested), num_users))
    if device.type == "cuda" and nnz <= GPUUserItemCSR.CUDA_FULL_BAG_NNZ_LIMIT:
        return 0

    target_group_ratings = max(batch_size * 16, 4096)
    auto_groups = (num_samples + target_group_ratings - 1) // target_group_ratings
    if num_samples >= 50_000:
        auto_groups = max(auto_groups, 16)
    return max(1, min(num_users, int(auto_groups)))


def _prepare_user_sorted_ratings(
    train_users: np.ndarray,
    train_items: np.ndarray,
    train_ratings: np.ndarray,
    num_users: int,
    device: torch.device,
):
    """학습 평점을 유저 ID 순으로 1회 정렬해 유저 그룹 슬라이싱을 O(그룹 평점 수)로 처리합니다."""
    u_np = np.asarray(train_users, dtype=np.int64)
    i_np = np.asarray(train_items, dtype=np.int64)
    r_np = np.asarray(train_ratings, dtype=np.float32)
    order = np.argsort(u_np, kind="mergesort")
    i_sorted = torch.from_numpy(i_np[order]).to(device)
    r_sorted = torch.from_numpy(r_np[order]).to(device)
    r_counts = np.bincount(u_np, minlength=num_users).astype(np.int64)
    r_indptr_np = np.empty(num_users + 1, dtype=np.int64)
    r_indptr_np[0] = 0
    np.cumsum(r_counts, out=r_indptr_np[1:])
    r_indptr = torch.from_numpy(r_indptr_np).to(device)
    return i_sorted, r_sorted, r_indptr


def _apply_group_implicit_update(
    y_weight: torch.Tensor,
    bag_indices: torch.Tensor,
    bag_offsets: torch.Tensor,
    inv_sqrt: torch.Tensor,
    grad_imp_g: torch.Tensor,
    group_counts: torch.Tensor,
    lr: float,
    reg_lambda: float,
) -> None:
    """
    Koren (2008) 유저 그룹 종료 시 해당 그룹의 아이템 집합(bag_indices)에만 y_j를 일괄 업데이트합니다.
    에폭 전체 그룹을 합산해도 F.embedding_bag 조회량은 정확히 1× NNZ(이론 하한)입니다.
    """
    if bag_indices.numel() == 0:
        return

    num_items, latent_dim = y_weight.shape
    device = y_weight.device

    # 단 1회의 F.embedding_bag 전치 역전파로 grad_y (M, d)와 누적 감쇠 횟수 K_j (M,) 동시 계산
    y_aug_dummy = torch.zeros(
        (num_items, latent_dim + 1),
        dtype=y_weight.dtype,
        device=device,
        requires_grad=True,
    )
    bag_aug = F.embedding_bag(bag_indices, y_aug_dummy, bag_offsets, mode="sum")
    m_g = torch.cat([grad_imp_g * inv_sqrt.unsqueeze(1), group_counts.unsqueeze(1)], dim=1)
    grad_aug = torch.autograd.grad((bag_aug * m_g).sum(), y_aug_dummy)[0]

    with torch.no_grad():
        grad_y = grad_aug[:, :-1]
        k_f64 = grad_aug[:, -1].to(torch.float64)
        alpha = float(lr * reg_lambda)
        if alpha <= 0.0:
            y_weight.add_(grad_y, alpha=lr)
            return

        alpha_safe = min(alpha, 1.0 - 1e-7)
        log_1m_a = math.log1p(-alpha_safe)
        exp_arg = k_f64 * log_1m_a
        rho = torch.exp(exp_arg)
        denom = alpha_safe * k_f64
        safe_denom = torch.where(k_f64 > 0.0, denom, torch.ones_like(denom))
        # -expm1(exp_arg) = 1 - exp(exp_arg)로 K_j*α가 작을 때도 수치 소멸 방지
        scale = torch.where(k_f64 > 0.0, -torch.expm1(exp_arg) / safe_denom, torch.ones_like(k_f64))

        y_weight.mul_(rho.to(y_weight.dtype).unsqueeze(1))
        y_weight.add_(grad_y * (lr * scale).to(y_weight.dtype).unsqueeze(1))


def _gather_group_slot_ratings(
    g_users: torch.Tensor,
    r_indptr: torch.Tensor,
    i_sorted: torch.Tensor,
    r_sorted: torch.Tensor,
):
    """
    유저 그룹(g_users)의 평점을 수집한 뒤, 유저별 랜덤 순환 시프트 + 슬롯 순 정렬로 배치합니다.
    - 같은 유저의 평점이 한 미니배치에 몰리는 충돌을 최소화합니다.
    - 공격 유저의 타겟 아이템이 슬롯 0에 동시에 몰리는 현상을 순환 시프트로 분산합니다.
    """
    device = g_users.device
    num_g = int(g_users.shape[0])
    r_starts = r_indptr[g_users]
    r_ends = r_indptr[g_users + 1]
    r_lens = r_ends - r_starts
    total_r = int(r_lens.sum().item())
    if total_r == 0:
        return None, None, None, None, r_lens, 0

    r_off = torch.zeros_like(r_lens)
    if num_g > 1:
        r_off[1:] = torch.cumsum(r_lens[:-1], dim=0)

    local_u = torch.repeat_interleave(
        torch.arange(num_g, device=device), r_lens, output_size=total_r
    )
    within_slot = torch.arange(total_r, device=device) - r_off[local_u]
    # 유저마다 랜덤 오프셋으로 평점 순서를 순환 이동해 타겟 아이템 슬롯 편중 방지
    rand_shift = (torch.rand(num_g, device=device) * r_lens.to(torch.float32)).to(torch.long)
    shifted_within = (within_slot + rand_shift[local_u]) % r_lens[local_u]
    flat_pos = r_starts[local_u] + shifted_within

    slot_order = torch.argsort(within_slot)
    gu = g_users[local_u[slot_order]]
    gi = i_sorted[flat_pos[slot_order]]
    gr = r_sorted[flat_pos[slot_order]]
    lu = local_u[slot_order]
    return gu, gi, gr, lu, r_lens, total_r


def _train_koren_user_grouped(
    model: nn.Module,
    gpu_csr: GPUUserItemCSR,
    train_users: np.ndarray,
    train_items: np.ndarray,
    train_ratings: np.ndarray,
    num_users: int,
    num_items: int,
    latent_dim: int,
    lr: float,
    lr_decay: float,
    reg_lambda: float,
    epochs: int,
    batch_size: int,
    use_sum: bool,
    num_groups: int,
    device: torch.device,
    verbose: bool,
    tag: str,
    is_attresrec: bool = False,
    max_rating: float = 5.0,
    start_epoch: int = 1,
    initial_history: Optional[List[Dict[str, Any]]] = None,
    epoch_callback: Optional[
        Callable[[int, nn.Module, GPUUserItemCSR, Dict[str, Any], List[Dict[str, Any]]], None]
    ] = None,
) -> List[Dict[str, Any]]:
    """
    Koren (2008) 유저 그룹 분할 고속 학습 루프 (SVD++ / AttResRec 공용).
    - 에폭마다 유저를 겹치지 않는 G개 그룹으로 무작위 분할해 처리합니다.
    - 각 그룹마다:
        (1) 그룹 유저들의 암묵적 피드백 z_u를 단 1회 F.embedding_bag으로 계산
        (2) 그룹 내 평점을 슬롯 순 미니배치로 돌며 b_u, b_i, p_u, q_i를 즉시 업데이트하고 grad_imp 누적
            (헤비 유저/타겟 집중 배치에서는 자동 충돌 감쇠로 NaN 발산을 원천 차단)
        (3) 그룹 종료 시 누적된 grad_imp를 단 1회 F.embedding_bag 역전파로 y_j에 반영
    """
    num_samples = len(train_ratings)
    i_sorted, r_sorted, r_indptr = _prepare_user_sorted_ratings(
        train_users, train_items, train_ratings, num_users, device
    )

    bu_w = model.user_bias.weight.data.squeeze(1)
    bi_w = model.item_bias.weight.data.squeeze(1)
    pu_w = model.user_factors.weight.data
    qi_w = model.item_factors.weight.data
    y_w = model.item_implicit.weight.data
    cred_t = model.user_credibility if is_attresrec else None

    half_reg = 0.5 * reg_lambda
    mu_val = float(model.mu.item())
    group_users_size = max(1, (num_users + num_groups - 1) // num_groups)
    ones_buf = torch.ones(batch_size, dtype=torch.float32, device=device)
    i_batch_cnt = torch.zeros(num_items, dtype=torch.float32, device=device)
    use_triton = (
        is_triton_koren_usable(device=device, latent_dim=latent_dim, verbose=verbose)
        and bu_w.dtype == torch.float32
        and pu_w.dtype == torch.float32
        and qi_w.dtype == torch.float32
        and pu_w.is_contiguous()
        and qi_w.is_contiguous()
    )
    triton_scratch = TritonKorenScratch(batch_size, latent_dim, device) if use_triton else None
    cur_lr = float(lr)
    history: List[Dict[str, Any]] = list(initial_history) if initial_history else []

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        user_perm = torch.randperm(num_users, device=device)
        log_this_epoch = (epoch_callback is not None) or (
            verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs)
        )
        total_sq_err = torch.zeros((), dtype=torch.float32, device=device) if log_this_epoch else None
        total_loss = torch.zeros((), dtype=torch.float32, device=device) if log_this_epoch else None

        for g_start in range(0, num_users, group_users_size):
            g_users = user_perm[g_start : g_start + group_users_size]
            num_g = int(g_users.shape[0])

            with torch.no_grad():
                gu, gi, gr, lu, r_lens, total_r = _gather_group_slot_ratings(
                    g_users, r_indptr, i_sorted, r_sorted
                )
                if total_r == 0:
                    continue

                bag_indices, bag_offsets, inv_sqrt = gpu_csr.gather_sub_bag_gpu(g_users)
                if bag_indices.numel() == 0:
                    group_imp = torch.zeros((num_g, latent_dim), dtype=y_w.dtype, device=device)
                    group_y_sq = (
                        torch.zeros(num_g, dtype=y_w.dtype, device=device)
                        if log_this_epoch
                        else None
                    )
                elif log_this_epoch:
                    y_sq_col = y_w.pow(2).sum(dim=1, keepdim=True)
                    y_aug = torch.cat([y_w, y_sq_col], dim=1)
                    g_bag = F.embedding_bag(bag_indices, y_aug, bag_offsets, mode="sum")
                    group_imp = g_bag[:, :-1] * inv_sqrt.unsqueeze(1)
                    group_y_sq = g_bag[:, -1]
                else:
                    group_imp = (
                        F.embedding_bag(bag_indices, y_w, bag_offsets, mode="sum")
                        * inv_sqrt.unsqueeze(1)
                    )
                    group_y_sq = None

                grad_imp_g = torch.zeros((num_g, latent_dim), dtype=y_w.dtype, device=device)
                group_counts = (
                    r_lens.to(torch.float32)
                    if use_sum
                    else torch.zeros(num_g, dtype=torch.float32, device=device)
                )
                u_batch_cnt = torch.zeros(num_g, dtype=torch.float32, device=device)

                for start in range(0, total_r, batch_size):
                    end = min(start + batch_size, total_r)
                    bu = gu[start:end]
                    bi = gi[start:end]
                    br = gr[start:end]
                    blu = lu[start:end]
                    bsz = int(bu.shape[0])
                    inv_scale = 1.0 if use_sum else (1.0 / bsz)
                    step_lr = cur_lr * inv_scale

                    if use_triton and triton_scratch is not None:
                        triton_koren_minibatch_step(
                            bu=bu,
                            bi=bi,
                            br=br,
                            blu=blu,
                            bu_w=bu_w,
                            bi_w=bi_w,
                            pu_w=pu_w,
                            qi_w=qi_w,
                            group_imp=group_imp,
                            grad_imp_g=grad_imp_g,
                            group_counts=group_counts,
                            u_batch_cnt=u_batch_cnt,
                            i_batch_cnt=i_batch_cnt,
                            scratch=triton_scratch,
                            mu=mu_val,
                            step_lr=step_lr,
                            reg_lambda=reg_lambda,
                            half_reg=half_reg,
                            inv_scale=inv_scale,
                            use_sum=use_sum,
                            is_attresrec=is_attresrec,
                            max_rating=max_rating,
                            cred_t=cred_t,
                            log_this_epoch=log_this_epoch,
                            group_y_sq=group_y_sq,
                            total_sq_err=total_sq_err,
                            total_loss=total_loss,
                        )
                        continue

                    b_u = bu_w[bu]
                    b_i = bi_w[bi]
                    p_u = pu_w[bu]
                    q_i = qi_w[bi]
                    x_u = p_u + group_imp[blu]
                    preds = model.mu + b_u + b_i + (q_i * x_u).sum(dim=1)
                    errors = br - preds

                    if is_attresrec:
                        delta_u = cred_t[bu]
                        thr = max_rating * delta_u
                        chl_grad = torch.clamp(errors, -thr, thr)
                        w = delta_u * chl_grad
                    else:
                        w = errors

                    # 헤비 유저(예: ML-25M 25,000평점 유저)나 단일 타겟 집중 시 배치 내 충돌 발산 방지:
                    # 평상시(count * step_lr <= 0.25)에는 감쇠율 = 1.0 (정확히 Eq. 17~20 유지)
                    ones_b = ones_buf[:bsz]
                    u_batch_cnt.zero_()
                    u_batch_cnt.index_add_(0, blu, ones_b)
                    u_step = step_lr * torch.clamp(
                        0.25 / (u_batch_cnt[blu] * step_lr).clamp(min=1e-12),
                        max=1.0,
                    )

                    i_batch_cnt.zero_()
                    i_batch_cnt.index_add_(0, bi, ones_b)
                    i_step = step_lr * torch.clamp(
                        0.25 / (i_batch_cnt[bi] * step_lr).clamp(min=1e-12),
                        max=1.0,
                    )

                    bu_w.index_add_(0, bu, u_step * (w - reg_lambda * b_u))
                    bi_w.index_add_(0, bi, i_step * (w - reg_lambda * b_i))
                    w_col = w.unsqueeze(1)
                    pu_w.index_add_(0, bu, u_step.unsqueeze(1) * (w_col * q_i - reg_lambda * p_u))
                    qi_w.index_add_(0, bi, i_step.unsqueeze(1) * (w_col * x_u - reg_lambda * q_i))

                    if use_sum:
                        grad_imp_g.index_add_(0, blu, w_col * q_i)
                    else:
                        grad_imp_g.index_add_(0, blu, (w_col * inv_scale) * q_i)
                        group_counts.index_add_(0, blu, ones_b * inv_scale)

                    if log_this_epoch:
                        reg_s = (
                            b_u.pow(2)
                            + b_i.pow(2)
                            + p_u.pow(2).sum(dim=1)
                            + q_i.pow(2).sum(dim=1)
                            + group_y_sq[blu]
                        )
                        total_sq_err = total_sq_err + errors.pow(2).sum()
                        if is_attresrec:
                            abs_e = errors.abs()
                            chl_s = torch.where(
                                abs_e <= thr,
                                0.5 * errors.pow(2),
                                thr * (abs_e - 0.5 * thr),
                            )
                            total_loss = total_loss + (delta_u * chl_s + half_reg * reg_s).sum()
                        else:
                            total_loss = total_loss + (0.5 * errors.pow(2) + half_reg * reg_s).sum()

            _apply_group_implicit_update(
                y_weight=y_w,
                bag_indices=bag_indices,
                bag_offsets=bag_offsets,
                inv_sqrt=inv_sqrt,
                grad_imp_g=grad_imp_g,
                group_counts=group_counts,
                lr=cur_lr,
                reg_lambda=reg_lambda,
            )

        epoch_lr = cur_lr
        cur_lr *= lr_decay
        if log_this_epoch:
            train_rmse = float(np.sqrt(total_sq_err.item() / max(num_samples, 1)))
            avg_loss = float(total_loss.item() / max(num_samples, 1))
            record: Dict[str, Any] = {
                "epoch": epoch,
                "loss": avg_loss,
                "train_rmse": train_rmse,
                "lr": epoch_lr,
                "next_lr": cur_lr,
            }
            history.append(record)
            if epoch_callback is not None:
                epoch_callback(epoch, model, gpu_csr, record, history)
            elif verbose:
                print(
                    f"  [{tag}] Epoch {epoch:02d}/{epochs} | "
                    f"Loss={avg_loss:.4f} | Train RMSE={train_rmse:.4f} | Next LR={cur_lr:.5f}"
                )

    return history


def train_svdpp(
    train_users: np.ndarray,
    train_items: np.ndarray,
    train_ratings: np.ndarray,
    user_train_items: List[np.ndarray],
    num_users: int,
    num_items: int,
    latent_dim: int = 32,
    lr: float = 0.007,
    lr_decay: float = 0.9,
    reg_lambda: float = 0.015,
    epochs: int = 25,
    batch_size: int = 256,
    loss_reduction: str = "sum",
    grad_clip: Optional[float] = None,
    device: Optional[torch.device] = None,
    seed: int = 42,
    verbose: bool = True,
    precomputed_csr: Optional[GPUUserItemCSR | csr_matrix] = None,
    num_user_groups: Optional[int] = None,
    epoch_callback: Optional[
        Callable[[int, nn.Module, GPUUserItemCSR, Dict[str, Any], List[Dict[str, Any]]], None]
    ] = None,
    resume_from: Optional[str | Path] = None,
) -> Dict[str, object]:
    """
    순수 SVD++ 모델 학습 함수 (MSE Loss + 일반 SGD + 매 에폭 lr_decay).
    기본적으로 Koren (2008) 유저 그룹 분할 고속 알고리즘(1× NNZ)을 사용합니다.
    (num_user_groups=0 지정 시 기존 배치별 Autograd 경로로 실행)

    반환값:
      {"model": 학습된 SVDPlusPlus, "user_csr": 학습용 GPUUserItemCSR, "history": 에폭별 손실/RMSE 기록}
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    global_mean = float(np.mean(train_ratings))
    model = SVDPlusPlus(
        num_users=num_users,
        num_items=num_items,
        latent_dim=latent_dim,
        global_mean=global_mean,
    ).to(device)

    if isinstance(precomputed_csr, GPUUserItemCSR) and precomputed_csr.device == device:
        gpu_csr = precomputed_csr
    elif isinstance(precomputed_csr, csr_matrix):
        gpu_csr = GPUUserItemCSR(precomputed_csr, device)
    else:
        user_csr = build_user_item_csr(user_train_items, num_items=num_items)
        gpu_csr = GPUUserItemCSR(user_csr, device)

    start_epoch = 1
    start_lr = float(lr)
    initial_history: List[Dict[str, Any]] = []
    if resume_from is not None:
        from src.utils.tracking import load_model_checkpoint

        ckpt = load_model_checkpoint(resume_from, model=model, device=device)
        done_epoch = int(ckpt["epoch"])
        start_epoch = done_epoch + 1
        start_lr = float(ckpt.get("cur_lr", float(lr) * (float(lr_decay) ** done_epoch)))
        initial_history = list(ckpt.get("history", []))
        if verbose:
            print(
                f"  [SVD++] 체크포인트 복원: {resume_from} "
                f"(완료 에폭={done_epoch}, 재개 LR={start_lr:.5f})"
            )
        if start_epoch > epochs:
            if verbose:
                print(
                    f"  [SVD++] 이미 목표 에폭({epochs})까지 완료됨 "
                    f"(체크포인트 에폭={done_epoch}) — 추가 학습을 건너뜁니다."
                )
            return {"model": model, "user_csr": gpu_csr, "history": initial_history}

    num_samples = len(train_ratings)
    do_clip = grad_clip is not None and grad_clip > 0
    clip_val = float(grad_clip) if do_clip else 0.0
    half_reg = 0.5 * reg_lambda
    use_sum = loss_reduction == "sum"

    # Koren (2008) 유저 그룹 분할 고속 경로 (CUDA nnz <= 30만은 0-sync full_bag, 중·대규모/CPU는 Koren)
    koren_groups = _resolve_koren_num_groups(
        requested=num_user_groups,
        num_users=num_users,
        num_samples=num_samples,
        batch_size=batch_size,
        do_clip=do_clip,
        device=device,
        nnz=gpu_csr.nnz,
    )
    if koren_groups > 0:
        history = _train_koren_user_grouped(
            model=model,
            gpu_csr=gpu_csr,
            train_users=train_users,
            train_items=train_items,
            train_ratings=train_ratings,
            num_users=num_users,
            num_items=num_items,
            latent_dim=latent_dim,
            lr=start_lr,
            lr_decay=lr_decay,
            reg_lambda=reg_lambda,
            epochs=epochs,
            batch_size=batch_size,
            use_sum=use_sum,
            num_groups=koren_groups,
            device=device,
            verbose=verbose,
            tag="SVD++",
            is_attresrec=False,
            start_epoch=start_epoch,
            initial_history=initial_history,
            epoch_callback=epoch_callback,
        )
        return {"model": model, "user_csr": gpu_csr, "history": history}

    # [폴백 경로] num_user_groups=0 또는 grad_clip 사용 시 기존 배치별 Autograd 경로
    u_tensor = torch.from_numpy(np.asarray(train_users, dtype=np.int64)).to(device)
    i_tensor = torch.from_numpy(np.asarray(train_items, dtype=np.int64)).to(device)
    r_tensor = torch.from_numpy(np.asarray(train_ratings, dtype=np.float32)).to(device)
    history: List[Dict[str, Any]] = list(initial_history)

    params = list(model.parameters())
    # 일반 SGD 옵티마이저 (L2 정규화는 Eq. 5/17~21에 맞춰 loss에 직접 더했으므로 weight_decay=0)
    optimizer = _make_sgd_optimizer(params, lr=start_lr, device=device)
    # 논문 Section IV-D: 매 에폭마다 학습률에 lr_decay(=0.9)를 곱함
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        # 에폭당 1회만 GPU에서 셔플하고 배치는 연속 슬라이스(zero-copy view)로 읽어 gather 커널을 제거!
        perm = torch.randperm(num_samples, device=device)
        u_shuf = u_tensor[perm]
        i_shuf = i_tensor[perm]
        r_shuf = r_tensor[perm]

        log_this_epoch = (epoch_callback is not None) or (
            verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs)
        )
        if log_this_epoch:
            total_sq_err = torch.zeros((), device=device)
            total_loss = torch.zeros((), device=device)

        for start in range(0, num_samples, batch_size):
            end = start + batch_size
            bu = u_shuf[start:end]
            bi = i_shuf[start:end]
            br = r_shuf[start:end]

            optimizer.zero_grad(set_to_none=True)

            # 1. 순전파 (Forward Pass — 100% GPU 연산)
            preds, reg_per_sample = model.forward_batch(bu, bi, gpu_csr)

            # 2. 순수 SVD++ 손실 함수: 모든 유저에게 동일한 MSE (0.5 * e^2) + L2 정규화
            errors = br - preds
            per_sample_obj = 0.5 * errors.pow(2) + half_reg * reg_per_sample
            loss = per_sample_obj.sum() if use_sum else per_sample_obj.mean()

            # 3. 역전파 (Backward Pass) 및 파라미터 업데이트
            loss.backward()
            if do_clip:
                _clip_grad_value_fast(params, clip_val)
            optimizer.step()

            if log_this_epoch:
                total_sq_err = total_sq_err + errors.detach().pow(2).sum()
                total_loss = total_loss + per_sample_obj.detach().sum()

        epoch_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        if log_this_epoch:
            train_rmse = float(np.sqrt(total_sq_err.item() / num_samples))
            avg_loss = float(total_loss.item() / num_samples)
            next_lr = float(scheduler.get_last_lr()[0])
            record: Dict[str, Any] = {
                "epoch": epoch,
                "loss": avg_loss,
                "train_rmse": train_rmse,
                "lr": epoch_lr,
                "next_lr": next_lr,
            }
            history.append(record)
            if epoch_callback is not None:
                epoch_callback(epoch, model, gpu_csr, record, history)
            elif verbose:
                print(
                    f"  [SVD++] Epoch {epoch:02d}/{epochs} | "
                    f"Loss={avg_loss:.4f} | Train RMSE={train_rmse:.4f} | Next LR={next_lr:.5f}"
                )

    return {"model": model, "user_csr": gpu_csr, "history": history}
