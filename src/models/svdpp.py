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
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix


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

    # CUDA(A100 등 2TB/s HBM)에서는 nnz <= 200만(ML-100K, Amazon Music 전체 공격 포함)까지
    # CPU-GPU 동기화(.item/torch.unique) 0회인 full-bag 경로가 batch_size=4096에서 훨씬 빠릅니다.
    # 반면 ML-25M(2,000만+ nnz)에서는 서브에폭 캐시형 암묵적 피드백 경로가 50~100배 빠릅니다.
    CUDA_FULL_BAG_NNZ_LIMIT = 2_000_000
    CACHED_IMPLICIT_NNZ_THRESHOLD = 2_000_000
    DEFAULT_IMPLICIT_SUB_EPOCHS = 16
    CPU_FULL_BAG_NNZ_LIMIT = 200_000
    CPU_FULL_BAG_MAX_USERS = 4_096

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


def _apply_cached_implicit_update(
    y_weight: torch.Tensor,
    gpu_csr: GPUUserItemCSR,
    grad_imp: torch.Tensor,
    u_counts: torch.Tensor,
    lr: float,
    reg_lambda: float,
) -> None:
    """
    대규모 데이터셋(ML-25M 등)용 서브에폭 누적 암묵적 피드백(y_j) 일괄 업데이트.

    원리:
      1. 서브에폭 동안 각 유저 u의 암묵적 피드백 항 z_u = |I(u)|^{-1/2} * sum_{j∈I(u)} y_j에 대한
         기울기를 grad_imp[u]에 O(1)로 누적합니다.
      2. 서브에폭 종료 시 단 1회의 F.embedding_bag 역전파로
           grad_y[j] = sum_{u: j∈I(u)} grad_imp[u] * |I(u)|^{-1/2}
           K_j       = sum_{u: j∈I(u)} u_counts[u]
         를 동시에 계산합니다.
      3. 연속 K_j회 SGD L2 감쇠(α = lr * λ)의 정확한 등비수열 합 공식
           y_j ← (1-α)^{K_j} * y_j + lr * ((1-(1-α)^{K_j}) / (α*K_j)) * grad_y[j]
         을 float64로 안전하게 적용해 인기 아이템 발산 없이 논문 Eq. (21)을 정밀 재현합니다.
    """
    if gpu_csr.nnz == 0:
        return

    num_items, latent_dim = y_weight.shape
    device = y_weight.device
    inv_sqrt_col = gpu_csr.inv_sqrt_len.unsqueeze(1)

    # 1회의 F.embedding_bag 전치 역전파로 grad_y (M, d)와 아이템별 누적 횟수 K_j (M,) 동시 산출
    y_aug_dummy = torch.zeros(
        (num_items, latent_dim + 1),
        dtype=y_weight.dtype,
        device=device,
        requires_grad=True,
    )
    bag_aug = F.embedding_bag(gpu_csr.indices, y_aug_dummy, gpu_csr.offsets, mode="sum")
    m_u = torch.cat([grad_imp * inv_sqrt_col, u_counts.unsqueeze(1)], dim=1)
    grad_aug = torch.autograd.grad((bag_aug * m_u).sum(), y_aug_dummy)[0]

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
        # -expm1(exp_arg) = 1 - exp(exp_arg)로 K_j*α가 아주 작을 때도 수치 소멸(cancellation) 방지
        scale = torch.where(k_f64 > 0.0, -torch.expm1(exp_arg) / safe_denom, torch.ones_like(k_f64))

        y_weight.mul_(rho.to(y_weight.dtype).unsqueeze(1))
        y_weight.add_(grad_y * (lr * scale).to(y_weight.dtype).unsqueeze(1))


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
    implicit_sub_epochs: Optional[int] = None,
) -> Dict[str, object]:
    """
    순수 SVD++ 모델 학습 함수 (MSE Loss + 일반 SGD + 매 에폭 lr_decay).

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

    # 학습 데이터 텐서를 미리 GPU(A100)에 올려두어 매 에폭 CPU→GPU 복사 병목을 제거합니다.
    u_tensor = torch.from_numpy(np.asarray(train_users, dtype=np.int64)).to(device)
    i_tensor = torch.from_numpy(np.asarray(train_items, dtype=np.int64)).to(device)
    r_tensor = torch.from_numpy(np.asarray(train_ratings, dtype=np.float32)).to(device)
    num_samples = len(train_ratings)

    history: List[Dict[str, float]] = []
    do_clip = grad_clip is not None and grad_clip > 0
    clip_val = float(grad_clip) if do_clip else 0.0
    half_reg = 0.5 * reg_lambda
    use_sum = loss_reduction == "sum"

    # 대규모 데이터셋(ML-25M 등 nnz > 200만)에서는 서브에폭 캐시형 고속 경로 자동 활성화
    if implicit_sub_epochs is None:
        sub_epochs = (
            GPUUserItemCSR.DEFAULT_IMPLICIT_SUB_EPOCHS
            if (gpu_csr.nnz > GPUUserItemCSR.CACHED_IMPLICIT_NNZ_THRESHOLD and not do_clip)
            else 0
        )
    else:
        sub_epochs = int(implicit_sub_epochs) if not do_clip else 0

    if sub_epochs > 0:
        sub_size = max(batch_size, (num_samples + sub_epochs - 1) // sub_epochs)
        bu_w = model.user_bias.weight.data.squeeze(1)
        bi_w = model.item_bias.weight.data.squeeze(1)
        pu_w = model.user_factors.weight.data
        qi_w = model.item_factors.weight.data
        y_w = model.item_implicit.weight.data
        inv_sqrt_col = gpu_csr.inv_sqrt_len.unsqueeze(1)
        grad_imp = torch.empty((num_users, latent_dim), dtype=y_w.dtype, device=device)
        u_counts = torch.empty(num_users, dtype=torch.float32, device=device)
        ones_buf = torch.ones(batch_size, dtype=torch.float32, device=device)
        cur_lr = float(lr)

        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(num_samples, device=device)
            u_shuf = u_tensor[perm]
            i_shuf = i_tensor[perm]
            r_shuf = r_tensor[perm]

            log_this_epoch = verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs)
            if log_this_epoch:
                total_sq_err = torch.zeros((), device=device)
                total_loss = torch.zeros((), device=device)

            for sub_start in range(0, num_samples, sub_size):
                sub_end = min(sub_start + sub_size, num_samples)
                with torch.no_grad():
                    if gpu_csr.nnz == 0:
                        all_imp = torch.zeros((num_users, latent_dim), dtype=y_w.dtype, device=device)
                        all_y_sq = torch.zeros(num_users, dtype=y_w.dtype, device=device) if log_this_epoch else None
                    elif log_this_epoch:
                        y_sq_col = y_w.pow(2).sum(dim=1, keepdim=True)
                        y_aug = torch.cat([y_w, y_sq_col], dim=1)
                        all_bag = F.embedding_bag(gpu_csr.indices, y_aug, gpu_csr.offsets, mode="sum")
                        all_imp = all_bag[:, :-1] * inv_sqrt_col
                        all_y_sq = all_bag[:, -1]
                    else:
                        all_imp = (
                            F.embedding_bag(gpu_csr.indices, y_w, gpu_csr.offsets, mode="sum")
                            * inv_sqrt_col
                        )
                        all_y_sq = None

                    grad_imp.zero_()
                    u_counts.zero_()

                    for start in range(sub_start, sub_end, batch_size):
                        end = min(start + batch_size, sub_end)
                        bu = u_shuf[start:end]
                        bi = i_shuf[start:end]
                        br = r_shuf[start:end]
                        bsz = int(bu.shape[0])
                        inv_scale = 1.0 if use_sum else (1.0 / bsz)
                        step_lr = cur_lr * inv_scale

                        b_u = bu_w[bu]
                        b_i = bi_w[bi]
                        p_u = pu_w[bu]
                        q_i = qi_w[bi]
                        x_u = p_u + all_imp[bu]
                        preds = model.mu + b_u + b_i + (q_i * x_u).sum(dim=1)
                        w = br - preds  # Eq. (5) 순수 MSE 오차

                        # Eq. (5) SGD 업데이트 (b_u, b_i, p_u, q_i 매 배치 즉시 갱신)
                        bu_w.index_add_(0, bu, step_lr * (w - reg_lambda * b_u))
                        bi_w.index_add_(0, bi, step_lr * (w - reg_lambda * b_i))
                        w_col = w.unsqueeze(1)
                        pu_w.index_add_(0, bu, step_lr * (w_col * q_i - reg_lambda * p_u))
                        qi_w.index_add_(0, bi, step_lr * (w_col * x_u - reg_lambda * q_i))

                        # y_j용 기울기 및 감쇠 횟수 누적
                        if use_sum:
                            grad_imp.index_add_(0, bu, w_col * q_i)
                            u_counts.index_add_(0, bu, ones_buf[:bsz])
                        else:
                            grad_imp.index_add_(0, bu, (w_col * inv_scale) * q_i)
                            u_counts.index_add_(0, bu, ones_buf[:bsz] * inv_scale)

                        if log_this_epoch:
                            sq_err = w.pow(2)
                            reg_s = (
                                b_u.pow(2)
                                + b_i.pow(2)
                                + p_u.pow(2).sum(dim=1)
                                + q_i.pow(2).sum(dim=1)
                                + all_y_sq[bu]
                            )
                            total_sq_err = total_sq_err + sq_err.sum()
                            total_loss = total_loss + (0.5 * sq_err + half_reg * reg_s).sum()

                _apply_cached_implicit_update(
                    y_weight=y_w,
                    gpu_csr=gpu_csr,
                    grad_imp=grad_imp,
                    u_counts=u_counts,
                    lr=cur_lr,
                    reg_lambda=reg_lambda,
                )

            cur_lr *= lr_decay
            if log_this_epoch:
                train_rmse = float(np.sqrt(total_sq_err.item() / num_samples))
                avg_loss = float(total_loss.item() / num_samples)
                history.append({"epoch": epoch, "loss": avg_loss, "train_rmse": train_rmse})
                print(
                    f"  [SVD++] Epoch {epoch:02d}/{epochs} | "
                    f"Loss={avg_loss:.4f} | Train RMSE={train_rmse:.4f} | Next LR={cur_lr:.5f}"
                )

        return {"model": model, "user_csr": gpu_csr, "history": history}

    params = list(model.parameters())
    # 일반 SGD 옵티마이저 (L2 정규화는 Eq. 5/17~21에 맞춰 loss에 직접 더했으므로 weight_decay=0)
    optimizer = _make_sgd_optimizer(params, lr=lr, device=device)
    # 논문 Section IV-D: 매 에폭마다 학습률에 lr_decay(=0.9)를 곱함
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)

    for epoch in range(1, epochs + 1):
        model.train()
        # 에폭당 1회만 GPU에서 셔플하고 배치는 연속 슬라이스(zero-copy view)로 읽어 gather 커널을 제거!
        perm = torch.randperm(num_samples, device=device)
        u_shuf = u_tensor[perm]
        i_shuf = i_tensor[perm]
        r_shuf = r_tensor[perm]

        log_this_epoch = verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs)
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

        scheduler.step()
        if log_this_epoch:
            train_rmse = float(np.sqrt(total_sq_err.item() / num_samples))
            avg_loss = float(total_loss.item() / num_samples)
            history.append({"epoch": epoch, "loss": avg_loss, "train_rmse": train_rmse})
            cur_lr = scheduler.get_last_lr()[0]
            print(
                f"  [SVD++] Epoch {epoch:02d}/{epochs} | "
                f"Loss={avg_loss:.4f} | Train RMSE={train_rmse:.4f} | Next LR={cur_lr:.5f}"
            )

    return {"model": model, "user_csr": gpu_csr, "history": history}
