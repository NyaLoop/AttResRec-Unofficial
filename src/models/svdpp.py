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

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix


def build_user_item_csr(user_items: List[np.ndarray], num_items: int) -> csr_matrix:
    """
    유저별 학습 아이템 리스트 [I(u_0), I(u_1), ...]를
    SciPy 희소 행렬(CSR)로 변환합니다.
    """
    num_users = len(user_items)
    indptr = np.zeros(num_users + 1, dtype=np.int64)
    chunks: List[np.ndarray] = []
    for u, items in enumerate(user_items):
        uniq = np.unique(items).astype(np.int64) if len(items) > 0 else np.empty(0, dtype=np.int64)
        chunks.append(uniq)
        indptr[u + 1] = indptr[u] + len(uniq)
    indices = np.concatenate(chunks) if chunks and indptr[-1] > 0 else np.empty(0, dtype=np.int64)
    data = np.ones(len(indices), dtype=np.int8)
    return csr_matrix((data, indices, indptr), shape=(num_users, num_items))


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

    # 전체 상호작용 수가 이 값 이하(ML-100K, ML-1M, Amazon Music)면
    # 매 배치 CPU 동기화 0회로 전체 유저 EmbeddingBag을 GPU에서 한 번에 계산하는 초고속 경로 사용
    FULL_BAG_NNZ_LIMIT = 1_500_000

    def __init__(self, user_csr: csr_matrix, device: torch.device) -> None:
        self.num_users = user_csr.shape[0]
        self.num_items = user_csr.shape[1]
        self.nnz = int(user_csr.nnz)
        self.device = device
        self.use_full_bag = self.nnz <= self.FULL_BAG_NNZ_LIMIT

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

        # 각 유저의 시작 위치에서 0, 1, ..., len-1 만큼 오프셋을 더해 연속 인덱스 배열 생성
        group_ids = torch.repeat_interleave(
            torch.arange(len(user_ids), device=self.device), lens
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

        if gpu_csr.use_full_bag:
            # [초고속 경로] CPU 동기화(.item/.cpu) 0회!
            # GPU에 올라간 전체 CSR로 1번에 EmbeddingBag을 계산한 뒤 batch_u 행만 인덱싱합니다.
            # (PyTorch Autograd는 batch_u에 등장한 유저의 y_j에만 정확히 기울기를 전파합니다.)
            all_y_sum = F.embedding_bag(
                gpu_csr.indices,
                self.item_implicit.weight,
                gpu_csr.offsets,
                mode="sum",
            )
            all_implicit = all_y_sum * gpu_csr.inv_sqrt_len.unsqueeze(1)
            all_y_sq = F.embedding_bag(
                gpu_csr.indices,
                self.item_implicit.weight.pow(2).sum(dim=1, keepdim=True),
                gpu_csr.offsets,
                mode="sum",
            ).squeeze(1)
            return all_implicit[batch_u], all_y_sq[batch_u]

        # [대규모 데이터셋 경로: ML-25M 등] 배치 내 unique 유저만 순수 GPU에서 추출
        unique_u, inverse_idx = torch.unique(batch_u, return_inverse=True)
        bag_indices, bag_offsets, inv_sqrt = gpu_csr.gather_sub_bag_gpu(unique_u)
        y_sum = F.embedding_bag(
            bag_indices, self.item_implicit.weight, bag_offsets, mode="sum"
        )
        implicit_unique = y_sum * inv_sqrt.unsqueeze(1)
        y_sq_unique = F.embedding_bag(
            bag_indices,
            self.item_implicit.weight.pow(2).sum(dim=1, keepdim=True),
            bag_offsets,
            mode="sum",
        ).squeeze(1)
        return implicit_unique[inverse_idx], y_sq_unique[inverse_idx]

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
        user_ids: np.ndarray,
        user_csr: csr_matrix | GPUUserItemCSR,
        device: torch.device,
        chunk_size: int = 2048,
    ) -> torch.Tensor:
        """
        평가/추론 시 사용할 사용자 최종 표현 벡터 x_u = p_u + (1/sqrt(|I(u)|)) * sum y_j를
        미리 한 번에 계산합니다. (@torch.no_grad(): 추론 시 미분 그래프를 안 쌓아 메모리/속도 절약)
        """
        self.eval()
        gpu_csr = (
            user_csr
            if isinstance(user_csr, GPUUserItemCSR)
            else GPUUserItemCSR(user_csr, device)
        )
        out_chunks: List[torch.Tensor] = []
        for start in range(0, len(user_ids), chunk_size):
            u_np = user_ids[start : start + chunk_size]
            u_t = torch.from_numpy(u_np.astype(np.int64)).to(device)
            implicit_u, _ = self._compute_implicit_for_batch(u_t, gpu_csr)
            p_u = self.user_factors(u_t)
            out_chunks.append(p_u + implicit_u)
        return torch.cat(out_chunks, dim=0)

    @torch.no_grad()
    def predict_item_for_users(
        self,
        user_ids: np.ndarray,
        item_id: int,
        user_csr: csr_matrix,
        device: torch.device,
    ) -> np.ndarray:
        """특정 타겟 아이템(item_id)에 대한 여러 유저(user_ids)의 예측 평점을 계산합니다. (PS 계산용)"""
        self.eval()
        x_u = self.build_user_effective_vectors(user_ids, user_csr, device)
        u_t = torch.from_numpy(user_ids.astype(np.int64)).to(device)
        i_t = torch.tensor(item_id, dtype=torch.long, device=device)

        b_u = self.user_bias(u_t).squeeze(1)
        b_i = self.item_bias(i_t).squeeze(0)
        q_i = self.item_factors(i_t)  # (d,)

        preds = self.mu + b_u + b_i + (x_u @ q_i)
        return preds.cpu().numpy()

    @torch.no_grad()
    def predict_all_items_for_user_batch(
        self,
        user_ids: np.ndarray,
        user_eff_vecs: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """
        유저 배치에 대해 전체 아이템 M개의 예측 평점 행렬 (B, M)을 GPU 행렬곱 1번으로 계산합니다.
        (NDCG@5 및 HR@10 계산용)
        """
        self.eval()
        u_t = torch.from_numpy(user_ids.astype(np.int64)).to(device)
        b_u = self.user_bias(u_t)                              # (B, 1)
        b_i = self.item_bias.weight.squeeze(1).unsqueeze(0)    # (1, M)
        Q = self.item_factors.weight                           # (M, d)

        # (B, d) @ (d, M) → (B, M)
        scores = self.mu + b_u + b_i + (user_eff_vecs @ Q.T)
        return scores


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
    batch_size: int = 512,
    loss_reduction: str = "sum",
    grad_clip: Optional[float] = 5.0,
    device: Optional[torch.device] = None,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, object]:
    """
    순수 SVD++ 모델 학습 함수 (MSE Loss + 일반 SGD + 매 에폭 lr_decay).

    반환값:
      {"model": 학습된 SVDPlusPlus, "user_csr": 학습용 CSR 행렬, "history": 에폭별 손실/RMSE 기록}
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    global_mean = float(np.mean(train_ratings))
    model = SVDPlusPlus(
        num_users=num_users,
        num_items=num_items,
        latent_dim=latent_dim,
        global_mean=global_mean,
    ).to(device)

    user_csr = build_user_item_csr(user_train_items, num_items=num_items)
    # CSR 구조를 학습 시작 전 GPU(VRAM)에 딱 1번만 올려두어 매 배치 CPU↔GPU 병목 제거!
    gpu_csr = GPUUserItemCSR(user_csr, device)

    # 학습 데이터 텐서를 미리 GPU(A100)에 올려두어 매 에폭 CPU→GPU 복사 병목을 제거합니다.
    u_tensor = torch.from_numpy(train_users.astype(np.int64)).to(device)
    i_tensor = torch.from_numpy(train_items.astype(np.int64)).to(device)
    r_tensor = torch.from_numpy(train_ratings.astype(np.float32)).to(device)
    num_samples = len(train_ratings)

    # 일반 SGD 옵티마이저 (L2 정규화는 Eq. 5/17~21에 맞춰 loss에 직접 더했으므로 weight_decay=0)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=0.0)
    # 논문 Section IV-D: 매 에폭마다 학습률에 lr_decay(=0.9)를 곱함
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)

    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        # 매 에폭마다 학습 샘플 순서를 무작위로 섞음 (GPU 위에서 바로 randperm 생성)
        perm = torch.randperm(num_samples, device=device)

        # 에폭 내 손실 누적도 GPU 스칼라 텐서로 유지해 매 배치 .item() 동기화 스톨 방지!
        total_sq_err = torch.zeros((), device=device)
        total_loss = torch.zeros((), device=device)

        for start in range(0, num_samples, batch_size):
            idx = perm[start : start + batch_size]
            bu = u_tensor[idx]
            bi = i_tensor[idx]
            br = r_tensor[idx]

            optimizer.zero_grad(set_to_none=True)

            # 1. 순전파 (Forward Pass — 100% GPU 연산)
            preds, reg_per_sample = model.forward_batch(bu, bi, gpu_csr)

            # 2. 순수 SVD++ 손실 함수: 모든 유저에게 동일한 MSE (0.5 * e^2) + L2 정규화
            errors = br - preds
            mse_per_sample = 0.5 * errors.pow(2)
            per_sample_obj = mse_per_sample + 0.5 * reg_lambda * reg_per_sample

            if loss_reduction == "sum":
                loss = per_sample_obj.sum()
            else:
                loss = per_sample_obj.mean()

            # 3. 역전파 (Backward Pass) 및 파라미터 업데이트
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                # 기울기가 지나치게 커지는 폭발(gradient explosion)을 방지하는 안전장치
                torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=grad_clip)
            optimizer.step()

            total_sq_err = total_sq_err + errors.detach().pow(2).sum()
            total_loss = total_loss + per_sample_obj.detach().sum()

        scheduler.step()
        # 에폭이 끝날 때 딱 1번만 GPU → CPU로 스칼라 값 읽기
        train_rmse = float(np.sqrt(total_sq_err.item() / num_samples))
        avg_loss = float(total_loss.item() / num_samples)
        history.append({"epoch": epoch, "loss": avg_loss, "train_rmse": train_rmse})

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            cur_lr = scheduler.get_last_lr()[0]
            print(
                f"  [SVD++] Epoch {epoch:02d}/{epochs} | "
                f"Loss={avg_loss:.4f} | Train RMSE={train_rmse:.4f} | Next LR={cur_lr:.5f}"
            )

    return {"model": model, "user_csr": gpu_csr, "history": history}
