"""
================================================================================
src/models/attresrec.py — AttResRec 모델 (CHL + CW-SGD, PyTorch GPU 구현)
--------------------------------------------------------------------------------
논문 Section IV-C (Eq. 13~16) 및 Section IV-D (Eq. 17~21)를 구현합니다.

[순수 SVD++ (src/models/svdpp.py)와의 핵심 차이점 2가지!]
1. Phase 2 — Credibility-Aware Huber Loss (CHL, Eq. 13~15):
   - 순수 SVD++: 모든 유저에게 동일한 제곱 오차 `0.5 * e^2` 적용 → 공격자의 큰 오차에 취약
   - AttResRec : 유저 신뢰도 δ_u ∈ (0, 1)로 Huber 임계값 `τ_u = r_max * δ_u (= 5 * δ_u)`를 동적 설정
       · |e_{u,i}| <= 5 * δ_u  →  0.5 * e_{u,i}^2                      (2차 함수: 정확도 유지)
       · |e_{u,i}| >  5 * δ_u  →  5 * δ_u * (|e_{u,i}| - 2.5 * δ_u)    (1차 함수: 기울기 상한 5*δ_u)
     → 신뢰도가 낮은 공격자는 아주 작은 오차에서도 1차(선형) 영역에 들어가 영향력이 제한됨!

2. Phase 3 — Credibility-Weighted SGD (CW-SGD, Eq. 17~21):
   - 순수 SVD++: θ ← θ - γ * ( ∂L/∂θ + λθ )
   - AttResRec : θ ← θ - γ * ( δ_u * ∂L_{δ_u}/∂θ + λθ )
   - [PyTorch 트릭] δ_u는 Phase 1에서 미리 계산된 상수이므로,
     데이터 손실 항에만 `delta_u.detach()`를 곱해 `delta_u * L_{δ_u}`를 역전파하면
     Autograd가 정확히 `δ_u * (∂L_{δ_u}/∂θ)`를 계산해 줍니다!
     반면 L2 정규화 항 `0.5 * λ * ||θ||^2`에는 `delta_u`를 곱하지 않아 Eq. (17)~(21)과 100% 일치합니다.

[Ablation 옵션 (논문 Section V-E-3, V-E-4 재현용)]
- use_chl=True,  use_cw_sgd=True  → 완전한 AttResRec
- use_chl=False, use_cw_sgd=True  → AttResRec-MSE (CHL 대신 MSE 사용, Table II)
- use_chl=True,  use_cw_sgd=False → AttResRec-SGD (CW-SGD 대신 일반 SGD 사용, Table III)
================================================================================
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix

from src.models.svdpp import GPUUserItemCSR, build_user_item_csr


def credibility_aware_huber_loss(
    errors: torch.Tensor,
    delta_u: torch.Tensor,
    max_rating: float = 5.0,
) -> torch.Tensor:
    """
    논문 Eq. (13)의 Credibility-Aware Huber Loss (CHL)를 샘플별로 계산합니다.

    매개변수:
      - errors     : 예측 오차 e_{u,i} = r_{u,i} - r_hat_{u,i}, shape = (B,)
      - delta_u    : 각 샘플의 사용자 신뢰도 δ_u ∈ (0, 1), shape = (B,)
      - max_rating : 평점 척도 최댓값 (1~5점 척도에서 5.0)

    반환값:
      - loss_per_sample : L_{δ_u}(e_{u,i}), shape = (B,)

    [수식 검증 — 논문 Eq. (15)와의 일치성]
    이 함수의 errors에 대한 미분 dL/de는:
      · |e| <= 5*δ_u 일 때: e
      · |e| >  5*δ_u 일 때: 5*δ_u * sign(e)
    즉, clip(e, -5*δ_u, +5*δ_u)와 수학적으로 정확히 일치합니다!
    """
    abs_e = torch.abs(errors)
    # 임계값: |e| / 5 <= δ_u  <==>  |e| <= 5 * δ_u
    threshold = max_rating * delta_u

    # torch.where(조건, 참일 때 값, 거짓일 때 값)
    quadratic_part = 0.5 * errors.pow(2)
    linear_part = threshold * (abs_e - 0.5 * threshold)
    return torch.where(abs_e <= threshold, quadratic_part, linear_part)


class AttResRec(nn.Module):
    """
    AttResRec 추천 모델.
    예측 수식(Eq. 4)은 SVD++와 동일하며, 유저 신뢰도 δ_u를 모델 내부 버퍼로 보관합니다.
    (학습 코드 비교가 쉽도록 svdpp.py와 동일한 구조·변수명을 유지했습니다.)
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        user_credibility: np.ndarray,
        latent_dim: int = 32,
        global_mean: float = 3.5,
        max_rating: float = 5.0,
    ) -> None:
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.latent_dim = latent_dim
        self.max_rating = float(max_rating)

        if len(user_credibility) != num_users:
            raise ValueError(
                f"신뢰도 배열 길이({len(user_credibility)})와 유저 수({num_users})가 다릅니다."
            )

        self.register_buffer("mu", torch.tensor(float(global_mean), dtype=torch.float32))
        # Phase 1에서 추정된 사용자별 신뢰도 δ_u ∈ (0, 1) (학습 중 변하지 않는 상수 버퍼)
        self.register_buffer(
            "user_credibility",
            torch.tensor(user_credibility, dtype=torch.float32),
        )

        # SVD++와 동일한 5종 학습 파라미터 Θ = {b_u, b_i, p_u, q_i, y_j}
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.user_factors = nn.Embedding(num_users, latent_dim)
        self.item_factors = nn.Embedding(num_items, latent_dim)
        self.item_implicit = nn.Embedding(num_items, latent_dim)

        self._init_parameters()

    def _init_parameters(self) -> None:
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
        Eq. (4)의 암묵적 피드백 항 (1 / sqrt(|I(u)|)) * sum_{j ∈ I(u)} y_j 를 100% GPU에서 계산.
        ※ 논문 Eq. (20) 인쇄 오타(1/|I(u)|) 대신 Eq. (4), (21)과 일치하는 1/sqrt(|I(u)|) 사용!
        """
        device = batch_u.device
        gpu_csr = (
            user_csr
            if isinstance(user_csr, GPUUserItemCSR)
            else GPUUserItemCSR(user_csr, device)
        )

        if gpu_csr.use_full_bag:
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
        미니배치에 대해 예측 평점 r_hat, 샘플별 L2 정규화 항, 해당 유저의 신뢰도 δ_u를 반환합니다.
        """
        implicit_u, y_reg_u = self._compute_implicit_for_batch(batch_u, user_csr)

        b_u = self.user_bias(batch_u).squeeze(1)
        b_i = self.item_bias(batch_i).squeeze(1)
        p_u = self.user_factors(batch_u)
        q_i = self.item_factors(batch_i)

        user_repr = p_u + implicit_u
        preds = self.mu + b_u + b_i + (q_i * user_repr).sum(dim=1)

        reg_per_sample = (
            b_u.pow(2)
            + b_i.pow(2)
            + p_u.pow(2).sum(dim=1)
            + q_i.pow(2).sum(dim=1)
            + y_reg_u
        )

        # 배치 내 각 샘플 (u, i)에 대응하는 유저 신뢰도 δ_u 조회
        delta_u = self.user_credibility[batch_u]
        return preds, reg_per_sample, delta_u

    @torch.no_grad()
    def build_user_effective_vectors(
        self,
        user_ids: np.ndarray,
        user_csr: csr_matrix | GPUUserItemCSR,
        device: torch.device,
        chunk_size: int = 2048,
    ) -> torch.Tensor:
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
        self.eval()
        x_u = self.build_user_effective_vectors(user_ids, user_csr, device)
        u_t = torch.from_numpy(user_ids.astype(np.int64)).to(device)
        i_t = torch.tensor(item_id, dtype=torch.long, device=device)

        b_u = self.user_bias(u_t).squeeze(1)
        b_i = self.item_bias(i_t).squeeze(0)
        q_i = self.item_factors(i_t)

        preds = self.mu + b_u + b_i + (x_u @ q_i)
        return preds.cpu().numpy()

    @torch.no_grad()
    def predict_all_items_for_user_batch(
        self,
        user_ids: np.ndarray,
        user_eff_vecs: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        self.eval()
        u_t = torch.from_numpy(user_ids.astype(np.int64)).to(device)
        b_u = self.user_bias(u_t)
        b_i = self.item_bias.weight.squeeze(1).unsqueeze(0)
        Q = self.item_factors.weight
        return self.mu + b_u + b_i + (user_eff_vecs @ Q.T)


def train_attresrec(
    train_users: np.ndarray,
    train_items: np.ndarray,
    train_ratings: np.ndarray,
    user_train_items: List[np.ndarray],
    user_credibility: np.ndarray,
    num_users: int,
    num_items: int,
    max_rating: float = 5.0,
    latent_dim: int = 32,
    lr: float = 0.007,
    lr_decay: float = 0.9,
    reg_lambda: float = 0.015,
    epochs: int = 25,
    batch_size: int = 512,
    loss_reduction: str = "sum",
    grad_clip: Optional[float] = 5.0,
    use_chl: bool = True,
    use_cw_sgd: bool = True,
    device: Optional[torch.device] = None,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, object]:
    """
    AttResRec (및 Ablation 변형 모델) 학습 함수.

    변형 모델 매핑:
      - use_chl=True,  use_cw_sgd=True  → AttResRec (논문 전체 제안 모델)
      - use_chl=False, use_cw_sgd=True  → AttResRec-MSE (CHL 효과 검증용 Ablation)
      - use_chl=True,  use_cw_sgd=False → AttResRec-SGD (CW-SGD 효과 검증용 Ablation)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # 로그 출력용 모델 이름 자동 결정
    if use_chl and use_cw_sgd:
        tag = "AttResRec"
    elif (not use_chl) and use_cw_sgd:
        tag = "AttResRec-MSE"
    elif use_chl and (not use_cw_sgd):
        tag = "AttResRec-SGD"
    else:
        tag = "AttResRec-Plain(SVD++)"

    global_mean = float(np.mean(train_ratings))
    model = AttResRec(
        num_users=num_users,
        num_items=num_items,
        user_credibility=user_credibility,
        latent_dim=latent_dim,
        global_mean=global_mean,
        max_rating=max_rating,
    ).to(device)

    user_csr = build_user_item_csr(user_train_items, num_items=num_items)
    # CSR 구조를 학습 시작 전 GPU(VRAM)에 딱 1번만 올려두어 매 배치 CPU↔GPU 병목 제거!
    gpu_csr = GPUUserItemCSR(user_csr, device)

    u_tensor = torch.from_numpy(train_users.astype(np.int64)).to(device)
    i_tensor = torch.from_numpy(train_items.astype(np.int64)).to(device)
    r_tensor = torch.from_numpy(train_ratings.astype(np.float32)).to(device)
    num_samples = len(train_ratings)

    optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)

    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(num_samples, device=device)

        total_sq_err = torch.zeros((), device=device)
        total_loss = torch.zeros((), device=device)

        for start in range(0, num_samples, batch_size):
            idx = perm[start : start + batch_size]
            bu = u_tensor[idx]
            bi = i_tensor[idx]
            br = r_tensor[idx]

            optimizer.zero_grad(set_to_none=True)

            # 1. 순전파 (100% GPU 연산)
            preds, reg_per_sample, delta_u = model.forward_batch(bu, bi, gpu_csr)
            errors = br - preds  # Eq. (14): e_{u,i} = r_{u,i} - r_hat_{u,i}

            # 2. Phase 2: 손실 함수 선택 (CHL vs MSE)
            if use_chl:
                # Eq. (13): Credibility-Aware Huber Loss
                base_loss = credibility_aware_huber_loss(
                    errors=errors,
                    delta_u=delta_u,
                    max_rating=max_rating,
                )
            else:
                # Ablation (AttResRec-MSE): 일반 제곱 손실
                base_loss = 0.5 * errors.pow(2)

            # 3. Phase 3: 최적화 가중치 선택 (CW-SGD vs 일반 SGD)
            # Eq. (17)~(21): 데이터 손실 기울기에만 δ_u를 곱하고, L2 정규화에는 곱하지 않음!
            if use_cw_sgd:
                weighted_data_loss = delta_u.detach() * base_loss
            else:
                weighted_data_loss = base_loss

            per_sample_obj = weighted_data_loss + 0.5 * reg_lambda * reg_per_sample

            if loss_reduction == "sum":
                loss = per_sample_obj.sum()
            else:
                loss = per_sample_obj.mean()

            # 4. 역전파 및 업데이트
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=grad_clip)
            optimizer.step()

            total_sq_err = total_sq_err + errors.detach().pow(2).sum()
            total_loss = total_loss + per_sample_obj.detach().sum()

        scheduler.step()
        train_rmse = float(np.sqrt(total_sq_err.item() / num_samples))
        avg_loss = float(total_loss.item() / num_samples)
        history.append({"epoch": epoch, "loss": avg_loss, "train_rmse": train_rmse})

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            cur_lr = scheduler.get_last_lr()[0]
            print(
                f"  [{tag}] Epoch {epoch:02d}/{epochs} | "
                f"Loss={avg_loss:.4f} | Train RMSE={train_rmse:.4f} | Next LR={cur_lr:.5f}"
            )

    return {"model": model, "user_csr": gpu_csr, "history": history}
