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
================================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix

from src.models.svdpp import (
    GPUUserItemCSR,
    _clip_grad_value_fast,
    _make_sgd_optimizer,
    _resolve_koren_num_groups,
    _train_koren_user_grouped,
    build_user_item_csr,
)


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

        y_weight = self.item_implicit.weight
        y_sq_col = y_weight.pow(2).sum(dim=1, keepdim=True)
        y_aug = torch.cat([y_weight, y_sq_col], dim=1)

        if gpu_csr.use_full_bag:
            if gpu_csr.nnz == 0:
                z_imp = torch.zeros((batch_u.shape[0], self.latent_dim), dtype=y_weight.dtype, device=device)
                z_reg = torch.zeros((batch_u.shape[0],), dtype=y_weight.dtype, device=device)
                return z_imp, z_reg
            all_bag = F.embedding_bag(
                gpu_csr.indices,
                y_aug,
                gpu_csr.offsets,
                mode="sum",
            )
            bag_u = all_bag[batch_u]
            implicit_u = bag_u[:, :-1] * gpu_csr.inv_sqrt_len[batch_u].unsqueeze(1)
            return implicit_u, bag_u[:, -1]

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
        user_ids: np.ndarray | torch.Tensor,
        user_csr: csr_matrix | GPUUserItemCSR,
        device: torch.device,
        chunk_size: int = 8192,
    ) -> torch.Tensor:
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
        q_i = self.item_factors(i_t)

        preds = self.mu + b_u + b_i + (x_u @ q_i)
        return preds.cpu().numpy()

    @torch.no_grad()
    def predict_all_items_for_user_batch(
        self,
        user_ids: np.ndarray | torch.Tensor,
        user_eff_vecs: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        self.eval()
        u_t = (
            user_ids.to(device=device, dtype=torch.long)
            if isinstance(user_ids, torch.Tensor)
            else torch.from_numpy(np.asarray(user_ids, dtype=np.int64)).to(device)
        )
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
    AttResRec (CHL + CW-SGD) 학습 함수.
    기본적으로 SVD++와 동일한 Koren (2008) 유저 그룹 분할 고속 알고리즘(1× NNZ)을 사용합니다.
    (num_user_groups=0 지정 시 기존 배치별 Autograd 경로로 실행)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    tag = "AttResRec"

    global_mean = float(np.mean(train_ratings))
    model = AttResRec(
        num_users=num_users,
        num_items=num_items,
        user_credibility=user_credibility,
        latent_dim=latent_dim,
        global_mean=global_mean,
        max_rating=max_rating,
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
                f"  [{tag}] 체크포인트 복원: {resume_from} "
                f"(완료 에폭={done_epoch}, 재개 LR={start_lr:.5f})"
            )
        if start_epoch > epochs:
            if verbose:
                print(
                    f"  [{tag}] 이미 목표 에폭({epochs})까지 완료됨 "
                    f"(체크포인트 에폭={done_epoch}) — 추가 학습을 건너뜁니다."
                )
            return {"model": model, "user_csr": gpu_csr, "history": initial_history}

    num_samples = len(train_ratings)
    do_clip = grad_clip is not None and grad_clip > 0
    clip_val = float(grad_clip) if do_clip else 0.0
    half_reg = 0.5 * reg_lambda
    use_sum = loss_reduction == "sum"

    # Koren (2008) 유저 그룹 분할 고속 경로로 전 데이터셋·디바이스 통일 (num_user_groups=0 지정 시 Autograd 폴백)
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
            tag=tag,
            is_attresrec=True,
            max_rating=max_rating,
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
    optimizer = _make_sgd_optimizer(params, lr=start_lr, device=device)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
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

            # 1. 순전파 (100% GPU 연산)
            preds, reg_per_sample, delta_u = model.forward_batch(bu, bi, gpu_csr)
            errors = br - preds  # Eq. (14): e_{u,i} = r_{u,i} - r_hat_{u,i}

            # 2. Phase 2: Credibility-Aware Huber Loss (Eq. 13)
            base_loss = credibility_aware_huber_loss(
                errors=errors,
                delta_u=delta_u,
                max_rating=max_rating,
            )

            # 3. Phase 3: Credibility-Weighted SGD (Eq. 17~21)
            # 데이터 손실 기울기에만 δ_u를 곱하고, L2 정규화에는 곱하지 않음!
            weighted_data_loss = delta_u.detach() * base_loss
            per_sample_obj = weighted_data_loss + half_reg * reg_per_sample
            loss = per_sample_obj.sum() if use_sum else per_sample_obj.mean()

            # 4. 역전파 및 업데이트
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
                    f"  [{tag}] Epoch {epoch:02d}/{epochs} | "
                    f"Loss={avg_loss:.4f} | Train RMSE={train_rmse:.4f} | Next LR={next_lr:.5f}"
                )

    return {"model": model, "user_csr": gpu_csr, "history": history}
