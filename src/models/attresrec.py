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

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix

from src.models.svdpp import (
    GPUUserItemCSR,
    _apply_cached_implicit_update,
    _clip_grad_value_fast,
    _make_sgd_optimizer,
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
    implicit_sub_epochs: Optional[int] = None,
) -> Dict[str, object]:
    """
    AttResRec (CHL + CW-SGD) 학습 함수.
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
        cred_t = model.user_credibility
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
                        errors = br - preds

                        # Phase 2 (CHL, Eq. 15) + Phase 3 (CW-SGD, Eq. 17~21)
                        delta_u = cred_t[bu]
                        thr = max_rating * delta_u
                        chl_grad = torch.clamp(errors, -thr, thr)
                        w = delta_u * chl_grad

                        # Eq. (17)~(20) 즉시 업데이트 (L2 정규화에는 δ_u를 곱하지 않음)
                        bu_w.index_add_(0, bu, step_lr * (w - reg_lambda * b_u))
                        bi_w.index_add_(0, bi, step_lr * (w - reg_lambda * b_i))
                        w_col = w.unsqueeze(1)
                        pu_w.index_add_(0, bu, step_lr * (w_col * q_i - reg_lambda * p_u))
                        qi_w.index_add_(0, bi, step_lr * (w_col * x_u - reg_lambda * q_i))

                        # Eq. (21) y_j용 기울기 및 감쇠 횟수 누적
                        if use_sum:
                            grad_imp.index_add_(0, bu, w_col * q_i)
                            u_counts.index_add_(0, bu, ones_buf[:bsz])
                        else:
                            grad_imp.index_add_(0, bu, (w_col * inv_scale) * q_i)
                            u_counts.index_add_(0, bu, ones_buf[:bsz] * inv_scale)

                        if log_this_epoch:
                            abs_e = errors.abs()
                            chl_s = torch.where(
                                abs_e <= thr,
                                0.5 * errors.pow(2),
                                thr * (abs_e - 0.5 * thr),
                            )
                            reg_s = (
                                b_u.pow(2)
                                + b_i.pow(2)
                                + p_u.pow(2).sum(dim=1)
                                + q_i.pow(2).sum(dim=1)
                                + all_y_sq[bu]
                            )
                            total_sq_err = total_sq_err + errors.pow(2).sum()
                            total_loss = total_loss + (delta_u * chl_s + half_reg * reg_s).sum()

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
                    f"  [{tag}] Epoch {epoch:02d}/{epochs} | "
                    f"Loss={avg_loss:.4f} | Train RMSE={train_rmse:.4f} | Next LR={cur_lr:.5f}"
                )

        return {"model": model, "user_csr": gpu_csr, "history": history}

    params = list(model.parameters())
    optimizer = _make_sgd_optimizer(params, lr=lr, device=device)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)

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

        scheduler.step()
        if log_this_epoch:
            train_rmse = float(np.sqrt(total_sq_err.item() / num_samples))
            avg_loss = float(total_loss.item() / num_samples)
            history.append({"epoch": epoch, "loss": avg_loss, "train_rmse": train_rmse})
            cur_lr = scheduler.get_last_lr()[0]
            print(
                f"  [{tag}] Epoch {epoch:02d}/{epochs} | "
                f"Loss={avg_loss:.4f} | Train RMSE={train_rmse:.4f} | Next LR={cur_lr:.5f}"
            )

    return {"model": model, "user_csr": gpu_csr, "history": history}
