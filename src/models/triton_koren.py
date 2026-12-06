"""
================================================================================
src/models/triton_koren.py — Koren (2008) 미니배치 업데이트용 Triton 융합 커널
--------------------------------------------------------------------------------
목적:
  svdpp.py의 `_train_koren_user_grouped` 내부 미니배치 루프에서 매 배치마다
  25~30개의 작은 PyTorch CUDA 커널을 따로 발사하던 CPU/HBM 병목을
  3개의 경량 Triton 커널(Stage 1: 카운트+순전파+grad_imp, Stage 2: 동기 업데이트,
  Stage 3: 사용된 인덱스 카운트 0 초기화)로 융합합니다.

안전장치:
  - CPU 환경이거나 Triton 미설치 시 자동으로 비활성화(PyTorch 경로 폴백)
  - CUDA 최초 실행 시 1회 경량 수치 일치 검증(SVD++/AttResRec, log=False/True 4종)을
    수행하여 PyTorch 기준선과 오차 <= 1e-4 확인 후에만 활성화 (실패 시 자동 폴백)
  - 환경변수 `DISABLE_TRITON_KOREN=1`로 언제든 강제 비활성화 가능
================================================================================
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

# (device_index, latent_dim)별 런타임 자가 검증 결과 캐시
_VERIFIED_CACHE: Dict[Tuple[int, int], bool] = {}
_LOGGED_STATUS: set[Tuple[int, int]] = set()
_MAX_TRITON_LATENT_DIM = 256


if _TRITON_AVAILABLE:

    @triton.jit
    def _koren_stage1_count_forward_kernel(
        bu_ptr,
        bi_ptr,
        br_ptr,
        blu_ptr,
        bu_w_ptr,
        bi_w_ptr,
        pu_w_ptr,
        qi_w_ptr,
        group_imp_ptr,
        grad_imp_g_ptr,
        group_counts_ptr,
        u_cnt_ptr,
        i_cnt_ptr,
        cred_ptr,
        group_y_sq_ptr,
        total_sq_err_ptr,
        total_loss_ptr,
        tmp_w_ptr,
        tmp_bu_ptr,
        tmp_bi_ptr,
        tmp_pu_ptr,
        tmp_qi_ptr,
        tmp_xu_ptr,
        B,
        mu,
        max_rating,
        half_reg,
        imp_scale,
        inv_scale,
        D: tl.constexpr,
        IS_ATTRESREC: tl.constexpr,
        ADD_GROUP_COUNTS: tl.constexpr,
        LOG_METRICS: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offs_s = (pid * BLOCK_B + tl.arange(0, BLOCK_B)).to(tl.int64)
        s_mask = offs_s < B
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = offs_d < D
        sd_mask = s_mask[:, None] & d_mask[None, :]

        u_idx = tl.load(bu_ptr + offs_s, mask=s_mask, other=0).to(tl.int64)
        i_idx = tl.load(bi_ptr + offs_s, mask=s_mask, other=0).to(tl.int64)
        r_val = tl.load(br_ptr + offs_s, mask=s_mask, other=0.0)
        lu_idx = tl.load(blu_ptr + offs_s, mask=s_mask, other=0).to(tl.int64)

        # 1. 배치 내 유저/아이템 출현 횟수 누적 (충돌 감쇠 계수 산출용)
        ones = tl.full([BLOCK_B], 1.0, dtype=tl.float32)
        tl.atomic_add(u_cnt_ptr + lu_idx, ones, mask=s_mask)
        tl.atomic_add(i_cnt_ptr + i_idx, ones, mask=s_mask)

        # 2. 업데이트 전(pre-batch) 파라미터 동기 로드
        b_u = tl.load(bu_w_ptr + u_idx, mask=s_mask, other=0.0)
        b_i = tl.load(bi_w_ptr + i_idx, mask=s_mask, other=0.0)
        pu_ptrs = pu_w_ptr + u_idx[:, None] * D + offs_d[None, :]
        qi_ptrs = qi_w_ptr + i_idx[:, None] * D + offs_d[None, :]
        imp_ptrs = group_imp_ptr + lu_idx[:, None] * D + offs_d[None, :]

        p_u = tl.load(pu_ptrs, mask=sd_mask, other=0.0)
        q_i = tl.load(qi_ptrs, mask=sd_mask, other=0.0)
        imp_u = tl.load(imp_ptrs, mask=sd_mask, other=0.0)

        # 3. 순전파 예측 및 오차 계산 (Eq. 4, 14)
        x_u = p_u + imp_u
        dot = tl.sum(q_i * x_u, axis=1)
        pred = mu + b_u + b_i + dot
        err = r_val - pred

        # 4. CHL + CW-SGD 가중 기울기(w) 계산 (Eq. 15, 17~21)
        if IS_ATTRESREC:
            delta_u = tl.load(cred_ptr + u_idx, mask=s_mask, other=0.0)
            thr = max_rating * delta_u
            chl_grad = tl.minimum(tl.maximum(err, -thr), thr)
            w = delta_u * chl_grad
        else:
            w = err

        # 5. Stage 2 동기 업데이트용 L2 상주 임시 버퍼 저장
        tl.store(tmp_w_ptr + offs_s, w, mask=s_mask)
        tl.store(tmp_bu_ptr + offs_s, b_u, mask=s_mask)
        tl.store(tmp_bi_ptr + offs_s, b_i, mask=s_mask)
        tmp_ptrs = offs_s[:, None] * D + offs_d[None, :]
        tl.store(tmp_pu_ptr + tmp_ptrs, p_u, mask=sd_mask)
        tl.store(tmp_qi_ptr + tmp_ptrs, q_i, mask=sd_mask)
        tl.store(tmp_xu_ptr + tmp_ptrs, x_u, mask=sd_mask)

        # 6. 암묵적 피드백 기울기 누적 (배치 루프 중 쓰기 전용 → 데이터 경합 없음)
        grad_imp_ptrs = grad_imp_g_ptr + lu_idx[:, None] * D + offs_d[None, :]
        tl.atomic_add(grad_imp_ptrs, (w * imp_scale)[:, None] * q_i, mask=sd_mask)
        if ADD_GROUP_COUNTS:
            inv_vec = tl.full([BLOCK_B], inv_scale, dtype=tl.float32)
            tl.atomic_add(group_counts_ptr + lu_idx, inv_vec, mask=s_mask)

        # 7. 로깅 에폭에서만 Train RMSE 및 손실 누적
        if LOG_METRICS:
            sq_err = err * err
            y_sq = tl.load(group_y_sq_ptr + lu_idx, mask=s_mask, other=0.0)
            pu_sq = tl.sum(p_u * p_u, axis=1)
            qi_sq = tl.sum(q_i * q_i, axis=1)
            reg_s = b_u * b_u + b_i * b_i + pu_sq + qi_sq + y_sq
            if IS_ATTRESREC:
                abs_e = tl.abs(err)
                chl_s = tl.where(abs_e <= thr, 0.5 * sq_err, thr * (abs_e - 0.5 * thr))
                loss_s = delta_u * chl_s + half_reg * reg_s
            else:
                loss_s = 0.5 * sq_err + half_reg * reg_s
            sq_err_masked = tl.where(s_mask, sq_err, 0.0)
            loss_masked = tl.where(s_mask, loss_s, 0.0)
            tl.atomic_add(total_sq_err_ptr, tl.sum(sq_err_masked, axis=0))
            tl.atomic_add(total_loss_ptr, tl.sum(loss_masked, axis=0))

    @triton.jit
    def _koren_stage2_update_kernel(
        bu_ptr,
        bi_ptr,
        blu_ptr,
        bu_w_ptr,
        bi_w_ptr,
        pu_w_ptr,
        qi_w_ptr,
        u_cnt_ptr,
        i_cnt_ptr,
        tmp_w_ptr,
        tmp_bu_ptr,
        tmp_bi_ptr,
        tmp_pu_ptr,
        tmp_qi_ptr,
        tmp_xu_ptr,
        B,
        step_lr,
        reg_lambda,
        D: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offs_s = (pid * BLOCK_B + tl.arange(0, BLOCK_B)).to(tl.int64)
        s_mask = offs_s < B
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = offs_d < D
        sd_mask = s_mask[:, None] & d_mask[None, :]

        u_idx = tl.load(bu_ptr + offs_s, mask=s_mask, other=0).to(tl.int64)
        i_idx = tl.load(bi_ptr + offs_s, mask=s_mask, other=0).to(tl.int64)
        lu_idx = tl.load(blu_ptr + offs_s, mask=s_mask, other=0).to(tl.int64)

        w = tl.load(tmp_w_ptr + offs_s, mask=s_mask, other=0.0)
        b_u = tl.load(tmp_bu_ptr + offs_s, mask=s_mask, other=0.0)
        b_i = tl.load(tmp_bi_ptr + offs_s, mask=s_mask, other=0.0)

        uc = tl.load(u_cnt_ptr + lu_idx, mask=s_mask, other=1.0)
        ic = tl.load(i_cnt_ptr + i_idx, mask=s_mask, other=1.0)

        # 배치 내 충돌 감쇠: count * step_lr <= 0.25 구간에서는 정확히 step_lr 유지
        u_step = step_lr * tl.minimum(0.25 / tl.maximum(uc * step_lr, 1e-12), 1.0)
        i_step = step_lr * tl.minimum(0.25 / tl.maximum(ic * step_lr, 1e-12), 1.0)

        tl.atomic_add(bu_w_ptr + u_idx, u_step * (w - reg_lambda * b_u), mask=s_mask)
        tl.atomic_add(bi_w_ptr + i_idx, i_step * (w - reg_lambda * b_i), mask=s_mask)

        tmp_ptrs = offs_s[:, None] * D + offs_d[None, :]
        p_u = tl.load(tmp_pu_ptr + tmp_ptrs, mask=sd_mask, other=0.0)
        q_i = tl.load(tmp_qi_ptr + tmp_ptrs, mask=sd_mask, other=0.0)
        x_u = tl.load(tmp_xu_ptr + tmp_ptrs, mask=sd_mask, other=0.0)

        w_col = w[:, None]
        pu_ptrs = pu_w_ptr + u_idx[:, None] * D + offs_d[None, :]
        qi_ptrs = qi_w_ptr + i_idx[:, None] * D + offs_d[None, :]
        tl.atomic_add(pu_ptrs, u_step[:, None] * (w_col * q_i - reg_lambda * p_u), mask=sd_mask)
        tl.atomic_add(qi_ptrs, i_step[:, None] * (w_col * x_u - reg_lambda * q_i), mask=sd_mask)

    @triton.jit
    def _koren_stage3_zero_counts_kernel(
        bi_ptr,
        blu_ptr,
        u_cnt_ptr,
        i_cnt_ptr,
        B,
        BLOCK_B: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offs_s = (pid * BLOCK_B + tl.arange(0, BLOCK_B)).to(tl.int64)
        s_mask = offs_s < B
        i_idx = tl.load(bi_ptr + offs_s, mask=s_mask, other=0).to(tl.int64)
        lu_idx = tl.load(blu_ptr + offs_s, mask=s_mask, other=0).to(tl.int64)
        zeros = tl.zeros([BLOCK_B], dtype=tl.float32)
        tl.store(u_cnt_ptr + lu_idx, zeros, mask=s_mask)
        tl.store(i_cnt_ptr + i_idx, zeros, mask=s_mask)


class TritonKorenScratch:
    """에폭 전체에서 재사용하는 L2 상주 임시 버퍼 (배치마다 텐서 재할당 제거)."""

    def __init__(self, max_batch_size: int, latent_dim: int, device: torch.device) -> None:
        self.tmp_w = torch.empty(max_batch_size, dtype=torch.float32, device=device)
        self.tmp_bu = torch.empty(max_batch_size, dtype=torch.float32, device=device)
        self.tmp_bi = torch.empty(max_batch_size, dtype=torch.float32, device=device)
        self.tmp_pu = torch.empty((max_batch_size, latent_dim), dtype=torch.float32, device=device)
        self.tmp_qi = torch.empty((max_batch_size, latent_dim), dtype=torch.float32, device=device)
        self.tmp_xu = torch.empty((max_batch_size, latent_dim), dtype=torch.float32, device=device)


def triton_koren_minibatch_step(
    bu: torch.Tensor,
    bi: torch.Tensor,
    br: torch.Tensor,
    blu: torch.Tensor,
    bu_w: torch.Tensor,
    bi_w: torch.Tensor,
    pu_w: torch.Tensor,
    qi_w: torch.Tensor,
    group_imp: torch.Tensor,
    grad_imp_g: torch.Tensor,
    group_counts: torch.Tensor,
    u_batch_cnt: torch.Tensor,
    i_batch_cnt: torch.Tensor,
    scratch: TritonKorenScratch,
    mu: float,
    step_lr: float,
    reg_lambda: float,
    half_reg: float,
    inv_scale: float,
    use_sum: bool,
    is_attresrec: bool,
    max_rating: float,
    cred_t: Optional[torch.Tensor],
    log_this_epoch: bool,
    group_y_sq: Optional[torch.Tensor],
    total_sq_err: Optional[torch.Tensor],
    total_loss: Optional[torch.Tensor],
) -> None:
    """Koren 미니배치 1스텝을 3개의 Triton 융합 커널로 실행합니다."""
    bsz = int(bu.shape[0])
    if bsz == 0:
        return
    latent_dim = int(pu_w.shape[1])
    block_b = 32
    block_d = int(triton.next_power_of_2(latent_dim))
    grid = (triton.cdiv(bsz, block_b),)

    dummy = bu_w
    cred_arg = cred_t if (is_attresrec and cred_t is not None) else dummy
    y_sq_arg = group_y_sq if (log_this_epoch and group_y_sq is not None) else dummy
    sq_err_arg = total_sq_err if (log_this_epoch and total_sq_err is not None) else dummy
    loss_arg = total_loss if (log_this_epoch and total_loss is not None) else dummy
    imp_scale = 1.0 if use_sum else float(inv_scale)

    _koren_stage1_count_forward_kernel[grid](
        bu,
        bi,
        br,
        blu,
        bu_w,
        bi_w,
        pu_w,
        qi_w,
        group_imp,
        grad_imp_g,
        group_counts,
        u_batch_cnt,
        i_batch_cnt,
        cred_arg,
        y_sq_arg,
        sq_err_arg,
        loss_arg,
        scratch.tmp_w,
        scratch.tmp_bu,
        scratch.tmp_bi,
        scratch.tmp_pu,
        scratch.tmp_qi,
        scratch.tmp_xu,
        bsz,
        float(mu),
        float(max_rating),
        float(half_reg),
        imp_scale,
        float(inv_scale),
        D=latent_dim,
        IS_ATTRESREC=is_attresrec,
        ADD_GROUP_COUNTS=(not use_sum),
        LOG_METRICS=log_this_epoch,
        BLOCK_B=block_b,
        BLOCK_D=block_d,
    )

    _koren_stage2_update_kernel[grid](
        bu,
        bi,
        blu,
        bu_w,
        bi_w,
        pu_w,
        qi_w,
        u_batch_cnt,
        i_batch_cnt,
        scratch.tmp_w,
        scratch.tmp_bu,
        scratch.tmp_bi,
        scratch.tmp_pu,
        scratch.tmp_qi,
        scratch.tmp_xu,
        bsz,
        float(step_lr),
        float(reg_lambda),
        D=latent_dim,
        BLOCK_B=block_b,
        BLOCK_D=block_d,
    )

    _koren_stage3_zero_counts_kernel[grid](
        bi,
        blu,
        u_batch_cnt,
        i_batch_cnt,
        bsz,
        BLOCK_B=block_b,
    )


def _reference_pytorch_step(
    bu: torch.Tensor,
    bi: torch.Tensor,
    br: torch.Tensor,
    blu: torch.Tensor,
    bu_w: torch.Tensor,
    bi_w: torch.Tensor,
    pu_w: torch.Tensor,
    qi_w: torch.Tensor,
    group_imp: torch.Tensor,
    grad_imp_g: torch.Tensor,
    group_counts: torch.Tensor,
    mu: float,
    step_lr: float,
    reg_lambda: float,
    half_reg: float,
    inv_scale: float,
    use_sum: bool,
    is_attresrec: bool,
    max_rating: float,
    cred_t: Optional[torch.Tensor],
    log_this_epoch: bool,
    group_y_sq: Optional[torch.Tensor],
    total_sq_err: Optional[torch.Tensor],
    total_loss: Optional[torch.Tensor],
) -> None:
    """자가 검증용 순수 PyTorch 기준 스텝 (svdpp.py 루프와 100% 동일)."""
    bsz = int(bu.shape[0])
    num_g = int(group_imp.shape[0])
    num_items = int(bi_w.shape[0])
    device = bu.device

    b_u = bu_w[bu]
    b_i = bi_w[bi]
    p_u = pu_w[bu]
    q_i = qi_w[bi]
    x_u = p_u + group_imp[blu]
    preds = mu + b_u + b_i + (q_i * x_u).sum(dim=1)
    errors = br - preds

    if is_attresrec and cred_t is not None:
        delta_u = cred_t[bu]
        thr = max_rating * delta_u
        chl_grad = torch.clamp(errors, -thr, thr)
        w = delta_u * chl_grad
    else:
        w = errors

    ones_b = torch.ones(bsz, dtype=torch.float32, device=device)
    u_cnt = torch.zeros(num_g, dtype=torch.float32, device=device)
    u_cnt.index_add_(0, blu, ones_b)
    u_step = step_lr * torch.clamp(0.25 / (u_cnt[blu] * step_lr).clamp(min=1e-12), max=1.0)

    i_cnt = torch.zeros(num_items, dtype=torch.float32, device=device)
    i_cnt.index_add_(0, bi, ones_b)
    i_step = step_lr * torch.clamp(0.25 / (i_cnt[bi] * step_lr).clamp(min=1e-12), max=1.0)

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

    if log_this_epoch and group_y_sq is not None and total_sq_err is not None and total_loss is not None:
        reg_s = (
            b_u.pow(2)
            + b_i.pow(2)
            + p_u.pow(2).sum(dim=1)
            + q_i.pow(2).sum(dim=1)
            + group_y_sq[blu]
        )
        total_sq_err.add_(errors.pow(2).sum())
        if is_attresrec and cred_t is not None:
            abs_e = errors.abs()
            chl_s = torch.where(abs_e <= thr, 0.5 * errors.pow(2), thr * (abs_e - 0.5 * thr))
            total_loss.add_((delta_u * chl_s + half_reg * reg_s).sum())
        else:
            total_loss.add_((0.5 * errors.pow(2) + half_reg * reg_s).sum())


def is_triton_koren_usable(
    device: torch.device,
    latent_dim: int,
    verbose: bool = False,
) -> bool:
    """
    현재 디바이스·차원에서 Triton 융합 커널을 안전하게 사용할 수 있는지 확인합니다.
    최초 1회 경량 수치 일치 검증(4가지 조합, 오차 <= 1e-4)을 통과해야 활성화됩니다.
    """
    if os.environ.get("DISABLE_TRITON_KOREN", "0") == "1":
        return False
    if not _TRITON_AVAILABLE or device.type != "cuda":
        return False
    if latent_dim <= 0 or latent_dim > _MAX_TRITON_LATENT_DIM:
        return False

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(dev_idx), int(latent_dim))
    if key in _VERIFIED_CACHE:
        return _VERIFIED_CACHE[key]

    try:
        with torch.no_grad():
            gen = torch.Generator(device=device)
            gen.manual_seed(12345)
            num_u, num_i, num_g, bsz = 64, 48, 32, 80
            # 충돌 감쇠(동일 유저/아이템 중복)까지 검증하도록 의도적으로 bsz > num_g, num_i 설정
            bu = torch.randint(0, num_u, (bsz,), generator=gen, device=device, dtype=torch.int64)
            bi = torch.randint(0, num_i, (bsz,), generator=gen, device=device, dtype=torch.int64)
            blu = torch.randint(0, num_g, (bsz,), generator=gen, device=device, dtype=torch.int64)
            br = torch.randint(1, 6, (bsz,), generator=gen, device=device).to(torch.float32)

            bu_w0 = torch.randn(num_u, generator=gen, device=device) * 0.1
            bi_w0 = torch.randn(num_i, generator=gen, device=device) * 0.1
            pu_w0 = torch.randn((num_u, latent_dim), generator=gen, device=device) * 0.05
            qi_w0 = torch.randn((num_i, latent_dim), generator=gen, device=device) * 0.05
            gimp0 = torch.randn((num_g, latent_dim), generator=gen, device=device) * 0.05
            cred0 = torch.rand(num_u, generator=gen, device=device)
            y_sq0 = torch.rand(num_g, generator=gen, device=device)

            scratch = TritonKorenScratch(bsz, latent_dim, device)
            max_err = 0.0
            test_cases = (
                (False, False, True),
                (False, True, True),
                (True, False, True),
                (True, True, True),
                (True, False, False),
            )
            for is_att, log_ep, use_sum_case in test_cases:
                inv_sc = 1.0 if use_sum_case else (1.0 / bsz)
                s_lr = 0.05 * inv_sc
                bu_t, bi_t = bu_w0.clone(), bi_w0.clone()
                pu_t, qi_t = pu_w0.clone(), qi_w0.clone()
                gi_t = torch.zeros((num_g, latent_dim), dtype=torch.float32, device=device)
                gc_t = torch.zeros(num_g, dtype=torch.float32, device=device)
                uc_t = torch.zeros(num_g, dtype=torch.float32, device=device)
                ic_t = torch.zeros(num_i, dtype=torch.float32, device=device)
                sq_t = torch.zeros((), dtype=torch.float32, device=device)
                ls_t = torch.zeros((), dtype=torch.float32, device=device)

                bu_r, bi_r = bu_w0.clone(), bi_w0.clone()
                pu_r, qi_r = pu_w0.clone(), qi_w0.clone()
                gi_r = torch.zeros((num_g, latent_dim), dtype=torch.float32, device=device)
                gc_r = torch.zeros(num_g, dtype=torch.float32, device=device)
                sq_r = torch.zeros((), dtype=torch.float32, device=device)
                ls_r = torch.zeros((), dtype=torch.float32, device=device)

                triton_koren_minibatch_step(
                    bu, bi, br, blu,
                    bu_t, bi_t, pu_t, qi_t, gimp0, gi_t, gc_t, uc_t, ic_t, scratch,
                    mu=3.5, step_lr=s_lr, reg_lambda=0.015, half_reg=0.0075,
                    inv_scale=inv_sc, use_sum=use_sum_case, is_attresrec=is_att, max_rating=5.0,
                    cred_t=cred0, log_this_epoch=log_ep, group_y_sq=y_sq0,
                    total_sq_err=sq_t, total_loss=ls_t,
                )
                _reference_pytorch_step(
                    bu, bi, br, blu,
                    bu_r, bi_r, pu_r, qi_r, gimp0, gi_r, gc_r,
                    mu=3.5, step_lr=s_lr, reg_lambda=0.015, half_reg=0.0075,
                    inv_scale=inv_sc, use_sum=use_sum_case, is_attresrec=is_att, max_rating=5.0,
                    cred_t=cred0, log_this_epoch=log_ep, group_y_sq=y_sq0,
                    total_sq_err=sq_r, total_loss=ls_r,
                )

                diffs = [
                    (bu_t - bu_r).abs().max().item(),
                    (bi_t - bi_r).abs().max().item(),
                    (pu_t - pu_r).abs().max().item(),
                    (qi_t - qi_r).abs().max().item(),
                    (gi_t - gi_r).abs().max().item(),
                    (gc_t - gc_r).abs().max().item(),
                    uc_t.abs().max().item(),
                    ic_t.abs().max().item(),
                ]
                if log_ep:
                    diffs.append((sq_t - sq_r).abs().item() / max(abs(sq_r.item()), 1.0))
                    diffs.append((ls_t - ls_r).abs().item() / max(abs(ls_r.item()), 1.0))
                max_err = max(max_err, max(diffs))

            ok = max_err <= 1e-4
            _VERIFIED_CACHE[key] = ok
            if verbose and key not in _LOGGED_STATUS:
                _LOGGED_STATUS.add(key)
                if ok:
                    print(
                        f"  [Triton] Koren 미니배치 융합 커널 활성화 완료 "
                        f"(d={latent_dim}, 자가검증 최대오차={max_err:.2e})"
                    )
                else:
                    print(
                        f"  [Triton 경고] 자가검증 오차 초과({max_err:.2e} > 1e-4) — "
                        "PyTorch 기준 경로로 자동 폴백합니다."
                    )
            return ok
    except Exception as exc:
        _VERIFIED_CACHE[key] = False
        if verbose and key not in _LOGGED_STATUS:
            _LOGGED_STATUS.add(key)
            print(f"  [Triton 폴백] 커널 컴파일/검증 실패({type(exc).__name__}: {exc}) — PyTorch 경로 사용")
        return False


def warmup_triton_koren_kernels(device: torch.device, latent_dim: int, verbose: bool = True) -> bool:
    """멀티워커 풀 생성 전에 메인 프로세스에서 Triton JIT 컴파일 및 수치 검증을 1회 선행합니다."""
    return is_triton_koren_usable(device=device, latent_dim=latent_dim, verbose=verbose)
