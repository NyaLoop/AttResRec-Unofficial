"""
================================================================================
scripts/test_toy_example.py — 단위 테스트 및 논문 Fig. 3 / 수식 정합성 검증
--------------------------------------------------------------------------------
본격적인 데이터셋 학습 전에 아래 3가지를 1초 만에 검증합니다:
  1. [Phase 1] 논문 Fig. 3 (유저 5명, 아이템 6개, ρ=0.4)에서 추출된 패턴 P_1~P_6와
     악성 유저 u_5가 가장 낮은 신뢰도 δ_{u_5}를 받는지 검증
  2. [Phase 2] Credibility-Aware Huber Loss (Eq. 13)의 PyTorch 자동 미분값이
     논문 도함수 수식 (Eq. 15)의 해석적 기울기 clip(e, -5δ, +5δ)와 일치하는지 검증
  3. [Phase 3] CW-SGD (Eq. 17~21)의 PyTorch 자동 미분 업데이트가
     손으로 직접 미분한 논문 공식과 소수점 6자리까지 일치하는지 검증

실행 방법:
  python scripts/test_toy_example.py
================================================================================
"""

from __future__ import annotations

import sys
from pathlib import Path

# 프로젝트 루트를 import 경로에 추가 (어느 위치에서 실행해도 `import src...`가 동작하도록)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.credibility.estimator import estimate_user_credibility
from src.models.attresrec import AttResRec, credibility_aware_huber_loss
from src.models.svdpp import build_user_item_csr


def test_fig3_credibility() -> None:
    """논문 Fig. 3 (5 users, 6 items, ρ=0.4) 예제로 Phase 1을 검증합니다."""
    print("=== [Test 1] 논문 Fig. 3 사용자 신뢰도 추정 검증 ===")
    # 0-based 인덱싱: i_1 -> 0, i_2 -> 1, i_3 -> 2, i_4 -> 3, i_5 -> 4, i_6 -> 5
    # u_1: {i_1, i_4, i_5}
    # u_2: {i_1, i_2, i_4, i_6}
    # u_3: {i_3, i_4, i_5}
    # u_4: {i_1, i_2, i_4}
    # u_5 (악성 유저, i_6 push attack): {i_3, i_5, i_6}
    user_items = [
        np.array([0, 3, 4], dtype=np.int64),     # u_1 (정상)
        np.array([0, 1, 3, 5], dtype=np.int64),  # u_2 (정상)
        np.array([2, 3, 4], dtype=np.int64),     # u_3 (정상)
        np.array([0, 1, 3], dtype=np.int64),     # u_4 (정상)
        np.array([2, 4, 5], dtype=np.int64),     # u_5 (악성)
    ]

    result = estimate_user_credibility(
        user_items=user_items,
        num_items=6,
        min_support=0.4,       # 논문 Fig. 3 설정: 5명 중 2명 이상(0.4) 등장하면 패턴
        max_pattern_len=None,
        sigmoid_scale=10.0,
        verbose=True,
    )

    # 논문 Fig. 3의 정답 패턴 집합 (0-based):
    # P_1={i_1,i_4}=(0,3), P_2={i_1,i_2}=(0,1), P_3={i_2,i_4}=(1,3),
    # P_4={i_3,i_5}=(2,4), P_5={i_4,i_5}=(3,4), P_6={i_1,i_2,i_4}=(0,1,3)
    expected_patterns = {(0, 3), (0, 1), (1, 3), (2, 4), (3, 4), (0, 1, 3)}
    found_patterns = set(result.patterns)
    assert found_patterns == expected_patterns, (
        f"패턴 불일치!\n기대: {expected_patterns}\n실제: {found_patterns}"
    )

    # 각 유저의 일치 패턴 수 |C_P(u)| 검증: u1=2, u2=4, u3=2, u4=4, u5=1
    expected_counts = np.array([2, 4, 2, 4, 1], dtype=np.int64)
    assert np.array_equal(result.matched_counts, expected_counts), (
        f"일치 패턴 수 불일치: 기대={expected_counts}, 실제={result.matched_counts}"
    )

    for u in range(5):
        role = "악성(u5)" if u == 4 else f"정상(u{u+1})"
        print(
            f"  {role}: |C_P|={result.matched_counts[u]}, "
            f"raw_δ={result.raw_credibility[u]:.4f}, final_δ={result.credibility[u]:.4f}"
        )

    # 핵심 검증: 악성 유저 u_5의 신뢰도가 모든 정상 유저(u_1~u_4)보다 엄격히 낮아야 함!
    assert result.credibility[4] < np.min(result.credibility[:4]), (
        "악성 유저 u_5의 신뢰도가 정상 유저보다 낮지 않습니다!"
    )
    print("  -> [통과] 패턴 P_1~P_6, 일치 수, 악성 유저 최저 신뢰도 모두 일치!\n")


def test_chl_gradient() -> None:
    """Eq. (13) CHL의 PyTorch 자동 미분값이 Eq. (15) 해석적 기울기와 일치하는지 검증합니다."""
    print("=== [Test 2] CHL 손실 함수 및 자동 미분(Eq. 13, 15) 검증 ===")
    errors = torch.tensor([-4.5, -2.0, -0.5, 0.0, 0.8, 3.2, 4.9], requires_grad=True)
    deltas = torch.tensor([0.2, 0.6, 0.4, 0.5, 0.1, 0.8, 0.3])

    loss = credibility_aware_huber_loss(errors, deltas, max_rating=5.0)
    loss.sum().backward()

    # 논문 Eq. (15) 해석적 도함수: clip(e, -5*δ, +5*δ)
    expected_grad = torch.clamp(errors.detach(), min=-5.0 * deltas, max=5.0 * deltas)
    max_diff = float(torch.max(torch.abs(errors.grad - expected_grad)).item())
    print(f"  최대 기울기 오차 = {max_diff:.2e}")
    assert max_diff < 1e-6, f"CHL 기울기 불일치: max_diff={max_diff}"
    print("  -> [통과] PyTorch Autograd가 Eq. (15)와 소수점 6자리 이상 정확히 일치!\n")


def test_cw_sgd_single_step() -> None:
    """1개 샘플에 대한 CW-SGD 업데이트가 논문 Eq. (17)~(21)과 일치하는지 검증합니다."""
    print("=== [Test 3] CW-SGD 파라미터 업데이트 수식(Eq. 17~21) 검증 ===")
    torch.manual_seed(0)
    num_users, num_items, d = 2, 3, 4
    delta_arr = np.array([0.3, 0.8], dtype=np.float32)
    user_items = [np.array([0, 2], dtype=np.int64), np.array([1], dtype=np.int64)]
    user_csr = build_user_item_csr(user_items, num_items)

    model = AttResRec(
        num_users=num_users,
        num_items=num_items,
        user_credibility=delta_arr,
        latent_dim=d,
        global_mean=3.0,
        max_rating=5.0,
    )

    u_id, i_id, r_val = 0, 2, 5.0
    lam, lr = 0.015, 0.007

    # 업데이트 전 파라미터 스냅샷 저장
    bu0 = model.user_bias.weight[u_id].detach().clone()
    bi0 = model.item_bias.weight[i_id].detach().clone()
    pu0 = model.user_factors.weight[u_id].detach().clone()
    qi0 = model.item_factors.weight[i_id].detach().clone()
    y0_0 = model.item_implicit.weight[0].detach().clone()
    y0_2 = model.item_implicit.weight[2].detach().clone()

    # PyTorch CW-SGD 1스텝 실행
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=0.0)
    optimizer.zero_grad()
    bu_t = torch.tensor([u_id], dtype=torch.long)
    bi_t = torch.tensor([i_id], dtype=torch.long)
    br_t = torch.tensor([r_val], dtype=torch.float32)

    pred, reg, delta_u = model.forward_batch(bu_t, bi_t, user_csr)
    err = br_t - pred
    chl = credibility_aware_huber_loss(err, delta_u, max_rating=5.0)
    loss = (delta_u.detach() * chl + 0.5 * lam * reg).sum()
    loss.backward()
    optimizer.step()

    # 논문 Eq. (17)~(21) 손계산 결과와 비교
    delta = float(delta_arr[u_id])
    inv_sqrt = 1.0 / np.sqrt(2.0)  # |I(0)| = 2 ({0, 2})
    xu0 = pu0 + inv_sqrt * (y0_0 + y0_2)
    r_hat = 3.0 + bu0.item() + bi0.item() + float(torch.dot(qi0, xu0).item())
    e = r_val - r_hat
    g = float(np.clip(e, -5.0 * delta, 5.0 * delta))  # dL/de (Eq. 15)

    # Eq. (17)~(21): θ_new = θ - γ * (δ_u * (-g * ∂r_hat/∂θ) + λ * θ)
    bu_exp = bu0 + lr * (delta * g - lam * bu0)
    bi_exp = bi0 + lr * (delta * g - lam * bi0)
    pu_exp = pu0 + lr * (delta * g * qi0 - lam * pu0)
    qi_exp = qi0 + lr * (delta * g * xu0 - lam * qi0)
    y0_exp = y0_0 + lr * (delta * g * inv_sqrt * qi0 - lam * y0_0)
    y2_exp = y0_2 + lr * (delta * g * inv_sqrt * qi0 - lam * y0_2)

    diffs = [
        float((model.user_bias.weight[u_id].detach() - bu_exp).abs().max().item()),
        float((model.item_bias.weight[i_id].detach() - bi_exp).abs().max().item()),
        float((model.user_factors.weight[u_id].detach() - pu_exp).abs().max().item()),
        float((model.item_factors.weight[i_id].detach() - qi_exp).abs().max().item()),
        float((model.item_implicit.weight[0].detach() - y0_exp).abs().max().item()),
        float((model.item_implicit.weight[2].detach() - y2_exp).abs().max().item()),
    ]
    max_diff = max(diffs)
    print(f"  파라미터 5종(b_u, b_i, p_u, q_i, y_j) 최대 오차 = {max_diff:.2e}")
    assert max_diff < 1e-6, f"CW-SGD 업데이트 불일치: max_diff={max_diff}"
    print("  -> [통과] PyTorch CW-SGD가 논문 Eq. (17)~(21)과 정확히 일치!\n")


if __name__ == "__main__":
    test_fig3_credibility()
    test_chl_gradient()
    test_cw_sgd_single_step()
    print("모든 단위 테스트를 성공적으로 통과했습니다!")
