"""
================================================================================
src/data/attack.py — Shilling Attack (Push Attack) 데이터 주입 모듈
--------------------------------------------------------------------------------
논문 Section II-B 및 Fig. 1의 악성 사용자 프로필 생성 규칙을 그대로 구현합니다.

악성 사용자 프로필 1개의 구조 (Fig. 1):
  1. 타겟 아이템 (Poisoned Item, i^T): Push Attack이므로 최고 평점 r_max (= 5.0) 부여
  2. 필러 아이템 집합 (Filler Items, I_F): 위장을 위해 일반 아이템들에 그럴듯한 평점 부여
  3. 미평가 아이템 (Unrated Items, I_∅): 평점 없음

지원하는 3가지 휴리스틱 공격 (Section II-B):
  - random    : 필러 아이템을 무작위 선택, 평점 ~ N(전체 평균, 전체 표준편차)
  - average   : 필러 아이템을 무작위 선택, 평점 ~ N(해당 아이템 평균, 해당 아이템 표준편차)
  - bandwagon : 가장 인기 있는 아이템들을 필러로 선택, 평점 ~ N(해당 아이템 평균, 표준편차)
================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from src.data.loader import RatingDataset

# 데이터셋별 전체/아이템별 평균·표준편차·인기순 목록 캐시 (240회 반복 계산 방지)
_RATING_STATS_CACHE: Dict[int, Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]] = {}


@dataclass
class PoisonedTrainingData:
    """
    정상 학습 데이터(R^G) 뒤에 악성 사용자 데이터(R^A)를 이어 붙인 오염 행렬 R = [R^G ; R^A].
    논문 Eq. (6)의 입력에 해당합니다.
    """

    num_total_users: int        # 정상 유저 수 + 악성 유저 수
    num_genuine_users: int      # 정상 유저 수 (ID: 0 ~ num_genuine_users - 1)
    num_malicious_users: int    # 악성 유저 수 (ID: num_genuine_users ~ num_total_users - 1)
    num_items: int
    target_item: int
    attack_type: str
    attack_size: float
    filler_size: float

    # 오염된 학습 평점 배열 (정상 + 악성)
    train_users: np.ndarray     # int64
    train_items: np.ndarray     # int64
    train_ratings: np.ndarray   # float32

    # 전체 유저(정상 + 악성)의 학습 상호작용 아이템 리스트 I(u)
    user_train_items: List[np.ndarray]

    # 악성 유저 ID 목록 (평가 및 Fig. 10 신뢰도 분포 시각화에만 사용! 학습에는 절대 쓰지 않음!)
    malicious_user_ids: np.ndarray


def _compute_rating_statistics(dataset: RatingDataset):
    """
    공격 프로필 생성에 필요한 전체/아이템별 평균·표준편차 및 인기순 아이템 목록을 계산합니다.
    동일 데이터셋에서는 1회만 계산하고 캐시에서 재사용합니다.
    """
    cache_key = id(dataset)
    cached = _RATING_STATS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    global_mean = float(np.mean(dataset.train_ratings))
    global_std = float(np.std(dataset.train_ratings))
    if global_std < 1e-6:
        global_std = 1.0

    num_items = dataset.num_items
    # 아이템별 평점 개수, 합계, 제곱합을 이용해 O(|R|)으로 평균/표준편차를 한 번에 계산
    counts = np.bincount(dataset.train_items, minlength=num_items).astype(np.float64)
    sums = np.bincount(dataset.train_items, weights=dataset.train_ratings, minlength=num_items)
    sq_sums = np.bincount(
        dataset.train_items,
        weights=dataset.train_ratings.astype(np.float64) ** 2,
        minlength=num_items,
    )

    item_means = np.full(num_items, global_mean, dtype=np.float64)
    item_stds = np.full(num_items, global_std, dtype=np.float64)

    has_ratings = counts > 0
    item_means[has_ratings] = sums[has_ratings] / counts[has_ratings]

    # 평점이 2개 이상인 아이템만 자체 표준편차 사용 (1개뿐이면 분산이 0이므로 전체 표준편차 대체)
    has_multi = counts > 1
    var = np.maximum(
        sq_sums[has_multi] / counts[has_multi] - item_means[has_multi] ** 2,
        1e-4,
    )
    item_stds[has_multi] = np.sqrt(var)

    # 인기순 정렬 (평점 개수가 많은 아이템이 앞에 오도록 내림차순 정렬)
    popular_items = np.argsort(-counts)

    result = (global_mean, global_std, item_means, item_stds, popular_items)
    _RATING_STATS_CACHE[cache_key] = result
    return result


def generate_push_attack(
    dataset: RatingDataset,
    target_item: int,
    attack_type: str = "average",
    attack_size: float = 0.10,
    filler_size: float = 0.03,
    seed: int = 42,
) -> PoisonedTrainingData:
    """
    주어진 정상 데이터셋(dataset)에 특정 타겟 아이템을 밀어 올리는(Push) 악성 유저를 주입합니다.

    매개변수:
      - dataset     : 정상 데이터셋 (RatingDataset)
      - target_item : 공격 대상 아이템 ID (i^T)
      - attack_type : 'random', 'average', 'bandwagon' 중 하나
      - attack_size : 정상 유저 수 대비 주입할 악성 유저 비율 (예: 0.10 → 10%)
      - filler_size : 전체 아이템 수 대비 악성 유저 1명이 평가할 필러 아이템 비율 (예: 0.03 → 3%)
      - seed        : 공격 프로필 생성용 랜덤 시드
    """
    attack_type = attack_type.lower()
    if attack_type not in ("random", "average", "bandwagon"):
        raise ValueError(f"지원하지 않는 공격 유형입니다: {attack_type}")

    rng = np.random.default_rng(seed)

    num_genuine = dataset.num_users
    num_items = dataset.num_items

    # 주입할 악성 사용자 수 |U^A| 및 1명당 필러 아이템 수 |I_F| 계산
    num_malicious = max(1, int(round(num_genuine * attack_size)))
    num_fillers = max(1, int(round(num_items * filler_size)))
    # 필러 개수가 타겟을 제외한 전체 아이템 수를 넘지 않도록 제한
    num_fillers = min(num_fillers, num_items - 1)

    global_mean, global_std, item_means, item_stds, popular_items = _compute_rating_statistics(
        dataset
    )

    # 타겟 아이템을 제외한 후보 아이템 풀
    non_target_items = np.array([i for i in range(num_items) if i != target_item], dtype=np.int64)
    popular_non_target = popular_items[popular_items != target_item]

    mal_users_list: List[np.ndarray] = []
    mal_items_list: List[np.ndarray] = []
    mal_ratings_list: List[np.ndarray] = []
    mal_user_train_items: List[np.ndarray] = []

    # 악성 유저 ID는 정상 유저 ID 뒤(num_genuine)부터 차례대로 부여합니다.
    for m_idx in range(num_malicious):
        uid = num_genuine + m_idx

        if attack_type == "random":
            # Random Attack: 무작위 필러 아이템 + 전체 평균/표준편차 정규분포 평점
            fillers = rng.choice(non_target_items, size=num_fillers, replace=False)
            f_ratings = rng.normal(loc=global_mean, scale=global_std, size=num_fillers)

        elif attack_type == "average":
            # Average Attack: 무작위 필러 아이템 + 각 아이템별 평균/표준편차 정규분포 평점
            fillers = rng.choice(non_target_items, size=num_fillers, replace=False)
            f_ratings = rng.normal(
                loc=item_means[fillers],
                scale=item_stds[fillers],
            )

        elif attack_type == "bandwagon":
            # 표준 Bandwagon Attack (논문 Section II-B, Mobasher et al. [32] / Burke et al. [29] 준용):
            # - 필러의 20% (최대 20개)를 상위 3% 인기 풀에서 무작위 선택(Selected items)
            # - 나머지 필러는 일반 아이템에서 무작위 선택(Random fillers)
            # - 모든 필러 평점은 각 아이템의 정규분포 N(r_bar_i, s_i)에서 샘플링
            # → 논문 Fig. 10(c)처럼 Bandwagon 악성 유저의 δ_u 분산이 Average/Random보다 뚜렷하게
            #   넓어지되, 공격자끼리의 동일 거대 클리크(FP-Growth 조합 폭발)는 방지합니다.
            n_selected = max(1, min(20, int(round(num_fillers * 0.20)), num_fillers))
            n_random = num_fillers - n_selected

            pop_pool_size = min(
                len(popular_non_target),
                max(int(round(n_selected * 2.5)), int(round(num_items * 0.03))),
            )
            pop_pool = popular_non_target[:pop_pool_size]
            selected_items = rng.choice(pop_pool, size=n_selected, replace=False)

            if n_random > 0:
                rem_mask = np.ones(num_items, dtype=bool)
                rem_mask[target_item] = False
                rem_mask[selected_items] = False
                rem_pool = np.flatnonzero(rem_mask)
                rand_items = rng.choice(rem_pool, size=min(n_random, len(rem_pool)), replace=False)
                fillers = np.concatenate([selected_items, rand_items])
            else:
                fillers = selected_items

            f_ratings = rng.normal(
                loc=item_means[fillers],
                scale=item_stds[fillers],
            )

        # 생성된 연속 정규분포 평점을 [1, 5] 정수 평점 척도로 일반 사사오입 및 클리핑
        f_ratings = np.clip(
            np.floor(f_ratings + 0.5), dataset.min_rating, dataset.max_rating
        ).astype(np.float32)

        # 타겟 아이템(i^T)에는 Push Attack이므로 최고 평점 r_max (5.0) 부여
        profile_items = np.concatenate([fillers, np.array([target_item], dtype=np.int64)])
        profile_ratings = np.concatenate(
            [f_ratings, np.array([dataset.max_rating], dtype=np.float32)]
        )
        profile_users = np.full(len(profile_items), uid, dtype=np.int64)

        mal_users_list.append(profile_users)
        mal_items_list.append(profile_items)
        mal_ratings_list.append(profile_ratings)
        mal_user_train_items.append(profile_items)

    # 정상 학습 데이터(R^G)와 악성 데이터(R^A)를 하나로 결합: R = [R^G ; R^A]
    all_train_users = np.concatenate([dataset.train_users] + mal_users_list)
    all_train_items = np.concatenate([dataset.train_items] + mal_items_list)
    all_train_ratings = np.concatenate([dataset.train_ratings] + mal_ratings_list)
    all_user_train_items = list(dataset.user_train_items) + mal_user_train_items

    malicious_user_ids = np.arange(num_genuine, num_genuine + num_malicious, dtype=np.int64)

    return PoisonedTrainingData(
        num_total_users=num_genuine + num_malicious,
        num_genuine_users=num_genuine,
        num_malicious_users=num_malicious,
        num_items=num_items,
        target_item=target_item,
        attack_type=attack_type,
        attack_size=attack_size,
        filler_size=filler_size,
        train_users=all_train_users,
        train_items=all_train_items,
        train_ratings=all_train_ratings,
        user_train_items=all_user_train_items,
        malicious_user_ids=malicious_user_ids,
    )
