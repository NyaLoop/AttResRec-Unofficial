"""
================================================================================
scripts/run_compare.py — SVD++ vs AttResRec (+ Ablation) 일괄 비교 벤치마크
--------------------------------------------------------------------------------
동일한 데이터 분할, 동일한 타겟 아이템, 동일한 악성 유저 프로필 위에서
아래 4개 모델을 한 번에 공정 비교하고 CSV/JSON/신뢰도 분포(.npz)를 저장합니다:
  1. SVD++         : 순수 Extended SVD (src/models/svdpp.py)
  2. AttResRec-MSE : CW-SGD만 적용, CHL 대신 MSE (논문 Table II Ablation)
  3. AttResRec-SGD : CHL만 적용, CW-SGD 대신 일반 SGD (논문 Table III Ablation)
  4. AttResRec     : CHL + CW-SGD 전체 제안 모델 (src/models/attresrec.py)

[속도 최적화 설계]
- 각 모델의 Before-Attack (Clean) 기준 모델은 맨 처음에 딱 1번만 학습해서 재사용합니다.
- 각 (attack_type, attack_size, target_item) 조합에서 Phase 1 신뢰도 δ_u도 딱 1번만 계산해
  AttResRec / AttResRec-MSE / AttResRec-SGD 3개 모델이 공유합니다.

실행 예시:
  python scripts/run_compare.py --config configs/ml100k.yaml --output_dir outputs/ml100k
================================================================================
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.credibility.estimator import estimate_user_credibility, summarize_credibility_by_group
from src.data.attack import generate_push_attack
from src.data.loader import load_dataset, select_target_items
from src.evaluation.metrics import (
    compute_prediction_shift,
    evaluate_ranking_metrics,
    get_eval_users_for_target,
)
from src.models.attresrec import train_attresrec
from src.models.svdpp import train_svdpp
from src.utils.io import (
    ensure_dir,
    load_config,
    log_to_vessl,
    resolve_device,
    save_csv,
    save_json,
    set_seed,
)

# 비교할 모델 사양 정의 (기본: 순수 SVD++ vs AttResRec)
# ※ 논문의 Ablation Study(Table II: AttResRec-MSE, Table III: AttResRec-SGD)를
#    추후 실행하고 싶으시면 아래 주석을 해제하시면 됩니다!
MODEL_SPECS = {
    "SVD++": {"kind": "svdpp"},
    # "AttResRec-MSE": {"kind": "attresrec", "use_chl": False, "use_cw_sgd": True},
    # "AttResRec-SGD": {"kind": "attresrec", "use_chl": True, "use_cw_sgd": False},
    "AttResRec": {"kind": "attresrec", "use_chl": True, "use_cw_sgd": True},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SVD++ vs AttResRec 비교 실험")
    parser.add_argument("--config", type=str, default="configs/ml100k.yaml")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="outputs/compare")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument(
        "--models",
        nargs="+",
        default=["SVD++", "AttResRec"],
        # Ablation 포함 실행 시 위 MODEL_SPECS 주석 해제 후 아래처럼 사용:
        # default=["SVD++", "AttResRec-MSE", "AttResRec-SGD", "AttResRec"],
        choices=list(MODEL_SPECS.keys()),
        help="비교할 모델 목록 선택 (기본: SVD++ AttResRec)",
    )
    parser.add_argument("--attack_types", nargs="+", default=None, help="공격 유형 덮어쓰기")
    parser.add_argument("--attack_sizes", nargs="+", type=float, default=None, help="공격 크기 덮어쓰기")
    parser.add_argument("--filler_size", type=float, default=None, help="필러 크기 덮어쓰기 (예: 0.01, 0.03, 0.05, 0.07)")
    parser.add_argument("--num_targets", type=int, default=None, help="타겟 아이템 개수 덮어쓰기")
    parser.add_argument("--epochs", type=int, default=None, help="에폭 수 덮어쓰기")
    return parser.parse_args()


def _train_by_spec(
    model_name: str,
    train_users: np.ndarray,
    train_items: np.ndarray,
    train_ratings: np.ndarray,
    user_train_items: List[np.ndarray],
    user_credibility: np.ndarray,
    num_users: int,
    num_items: int,
    max_rating: float,
    m_cfg: dict,
    epochs: int,
    device,
    seed: int,
    verbose: bool = False,
):
    """모델 이름에 따라 svdpp.py 또는 attresrec.py의 학습 함수를 호출합니다."""
    spec = MODEL_SPECS[model_name]
    if spec["kind"] == "svdpp":
        return train_svdpp(
            train_users=train_users,
            train_items=train_items,
            train_ratings=train_ratings,
            user_train_items=user_train_items,
            num_users=num_users,
            num_items=num_items,
            latent_dim=int(m_cfg["latent_dim"]),
            lr=float(m_cfg["lr"]),
            lr_decay=float(m_cfg["lr_decay"]),
            reg_lambda=float(m_cfg["reg_lambda"]),
            epochs=epochs,
            batch_size=int(m_cfg["batch_size"]),
            loss_reduction=str(m_cfg.get("loss_reduction", "sum")),
            grad_clip=float(m_cfg.get("grad_clip", 5.0)),
            device=device,
            seed=seed,
            verbose=verbose,
        )
    else:
        return train_attresrec(
            train_users=train_users,
            train_items=train_items,
            train_ratings=train_ratings,
            user_train_items=user_train_items,
            user_credibility=user_credibility,
            num_users=num_users,
            num_items=num_items,
            max_rating=max_rating,
            latent_dim=int(m_cfg["latent_dim"]),
            lr=float(m_cfg["lr"]),
            lr_decay=float(m_cfg["lr_decay"]),
            reg_lambda=float(m_cfg["reg_lambda"]),
            epochs=epochs,
            batch_size=int(m_cfg["batch_size"]),
            loss_reduction=str(m_cfg.get("loss_reduction", "sum")),
            grad_clip=float(m_cfg.get("grad_clip", 5.0)),
            use_chl=bool(spec["use_chl"]),
            use_cw_sgd=bool(spec["use_cw_sgd"]),
            device=device,
            seed=seed,
            verbose=verbose,
        )


def main() -> None:
    t0 = time.time()
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(args.device)
    out_dir = ensure_dir(args.output_dir)

    dataset = load_dataset(cfg, data_dir_override=args.data_dir)
    print(f"[환경] Device={device} | Models={args.models}")
    print(dataset.summary())

    c_cfg = cfg["credibility"]
    m_cfg = cfg["model"]
    a_cfg = cfg["attack"]
    e_cfg = cfg["evaluation"]

    epochs = args.epochs if args.epochs is not None else int(m_cfg["epochs"])
    min_support = float(c_cfg["min_support"])
    max_pat_len = c_cfg.get("max_pattern_len", 4)
    sigmoid_scale = float(c_cfg.get("sigmoid_scale", 10.0))
    chunk_size = int(c_cfg.get("chunk_size", 1024))

    attack_types = args.attack_types if args.attack_types else list(a_cfg["types"])
    attack_sizes = args.attack_sizes if args.attack_sizes else [float(x) for x in a_cfg["attack_sizes"]]
    filler_size = args.filler_size if args.filler_size is not None else float(a_cfg["filler_size"])
    num_targets = args.num_targets if args.num_targets is not None else int(a_cfg["num_target_items"])

    ndcg_k = int(e_cfg["ndcg_k"])
    hr_k = int(e_cfg["hr_k"])
    eval_bs = int(e_cfg["eval_batch_size"])

    target_items = select_target_items(
        dataset,
        num_targets=num_targets,
        strategy=a_cfg.get("target_selection", "random"),
        seed=seed,
    )
    print(f"[타겟 아이템] {len(target_items)}개: {target_items}")

    # ------------------------------------------------------------------
    # Step 1: 공격 전(Clean) 기준 모델 학습 (모델별 1회만 수행 후 캐싱!)
    # ------------------------------------------------------------------
    print("\n=== [Step 1] 공격 전(Clean) 기준 모델 학습 ===")
    clean_cred = estimate_user_credibility(
        user_items=dataset.user_train_items,
        num_items=dataset.num_items,
        min_support=min_support,
        max_pattern_len=max_pat_len,
        sigmoid_scale=sigmoid_scale,
        chunk_size=chunk_size,
        verbose=True,
    )

    # clean_before_preds[model_name][target_item] = np.ndarray (eval_users에 대한 공격 전 예측 평점)
    clean_before_preds: Dict[str, Dict[int, np.ndarray]] = {}
    clean_summary: Dict[str, Dict[str, float]] = {}

    for m_name in args.models:
        res = _train_by_spec(
            model_name=m_name,
            train_users=dataset.train_users,
            train_items=dataset.train_items,
            train_ratings=dataset.train_ratings,
            user_train_items=dataset.user_train_items,
            user_credibility=clean_cred.credibility,
            num_users=dataset.num_users,
            num_items=dataset.num_items,
            max_rating=dataset.max_rating,
            m_cfg=m_cfg,
            epochs=epochs,
            device=device,
            seed=seed,
            verbose=True,
        )
        c_model, c_csr = res["model"], res["user_csr"]
        c_metrics = evaluate_ranking_metrics(
            c_model, c_csr, dataset, device, ndcg_k=ndcg_k, hr_k=hr_k, eval_batch_size=eval_bs
        )
        clean_summary[m_name] = c_metrics
        print(
            f"  [Clean {m_name:14s}] NDCG@{ndcg_k}={c_metrics[f'ndcg@{ndcg_k}']:.4f} | "
            f"RMSE={c_metrics['test_rmse']:.4f}"
        )

        # 모든 타겟 아이템에 대한 공격 전 예측 평점을 미리 계산해 저장
        clean_before_preds[m_name] = {}
        for t_item in target_items:
            eval_users = get_eval_users_for_target(dataset, t_item)
            clean_before_preds[m_name][t_item] = c_model.predict_item_for_users(
                eval_users, t_item, c_csr, device
            )

    # ------------------------------------------------------------------
    # Step 2: 공격 유형 × 공격 크기 × 타겟 아이템별 비교 실행
    # ------------------------------------------------------------------
    summary_rows: List[Dict[str, object]] = []
    cred_distributions_to_save: Dict[str, np.ndarray] = {}

    # 신뢰도 박스플롯(논문 Fig. 10)을 그릴 대표 공격 크기 선택 (보통 중간/최대값)
    rep_attack_size = attack_sizes[-1]

    step_idx = 0
    for atk_type in attack_types:
        for atk_size in attack_sizes:
            print(
                f"\n=== [Attack: {atk_type} | Size: {atk_size*100:.1f}% | Filler: {filler_size*100:.1f}%] ==="
            )
            per_model_trials: Dict[str, List[Dict[str, float]]] = {m: [] for m in args.models}

            for t_idx, t_item in enumerate(target_items, start=1):
                eval_users = get_eval_users_for_target(dataset, t_item)
                poisoned = generate_push_attack(
                    dataset=dataset,
                    target_item=t_item,
                    attack_type=atk_type,
                    attack_size=atk_size,
                    filler_size=filler_size,
                    seed=seed + t_idx,
                )

                # Phase 1: 오염된 데이터에서 사용자 신뢰도 1회 추정 (AttResRec 계열 공유)
                atk_cred = estimate_user_credibility(
                    user_items=poisoned.user_train_items,
                    num_items=poisoned.num_items,
                    min_support=min_support,
                    max_pattern_len=max_pat_len,
                    sigmoid_scale=sigmoid_scale,
                    chunk_size=chunk_size,
                    verbose=False,
                )

                # 대표 공격 크기의 첫 번째 타겟에서 정상 vs 악성 신뢰도 분포 저장 (Fig. 10 그래프용)
                if atk_size == rep_attack_size and t_idx == 1:
                    cred_distributions_to_save[f"{atk_type}_genuine"] = atk_cred.credibility[
                        : poisoned.num_genuine_users
                    ]
                    cred_distributions_to_save[f"{atk_type}_malicious"] = atk_cred.credibility[
                        poisoned.num_genuine_users :
                    ]
                    grp = summarize_credibility_by_group(
                        atk_cred.credibility, poisoned.num_genuine_users
                    )
                    print(
                        f"  [신뢰도 분포 예시] 정상 median={grp['genuine']['median']:.3f} "
                        f"(mean={grp['genuine']['mean']:.3f}) vs "
                        f"악성 median={grp['malicious']['median']:.3f} "
                        f"(mean={grp['malicious']['mean']:.3f})"
                    )

                for m_name in args.models:
                    res = _train_by_spec(
                        model_name=m_name,
                        train_users=poisoned.train_users,
                        train_items=poisoned.train_items,
                        train_ratings=poisoned.train_ratings,
                        user_train_items=poisoned.user_train_items,
                        user_credibility=atk_cred.credibility,
                        num_users=poisoned.num_total_users,
                        num_items=poisoned.num_items,
                        max_rating=dataset.max_rating,
                        m_cfg=m_cfg,
                        epochs=epochs,
                        device=device,
                        seed=seed,
                        verbose=False,
                    )
                    a_model, a_csr = res["model"], res["user_csr"]
                    preds_after = a_model.predict_item_for_users(eval_users, t_item, a_csr, device)
                    ps = compute_prediction_shift(clean_before_preds[m_name][t_item], preds_after)

                    metrics = evaluate_ranking_metrics(
                        a_model,
                        a_csr,
                        dataset,
                        device,
                        ndcg_k=ndcg_k,
                        hr_k=hr_k,
                        target_item=t_item,
                        eval_batch_size=eval_bs,
                    )
                    per_model_trials[m_name].append(
                        {
                            f"ndcg@{ndcg_k}": metrics[f"ndcg@{ndcg_k}"],
                            "test_rmse": metrics["test_rmse"],
                            "ps": ps,
                            f"hr@{hr_k}": metrics[f"hr@{hr_k}"],
                        }
                    )

            # 타겟 아이템 평균 집계 및 출력
            step_idx += 1
            for m_name in args.models:
                trials = per_model_trials[m_name]
                row = {
                    "dataset": dataset.name,
                    "attack_type": atk_type,
                    "attack_size": atk_size,
                    "filler_size": filler_size,
                    "model": m_name,
                    f"ndcg@{ndcg_k}": float(np.mean([r[f"ndcg@{ndcg_k}"] for r in trials])),
                    "test_rmse": float(np.mean([r["test_rmse"] for r in trials])),
                    "ps": float(np.mean([r["ps"] for r in trials])),
                    f"hr@{hr_k}": float(np.mean([r[f"hr@{hr_k}"] for r in trials])),
                }
                summary_rows.append(row)
                print(
                    f"  [{m_name:14s}] NDCG@{ndcg_k}={row[f'ndcg@{ndcg_k}']:.4f} | "
                    f"RMSE={row['test_rmse']:.4f} | PS={row['ps']:.4f} | "
                    f"HR@{hr_k}={row[f'hr@{hr_k}']:.4f}"
                )
                log_to_vessl(
                    {
                        f"{atk_type}/{m_name}/ndcg@{ndcg_k}": row[f"ndcg@{ndcg_k}"],
                        f"{atk_type}/{m_name}/ps": row["ps"],
                        f"{atk_type}/{m_name}/hr@{hr_k}": row[f"hr@{hr_k}"],
                    },
                    step=step_idx,
                )

    # ------------------------------------------------------------------
    # Step 3: 결과 저장 (CSV + JSON + 신뢰도 분포 NPZ)
    # ------------------------------------------------------------------
    csv_path = save_csv(summary_rows, out_dir / "summary.csv")
    json_path = save_json(
        {
            "config": cfg,
            "clean_summary": clean_summary,
            "summary_rows": summary_rows,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        out_dir / "detailed_results.json",
    )
    if cred_distributions_to_save:
        np.savez(out_dir / "credibility_distributions.npz", **cred_distributions_to_save)

    print(f"\n[전체 비교 완료] 총 소요 시간: {time.time() - t0:.1f}초")
    print(f"  - CSV 요약표  : {csv_path}")
    print(f"  - JSON 상세   : {json_path}")
    if cred_distributions_to_save:
        print(f"  - 신뢰도 분포 : {out_dir / 'credibility_distributions.npz'}")


if __name__ == "__main__":
    main()
