"""
================================================================================
scripts/run_attresrec.py — AttResRec 단독 학습 및 방어 성능 실험 스크립트
--------------------------------------------------------------------------------
[사용 목적]
run_svdpp.py와 완전히 동일한 데이터/공격 조건에서 AttResRec을 단독 실행하여:
  1. Phase 1에서 정상 유저 vs 악성 유저의 신뢰도 δ_u가 어떻게 갈리는지 직접 확인
  2. CHL + CW-SGD가 Prediction Shift(PS)와 HR@10을 얼마나 낮추는지 확인
  3. --no_chl / --no_cw_sgd 옵션으로 Ablation 모델(AttResRec-MSE, AttResRec-SGD)도 개별 실행 가능

실행 예시:
  python scripts/run_attresrec.py --config configs/ml100k.yaml --attack_type average --attack_size 0.10
================================================================================
"""

from __future__ import annotations

import argparse
import sys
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
from src.utils.io import ensure_dir, load_config, log_to_vessl, resolve_device, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AttResRec 단독 학습 및 공격 방어 실험")
    parser.add_argument("--config", type=str, default="configs/ml100k.yaml")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="outputs/attresrec")
    parser.add_argument("--attack_type", type=str, default="average", choices=["average", "random", "bandwagon"])
    parser.add_argument("--attack_size", type=float, default=0.10)
    parser.add_argument("--filler_size", type=float, default=None)
    parser.add_argument("--min_support", type=float, default=None, help="최소 지지도 ρ 덮어쓰기")
    parser.add_argument("--num_targets", type=int, default=None)
    parser.add_argument("--no_chl", action="store_true", help="CHL 대신 MSE 사용 (AttResRec-MSE)")
    parser.add_argument("--no_cw_sgd", action="store_true", help="CW-SGD 대신 일반 SGD 사용 (AttResRec-SGD)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(args.device)

    use_chl = not args.no_chl
    use_cw_sgd = not args.no_cw_sgd
    model_name = (
        "AttResRec"
        if (use_chl and use_cw_sgd)
        else ("AttResRec-MSE" if use_cw_sgd else ("AttResRec-SGD" if use_chl else "SVD++"))
    )
    print(f"[환경] Model = {model_name} | Device = {device} | Config = {args.config}")

    dataset = load_dataset(cfg, data_dir_override=args.data_dir)
    print(dataset.summary())

    c_cfg = cfg["credibility"]
    m_cfg = cfg["model"]
    e_cfg = cfg["evaluation"]
    a_cfg = cfg["attack"]

    min_support = args.min_support if args.min_support is not None else float(c_cfg["min_support"])
    max_pat_len = c_cfg.get("max_pattern_len", None)
    sigmoid_scale = float(c_cfg.get("sigmoid_scale", 10.0))
    chunk_size = int(c_cfg.get("chunk_size", 1024))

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
    print(f"[타겟 아이템] 총 {len(target_items)}개 선정: {target_items}")

    # 1. Before-Attack (정상 데이터) Phase 1 + Phase 2/3 학습
    print("\n=== [Step 1] 공격 전(Clean) Phase 1 신뢰도 추정 및 AttResRec 학습 ===")
    clean_cred = estimate_user_credibility(
        user_items=dataset.user_train_items,
        num_items=dataset.num_items,
        min_support=min_support,
        max_pattern_len=max_pat_len,
        sigmoid_scale=sigmoid_scale,
        chunk_size=chunk_size,
        verbose=True,
    )
    clean_res = train_attresrec(
        train_users=dataset.train_users,
        train_items=dataset.train_items,
        train_ratings=dataset.train_ratings,
        user_train_items=dataset.user_train_items,
        user_credibility=clean_cred.credibility,
        num_users=dataset.num_users,
        num_items=dataset.num_items,
        max_rating=dataset.max_rating,
        latent_dim=int(m_cfg["latent_dim"]),
        lr=float(m_cfg["lr"]),
        lr_decay=float(m_cfg["lr_decay"]),
        reg_lambda=float(m_cfg["reg_lambda"]),
        epochs=int(m_cfg["epochs"]),
        batch_size=int(m_cfg["batch_size"]),
        loss_reduction=str(m_cfg.get("loss_reduction", "sum")),
        grad_clip=float(m_cfg["grad_clip"]) if m_cfg.get("grad_clip") is not None else None,
        use_chl=use_chl,
        use_cw_sgd=use_cw_sgd,
        device=device,
        seed=seed,
        verbose=True,
    )
    clean_model = clean_res["model"]
    clean_csr = clean_res["user_csr"]

    clean_metrics = evaluate_ranking_metrics(
        clean_model, clean_csr, dataset, device, ndcg_k=ndcg_k, hr_k=hr_k, eval_batch_size=eval_bs
    )
    print(
        f"[공격 전 성능] NDCG@{ndcg_k}={clean_metrics[f'ndcg@{ndcg_k}']:.4f}, "
        f"Test RMSE={clean_metrics['test_rmse']:.4f}"
    )

    # 2. After-Attack: 매 타겟 아이템마다 오염된 행렬에서 Phase 1부터 끝까지 새로 실행!
    print(
        f"\n=== [Step 2] 공격 후(Poisoned) {model_name} 학습 "
        f"(type={args.attack_type}, attack_size={args.attack_size*100:.1f}%, ρ={min_support}) ==="
    )
    trial_rows: List[Dict[str, object]] = []

    for trial_idx, target_item in enumerate(target_items, start=1):
        eval_users = get_eval_users_for_target(dataset, target_item)
        preds_before = clean_model.predict_item_for_users(eval_users, target_item, clean_csr, device)

        poisoned = generate_push_attack(
            dataset=dataset,
            target_item=target_item,
            attack_type=args.attack_type,
            attack_size=args.attack_size,
            filler_size=filler_size,
            seed=seed + trial_idx,
        )

        # 핵심: 공격자가 누구인지 모르는 상태에서 오염된 행렬 전체로 신뢰도 추정
        atk_cred = estimate_user_credibility(
            user_items=poisoned.user_train_items,
            num_items=poisoned.num_items,
            min_support=min_support,
            max_pattern_len=max_pat_len,
            sigmoid_scale=sigmoid_scale,
            chunk_size=chunk_size,
            verbose=(trial_idx == 1),
        )
        cred_summary = summarize_credibility_by_group(
            atk_cred.credibility, poisoned.num_genuine_users
        )

        atk_res = train_attresrec(
            train_users=poisoned.train_users,
            train_items=poisoned.train_items,
            train_ratings=poisoned.train_ratings,
            user_train_items=poisoned.user_train_items,
            user_credibility=atk_cred.credibility,
            num_users=poisoned.num_total_users,
            num_items=poisoned.num_items,
            max_rating=dataset.max_rating,
            latent_dim=int(m_cfg["latent_dim"]),
            lr=float(m_cfg["lr"]),
            lr_decay=float(m_cfg["lr_decay"]),
            reg_lambda=float(m_cfg["reg_lambda"]),
            epochs=int(m_cfg["epochs"]),
            batch_size=int(m_cfg["batch_size"]),
            loss_reduction=str(m_cfg.get("loss_reduction", "sum")),
            grad_clip=float(m_cfg["grad_clip"]) if m_cfg.get("grad_clip") is not None else None,
            use_chl=use_chl,
            use_cw_sgd=use_cw_sgd,
            device=device,
            seed=seed,
            verbose=False,
        )
        atk_model = atk_res["model"]
        atk_csr = atk_res["user_csr"]

        preds_after = atk_model.predict_item_for_users(eval_users, target_item, atk_csr, device)
        ps = compute_prediction_shift(preds_before, preds_after)

        metrics = evaluate_ranking_metrics(
            atk_model,
            atk_csr,
            dataset,
            device,
            ndcg_k=ndcg_k,
            hr_k=hr_k,
            target_item=target_item,
            eval_batch_size=eval_bs,
        )
        row = {
            "target_item": int(target_item),
            f"ndcg@{ndcg_k}": metrics[f"ndcg@{ndcg_k}"],
            "test_rmse": metrics["test_rmse"],
            "ps": ps,
            f"hr@{hr_k}": metrics[f"hr@{hr_k}"],
            "genuine_delta_mean": cred_summary["genuine"]["mean"],
            "malicious_delta_mean": cred_summary["malicious"]["mean"],
        }
        trial_rows.append(row)
        print(
            f"  Trial {trial_idx}/{len(target_items)} (item={target_item}) | "
            f"NDCG@{ndcg_k}={row[f'ndcg@{ndcg_k}']:.4f} | PS={row['ps']:.4f} | "
            f"HR@{hr_k}={row[f'hr@{hr_k}']:.4f} | "
            f"δ_mean(정상={row['genuine_delta_mean']:.3f} vs 악성={row['malicious_delta_mean']:.3f})"
        )

    summary = {
        "model": model_name,
        "dataset": dataset.name,
        "attack_type": args.attack_type,
        "attack_size": args.attack_size,
        "filler_size": filler_size,
        "min_support": min_support,
        "clean_metrics": clean_metrics,
        "mean_metrics": {
            f"ndcg@{ndcg_k}": float(np.mean([r[f"ndcg@{ndcg_k}"] for r in trial_rows])),
            "test_rmse": float(np.mean([r["test_rmse"] for r in trial_rows])),
            "ps": float(np.mean([r["ps"] for r in trial_rows])),
            f"hr@{hr_k}": float(np.mean([r[f"hr@{hr_k}"] for r in trial_rows])),
            "genuine_delta_mean": float(np.mean([r["genuine_delta_mean"] for r in trial_rows])),
            "malicious_delta_mean": float(np.mean([r["malicious_delta_mean"] for r in trial_rows])),
        },
        "trials": trial_rows,
    }

    print(f"\n=== [최종 요약: {model_name}] ===")
    for k, v in summary["mean_metrics"].items():
        print(f"  {k}: {v:.4f}")

    out_dir = ensure_dir(args.output_dir)
    out_file = out_dir / f"{model_name.lower()}_{args.attack_type}_as{int(args.attack_size*100)}.json"
    save_json(summary, out_file)
    log_to_vessl(summary["mean_metrics"])
    print(f"[저장 완료] {out_file}")


if __name__ == "__main__":
    main()
