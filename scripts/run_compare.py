"""
================================================================================
scripts/run_compare.py — SVD++ vs AttResRec 일괄 비교 벤치마크
--------------------------------------------------------------------------------
동일한 데이터 분할, 동일한 타겟 아이템, 동일한 악성 유저 프로필 위에서
아래 2개 모델을 공정 비교하고 CSV/JSON/신뢰도 분포(.npz)를 저장합니다:
  1. SVD++     : 순수 Extended SVD (src/models/svdpp.py)
  2. AttResRec : CHL + CW-SGD 전체 제안 모델 (src/models/attresrec.py)

[속도 최적화 설계]
- 각 모델의 Before-Attack (Clean) 기준 모델은 맨 처음에 딱 1번만 학습해서 재사용합니다.
- 각 (attack_type, attack_size, target_item) 조합에서 CSR 행렬과 Phase 1 신뢰도 δ_u를
  1회만 계산하고 멀티워커 GPU로 병렬 실행합니다.

실행 예시:
  python scripts/run_compare.py --config configs/ml100k.yaml --output_dir outputs/ml100k
================================================================================
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

KST = datetime.timezone(datetime.timedelta(hours=9))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.credibility.estimator import estimate_user_credibility, summarize_credibility_by_group
from src.data.attack import generate_push_attack
from src.data.loader import RatingDataset, load_dataset, select_target_items
from src.evaluation.metrics import (
    compute_prediction_shift,
    evaluate_ranking_metrics,
    get_eval_users_for_target,
)
from src.models.attresrec import train_attresrec
from src.models.svdpp import GPUUserItemCSR, build_user_item_csr, train_svdpp
from src.models.triton_koren import warmup_triton_koren_kernels
from src.utils.io import (
    ensure_dir,
    load_config,
    log_to_vessl,
    resolve_device,
    save_csv,
    save_json,
    set_seed,
)

# 비교할 모델 사양 정의 (SVD++ vs AttResRec)
MODEL_SPECS = {
    "SVD++": {"kind": "svdpp"},
    "AttResRec": {"kind": "attresrec"},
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
        choices=list(MODEL_SPECS.keys()),
        help="비교할 모델 목록 선택 (기본: SVD++ AttResRec)",
    )
    parser.add_argument("--attack_types", nargs="+", default=None, help="공격 유형 덮어쓰기")
    parser.add_argument("--attack_sizes", nargs="+", type=float, default=None, help="공격 크기 덮어쓰기")
    parser.add_argument("--filler_size", type=float, default=None, help="필러 크기 덮어쓰기 (예: 0.01, 0.03, 0.05, 0.07)")
    parser.add_argument("--num_targets", type=int, default=None, help="타겟 아이템 개수 덮어쓰기")
    parser.add_argument("--epochs", type=int, default=None, help="에폭 수 덮어쓰기")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="병렬 타겟 워커 수 (0=자동: A100 등 고용량 GPU에서 최대 5개 병렬 실행, CPU는 1)",
    )
    return parser.parse_args()


def _configure_runtime(device: torch.device, num_threads: int) -> None:
    """OpenMP CPU 스레드 경합(CPU 100% 스핀락)을 방지하고 Ampere+ GPU TF32 가속을 활성화합니다."""
    torch.set_num_threads(max(1, int(num_threads)))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")


def _get_system_ram_gb() -> float:
    """리눅스/유닉스 시스템 전체 RAM 용량(GB)을 안전하게 조회합니다."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return (pages * page_size) / (1024.0**3)
    except (ValueError, OSError, AttributeError):
        pass
    return 64.0


def _resolve_num_workers(
    requested: int,
    device: torch.device,
    num_targets: int,
    num_train_ratings: int,
) -> int:
    if requested > 0:
        return max(1, min(requested, num_targets))
    if device.type != "cuda" or num_targets <= 1:
        return 1
    try:
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0**3)
    except Exception:
        return 1

    cpu_count = os.cpu_count() or 4
    ram_gb = _get_system_ram_gb()

    if num_train_ratings <= 2_000_000:
        # ML-100K / Amazon Music / ML-1M: 워커당 VRAM ~1GB, RAM ~1.5GB 소모
        # A100 80GB(11 vCPU, 128GB RAM) + MPS 환경에서 최대 10개 타겟을 1웨이브에 동시 처리!
        ram_cap = max(1, int((ram_gb * 0.70) // 2.0))
        if vram_gb >= 40:
            return min(num_targets, 10, max(5, cpu_count - 1), ram_cap)
        if vram_gb >= 20:
            return min(num_targets, 5, max(2, cpu_count - 1), ram_cap)
        if vram_gb >= 12:
            return min(num_targets, 3, ram_cap)
        if vram_gb >= 8:
            return min(num_targets, 2, ram_cap)
        return 1

    # ML-25M 등 대용량 데이터셋: 워커당 VRAM ~4.5~6GB, RAM ~6~8GB 소모
    # A100 80GB(128GB RAM, 11 vCPU) 기준 5워커(10개 타겟 2웨이브, VRAM ~23GB / RAM ~40GB)로 안전 가속
    if vram_gb < 20:
        return 1
    ram_cap = max(1, int((ram_gb * 0.72 - 6.0) // 8.0))
    vram_cap = max(1, int((vram_gb * 0.75) // 6.0))
    cpu_cap = max(1, min(5, cpu_count // 2))
    return min(num_targets, 5, ram_cap, vram_cap, cpu_cap)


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
    precomputed_csr: Optional[GPUUserItemCSR] = None,
):
    """모델 이름에 따라 svdpp.py 또는 attresrec.py의 학습 함수를 호출합니다."""
    spec = MODEL_SPECS[model_name]
    raw_gc = m_cfg.get("grad_clip", None)
    grad_clip = float(raw_gc) if raw_gc is not None else None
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
            grad_clip=grad_clip,
            device=device,
            seed=seed,
            verbose=verbose,
            precomputed_csr=precomputed_csr,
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
            grad_clip=grad_clip,
            device=device,
            seed=seed,
            verbose=verbose,
            precomputed_csr=precomputed_csr,
        )


def _execute_single_target_trial(
    dataset: RatingDataset,
    clean_before_preds: Dict[str, Dict[int, np.ndarray]],
    model_names: List[str],
    m_cfg: dict,
    c_cfg: dict,
    e_cfg: dict,
    epochs: int,
    seed: int,
    device: torch.device,
    atk_type: str,
    atk_size: float,
    filler_size: float,
    t_idx: int,
    t_item: int,
    capture_cred: bool,
) -> Tuple[int, Dict[str, Dict[str, float]], Optional[Tuple[np.ndarray, int]]]:
    """단일 (atk_type, atk_size, target_item) 시행을 수행합니다 (단일/병렬 워커 공용)."""
    min_support = float(c_cfg["min_support"])
    max_pat_len = c_cfg.get("max_pattern_len", None)
    sigmoid_scale = float(c_cfg.get("sigmoid_scale", 10.0))
    chunk_size = int(c_cfg.get("chunk_size", 1024))
    ndcg_k = int(e_cfg["ndcg_k"])
    hr_k = int(e_cfg["hr_k"])
    eval_bs = int(e_cfg["eval_batch_size"])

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

    # CSR을 1회만 구축해 GPU에 올려두고 SVD++와 AttResRec이 공유!
    trial_csr = build_user_item_csr(poisoned.user_train_items, num_items=poisoned.num_items)
    trial_gpu_csr = GPUUserItemCSR(trial_csr, device)
    all_genuine_gpu = torch.arange(dataset.num_users, dtype=torch.long, device=device)
    eval_users_gpu = torch.from_numpy(eval_users).to(device)

    trial_metrics: Dict[str, Dict[str, float]] = {}
    for m_name in model_names:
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
            precomputed_csr=trial_gpu_csr,
        )
        a_model, a_csr = res["model"], res["user_csr"]
        # x_all을 1회만 계산해 PS 예측과 랭킹/RMSE 평가 모두에서 재사용!
        x_all = a_model.build_user_effective_vectors(all_genuine_gpu, a_csr, device)
        preds_after = a_model.predict_item_for_users(
            eval_users_gpu, t_item, a_csr, device, x_u=x_all[eval_users_gpu]
        )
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
            x_all=x_all,
        )
        trial_metrics[m_name] = {
            f"ndcg@{ndcg_k}": metrics[f"ndcg@{ndcg_k}"],
            "test_rmse": metrics["test_rmse"],
            "ps": ps,
            f"hr@{hr_k}": metrics[f"hr@{hr_k}"],
        }

    cred_payload = (
        (atk_cred.credibility.copy(), poisoned.num_genuine_users) if capture_cred else None
    )
    return t_idx, trial_metrics, cred_payload


# 병렬 GPU 워커 프로세스 전역 상태 (Pool 초기화 시 1회만 전달해 반복 직렬화 비용 제거)
_WORKER_CTX: Dict[str, Any] = {}


def _init_gpu_worker(
    dataset: RatingDataset,
    clean_before_preds: Dict[str, Dict[int, np.ndarray]],
    model_names: List[str],
    m_cfg: dict,
    c_cfg: dict,
    e_cfg: dict,
    epochs: int,
    seed: int,
    device_str: str,
    threads_per_worker: int,
) -> None:
    device = torch.device(device_str)
    _configure_runtime(device, threads_per_worker)
    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        {
            "dataset": dataset,
            "clean_before_preds": clean_before_preds,
            "model_names": model_names,
            "m_cfg": m_cfg,
            "c_cfg": c_cfg,
            "e_cfg": e_cfg,
            "epochs": epochs,
            "seed": seed,
            "device": device,
        }
    )


def _worker_run_trial(task: Tuple[str, float, float, int, int, bool]):
    atk_type, atk_size, filler_size, t_idx, t_item, capture_cred = task
    return _execute_single_target_trial(
        dataset=_WORKER_CTX["dataset"],
        clean_before_preds=_WORKER_CTX["clean_before_preds"],
        model_names=_WORKER_CTX["model_names"],
        m_cfg=_WORKER_CTX["m_cfg"],
        c_cfg=_WORKER_CTX["c_cfg"],
        e_cfg=_WORKER_CTX["e_cfg"],
        epochs=_WORKER_CTX["epochs"],
        seed=_WORKER_CTX["seed"],
        device=_WORKER_CTX["device"],
        atk_type=atk_type,
        atk_size=atk_size,
        filler_size=filler_size,
        t_idx=t_idx,
        t_item=t_item,
        capture_cred=capture_cred,
    )


def main() -> None:
    t0 = time.time()
    start_time_str = datetime.datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(args.device)
    out_dir = ensure_dir(args.output_dir)

    dataset = load_dataset(cfg, data_dir_override=args.data_dir)
    d_cfg = cfg["dataset"]
    c_cfg = cfg["credibility"]
    m_cfg = cfg["model"]
    a_cfg = cfg["attack"]
    e_cfg = cfg["evaluation"]

    epochs = args.epochs if args.epochs is not None else int(m_cfg["epochs"])
    min_support = float(c_cfg["min_support"])
    max_pat_len = c_cfg.get("max_pattern_len", None)
    sigmoid_scale = float(c_cfg.get("sigmoid_scale", 10.0))
    chunk_size = int(c_cfg.get("chunk_size", 1024))
    raw_gc = m_cfg.get("grad_clip", None)

    attack_types = args.attack_types if args.attack_types else list(a_cfg["types"])
    attack_sizes = args.attack_sizes if args.attack_sizes else [float(x) for x in a_cfg["attack_sizes"]]
    filler_size = args.filler_size if args.filler_size is not None else float(a_cfg["filler_size"])
    num_targets = args.num_targets if args.num_targets is not None else int(a_cfg["num_target_items"])
    target_selection = str(a_cfg.get("target_selection", "random"))

    ndcg_k = int(e_cfg["ndcg_k"])
    hr_k = int(e_cfg["hr_k"])
    eval_bs = int(e_cfg["eval_batch_size"])

    target_items = select_target_items(
        dataset,
        num_targets=num_targets,
        strategy=target_selection,
        seed=seed,
    )

    num_workers = _resolve_num_workers(
        requested=args.num_workers,
        device=device,
        num_targets=len(target_items),
        num_train_ratings=len(dataset.train_ratings),
    )
    cpu_count = os.cpu_count() or 4
    threads_per_worker = max(1, min(4, cpu_count // max(num_workers, 1)))
    _configure_runtime(device, min(4, cpu_count))

    # 콘솔 출력과 CSV 저장이 100% 일치하도록 전체 하이퍼파라미터를 한곳에 정리
    all_hyperparams: Dict[str, object] = {
        "seed": seed,
        "test_ratio": float(d_cfg["test_ratio"]),
        "apply_k_core": bool(d_cfg.get("apply_k_core", False)),
        "min_user_ratings": int(d_cfg.get("min_user_ratings", 0)),
        "min_item_ratings": int(d_cfg.get("min_item_ratings", 0)),
        "round_ratings_to_int": bool(d_cfg.get("round_ratings_to_int", False)),
        "min_rating": float(d_cfg.get("min_rating", dataset.min_rating)),
        "max_rating": float(d_cfg.get("max_rating", dataset.max_rating)),
        "min_support": min_support,
        "max_pattern_len": "null" if max_pat_len is None else int(max_pat_len),
        "sigmoid_scale": sigmoid_scale,
        "chunk_size": chunk_size,
        "latent_dim": int(m_cfg["latent_dim"]),
        "lr": float(m_cfg["lr"]),
        "lr_decay": float(m_cfg["lr_decay"]),
        "reg_lambda": float(m_cfg["reg_lambda"]),
        "epochs": epochs,
        "batch_size": int(m_cfg["batch_size"]),
        "loss_reduction": str(m_cfg.get("loss_reduction", "sum")),
        "grad_clip": "null" if raw_gc is None else float(raw_gc),
        "attack_types_all": ",".join(attack_types),
        "attack_sizes_all": ",".join(f"{x:g}" for x in attack_sizes),
        "num_targets": len(target_items),
        "target_selection": target_selection,
        "ndcg_k": ndcg_k,
        "hr_k": hr_k,
        "eval_batch_size": eval_bs,
    }

    print("=" * 72)
    print(f"[실험 시작 시각] {start_time_str}")
    print(
        f"[환경] Device={device} | Models={args.models} | "
        f"GPU Workers={num_workers} (threads/worker={threads_per_worker})"
    )
    print("[전체 하이퍼파라미터]")
    print(
        f"  - Dataset     : name={dataset.name} | test_ratio={all_hyperparams['test_ratio']} | "
        f"apply_k_core={all_hyperparams['apply_k_core']} | "
        f"min_user_ratings={all_hyperparams['min_user_ratings']} | "
        f"min_item_ratings={all_hyperparams['min_item_ratings']} | "
        f"round_ratings_to_int={all_hyperparams['round_ratings_to_int']} | "
        f"rating=[{all_hyperparams['min_rating']}, {all_hyperparams['max_rating']}] | "
        f"seed={all_hyperparams['seed']}"
    )
    print(
        f"  - Credibility : min_support={all_hyperparams['min_support']} | "
        f"max_pattern_len={all_hyperparams['max_pattern_len']} | "
        f"sigmoid_scale={all_hyperparams['sigmoid_scale']} | "
        f"chunk_size={all_hyperparams['chunk_size']}"
    )
    print(
        f"  - Model       : latent_dim={all_hyperparams['latent_dim']} | "
        f"lr={all_hyperparams['lr']} | lr_decay={all_hyperparams['lr_decay']} | "
        f"reg_lambda={all_hyperparams['reg_lambda']} | epochs={all_hyperparams['epochs']} | "
        f"batch_size={all_hyperparams['batch_size']} | "
        f"loss_reduction={all_hyperparams['loss_reduction']} | "
        f"grad_clip={all_hyperparams['grad_clip']}"
    )
    print(
        f"  - Attack      : types={attack_types} | attack_sizes={attack_sizes} | "
        f"filler_size={filler_size} | num_targets={all_hyperparams['num_targets']} | "
        f"target_selection={all_hyperparams['target_selection']}"
    )
    print(
        f"  - Evaluation  : ndcg_k={all_hyperparams['ndcg_k']} | "
        f"hr_k={all_hyperparams['hr_k']} | eval_batch_size={all_hyperparams['eval_batch_size']}"
    )
    print("=" * 72)
    print(dataset.summary())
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

    clean_csr = build_user_item_csr(dataset.user_train_items, num_items=dataset.num_items)
    clean_gpu_csr = GPUUserItemCSR(clean_csr, device)
    all_genuine_gpu = torch.arange(dataset.num_users, dtype=torch.long, device=device)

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
            precomputed_csr=clean_gpu_csr,
        )
        c_model, c_csr = res["model"], res["user_csr"]
        c_x_all = c_model.build_user_effective_vectors(all_genuine_gpu, c_csr, device)
        c_metrics = evaluate_ranking_metrics(
            c_model,
            c_csr,
            dataset,
            device,
            ndcg_k=ndcg_k,
            hr_k=hr_k,
            eval_batch_size=eval_bs,
            x_all=c_x_all,
        )
        clean_summary[m_name] = c_metrics
        print(
            f"  [Clean {m_name:14s}] NDCG@{ndcg_k}={c_metrics[f'ndcg@{ndcg_k}']:.4f} | "
            f"RMSE={c_metrics['test_rmse']:.4f}"
        )

        # 모든 타겟 아이템에 대한 공격 전 예측 평점을 미리 계산해 저장 (c_x_all 1회 재사용!)
        clean_before_preds[m_name] = {}
        for t_item in target_items:
            eval_users = get_eval_users_for_target(dataset, t_item)
            eval_users_gpu = torch.from_numpy(eval_users).to(device)
            clean_before_preds[m_name][t_item] = c_model.predict_item_for_users(
                eval_users_gpu, t_item, c_csr, device, x_u=c_x_all[eval_users_gpu]
            )

    # ------------------------------------------------------------------
    # Step 2: 공격 유형 × 공격 크기 × 타겟 아이템별 비교 실행
    # ------------------------------------------------------------------
    summary_rows: List[Dict[str, object]] = []
    cred_distributions_to_save: Dict[str, np.ndarray] = {}

    # 신뢰도 박스플롯(논문 Fig. 10)을 그릴 대표 공격 크기 선택 (보통 중간/최대값)
    rep_attack_size = attack_sizes[-1]

    pool = None
    if num_workers > 1:
        # 멀티워커 풀 생성 전에 메인 프로세스에서 Triton 커널 JIT 컴파일·자가검증을 1회 선행
        if device.type == "cuda":
            warmup_triton_koren_kernels(device, int(m_cfg["latent_dim"]), verbose=True)
            torch.cuda.empty_cache()
        mp_ctx = torch.multiprocessing.get_context("spawn")
        pool = mp_ctx.Pool(
            processes=num_workers,
            initializer=_init_gpu_worker,
            initargs=(
                dataset,
                clean_before_preds,
                list(args.models),
                m_cfg,
                c_cfg,
                e_cfg,
                epochs,
                seed,
                str(device),
                threads_per_worker,
            ),
        )

    step_idx = 0
    try:
        for atk_type in attack_types:
            for atk_size in attack_sizes:
                atk_t0 = time.time()
                print(
                    f"\n=== [Attack: {atk_type} | Size: {atk_size*100:.1f}% | Filler: {filler_size*100:.1f}%] ==="
                )
                per_model_trials: Dict[str, List[Dict[str, float]]] = {m: [] for m in args.models}

                tasks = [
                    (
                        atk_type,
                        atk_size,
                        filler_size,
                        t_idx,
                        t_item,
                        (atk_size == rep_attack_size and t_idx == 1),
                    )
                    for t_idx, t_item in enumerate(target_items, start=1)
                ]

                if pool is not None:
                    results_list = pool.map(_worker_run_trial, tasks)
                else:
                    results_list = [
                        _execute_single_target_trial(
                            dataset=dataset,
                            clean_before_preds=clean_before_preds,
                            model_names=list(args.models),
                            m_cfg=m_cfg,
                            c_cfg=c_cfg,
                            e_cfg=e_cfg,
                            epochs=epochs,
                            seed=seed,
                            device=device,
                            atk_type=t[0],
                            atk_size=t[1],
                            filler_size=t[2],
                            t_idx=t[3],
                            t_item=t[4],
                            capture_cred=t[5],
                        )
                        for t in tasks
                    ]

                results_list.sort(key=lambda item: item[0])
                for _, trial_metrics, cred_payload in results_list:
                    if cred_payload is not None:
                        cred_arr, num_gen = cred_payload
                        cred_distributions_to_save[f"{atk_type}_genuine"] = cred_arr[:num_gen]
                        cred_distributions_to_save[f"{atk_type}_malicious"] = cred_arr[num_gen:]
                        grp = summarize_credibility_by_group(cred_arr, num_gen)
                        print(
                            f"  [신뢰도 분포 예시] 정상 median={grp['genuine']['median']:.3f} "
                            f"(mean={grp['genuine']['mean']:.3f}) vs "
                            f"악성 median={grp['malicious']['median']:.3f} "
                            f"(mean={grp['malicious']['mean']:.3f})"
                        )
                    for m_name in args.models:
                        per_model_trials[m_name].append(trial_metrics[m_name])

                # 타겟 아이템 평균 집계 및 출력
                step_idx += 1
                atk_elapsed_min = round((time.time() - atk_t0) / 60.0, 2)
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
                        "start_time": start_time_str,
                        "end_time": "",
                        "config_elapsed_min": atk_elapsed_min,
                        "total_elapsed_min": 0.0,
                        **all_hyperparams,
                    }
                    summary_rows.append(row)
                    print(
                        f"  [{m_name:14s}] NDCG@{ndcg_k}={row[f'ndcg@{ndcg_k}']:.4f} | "
                        f"RMSE={row['test_rmse']:.4f} | PS={row['ps']:.4f} | "
                        f"HR@{hr_k}={row[f'hr@{hr_k}']:.4f} | {atk_elapsed_min:.2f}min"
                    )
                    log_to_vessl(
                        {
                            f"{atk_type}/{m_name}/ndcg@{ndcg_k}": row[f"ndcg@{ndcg_k}"],
                            f"{atk_type}/{m_name}/ps": row["ps"],
                            f"{atk_type}/{m_name}/hr@{hr_k}": row[f"hr@{hr_k}"],
                        },
                        step=step_idx,
                    )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    # ------------------------------------------------------------------
    # Step 3: 결과 저장 (CSV + JSON + 신뢰도 분포 NPZ)
    # ------------------------------------------------------------------
    end_time_str = datetime.datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST")
    elapsed_sec = round(time.time() - t0, 2)
    elapsed_min = round(elapsed_sec / 60.0, 2)
    for row in summary_rows:
        row["end_time"] = end_time_str
        row["total_elapsed_min"] = elapsed_min

    effective_cfg = {
        **cfg,
        "model": {**m_cfg, "epochs": epochs},
        "attack": {
            **a_cfg,
            "types": attack_types,
            "attack_sizes": attack_sizes,
            "filler_size": filler_size,
            "num_target_items": len(target_items),
        },
    }

    csv_path = save_csv(summary_rows, out_dir / "summary.csv")
    json_path = save_json(
        {
            "start_time": start_time_str,
            "end_time": end_time_str,
            "config": effective_cfg,
            "hyperparameters": all_hyperparams,
            "clean_summary": clean_summary,
            "summary_rows": summary_rows,
            "elapsed_seconds": elapsed_sec,
            "elapsed_minutes": elapsed_min,
        },
        out_dir / "detailed_results.json",
    )
    if cred_distributions_to_save:
        np.savez(out_dir / "credibility_distributions.npz", **cred_distributions_to_save)

    print("\n" + "=" * 72)
    print("[전체 비교 완료]")
    print(f"  - 시작 시각   : {start_time_str}")
    print(f"  - 종료 시각   : {end_time_str}")
    print(f"  - 총 소요 시간: {elapsed_sec:.1f}초 ({elapsed_min:.2f}분)")
    print(f"  - CSV 요약표  : {csv_path}")
    print(f"  - JSON 상세   : {json_path}")
    if cred_distributions_to_save:
        print(f"  - 신뢰도 분포 : {out_dir / 'credibility_distributions.npz'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
