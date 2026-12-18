"""
================================================================================
src/utils/tracking.py — W&B 학습 모니터링 & PyTorch 모델 체크포인트 유틸리티
--------------------------------------------------------------------------------
학습 도중 매 에폭의 손실(Loss), 학습률(LR), Train/Val RMSE, NDCG@K, 가중치 노름을
Weights & Biases(W&B)에 실시간 기록하고, 주기적/최고 성능/마지막 체크포인트(.pt)를
안전하게 저장·재개(resume)할 수 있도록 지원합니다.
================================================================================
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from src.utils.io import ensure_dir


class WandbTracker:
    """
    Weights & Biases(W&B) 안전 래퍼.
    - enabled=False 이거나 wandb 패키지가 없으면 모든 메서드가 안전하게 무시(no-op)됩니다.
    - 여러 모델/단계를 한 Run에 기록할 때 x축 충돌을 방지하기 위해 define_metric을 지원합니다.
    """

    def __init__(
        self,
        enabled: bool = False,
        project: str = "attresrec",
        run_name: Optional[str] = None,
        entity: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
        mode: Optional[str] = None,
        dir_path: Optional[str | Path] = None,
    ) -> None:
        self.enabled = False
        self._wandb = None
        self.run = None
        self._defined_step_metrics: set[str] = set()

        if not enabled:
            return

        try:
            import wandb  # type: ignore
        except ImportError:
            print(
                "[경고] wandb 패키지가 설치되어 있지 않아 W&B 로깅을 비활성화합니다. "
                "(`pip install wandb`로 설치 후 다시 실행하세요.)"
            )
            return

        init_kwargs: Dict[str, Any] = {
            "project": project,
            "config": config or {},
        }
        if run_name:
            init_kwargs["name"] = run_name
        if entity:
            init_kwargs["entity"] = entity
        if tags:
            init_kwargs["tags"] = tags
        if mode:
            init_kwargs["mode"] = mode
        if dir_path is not None:
            ensure_dir(dir_path)
            init_kwargs["dir"] = str(dir_path)

        try:
            self.run = wandb.init(**init_kwargs)
            self._wandb = wandb
            self.enabled = True
            url = getattr(self.run, "url", None)
            if url:
                print(f"[W&B] 실시간 대시보드: {url}")
            else:
                print(f"[W&B] 로깅 활성화 (project={project}, mode={mode or os.environ.get('WANDB_MODE', 'online')})")
        except Exception as exc:
            print(f"[경고] W&B 초기화 실패로 로깅을 건너뜁니다: {exc}")
            self.enabled = False
            self.run = None

    def define_step_metric(self, metric_pattern: str, step_metric: str) -> None:
        """특정 지표 그룹이 독립적인 x축(예: clean/AttResRec/epoch)을 사용하도록 등록합니다."""
        if not self.enabled or self._wandb is None:
            return
        key = f"{metric_pattern}|{step_metric}"
        if key in self._defined_step_metrics:
            return
        try:
            self._wandb.define_metric(step_metric)
            self._wandb.define_metric(metric_pattern, step_metric=step_metric)
            self._defined_step_metrics.add(key)
        except Exception:
            pass

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        if not self.enabled or self._wandb is None:
            return
        try:
            if step is not None:
                self._wandb.log(metrics, step=step)
            else:
                self._wandb.log(metrics)
        except Exception:
            pass

    def log_histogram(self, key: str, values: np.ndarray, extra: Optional[Dict[str, Any]] = None) -> None:
        if not self.enabled or self._wandb is None:
            return
        arr = np.asarray(values, dtype=np.float32)
        if arr.size == 0:
            return
        try:
            payload: Dict[str, Any] = {key: self._wandb.Histogram(arr)}
            if extra:
                payload.update(extra)
            self._wandb.log(payload)
        except Exception:
            pass

    def set_summary(self, summary_dict: Dict[str, Any]) -> None:
        if not self.enabled or self.run is None:
            return
        try:
            for k, v in summary_dict.items():
                self.run.summary[k] = v
        except Exception:
            pass

    def finish(self) -> None:
        if not self.enabled or self._wandb is None:
            return
        try:
            self._wandb.finish()
        except Exception:
            pass
        finally:
            self.enabled = False
            self.run = None

    def __enter__(self) -> "WandbTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.finish()


@torch.no_grad()
def compute_weight_stats(model: nn.Module) -> Dict[str, float]:
    """
    SVD++ / AttResRec 주요 가중치의 노름 및 표준편차를 계산합니다.
    에폭 진행에 따라 임베딩이 정상 수렴하는지, 혹은 발산/과적합으로 폭주하는지 추적합니다.
    """
    stats: Dict[str, float] = {}
    sq_total = 0.0

    if hasattr(model, "user_factors"):
        pu = model.user_factors.weight.detach()
        stats["weights/p_u_norm"] = float(pu.norm(dim=1).mean().item())
        sq_total += float(pu.pow(2).sum().item())
    if hasattr(model, "item_factors"):
        qi = model.item_factors.weight.detach()
        stats["weights/q_i_norm"] = float(qi.norm(dim=1).mean().item())
        sq_total += float(qi.pow(2).sum().item())
    if hasattr(model, "item_implicit"):
        yj = model.item_implicit.weight.detach()
        stats["weights/y_j_norm"] = float(yj.norm(dim=1).mean().item())
        sq_total += float(yj.pow(2).sum().item())
    if hasattr(model, "user_bias"):
        bu = model.user_bias.weight.detach()
        stats["weights/b_u_std"] = float(bu.std(unbiased=False).item())
        sq_total += float(bu.pow(2).sum().item())
    if hasattr(model, "item_bias"):
        bi = model.item_bias.weight.detach()
        stats["weights/b_i_std"] = float(bi.std(unbiased=False).item())
        sq_total += float(bi.pow(2).sum().item())

    stats["weights/total_l2"] = float(np.sqrt(sq_total))
    return stats


def _cpu_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """GPU 텐서를 CPU로 옮겨 기기 독립적인 state_dict를 생성합니다."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def save_model_checkpoint(
    path: str | Path,
    model: nn.Module,
    epoch: int,
    cur_lr: float,
    history: List[Dict[str, Any]],
    metrics: Optional[Dict[str, float]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    모델 가중치 + 에폭 + 다음 학습률 + 히스토리 + 지표를 원자적으로(.tmp → rename) 저장합니다.
    저장 도중 중단되더라도 기존 체크포인트 파일이 손상되지 않습니다.
    """
    dst = Path(path)
    ensure_dir(dst.parent)

    model_meta: Dict[str, Any] = {
        "model_class": model.__class__.__name__,
        "num_users": int(getattr(model, "num_users", 0)),
        "num_items": int(getattr(model, "num_items", 0)),
        "latent_dim": int(getattr(model, "latent_dim", 0)),
    }
    if hasattr(model, "max_rating"):
        model_meta["max_rating"] = float(getattr(model, "max_rating"))

    payload: Dict[str, Any] = {
        "epoch": int(epoch),
        "cur_lr": float(cur_lr),
        "model_meta": model_meta,
        "model_state_dict": _cpu_state_dict(model),
        "metrics": dict(metrics or {}),
        "history": list(history),
        "extra": dict(extra or {}),
    }

    tmp = dst.with_suffix(dst.suffix + ".tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, dst)
    except OSError:
        # 일부 Object Volume(S3 FUSE) 마운트에서는 rename 덮어쓰기가 제한될 수 있어 직접 저장으로 폴백
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        torch.save(payload, dst)
    return dst


def load_model_checkpoint(
    path: str | Path,
    model: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    저장된 PyTorch 체크포인트(.pt)를 불러옵니다.
    model이 주어지면 구조(유저/아이템/차원) 호환성을 검증한 뒤 가중치를 로드합니다.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"체크포인트 파일을 찾을 수 없습니다: {src}")

    map_loc = device if device is not None else torch.device("cpu")
    ckpt: Dict[str, Any] = torch.load(src, map_location=map_loc, weights_only=False)

    if model is not None:
        meta = ckpt.get("model_meta") or {}
        expected_class = meta.get("model_class")
        if expected_class and expected_class != model.__class__.__name__:
            raise ValueError(
                f"체크포인트 모델 타입 불일치: 파일={expected_class}, 현재={model.__class__.__name__}"
            )
        for field in ("num_users", "num_items", "latent_dim"):
            if field in meta and hasattr(model, field):
                if int(meta[field]) != int(getattr(model, field)):
                    raise ValueError(
                        f"체크포인트 {field} 불일치: 파일={meta[field]}, 현재={getattr(model, field)}"
                    )
        model.load_state_dict(ckpt["model_state_dict"])

    return ckpt


class EpochMonitorCallback:
    """
    매 에폭 종료 시 호출되는 통합 모니터링·체크포인트 콜백.
    - 검증 데이터셋(eval_dataset)이 주어지면 eval_every 간격으로 val_rmse / val_ndcg@k 계산
    - 가중치 노름(weights/*) 계산
    - W&B 실시간 기록 (prefix별 독립 epoch x축 지원)
    - 체크포인트 저장: last.pt (매 에폭), epoch_XXX.pt (save_every 간격), best_rmse.pt, best_ndcg.pt
    """

    def __init__(
        self,
        tag: str,
        total_epochs: int,
        device: torch.device,
        eval_dataset: Optional[Any] = None,
        ndcg_k: int = 5,
        hr_k: int = 10,
        eval_batch_size: int = 1024,
        eval_every: int = 1,
        tracker: Optional[WandbTracker] = None,
        wandb_prefix: Optional[str] = None,
        checkpoint_dir: Optional[str | Path] = None,
        save_every: int = 5,
        verbose: bool = True,
        print_every: int = 5,
        initial_history: Optional[List[Dict[str, Any]]] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.tag = tag
        self.total_epochs = int(total_epochs)
        self.device = device
        self.eval_dataset = eval_dataset
        self.ndcg_k = int(ndcg_k)
        self.hr_k = int(hr_k)
        self.eval_batch_size = int(eval_batch_size)
        self.eval_every = max(1, int(eval_every))
        self.tracker = tracker
        self.wandb_prefix = wandb_prefix.strip("/") if wandb_prefix else ""
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.save_every = int(save_every)
        self.verbose = verbose
        self.print_every = max(1, int(print_every))
        self.extra_meta = dict(extra_meta or {})

        self.best_rmse: float = float("inf")
        self.best_rmse_epoch: int = -1
        self.best_ndcg: float = -1.0
        self.best_ndcg_epoch: int = -1
        self._synced_prior_history: bool = False

        if initial_history:
            self._sync_best_from_history(initial_history)
            self._synced_prior_history = True

        if self.checkpoint_dir is not None:
            ensure_dir(self.checkpoint_dir)

        if self.tracker is not None and self.tracker.enabled:
            step_key = self._prefixed("epoch")
            pattern = f"{self.wandb_prefix}/*" if self.wandb_prefix else "*"
            self.tracker.define_step_metric(pattern, step_key)

    def _sync_best_from_history(self, records: List[Dict[str, Any]]) -> None:
        """재개(resume) 시 기존 히스토리에서 이전 최고 기록을 복원해 best.pt가 덮어쓰이지 않도록 보호합니다."""
        ndcg_key = f"val_ndcg@{self.ndcg_k}"
        for rec in records:
            ep = int(rec.get("epoch", -1))
            rmse_val = rec.get("val_rmse", rec.get("train_rmse"))
            if rmse_val is not None and float(rmse_val) < self.best_rmse:
                self.best_rmse = float(rmse_val)
                self.best_rmse_epoch = ep
            ndcg_val = rec.get(ndcg_key)
            if ndcg_val is not None and float(ndcg_val) > self.best_ndcg:
                self.best_ndcg = float(ndcg_val)
                self.best_ndcg_epoch = ep

    def _prefixed(self, key: str) -> str:
        return f"{self.wandb_prefix}/{key}" if self.wandb_prefix else key

    def __call__(
        self,
        epoch: int,
        model: nn.Module,
        gpu_csr: Any,
        record: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> None:
        from src.evaluation.metrics import evaluate_ranking_metrics

        if not self._synced_prior_history and len(history) > 1:
            self._sync_best_from_history(history[:-1])
            self._synced_prior_history = True

        should_eval = (
            self.eval_dataset is not None
            and (epoch == 1 or epoch % self.eval_every == 0 or epoch == self.total_epochs)
        )

        ndcg_key = f"val_ndcg@{self.ndcg_k}"
        if should_eval:
            eval_res = evaluate_ranking_metrics(
                model=model,
                user_csr=gpu_csr,
                dataset=self.eval_dataset,
                device=self.device,
                ndcg_k=self.ndcg_k,
                hr_k=self.hr_k,
                eval_batch_size=self.eval_batch_size,
            )
            record["val_rmse"] = float(eval_res["test_rmse"])
            record[ndcg_key] = float(eval_res[f"ndcg@{self.ndcg_k}"])
            model.train()

        weight_stats = compute_weight_stats(model)
        record.update(weight_stats)

        # W&B 실시간 기록
        if self.tracker is not None and self.tracker.enabled:
            payload: Dict[str, Any] = {
                self._prefixed("epoch"): int(epoch),
                self._prefixed("train/loss"): float(record["loss"]),
                self._prefixed("train/rmse"): float(record["train_rmse"]),
                self._prefixed("train/lr"): float(record["lr"]),
            }
            if "val_rmse" in record:
                payload[self._prefixed("val/rmse")] = float(record["val_rmse"])
            if ndcg_key in record:
                payload[self._prefixed(f"val/ndcg@{self.ndcg_k}")] = float(record[ndcg_key])
            for wk, wv in weight_stats.items():
                payload[self._prefixed(wk)] = float(wv)
            self.tracker.log(payload)

        # 체크포인트 저장
        saved_tags: List[str] = []
        if self.checkpoint_dir is not None:
            next_lr = float(record.get("next_lr", record["lr"]))
            save_metrics = {
                k: float(v)
                for k, v in record.items()
                if isinstance(v, (int, float, np.floating, np.integer))
            }

            # 1) 항상 last.pt 갱신 (언제 중단되어도 정확히 이어 학습 가능)
            save_model_checkpoint(
                path=self.checkpoint_dir / "last.pt",
                model=model,
                epoch=epoch,
                cur_lr=next_lr,
                history=history,
                metrics=save_metrics,
                extra=self.extra_meta,
            )

            # 2) 주기적 에폭 체크포인트 (epoch_XXX.pt)
            if self.save_every > 0 and (
                epoch == 1 or epoch % self.save_every == 0 or epoch == self.total_epochs
            ):
                save_model_checkpoint(
                    path=self.checkpoint_dir / f"epoch_{epoch:03d}.pt",
                    model=model,
                    epoch=epoch,
                    cur_lr=next_lr,
                    history=history,
                    metrics=save_metrics,
                    extra=self.extra_meta,
                )

            # 3) 최고 RMSE 체크포인트 (val_rmse 우선, 없으면 train_rmse)
            rmse_metric = record.get("val_rmse", record.get("train_rmse"))
            if rmse_metric is not None and float(rmse_metric) < self.best_rmse:
                self.best_rmse = float(rmse_metric)
                self.best_rmse_epoch = int(epoch)
                save_model_checkpoint(
                    path=self.checkpoint_dir / "best_rmse.pt",
                    model=model,
                    epoch=epoch,
                    cur_lr=next_lr,
                    history=history,
                    metrics=save_metrics,
                    extra=self.extra_meta,
                )
                saved_tags.append("best_rmse")

            # 4) 최고 NDCG@K 체크포인트
            if ndcg_key in record and float(record[ndcg_key]) > self.best_ndcg:
                self.best_ndcg = float(record[ndcg_key])
                self.best_ndcg_epoch = int(epoch)
                save_model_checkpoint(
                    path=self.checkpoint_dir / "best_ndcg.pt",
                    model=model,
                    epoch=epoch,
                    cur_lr=next_lr,
                    history=history,
                    metrics=save_metrics,
                    extra=self.extra_meta,
                )
                saved_tags.append(f"best_ndcg@{self.ndcg_k}")

        # 콘솔 출력
        should_print = self.verbose and (
            epoch == 1 or epoch % self.print_every == 0 or epoch == self.total_epochs or bool(saved_tags)
        )
        if should_print:
            msg = (
                f"  [{self.tag}] Epoch {epoch:03d}/{self.total_epochs} | "
                f"Loss={record['loss']:.4f} | Train RMSE={record['train_rmse']:.4f} | "
                f"LR={record['lr']:.5f}"
            )
            if "val_rmse" in record:
                msg += f" | Val RMSE={record['val_rmse']:.4f}"
            if ndcg_key in record:
                msg += f" | NDCG@{self.ndcg_k}={record[ndcg_key]:.4f}"
            if saved_tags:
                msg += f"  (*{','.join(saved_tags)})"
            print(msg)

    def summarize_to_tracker(self) -> None:
        """학습 종료 후 최고 에폭 요약을 W&B summary에 기록합니다."""
        if self.tracker is None or not self.tracker.enabled:
            return
        summary: Dict[str, Any] = {}
        if self.best_rmse_epoch > 0:
            summary[self._prefixed("best_rmse")] = self.best_rmse
            summary[self._prefixed("best_rmse_epoch")] = self.best_rmse_epoch
        if self.best_ndcg_epoch > 0:
            summary[self._prefixed(f"best_ndcg@{self.ndcg_k}")] = self.best_ndcg
            summary[self._prefixed(f"best_ndcg@{self.ndcg_k}_epoch")] = self.best_ndcg_epoch
        if summary:
            self.tracker.set_summary(summary)
