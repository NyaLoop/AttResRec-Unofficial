"""
================================================================================
scripts/plot_results.py — 실험 결과 시각화 스크립트 (논문 Fig. 5, 7, 8, 10 스타일)
--------------------------------------------------------------------------------
run_compare.py가 생성한 `summary.csv`, `detailed_results.json`, `credibility_distributions.npz`를
읽어 아래 4장의 그래프를 PNG로 자동 저장합니다 (각 그래프 하단에 하이퍼파라미터·소요시간 표기):
  1. ndcg_comparison.png            : 공격 크기별 NDCG@5 추이 (Fig. 5 대응)
  2. prediction_shift_comparison.png: 공격 크기별 Prediction Shift 비교 (Fig. 7 대응)
  3. hr_comparison.png              : 공격 크기별 타겟 아이템 HR@10 비교 (Fig. 8 대응)
  4. credibility_distribution.png   : 정상 vs 악성 유저 신뢰도 δ_u 박스플롯 (Fig. 10 대응)

실행 예시:
  python scripts/plot_results.py --input_dir outputs/compare --output_dir outputs/compare/figures
================================================================================
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
import sys
import textwrap
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

# VESSL(GUI 화면이 없는 리눅스 서버)에서도 에러 없이 PNG를 저장하도록 Agg 백엔드 지정
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.io import ensure_dir

MODEL_STYLES = {
    "AttResRec": {"color": "#D62728", "marker": "s", "linewidth": 2.2},
    "SVD++": {"color": "#1F77B4", "marker": "o", "linewidth": 1.8},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AttResRec 실험 결과 그래프 생성")
    parser.add_argument("--input_dir", type=str, required=True, help="summary.csv가 있는 디렉터리")
    parser.add_argument("--output_dir", type=str, default=None, help="PNG 저장 디렉터리")
    parser.add_argument(
        "--archive_dir",
        type=str,
        default=None,
        help="스토리지(예: /data/figures)에 날짜·데이터셋별로 Figure PNG와 summary.csv를 보관할 루트 디렉터리",
    )
    return parser.parse_args()


def _fmt_nullable(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "null"
    s = str(val).strip()
    return "null" if s.lower() in ("none", "null", "nan", "") else s


def _fmt_elapsed(elapsed_min: Optional[float]) -> str:
    if elapsed_min is None or (isinstance(elapsed_min, float) and np.isnan(elapsed_min)):
        return ""
    total_m = float(elapsed_min)
    if total_m >= 60.0:
        h = int(total_m // 60)
        rem_m = total_m - h * 60
        return f"{total_m:.1f} min ({h}h {rem_m:.0f}m)"
    return f"{total_m:.2f} min"


def _build_hyperparam_footer(in_dir: Path, df: pd.DataFrame) -> str:
    """detailed_results.json 또는 summary.csv에서 하이퍼파라미터·소요시간 2줄 캡션을 생성합니다."""
    json_path = in_dir / "detailed_results.json"
    meta: dict = {}
    if json_path.exists():
        try:
            meta = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    cfg = meta.get("config") or {}
    d_cfg = cfg.get("dataset") or {}
    c_cfg = cfg.get("credibility") or {}
    m_cfg = cfg.get("model") or {}
    a_cfg = cfg.get("attack") or {}
    row0 = df.iloc[0].to_dict() if not df.empty else {}

    def _pick(cfg_dict: dict, cfg_key: str, csv_key: Optional[str] = None, default=None):
        if cfg_key in cfg_dict:
            return cfg_dict[cfg_key]
        k = csv_key or cfg_key
        if k in row0 and not (isinstance(row0[k], float) and np.isnan(row0[k])):
            return row0[k]
        return default

    dataset_name = _pick(d_cfg, "name", "dataset", "unknown")
    seed = _pick(cfg, "seed", "seed", None)
    test_ratio = _pick(d_cfg, "test_ratio", "test_ratio", None)
    filler_size = _pick(a_cfg, "filler_size", "filler_size", None)
    num_targets = _pick(a_cfg, "num_target_items", "num_targets", None)

    min_support = _pick(c_cfg, "min_support", "min_support", None)
    max_pat_len = _pick(c_cfg, "max_pattern_len", "max_pattern_len", None)
    sigmoid_scale = _pick(c_cfg, "sigmoid_scale", "sigmoid_scale", None)

    latent_dim = _pick(m_cfg, "latent_dim", "latent_dim", None)
    lr = _pick(m_cfg, "lr", "lr", None)
    lr_decay = _pick(m_cfg, "lr_decay", "lr_decay", None)
    reg_lambda = _pick(m_cfg, "reg_lambda", "reg_lambda", None)
    epochs = _pick(m_cfg, "epochs", "epochs", None)
    batch_size = _pick(m_cfg, "batch_size", "batch_size", None)
    grad_clip = _pick(m_cfg, "grad_clip", "grad_clip", None)

    elapsed_min: Optional[float] = None
    if "elapsed_minutes" in meta and meta["elapsed_minutes"] is not None:
        elapsed_min = float(meta["elapsed_minutes"])
    elif "elapsed_seconds" in meta and meta["elapsed_seconds"] is not None:
        elapsed_min = float(meta["elapsed_seconds"]) / 60.0
    elif "total_elapsed_min" in row0 and not (
        isinstance(row0["total_elapsed_min"], float) and np.isnan(row0["total_elapsed_min"])
    ):
        elapsed_min = float(row0["total_elapsed_min"])

    line1_parts = [f"Dataset: {dataset_name}"]
    elapsed_str = _fmt_elapsed(elapsed_min)
    if elapsed_str:
        line1_parts.append(f"Time: {elapsed_str}")
    if filler_size is not None:
        line1_parts.append(f"filler={float(filler_size) * 100:.1f}%")
    if num_targets is not None:
        line1_parts.append(f"targets={int(num_targets)}")
    if test_ratio is not None:
        line1_parts.append(f"test={float(test_ratio):g}")
    if seed is not None:
        line1_parts.append(f"seed={int(seed)}")

    line2_parts = []
    if min_support is not None:
        line2_parts.append(f"ρ={float(min_support):g}")
    if "max_pattern_len" in c_cfg or "max_pattern_len" in row0:
        line2_parts.append(f"max_len={_fmt_nullable(max_pat_len)}")
    if sigmoid_scale is not None:
        line2_parts.append(f"s={float(sigmoid_scale):g}")
    if latent_dim is not None:
        line2_parts.append(f"d={int(latent_dim)}")
    if lr is not None:
        line2_parts.append(f"lr={float(lr):g}")
    if lr_decay is not None:
        line2_parts.append(f"decay={float(lr_decay):g}")
    if reg_lambda is not None:
        line2_parts.append(f"λ={float(reg_lambda):g}")
    if epochs is not None:
        line2_parts.append(f"epochs={int(epochs)}")
    if batch_size is not None:
        line2_parts.append(f"bs={int(batch_size)}")
    if "grad_clip" in m_cfg or "grad_clip" in row0:
        line2_parts.append(f"clip={_fmt_nullable(grad_clip)}")

    line1 = " | ".join(line1_parts)
    line2 = ", ".join(line2_parts)
    return f"{line1}\n{line2}" if line2 else line1


def _attach_footer_and_save(fig: plt.Figure, footer: str, save_path: Path) -> None:
    """그래프 하단에 하이퍼파라미터·소요시간 박스를 깔끔하게 배치하고 저장합니다."""
    if footer:
        fig_w = float(fig.get_figwidth())
        max_chars = max(54, int(fig_w * 11.5))
        wrapped_lines = []
        for raw_line in footer.splitlines():
            wrapped_lines.extend(
                textwrap.wrap(raw_line, width=max_chars, break_long_words=False, break_on_hyphens=False)
                or [raw_line]
            )
        wrapped_footer = "\n".join(wrapped_lines)
        n_lines = len(wrapped_lines)
        bottom_margin = min(0.26, 0.06 + 0.036 * n_lines)
        fontsize = 8.5 if fig_w >= 8.0 else 7.5

        plt.tight_layout(rect=(0.0, bottom_margin, 1.0, 1.0))
        fig.text(
            0.5,
            0.02,
            wrapped_footer,
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color="#2C3E50",
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "#F8F9FA",
                "edgecolor": "#D5D8DC",
                "linewidth": 0.8,
            },
        )
    else:
        plt.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)
    print(f"[그래프 저장] {save_path}")


def _plot_metric_by_attack_size(
    df: pd.DataFrame,
    metric_col: str,
    ylabel: str,
    title_prefix: str,
    save_path: Path,
    footer: str = "",
) -> None:
    """공격 유형(average/random/bandwagon)별로 서브플롯을 나누어 꺾은선 그래프를 그립니다."""
    attack_types = list(df["attack_type"].unique())
    n_cols = len(attack_types)
    fig, axes = plt.subplots(1, n_cols, figsize=(5.2 * n_cols, 4.9), squeeze=False)

    for idx, atk in enumerate(attack_types):
        ax = axes[0, idx]
        sub = df[df["attack_type"] == atk].sort_values("attack_size")
        for model_name in sub["model"].unique():
            m_df = sub[sub["model"] == model_name]
            style = MODEL_STYLES.get(model_name, {"marker": "o", "linewidth": 1.5})
            ax.plot(
                m_df["attack_size"] * 100.0,
                m_df[metric_col],
                label=model_name,
                **style,
            )
        ax.set_title(f"{title_prefix} ({atk} attack)")
        ax.set_xlabel("Attack size (%)")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9)

    _attach_footer_and_save(fig, footer, save_path)


def _plot_credibility_boxplot(
    npz_path: Path,
    save_path: Path,
    footer: str = "",
) -> None:
    """정상 유저 vs 악성 유저의 신뢰도 δ_u 분포를 박스플롯(논문 Fig. 10)으로 그립니다."""
    data = np.load(npz_path)
    attack_types = sorted({k.rsplit("_", 1)[0] for k in data.files})
    if not attack_types:
        return

    fig, axes = plt.subplots(1, len(attack_types), figsize=(4.6 * len(attack_types), 4.9), squeeze=False)
    for idx, atk in enumerate(attack_types):
        ax = axes[0, idx]
        genuine = data[f"{atk}_genuine"]
        malicious = data[f"{atk}_malicious"]

        bp = ax.boxplot(
            [genuine, malicious],
            tick_labels=["Genuine\nusers", "Malicious\nusers"],
            showmeans=True,
            patch_artist=True,
            meanprops={"marker": "s", "markerfacecolor": "white", "markeredgecolor": "black"},
        )
        bp["boxes"][0].set_facecolor("#FADBD8")
        bp["boxes"][0].set_edgecolor("#C0392B")
        bp["boxes"][1].set_facecolor("#D6EAF8")
        bp["boxes"][1].set_edgecolor("#2980B9")

        ax.set_title(f"Credibility δ_u ({atk} attack)")
        ax.set_ylabel("Credibility score δ_u")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    _attach_footer_and_save(fig, footer, save_path)


def _archive_outputs(
    saved_paths: List[Path],
    archive_root: Path,
    dataset_name: str,
) -> Optional[Path]:
    """생성된 Figure PNG와 summary.csv를 스토리지에 <날짜>_<데이터셋>/<날짜>_<데이터셋>_<파일명> 형태로 보관합니다."""
    if not saved_paths:
        return None
    kst = datetime.timezone(datetime.timedelta(hours=9))
    stamp = datetime.datetime.now(kst).strftime("%Y%m%d_%H%M")
    safe_ds = re.sub(r"[^A-Za-z0-9._-]+", "_", str(dataset_name).strip() or "unknown")
    run_tag = f"{stamp}_{safe_ds}"
    dest_dir = archive_root / run_tag
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src in saved_paths:
            dst = dest_dir / f"{run_tag}_{src.name}"
            shutil.copy2(src, dst)
            print(f"[스토리지 보관] {dst}")
        return dest_dir
    except Exception as exc:
        print(f"[스토리지 보관 경고] {dest_dir} 저장 실패 ({type(exc).__name__}: {exc})")
        return None


def main() -> None:
    args = parse_args()
    in_dir = Path(args.input_dir)
    out_dir = ensure_dir(args.output_dir if args.output_dir else in_dir / "figures")

    csv_path = in_dir / "summary.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"summary.csv를 찾을 수 없습니다: {csv_path}")

    df = pd.read_csv(csv_path)
    footer = _build_hyperparam_footer(in_dir, df)
    ndcg_col = next((c for c in df.columns if c.startswith("ndcg@")), None)
    hr_col = next((c for c in df.columns if c.startswith("hr@")), None)
    saved_paths: List[Path] = []

    if ndcg_col:
        p = out_dir / "ndcg_comparison.png"
        _plot_metric_by_attack_size(
            df,
            metric_col=ndcg_col,
            ylabel=ndcg_col.upper(),
            title_prefix=ndcg_col.upper(),
            save_path=p,
            footer=footer,
        )
        saved_paths.append(p)
    if "ps" in df.columns:
        p = out_dir / "prediction_shift_comparison.png"
        _plot_metric_by_attack_size(
            df,
            metric_col="ps",
            ylabel="Prediction Shift (PS)",
            title_prefix="Prediction Shift",
            save_path=p,
            footer=footer,
        )
        saved_paths.append(p)
    if hr_col:
        p = out_dir / "hr_comparison.png"
        _plot_metric_by_attack_size(
            df,
            metric_col=hr_col,
            ylabel=f"{hr_col.upper()} for poisoned item",
            title_prefix=hr_col.upper(),
            save_path=p,
            footer=footer,
        )
        saved_paths.append(p)

    npz_path = in_dir / "credibility_distributions.npz"
    if npz_path.exists():
        p = out_dir / "credibility_distribution.png"
        _plot_credibility_boxplot(
            npz_path,
            p,
            footer=footer,
        )
        if p.exists():
            saved_paths.append(p)

    if args.archive_dir and args.archive_dir.lower() != "none":
        ds_name = str(df["dataset"].iloc[0]) if ("dataset" in df.columns and not df.empty) else in_dir.name
        archive_paths = [*saved_paths, csv_path]
        _archive_outputs(archive_paths, Path(args.archive_dir), ds_name)


if __name__ == "__main__":
    main()
