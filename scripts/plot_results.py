"""
================================================================================
scripts/plot_results.py — 실험 결과 시각화 스크립트 (논문 Fig. 5, 7, 8, 10 스타일)
--------------------------------------------------------------------------------
run_compare.py가 생성한 `summary.csv`와 `credibility_distributions.npz`를 읽어
아래 4장의 그래프를 PNG로 자동 저장합니다:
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
import sys
from pathlib import Path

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
    # Ablation 모델(추후 필요 시 주석 해제)
    # "AttResRec-MSE": {"color": "#2CA02C", "marker": "^", "linewidth": 1.6, "linestyle": "--"},
    # "AttResRec-SGD": {"color": "#FF7F0E", "marker": "D", "linewidth": 1.6, "linestyle": ":"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AttResRec 실험 결과 그래프 생성")
    parser.add_argument("--input_dir", type=str, required=True, help="summary.csv가 있는 디렉터리")
    parser.add_argument("--output_dir", type=str, default=None, help="PNG 저장 디렉터리")
    return parser.parse_args()


def _plot_metric_by_attack_size(
    df: pd.DataFrame,
    metric_col: str,
    ylabel: str,
    title_prefix: str,
    save_path: Path,
) -> None:
    """공격 유형(average/random/bandwagon)별로 서브플롯을 나누어 꺾은선 그래프를 그립니다."""
    attack_types = list(df["attack_type"].unique())
    n_cols = len(attack_types)
    fig, axes = plt.subplots(1, n_cols, figsize=(5.2 * n_cols, 4.2), squeeze=False)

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

    plt.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)
    print(f"[그래프 저장] {save_path}")


def _plot_credibility_boxplot(npz_path: Path, save_path: Path) -> None:
    """정상 유저 vs 악성 유저의 신뢰도 δ_u 분포를 박스플롯(논문 Fig. 10)으로 그립니다."""
    data = np.load(npz_path)
    attack_types = sorted({k.rsplit("_", 1)[0] for k in data.files})
    if not attack_types:
        return

    fig, axes = plt.subplots(1, len(attack_types), figsize=(4.5 * len(attack_types), 4.2), squeeze=False)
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

    plt.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)
    print(f"[그래프 저장] {save_path}")


def main() -> None:
    args = parse_args()
    in_dir = Path(args.input_dir)
    out_dir = ensure_dir(args.output_dir if args.output_dir else in_dir / "figures")

    csv_path = in_dir / "summary.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"summary.csv를 찾을 수 없습니다: {csv_path}")

    df = pd.read_csv(csv_path)
    ndcg_col = next((c for c in df.columns if c.startswith("ndcg@")), None)
    hr_col = next((c for c in df.columns if c.startswith("hr@")), None)

    if ndcg_col:
        _plot_metric_by_attack_size(
            df,
            metric_col=ndcg_col,
            ylabel=ndcg_col.upper(),
            title_prefix=ndcg_col.upper(),
            save_path=out_dir / "ndcg_comparison.png",
        )
    if "ps" in df.columns:
        _plot_metric_by_attack_size(
            df,
            metric_col="ps",
            ylabel="Prediction Shift (PS)",
            title_prefix="Prediction Shift",
            save_path=out_dir / "prediction_shift_comparison.png",
        )
    if hr_col:
        _plot_metric_by_attack_size(
            df,
            metric_col=hr_col,
            ylabel=f"{hr_col.upper()} for poisoned item",
            title_prefix=hr_col.upper(),
            save_path=out_dir / "hr_comparison.png",
        )

    npz_path = in_dir / "credibility_distributions.npz"
    if npz_path.exists():
        _plot_credibility_boxplot(npz_path, out_dir / "credibility_distribution.png")


if __name__ == "__main__":
    main()
