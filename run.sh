#!/usr/bin/env bash
# ==============================================================================
# run.sh — AttResRec 원클릭 실행 스크립트 (로컬 & VESSL A100 공용)
# ------------------------------------------------------------------------------
# 사용법:
#   ./run.sh test          # 논문 Fig. 3 / CHL / CW-SGD 단위 테스트 (1초)
#   ./run.sh ml100k        # ML-100K 전체 비교 (SVD++ vs AttResRec) + 그래프 자동 생성
#   ./run.sh ml100k-fast   # ML-100K 빠른 확인용 (타겟 3개, 2%/10%/14%) + 그래프
#   ./run.sh ml1m          # ML-1M 전체 비교 (SVD++ vs AttResRec) + 그래프 자동 생성
#   ./run.sh amazon        # Amazon Musical Instruments 전체 비교 + 그래프
#   ./run.sh ml25m         # ML-25M 전체 비교 + 그래프
#   ./run.sh svdpp         # 순수 SVD++ 단독 실행 (ML-100K)
#   ./run.sh attresrec     # AttResRec 단독 실행 (ML-100K)
#
# 옵션 환경변수 (필요할 때만 앞에 붙여서 덮어쓰기):
#   DEVICE=cuda ./run.sh ml100k
#   DATA_DIR=/data/ml-25m OUT_DIR=/output/ml25m ./run.sh ml25m
#   NUM_WORKERS=5 ENABLE_MPS=1 ./run.sh ml25m
#   FIG_ARCHIVE_DIR=/data/figures ./run.sh ml1m   # Figure PNG·summary.csv를 날짜·데이터셋별로 스토리지 자동 보관 (VESSL /data 존재 시 기본 활성화, 끄려면 none)
#   DISABLE_TRITON_KOREN=1 ./run.sh ml1m          # Triton 커널 수동 비활성화 필요 시
#   WANDB=1 WANDB_PROJECT=attresrec ./run.sh ml100k   # W&B 실시간 모니터링 활성화
#   SAVE_EVERY=5 RESUME=1 ./run.sh ml100k             # 체크포인트 주기 저장 및 이어서 실행
# ==============================================================================

set -euo pipefail

# 1. 파이썬 실행 파일 자동 선택 (로컬 .venv가 있으면 .venv 사용, VESSL 등에서는 시스템 python 사용)
if [[ -x ".venv/bin/python" ]]; then
  PYTHON=".venv/bin/python"
elif command -v python >/dev/null 2>&1; then
  PYTHON="python"
else
  PYTHON="python3"
fi

# 2. 장치 기본값 (auto: A100 같은 GPU가 있으면 자동으로 cuda, 없으면 cpu 선택)
DEVICE="${DEVICE:-auto}"
MODE="${1:-help}"
SUBMODE="${2:-}"

# VESSL 영구 볼륨(/data, attresrec-datasets)이 마운트되어 있으면
# 실행할 때마다 /data/outputs/<모드>/YYYY-MM-DD-<N> 폴더를 자동 생성합니다.
# (RESUME=1이고 OUT_DIR을 직접 지정하지 않은 경우에는 가장 최근 실행 폴더를 이어받습니다.)
resolve_out_dir() {
  local mode_dir="$1"
  local data_root="${VESSL_DATA_ROOT:-/data}"
  if [[ -n "${OUT_DIR:-}" ]]; then
    echo "${OUT_DIR}"
    return
  fi
  if [[ -d "${data_root}" && -w "${data_root}" ]]; then
    local base_dir="${data_root}/outputs/${mode_dir}"
    mkdir -p "${base_dir}"
    local today
    today="$("${PYTHON}" -c 'import datetime; kst=datetime.timezone(datetime.timedelta(hours=9)); print(datetime.datetime.now(kst).strftime("%Y-%m-%d"))')"
    local max_n=0
    local entry name num
    for entry in "${base_dir}/${today}-"*; do
      [[ -e "${entry}" ]] || continue
      name="$(basename "${entry}")"
      num="${name#${today}-}"
      if [[ "${num}" =~ ^[0-9]+$ ]] && (( num > max_n )); then
        max_n="${num}"
      fi
    done
    if [[ "${RESUME:-0}" == "1" ]]; then
      if (( max_n > 0 )); then
        echo "${base_dir}/${today}-${max_n}"
        return
      fi
      local latest=""
      latest="$("${PYTHON}" -c '
import re, sys
from pathlib import Path
p = Path(sys.argv[1])
pat = re.compile(r"^(\d{4}-\d{2}-\d{2})-(\d+)$")
items = []
for d in p.iterdir():
    if d.is_dir():
        m = pat.match(d.name)
        if m:
            items.append((m.group(1), int(m.group(2)), str(d)))
if items:
    items.sort()
    print(items[-1][2])
' "${base_dir}")"
      if [[ -n "${latest}" ]]; then
        echo "${latest}"
        return
      fi
    fi
    local next_n=$((max_n + 1))
    echo "${base_dir}/${today}-${next_n}"
  else
    echo "outputs/${mode_dir}"
  fi
}

# 데이터 경로 / 워커 수 옵션 조립 도우미
DATA_ARGS=()
if [[ -n "${DATA_DIR:-}" ]]; then
  DATA_ARGS=(--data_dir "${DATA_DIR}")
fi

WORKER_ARGS=()
if [[ -n "${NUM_WORKERS:-}" ]]; then
  WORKER_ARGS=(--num_workers "${NUM_WORKERS}")
fi

TRACK_ARGS=()
if [[ "${WANDB:-0}" == "1" ]]; then
  TRACK_ARGS+=(--wandb)
fi
if [[ -n "${WANDB_PROJECT:-}" ]]; then
  TRACK_ARGS+=(--wandb_project "${WANDB_PROJECT}")
fi
if [[ -n "${WANDB_RUN_NAME:-}" ]]; then
  TRACK_ARGS+=(--wandb_run_name "${WANDB_RUN_NAME}")
fi
if [[ -n "${SAVE_EVERY:-}" ]]; then
  TRACK_ARGS+=(--save_every "${SAVE_EVERY}")
fi
if [[ -n "${EPOCHS:-}" ]]; then
  TRACK_ARGS+=(--epochs "${EPOCHS}")
fi

COMPARE_RESUME_ARGS=()
if [[ "${RESUME:-0}" == "1" ]]; then
  COMPARE_RESUME_ARGS=(--resume)
fi

SINGLE_RESUME_ARGS=()
if [[ -n "${RESUME_CKPT:-}" ]]; then
  SINGLE_RESUME_ARGS=(--resume "${RESUME_CKPT}")
fi

# NVIDIA MPS 자동 활성화: 멀티워커가 A100 SM을 시분할이 아닌 동시(공간 분할) 실행하도록 가속
# (컨테이너 권한 부족 등으로 실패하면 에러 없이 일반 CUDA 모드로 안전 폴백)
maybe_enable_mps() {
  if [[ "${ENABLE_MPS:-1}" == "1" && "${DEVICE}" != "cpu" ]] && command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    if pgrep -x nvidia-cuda-mps-control >/dev/null 2>&1; then
      echo "[GPU] NVIDIA MPS 이미 활성화됨 (멀티워커 동시 실행)"
    elif nvidia-cuda-mps-control -d >/dev/null 2>&1; then
      echo "[GPU] NVIDIA MPS 활성화 완료 (멀티워커 A100 SM 동시 실행)"
    else
      echo "[GPU] NVIDIA MPS 권한 없음 — 일반 CUDA 멀티워커 모드로 실행합니다."
    fi
  fi
}

run_compare_and_plot() {
  local config="$1"
  local out_dir="$2"
  shift 2

  maybe_enable_mps

  echo "============================================================"
  echo "[실행] Python=${PYTHON} | Config=${config} | Device=${DEVICE}"
  echo "[저장] Output=${out_dir}"
  echo "============================================================"

  "${PYTHON}" scripts/run_compare.py \
    --config "${config}" \
    --output_dir "${out_dir}" \
    --device "${DEVICE}" \
    "$@" \
    "${DATA_ARGS[@]}" \
    "${WORKER_ARGS[@]}" \
    "${TRACK_ARGS[@]}" \
    "${COMPARE_RESUME_ARGS[@]}"

  echo ""
  echo "=== 결과 그래프 생성 중 ==="
  local archive_args=()
  local fig_archive_dir="${FIG_ARCHIVE_DIR:-}"
  if [[ -z "${fig_archive_dir}" && -d "/data" && -w "/data" ]]; then
    fig_archive_dir="/data/figures"
  fi
  if [[ -n "${fig_archive_dir}" && "${fig_archive_dir}" != "none" ]]; then
    archive_args=(--archive_dir "${fig_archive_dir}")
  fi

  "${PYTHON}" scripts/plot_results.py \
    --input_dir "${out_dir}" \
    --output_dir "${out_dir}/figures" \
    "${archive_args[@]}"

  echo ""
  echo "[완료!] 결과 확인 위치:"
  echo "  - 요약표(CSV) : ${out_dir}/summary.csv"
  echo "  - 그래프(PNG) : ${out_dir}/figures/"
  if [[ -n "${fig_archive_dir}" && "${fig_archive_dir}" != "none" ]]; then
    echo "  - 스토리지보관: ${fig_archive_dir}/<날짜>_<데이터셋>/ (PNG + summary.csv)"
  fi
}

run_train_only() {
  local config="$1"
  local out_dir="$2"
  shift 2

  maybe_enable_mps

  local train_epochs="${EPOCHS:-100}"
  local train_save_every="${SAVE_EVERY:-1}"
  local train_wandb="${WANDB:-1}"

  local train_args=(
    --train_only
    --epochs "${train_epochs}"
    --save_every "${train_save_every}"
  )
  if [[ "${train_wandb}" == "1" ]]; then
    train_args+=(--wandb)
  fi
  if [[ -n "${WANDB_PROJECT:-}" ]]; then
    train_args+=(--wandb_project "${WANDB_PROJECT}")
  fi
  if [[ -n "${WANDB_RUN_NAME:-}" ]]; then
    train_args+=(--wandb_run_name "${WANDB_RUN_NAME}")
  fi
  if [[ -n "${MODELS:-}" ]]; then
    # shellcheck disable=SC2206
    local model_list=(${MODELS})
    train_args+=(--models "${model_list[@]}")
  fi

  echo "============================================================"
  echo "[학습 모드] Python=${PYTHON} | Config=${config} | Device=${DEVICE}"
  echo "[설정] Epochs=${train_epochs} | SaveEvery=${train_save_every} | W&B=${train_wandb}"
  echo "[저장] Output=${out_dir}"
  echo "============================================================"

  "${PYTHON}" scripts/run_compare.py \
    --config "${config}" \
    --output_dir "${out_dir}" \
    --device "${DEVICE}" \
    "$@" \
    "${DATA_ARGS[@]}" \
    "${train_args[@]}" \
    "${COMPARE_RESUME_ARGS[@]}"
}

case "${MODE}" in
  test)
    "${PYTHON}" scripts/test_toy_example.py
    ;;

  ml100k)
    if [[ "${SUBMODE}" == "train" ]]; then
      OUT_DIR="$(resolve_out_dir "ml100k_train")"
      run_train_only "configs/ml100k.yaml" "${OUT_DIR}"
    else
      OUT_DIR="$(resolve_out_dir "ml100k")"
      run_compare_and_plot "configs/ml100k.yaml" "${OUT_DIR}"
    fi
    ;;

  ml100k-fast)
    if [[ "${SUBMODE}" == "train" ]]; then
      OUT_DIR="$(resolve_out_dir "ml100k_train")"
      run_train_only "configs/ml100k.yaml" "${OUT_DIR}"
    else
      OUT_DIR="$(resolve_out_dir "ml100k_fast")"
      run_compare_and_plot "configs/ml100k.yaml" "${OUT_DIR}" \
        --attack_sizes 0.02 0.10 0.14 \
        --num_targets 3 \
        --epochs 20
    fi
    ;;

  ml1m)
    if [[ "${SUBMODE}" == "train" ]]; then
      OUT_DIR="$(resolve_out_dir "ml1m_train")"
      run_train_only "configs/ml1m.yaml" "${OUT_DIR}"
    else
      OUT_DIR="$(resolve_out_dir "ml1m")"
      run_compare_and_plot "configs/ml1m.yaml" "${OUT_DIR}"
    fi
    ;;

  amazon)
    if [[ "${SUBMODE}" == "train" ]]; then
      OUT_DIR="$(resolve_out_dir "amazon_music_train")"
      run_train_only "configs/amazon_music.yaml" "${OUT_DIR}"
    else
      OUT_DIR="$(resolve_out_dir "amazon_music")"
      run_compare_and_plot "configs/amazon_music.yaml" "${OUT_DIR}"
    fi
    ;;

  ml25m)
    if [[ "${SUBMODE}" == "train" ]]; then
      OUT_DIR="$(resolve_out_dir "ml25m_train")"
      run_train_only "configs/ml25m.yaml" "${OUT_DIR}"
    else
      OUT_DIR="$(resolve_out_dir "ml25m")"
      run_compare_and_plot "configs/ml25m.yaml" "${OUT_DIR}"
    fi
    ;;

  svdpp)
    OUT_DIR="$(resolve_out_dir "svdpp")"
    echo "[저장] Output=${OUT_DIR}"
    "${PYTHON}" scripts/run_svdpp.py \
      --config "${CONFIG:-configs/ml100k.yaml}" \
      --output_dir "${OUT_DIR}" \
      --device "${DEVICE}" \
      "${DATA_ARGS[@]}" \
      "${TRACK_ARGS[@]}" \
      "${SINGLE_RESUME_ARGS[@]}"
    ;;

  attresrec)
    OUT_DIR="$(resolve_out_dir "attresrec")"
    echo "[저장] Output=${OUT_DIR}"
    "${PYTHON}" scripts/run_attresrec.py \
      --config "${CONFIG:-configs/ml100k.yaml}" \
      --output_dir "${OUT_DIR}" \
      --device "${DEVICE}" \
      "${DATA_ARGS[@]}" \
      "${TRACK_ARGS[@]}" \
      "${SINGLE_RESUME_ARGS[@]}"
    ;;

  help|*)
    cat <<'EOF'
사용법: ./run.sh <명령>

  ./run.sh test              논문 Fig. 3 및 수식 단위 테스트
  ./run.sh <dataset> train   학습·검증 전용 (100에폭, 매 1에폭 체크포인트 저장, W&B 기본 ON)
                             예: ./run.sh ml100k train / ./run.sh ml1m train / ./run.sh amazon train / ./run.sh ml25m train
  ./run.sh ml100k-fast       ML-100K 빠른 확인 (2%/10%/14%, 타겟 3개) + 그래프
  ./run.sh ml100k            ML-100K 논문 전체 설정 (1%~14%, 타겟 10개) + 그래프
  ./run.sh ml1m              ML-1M 전체 설정 (1%~14%, 타겟 10개) + 그래프
  ./run.sh amazon            Amazon Musical Instruments 전체 설정 + 그래프
  ./run.sh ml25m             ML-25M 전체 설정 + 그래프
  ./run.sh svdpp             순수 SVD++ 단독 실행
  ./run.sh attresrec         AttResRec 단독 실행

VESSL 볼륨 경로 지정 예시:
  DATA_DIR=/data/ml-25m OUT_DIR=/output/ml25m ./run.sh ml25m
EOF
    ;;
esac
