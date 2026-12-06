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
#   FIG_ARCHIVE_DIR=/data/figures ./run.sh ml1m   # Figure PNG만 날짜·데이터셋별로 스토리지 자동 보관 (VESSL /data 존재 시 기본 활성화, 끄려면 none)
#   DISABLE_TRITON_KOREN=1 ./run.sh ml1m          # Triton 커널 수동 비활성화 필요 시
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

# 데이터 경로 / 워커 수 옵션 조립 도우미
DATA_ARGS=()
if [[ -n "${DATA_DIR:-}" ]]; then
  DATA_ARGS=(--data_dir "${DATA_DIR}")
fi

WORKER_ARGS=()
if [[ -n "${NUM_WORKERS:-}" ]]; then
  WORKER_ARGS=(--num_workers "${NUM_WORKERS}")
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
    "${DATA_ARGS[@]}" \
    "${WORKER_ARGS[@]}" \
    "$@"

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
    echo "  - 스토리지보관: ${fig_archive_dir}/<날짜>_<데이터셋>/"
  fi
}

case "${MODE}" in
  test)
    "${PYTHON}" scripts/test_toy_example.py
    ;;

  ml100k)
    OUT_DIR="${OUT_DIR:-outputs/ml100k}"
    run_compare_and_plot "configs/ml100k.yaml" "${OUT_DIR}"
    ;;

  ml100k-fast)
    OUT_DIR="${OUT_DIR:-outputs/ml100k_fast}"
    run_compare_and_plot "configs/ml100k.yaml" "${OUT_DIR}" \
      --attack_sizes 0.02 0.10 0.14 \
      --num_targets 3 \
      --epochs 20
    ;;

  ml1m)
    OUT_DIR="${OUT_DIR:-outputs/ml1m}"
    run_compare_and_plot "configs/ml1m.yaml" "${OUT_DIR}"
    ;;

  amazon)
    OUT_DIR="${OUT_DIR:-outputs/amazon_music}"
    run_compare_and_plot "configs/amazon_music.yaml" "${OUT_DIR}"
    ;;

  ml25m)
    OUT_DIR="${OUT_DIR:-outputs/ml25m}"
    run_compare_and_plot "configs/ml25m.yaml" "${OUT_DIR}"
    ;;

  svdpp)
    OUT_DIR="${OUT_DIR:-outputs/svdpp}"
    "${PYTHON}" scripts/run_svdpp.py \
      --config "${CONFIG:-configs/ml100k.yaml}" \
      --output_dir "${OUT_DIR}" \
      --device "${DEVICE}" \
      "${DATA_ARGS[@]}"
    ;;

  attresrec)
    OUT_DIR="${OUT_DIR:-outputs/attresrec}"
    "${PYTHON}" scripts/run_attresrec.py \
      --config "${CONFIG:-configs/ml100k.yaml}" \
      --output_dir "${OUT_DIR}" \
      --device "${DEVICE}" \
      "${DATA_ARGS[@]}"
    ;;

  help|*)
    cat <<'EOF'
사용법: ./run.sh <명령>

  ./run.sh test          논문 Fig. 3 및 수식 단위 테스트
  ./run.sh ml100k-fast   ML-100K 빠른 확인 (2%/10%/14%, 타겟 3개) + 그래프
  ./run.sh ml100k        ML-100K 논문 전체 설정 (1%~14%, 타겟 10개) + 그래프
  ./run.sh ml1m          ML-1M 전체 설정 (1%~14%, 타겟 10개) + 그래프
  ./run.sh amazon        Amazon Musical Instruments 전체 설정 + 그래프
  ./run.sh ml25m         ML-25M 전체 설정 + 그래프
  ./run.sh svdpp         순수 SVD++ 단독 실행
  ./run.sh attresrec     AttResRec 단독 실행

VESSL 볼륨 경로 지정 예시:
  DATA_DIR=/data/ml-25m OUT_DIR=/output/ml25m ./run.sh ml25m
EOF
    ;;
esac
