#!/usr/bin/env bash
# =============================================================================
# One-Command Dual-Split MM-Fi 3D Official Benchmark Runner for Ubuntu GPU
#
# Runs BOTH Protocol 3 splits sequentially in one shot across all 3 seeds (0 1 2):
#   1. P3-S1: protocol3 + random_split        (70/30 sequence-disjoint — exact HPE-Li paper setup)
#   2. P3-S2: protocol3 + cross_subject_split (32 train / 8 unseen subjects — cross-subject benchmark)
#
# Both splits share ONE canonical 4.4 GB mmap cache (zero redundant disk I/O),
# run all 4 official_mmfi variants:
#   - original_paper_exact  (HPE-Li 2D verbatim main.py: SGD lr=1e-3, bs=16, val50)
#   - original_xyz_fair_64  (HPE-Li 3D fair 64-frame: AdamW, warmup_cosine, plain 3D MSE)
#   - mmfi_mse              (ST-DSKPose MM-Fi tailored architecture + plain 3D MSE)
#   - mmfi_full             (ST-DSKPose MM-Fi tailored + 3D Charbonnier + 3D Kinematic + L_bvec)
# and automatically resume from last.pt if interrupted!
#
# Usage (recommended inside tmux):
#   tmux new -s mmfi
#   bash scripts/run_mmfi_both_splits.sh --dataset-root ~/datasets/MMFi_Dataset
#   # Or directly from a ZIP without extracting:
#   bash scripts/run_mmfi_both_splits.sh --dataset-zip ~/datasets/MMFi_WiFiCSI_only.zip
# =============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

DATASET_ARG=()
LABEL_UNIT="m"
EPOCHS="60"
SEEDS="0 1 2"
WORKERS="4"
PRECISION="fp32"
OUTPUT_DIR="${REPO_DIR}/runs_mmfi_benchmark"
CACHE_DIR="${REPO_DIR}/data/mmfi_proposal_cache"
SKIP_TESTS="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset-root) DATASET_ARG=(--dataset-root "$2"); shift 2 ;;
    --dataset-zip)  DATASET_ARG=(--dataset-zip "$2"); shift 2 ;;
    --mmfi-label-unit) LABEL_UNIT="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --output) OUTPUT_DIR="$2"; shift 2 ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --skip-tests) SKIP_TESTS="1"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ ${#DATASET_ARG[@]} -eq 0 ]]; then
  echo "ERROR: Provide --dataset-root /path/to/MMFi_Dataset or --dataset-zip /path/to/MMFi.zip" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}" "${CACHE_DIR}"
STATE_FILE="${OUTPUT_DIR}/.active_suites.env"

echo "============================================================================"
echo " ST-DSKPose MM-Fi 3D Official Dual-Split Benchmark (P3-S1 + P3-S2)"
echo " Repo      : ${REPO_DIR}"
echo " Dataset   : ${DATASET_ARG[*]} (unit=${LABEL_UNIT})"
echo " Variants  : official_mmfi (original_paper_exact, original_xyz_fair_64, mmfi_mse, mmfi_full)"
echo " Seeds     : ${SEEDS} | Epochs: ${EPOCHS} | Precision: ${PRECISION} | Workers: ${WORKERS}"
echo " Cache Dir : ${CACHE_DIR} (shared 4.4 GB mmap across both splits)"
echo " Output Dir: ${OUTPUT_DIR}"
echo "============================================================================"

python3 -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

if [[ "${SKIP_TESTS}" == "0" ]]; then
  echo ""
  echo "[Step 1/4] Verifying package checksums & running unit tests..."
  python3 verify_package.py
  python3 -m unittest test_full_proposal.py test_sota_baselines.py test_mmfi_benchmark.py
fi

run_or_resume_split() {
  local split_name="$1"
  local var_key="SUITE_${split_name}"
  local existing_suite=""

  if [[ -f "${STATE_FILE}" ]]; then
    existing_suite="$(grep -E "^${var_key}=" "${STATE_FILE}" | tail -n 1 | cut -d'=' -f2- || true)"
  fi

  if [[ -n "${existing_suite}" && -d "${existing_suite}" ]]; then
    local status
    status="$(python3 -c "import json, pathlib; p=pathlib.Path(r'${existing_suite}')/'status.json'; print(json.loads(p.read_text())['status'] if p.exists() else 'missing')")"
    if [[ "${status}" == "complete" ]]; then
      echo "[SKIP] ${split_name} already complete: ${existing_suite}"
      return 0
    fi
    echo "[RESUME] Resuming ${split_name} from ${existing_suite} (status=${status})..."
    python3 run_full_proposal.py --resume-suite "${existing_suite}"
    return 0
  fi

  echo "[PREFLIGHT] Verifying GPU forward/backward & shapes on ${split_name}..."
  python3 run_full_proposal.py \
    --recipe mmfi \
    --dataset mmfi \
    "${DATASET_ARG[@]}" \
    --mmfi-protocol protocol3 \
    --mmfi-split "${split_name}" \
    --mmfi-label-unit "${LABEL_UNIT}" \
    --mode preflight \
    --stage final \
    --variants official_mmfi \
    --precision "${PRECISION}" \
    --cache off \
    --output "${OUTPUT_DIR}"

  echo "[TRAIN] Starting full 3-seed training on ${split_name}..."
  # Snapshot existing directories to locate the newly created suite reliably.
  local before_list after_suite
  before_list="$(mktemp)"
  ls -1d "${OUTPUT_DIR}/train_mmfi_${split_name}_final_"* 2>/dev/null | sort > "${before_list}" || true

  # Launch in foreground so Ctrl+C cleanly triggers atomic interrupt checkpointing.
  set +e
  python3 run_full_proposal.py \
    --recipe mmfi \
    --dataset mmfi \
    "${DATASET_ARG[@]}" \
    --mmfi-protocol protocol3 \
    --mmfi-split "${split_name}" \
    --mmfi-label-unit "${LABEL_UNIT}" \
    --mode train \
    --stage final \
    --variants official_mmfi \
    --epochs "${EPOCHS}" \
    --seeds ${SEEDS} \
    --workers "${WORKERS}" \
    --precision "${PRECISION}" \
    --cache mmap \
    --cache-dir "${CACHE_DIR}" \
    --output "${OUTPUT_DIR}"
  local rc=$?
  set -e

  after_suite="$(comm -13 "${before_list}" <(ls -1d "${OUTPUT_DIR}/train_mmfi_${split_name}_final_"* 2>/dev/null | sort) | tail -n 1 || true)"
  rm -f "${before_list}"
  if [[ -n "${after_suite}" ]]; then
    grep -v -E "^${var_key}=" "${STATE_FILE}" 2>/dev/null > "${STATE_FILE}.tmp" || true
    echo "${var_key}=${after_suite}" >> "${STATE_FILE}.tmp"
    mv "${STATE_FILE}.tmp" "${STATE_FILE}"
  fi
  if [[ $rc -ne 0 ]]; then
    echo "Training exited with code ${rc} on ${split_name}. Re-run this script to resume cleanly." >&2
    exit $rc
  fi
}

echo ""
echo "[Step 2/4] Running Split 1/2: P3-S1 (random_split 70/30 — original HPE-Li paper setup)..."
run_or_resume_split "random_split"

echo ""
echo "[Step 3/4] Running Split 2/2: P3-S2 (cross_subject_split 32/8 — unseen subjects, reuses shared mmap cache)..."
run_or_resume_split "cross_subject_split"

echo ""
echo "[Step 4/4] ALL MM-FI BENCHMARKS COMPLETE! Summary CSVs:"
cat "${STATE_FILE}"
for f in "${OUTPUT_DIR}"/train_mmfi_*_final_*/comparison.csv; do
  echo "  -> ${f}"
done
