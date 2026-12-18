#!/usr/bin/env bash
# =============================================================================
# Download & prepare ONLY WiFi-CSI + ground_truth.npy from MM-Fi on Ubuntu
# Saves ~65 GB of disk space by skipping RGB, Depth, Infra, LiDAR, and mmWave!
#
# Usage:
#   Option A (Download E01..E04 from official NTU MM-Fi Google Drive folder):
#     bash scripts/download_mmfi_ubuntu.sh --out ~/datasets/MMFi_Dataset --from-gdrive
#
#   Option B (Extract ONLY wifi-csi + ground_truth.npy from an existing ZIP):
#     bash scripts/download_mmfi_ubuntu.sh --out ~/datasets/MMFi_Dataset --from-zip /path/to/MMFi_Dataset.zip
#
#   Option C (Verify an already extracted MM-Fi directory):
#     bash scripts/download_mmfi_ubuntu.sh --out ~/datasets/MMFi_Dataset --verify-only
# =============================================================================
set -euo pipefail

OUT_DIR="${HOME}/datasets/MMFi_Dataset"
MODE=""
ZIP_PATH=""
KEEP_ZIPS="0"
GDRIVE_FOLDER_ID="1zDbhfH3BV-xCZVUHmK65EgVV1HMDEYcz"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT_DIR="$2"; shift 2 ;;
    --from-gdrive) MODE="gdrive"; shift ;;
    --from-zip) MODE="zip"; ZIP_PATH="$2"; shift 2 ;;
    --verify-only) MODE="verify"; shift ;;
    --keep-zips) KEEP_ZIPS="1"; shift ;;
    --gdrive-folder-id) GDRIVE_FOLDER_ID="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${MODE}" ]]; then
  echo "Usage:"
  echo "  bash scripts/download_mmfi_ubuntu.sh --out ~/datasets/MMFi_Dataset --from-gdrive"
  echo "  bash scripts/download_mmfi_ubuntu.sh --out ~/datasets/MMFi_Dataset --from-zip /path/to/MMFi_Dataset.zip"
  echo "  bash scripts/download_mmfi_ubuntu.sh --out ~/datasets/MMFi_Dataset --verify-only"
  exit 1
fi

mkdir -p "${OUT_DIR}"

normalize_layout() {
  # Handle archives that wrap E01..E04 inside an extra top-level MMFi_Dataset/ folder.
  if [[ ! -d "${OUT_DIR}/E01" && -d "${OUT_DIR}/MMFi_Dataset/E01" ]]; then
    echo "[Layout] Moving nested MMFi_Dataset/E0* -> ${OUT_DIR}/ ..."
    mv "${OUT_DIR}"/MMFi_Dataset/E0* "${OUT_DIR}/"
    rmdir "${OUT_DIR}/MMFi_Dataset" 2>/dev/null || true
  fi
}

extract_wifi_only() {
  local archive="$1"
  echo "[Extract] Extracting ONLY wifi-csi/*.mat and ground_truth.npy from $(basename "${archive}") ..."
  if ! command -v unzip >/dev/null 2>&1; then
    echo "Installing unzip..." >&2
    sudo apt-get update && sudo apt-get install -y unzip
  fi
  # unzip returns 0 (success) or 11 (pattern matched subset, harmless if one glob empty)
  unzip -q -o "${archive}" "*/wifi-csi/frame*.mat" "*/ground_truth.npy" -d "${OUT_DIR}" || {
    local rc=$?
    if [[ $rc -ne 11 ]]; then
      echo "unzip failed with exit code $rc on ${archive}" >&2
      exit $rc
    fi
  }
  normalize_layout
}

if [[ "${MODE}" == "gdrive" ]]; then
  if ! command -v gdown >/dev/null 2>&1; then
    echo "[Setup] Installing gdown..."
    pip install -U gdown
  fi
  DL_TMP="${OUT_DIR}/_gdrive_zips"
  mkdir -p "${DL_TMP}"
  echo "[Download] Fetching official MM-Fi Google Drive folder (${GDRIVE_FOLDER_ID}) into ${DL_TMP} ..."
  echo "           Note: If Google Drive reports quota exceeded on 83 GB, use scripts/pack_wifi_only_mmfi.py"
  echo "           on your Windows machine to create a ~6 GB WiFi-only ZIP and transfer via scp/rsync."
  gdown --folder "https://drive.google.com/drive/folders/${GDRIVE_FOLDER_ID}" -O "${DL_TMP}" --remaining-ok

  shopt -s nullglob
  ZIPS=("${DL_TMP}"/*.zip "${DL_TMP}"/*/*.zip)
  if [[ ${#ZIPS[@]} -eq 0 ]]; then
    echo "ERROR: No .zip files found inside ${DL_TMP}. Check Google Drive download output." >&2
    exit 1
  fi
  for z in "${ZIPS[@]}"; do
    extract_wifi_only "${z}"
    if [[ "${KEEP_ZIPS}" == "0" ]]; then
      echo "[Cleanup] Removing archive $(basename "${z}") to reclaim disk space ..."
      rm -f "${z}"
    fi
  done
  if [[ "${KEEP_ZIPS}" == "0" ]]; then
    rm -rf "${DL_TMP}"
  fi
elif [[ "${MODE}" == "zip" ]]; then
  if [[ ! -f "${ZIP_PATH}" ]]; then
    echo "ERROR: Archive not found: ${ZIP_PATH}" >&2
    exit 1
  fi
  extract_wifi_only "${ZIP_PATH}"
fi

normalize_layout

echo "[Verify] Auditing MM-Fi WiFi-CSI + ground_truth.npy integrity in ${OUT_DIR} ..."
python3 - "${OUT_DIR}" <<'PY'
import sys
from pathlib import Path
import numpy as np
import scipy.io

root = Path(sys.argv[1])
scenes = sorted(p.name for p in root.glob("E0*") if p.is_dir())
gt_files = sorted(root.glob("E0*/S*/A*/ground_truth.npy"))
mat_files = sorted(root.glob("E0*/S*/A*/wifi-csi/frame*.mat"))
nonempty_mats = [p for p in mat_files if p.stat().st_size > 0]
zero_mats = len(mat_files) - len(nonempty_mats)

print(f"  Scenes found         : {scenes} (expected ['E01', 'E02', 'E03', 'E04'])")
print(f"  ground_truth.npy     : {len(gt_files)} (expected 1080 for full Protocol 3)")
print(f"  wifi-csi/frame*.mat  : {len(nonempty_mats)} non-empty, {zero_mats} zero-byte")

if scenes != ["E01", "E02", "E03", "E04"] or len(gt_files) != 1080:
    print("ERROR: Incomplete MM-Fi dataset! Expected 4 scenes and 1080 sequences.", file=sys.stderr)
    sys.exit(1)

gt = np.load(gt_files[0], allow_pickle=False)
pelvis_head = float(np.median(np.linalg.norm(gt[:, 10] - gt[:, 0], axis=-1)))
csi = scipy.io.loadmat(nonempty_mats[0])["CSIamp"]
unit_guess = "m" if 0.2 <= pelvis_head <= 2.0 else ("mm" if 200 <= pelvis_head <= 2000 else "UNKNOWN")
print(f"  Sample GT shape/unit : {gt.shape} {gt.dtype}, median Pelvis->Head = {pelvis_head:.4f} -> --mmfi-label-unit {unit_guess}")
print(f"  Sample CSI shape     : {csi.shape} {csi.dtype}")
if csi.shape != (3, 114, 10) or gt.shape != (297, 17, 3):
    print("ERROR: Unexpected MM-Fi tensor shapes!", file=sys.stderr)
    sys.exit(1)
print("MM-FI DATASET AUDIT: 100% PASS!")
PY
