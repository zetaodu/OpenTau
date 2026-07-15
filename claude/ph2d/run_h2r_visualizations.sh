#!/usr/bin/env bash
set -euo pipefail

cd /data/OpenTau

PYTHON=${PYTHON:-/data/OpenTau/.venv/bin/python}
DATASET_ROOT=${DATASET_ROOT:-/data/ph2d/duzetao/ph2d_20dim_v21_video}
MANIFEST=${MANIFEST:-claude/ph2d/ph2d_manifest.csv}
SPLITS=${SPLITS:-claude/ph2d/ph2d_splits_h2r.json}
SPLIT_NAME=${SPLIT_NAME:-test_shared}
NUM_SAMPLES=${NUM_SAMPLES:-96}
BATCH_SIZE=${BATCH_SIZE:-4}
PERPLEXITY=${PERPLEXITY:-30}

BASE_CKPT=${BASE_CKPT:-/data/TensorAuto_pi05_base}
FT_CKPT=${FT_CKPT:-/data/OpenTau/outputs/train/2026-03-19/15-20-10_pi05/checkpoints/0036000}
OUT_ROOT=${OUT_ROOT:-outputs/ph2d_h2r}
LOG_DIR=${LOG_DIR:-${OUT_ROOT}/logs}

mkdir -p "${LOG_DIR}"

run_one() {
  local name=$1
  local checkpoint=$2
  local pool_mode=$3
  local norm_checkpoint=${4:-}
  local out_dir="${OUT_ROOT}/${name}_${pool_mode}"
  local log_file="${LOG_DIR}/${name}_${pool_mode}.log"

  local norm_args=()
  if [[ -n "${norm_checkpoint}" ]]; then
    norm_args=(--normalization_checkpoint "${norm_checkpoint}")
  fi

  "${PYTHON}" claude/vis/extract_vlm_embeddings.py \
    --checkpoint "${checkpoint}" \
    "${norm_args[@]}" \
    --dataset_root "${DATASET_ROOT}" \
    --source_label mixed \
    --manifest "${MANIFEST}" \
    --split_file "${SPLITS}" \
    --split_name "${SPLIT_NAME}" \
    --balance_by coarse_task_source \
    --pool_mode "${pool_mode}" \
    --num_samples "${NUM_SAMPLES}" \
    --batch_size "${BATCH_SIZE}" \
    --output_dir "${out_dir}" \
    --perplexity "${PERPLEXITY}" \
    > "${log_file}" 2>&1
}

run_one base "${BASE_CKPT}" first200 "${FT_CKPT}"
run_one base "${BASE_CKPT}" lang "${FT_CKPT}"
run_one ft0036000 "${FT_CKPT}" first200
run_one ft0036000 "${FT_CKPT}" lang

echo "Done. Outputs: ${OUT_ROOT}"
echo "Logs: ${LOG_DIR}"
