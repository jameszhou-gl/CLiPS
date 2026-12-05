#!/bin/bash
#PBS -l select=1:ncpus=6:ngpus=1:mem=46gb:gpu_model=H200
#PBS -l walltime=12:00:00
#PBS -j oe
#
# Submit with:
#   qsub -N <job_name> -v EXP_NAME=<name>,BATCH_SIZE=<16|32> pbs_cmd/4-pretraining.sh
#

set -euo pipefail

DATA_LOG_DIR="${DATA_LOG_DIR:-output/2026-04-16_11_12_00}"
EXP_NAME="${EXP_NAME:?EXP_NAME is required}"
BATCH_SIZE="${BATCH_SIZE:?BATCH_SIZE is required}"

EXP_ROOT="${EXP_ROOT:-${DATA_LOG_DIR}/experiments}"
OUTPUT_LOG_DIR="${EXP_ROOT}/${EXP_NAME}"
CLINICAL_CONTEXT_PARQUET="${CLINICAL_CONTEXT_PARQUET:-output/artifacts/note_to_icd10cm/clinical_context-two-step-llm-qwen3-4b.parquet}"
LR="${LR:-3e-4}"
PATIENCE="${PATIENCE:-10}"
TARGET_TOKENS="${TARGET_TOKENS:-}"
MAX_TEXT_TOKENS="${MAX_TEXT_TOKENS:-128}"
WANDB_NAME="${WANDB_NAME:-${EXP_NAME}}"

mkdir -p "${OUTPUT_LOG_DIR}"

cd "$PBS_O_WORKDIR"
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate facilitate-meds

echo "============================================================"
echo "Multimodal pretraining"
echo "Started at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "data_log_dir=${DATA_LOG_DIR}"
echo "output_log_dir=${OUTPUT_LOG_DIR}"
echo "batch_size=${BATCH_SIZE}"
echo "lr=${LR}"
echo "patience=${PATIENCE}"
if [[ -n "${TARGET_TOKENS}" ]]; then
  echo "target_tokens=${TARGET_TOKENS}"
else
  echo "target_tokens=<unset; using trainer 200-epoch fallback>"
fi
echo "max_text_tokens=${MAX_TEXT_TOKENS}"
echo "============================================================"

cmd=(
  python -m model.pretraining
  --LOG_DIR "${OUTPUT_LOG_DIR}"
  --DATA_LOG_DIR "${DATA_LOG_DIR}"
  --clinical_context_parquet "${CLINICAL_CONTEXT_PARQUET}"
  --batch_size "${BATCH_SIZE}"
  --lr "${LR}"
  --patience "${PATIENCE}"
  --max_text_tokens "${MAX_TEXT_TOKENS}"
  --wandb_log
  --wandb_name "${WANDB_NAME}"
)

if [[ -n "${TARGET_TOKENS}" ]]; then
  cmd+=(--target_tokens "${TARGET_TOKENS}")
fi

"${cmd[@]}"

echo "============================================================"
echo "Finished at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
