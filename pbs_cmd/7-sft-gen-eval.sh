#!/bin/bash
#PBS -l select=1:ncpus=6:ngpus=1:mem=46gb:gpu_model=H200
#PBS -l walltime=02:30:00
#PBS -j oe
#
# Submit with:
#   qsub -N <job_name> -v LOG_DIR=<...>,PRETRAIN_DIR=<...>,TOP_FRACTION=<...>,SUBSET_SIZE=<...>,STEP_A_QUANTILE=<...> pbs_cmd/7-sft-gen-eval.sh
#

set -euo pipefail

LOG_DIR="${LOG_DIR:-output/2026-04-16_11_12_00}"
PRETRAIN_DIR="${PRETRAIN_DIR:-${LOG_DIR}/experiments/mm_pretrain_ctxprefix_bs32}"
TOP_FRACTION="${TOP_FRACTION:?TOP_FRACTION is required}"
SUBSET_SIZE="${SUBSET_SIZE:?SUBSET_SIZE is required}"
STEP_A_QUANTILE="${STEP_A_QUANTILE:?STEP_A_QUANTILE is required}"

TOP_P="${TOP_P:-0.98}"
TEMPERATURE="${TEMPERATURE:-1.0}"
MAX_VISITS="${MAX_VISITS:-2000}"
RUN_SFT="${RUN_SFT:-1}"
RUN_GENERATE="${RUN_GENERATE:-1}"
RUN_PRIVACY="${RUN_PRIVACY:-1}"

cd "$PBS_O_WORKDIR"
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate facilitate-meds

echo "============================================================"
echo "SFT + generate + evaluate"
echo "Started at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "log_dir=${LOG_DIR}"
echo "pretrain_dir=${PRETRAIN_DIR}"
echo "top_fraction=${TOP_FRACTION}"
echo "subset_size=${SUBSET_SIZE}"
echo "step_a_quantile=${STEP_A_QUANTILE}"
echo "top_p=${TOP_P}"
echo "temperature=${TEMPERATURE}"
echo "max_visits=${MAX_VISITS}"
echo "run_sft=${RUN_SFT}"
echo "run_generate=${RUN_GENERATE}"
echo "run_privacy=${RUN_PRIVACY}"
echo "============================================================"

export LOG_DIR PRETRAIN_DIR TOP_FRACTION SUBSET_SIZE STEP_A_QUANTILE
export TOP_P TEMPERATURE MAX_VISITS RUN_SFT RUN_GENERATE RUN_PRIVACY

bash pbs_cmd/7-sft-gen-eval-driver.sh

echo "============================================================"
echo "Finished at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
