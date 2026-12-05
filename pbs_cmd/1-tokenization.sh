#!/bin/bash
#PBS -N 1-tokenization
#PBS -l select=1:ncpus=6:mem=100gb
#PBS -l walltime=12:00:00
#PBS -j oe

cd "$PBS_O_WORKDIR"
source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate facilitate-meds

echo "Job started at: $(date '+%Y-%m-%d-%H_%M_%S')"

TIMESTAMP=$(date '+%Y-%m-%d_%H_%M_%S')
LOG_DIR="output/${TIMESTAMP}"
mkdir -p "$LOG_DIR"
mkdir -p "$LOG_DIR/logs"
python -m scripts.process_mimiciv_meds --LOG_DIR $LOG_DIR --icd10cm_top_n -1 --icd10pcs_top_n -1 --atc_top_n -1 --lab_top_n -1
python -m scripts.token_processor_complete \
  --config "configs/coogee.yaml" \
  --LOG_DIR $LOG_DIR
  # --quick_test
python -m scripts.map_concept_label --LOG_DIR $LOG_DIR

ln -sfn "$(pwd)/output/artifacts/knowledge_embd" "$LOG_DIR/knowledge_embd"

echo "Job finished at: $(date '+%Y-%m-%d-%H_%M_%S')"