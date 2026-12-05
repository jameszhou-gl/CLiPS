#!/bin/bash

echo "Job started at: $(date '+%Y-%m-%d-%H_%M_%S')"

LOG_DIR="output/2026-03-24_11_12_54"

# # CLiPS (note-conditioned, visit-level generation)
# python -m evaluation.context_consistency \
#     --LOG_DIR $LOG_DIR \
#     --syn_dir_name synthetic_data_clips_topp_0.98_temperature_1.0 \
#     --model_name Qwen/Qwen3-4B-Instruct-2507

# # Baseline (unconditional, subject-level generation)
# python -m evaluation.context_consistency \
#     --LOG_DIR $LOG_DIR \
#     --syn_dir_name synthetic_data_topp_0.98_temperature_1.0 \
#     --model_name Qwen/Qwen3-4B-Instruct-2507

# echo "Job finished at: $(date '+%Y-%m-%d-%H_%M_%S')"

python -m evaluation.context_consistency \
    --LOG_DIR $LOG_DIR \
    --syn_dir_name synthetic_data_clips_topp_0.98_temperature_1.0 \
    --skip_extraction

python -m evaluation.context_consistency \
    --LOG_DIR $LOG_DIR \
    --syn_dir_name synthetic_data_topp_0.98_temperature_1.0 \
    --skip_extraction