#!/usr/bin/env bash
set -euo pipefail

LOG_DIR="${LOG_DIR:-output/2026-04-16_11_12_00}"
PRETRAIN_DIR="${PRETRAIN_DIR:-${LOG_DIR}/experiments/mm_pretrain_ctxprefix_bs32}"
MAP_JSON="${MAP_JSON:-output/artifacts/note_to_icd10cm/map_terms_to_icd10cm-two-step-llm-qwen3-4b.json}"
TOP_P="${TOP_P:-0.98}"
TEMPERATURE="${TEMPERATURE:-1.0}"
MAX_VISITS="${MAX_VISITS:-2000}"

RUN_SFT="${RUN_SFT:-1}"
RUN_GENERATE="${RUN_GENERATE:-1}"
RUN_PRIVACY="${RUN_PRIVACY:-1}"

TOP_FRACTION="${TOP_FRACTION:-0.2}"
SUBSET_SIZE="${SUBSET_SIZE:-5000}"
STEP_A_QUANTILE="${STEP_A_QUANTILE:-0.75}"

format_top_label() {
  python - "$1" <<'PY'
import sys
value = float(sys.argv[1])
print(f"top{int(round(value * 100))}")
PY
}

format_q_label() {
  python - "$1" <<'PY'
import sys
value = float(sys.argv[1])
percentile = value * 100.0
formatted = f"{percentile:.4f}".rstrip("0").rstrip(".")
print("q" + formatted.replace(".", "p"))
PY
}

TOP_LABEL="${TOP_LABEL:-$(format_top_label "${TOP_FRACTION}")}"
STEP_A_LABEL="${STEP_A_LABEL:-$(format_q_label "${STEP_A_QUANTILE}")}"
SUBSET_STEM="${SUBSET_STEM:-${TOP_LABEL}_${STEP_A_LABEL}_${SUBSET_SIZE}_train}"
PRETRAIN_NAME="$(basename "${PRETRAIN_DIR}")"
PRETRAIN_PARENT="$(dirname "${PRETRAIN_DIR}")"

SFT_PARQUET="${SFT_PARQUET:-${LOG_DIR}/curated_sft_dataset/subsets_ready/${SUBSET_STEM}.parquet}"
SFT_DIR="${SFT_DIR:-${PRETRAIN_PARENT}/${PRETRAIN_NAME}__sft__${SUBSET_STEM}}"

SYN_DIR="${SYN_DIR:-${SFT_DIR}/synthetic_data_multimodal_topp_${TOP_P}_temperature_${TEMPERATURE}}"
DATA_PATH="${DATA_PATH:-${SYN_DIR}/synthetic_data.parquet}"

STEM="$(basename "${DATA_PATH}" .parquet)"
OUT_JSON="${OUT_JSON:-${SYN_DIR}/${STEM}-max_visits_${MAX_VISITS}_eval_summary.json}"
TMP_DIR="$(mktemp -d)"

cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

echo "============================================================"
echo "Evaluating multimodal synthetic data"
echo "Pretrain dir: ${PRETRAIN_DIR}"
echo "SFT train parquet: ${SFT_PARQUET}"
echo "SFT experiment dir: ${SFT_DIR}"
echo "Data path: ${DATA_PATH}"
echo "Output json: ${OUT_JSON}"
echo "============================================================"

# Set RUN_SFT=0 or RUN_GENERATE=0 when you want to reuse existing artifacts.
if [[ "${RUN_SFT}" == "1" ]]; then
  python -m model.sft_multimodal \
    --pretrain_dir "${PRETRAIN_DIR}" \
    --sft_train_parquet "${SFT_PARQUET}" \
    --output_dir "${SFT_DIR}" \
    --data_log_dir "${LOG_DIR}" \
    --epochs 3 \
    --batch_size 32 \
    --lr 3e-4
fi

if [[ "${RUN_GENERATE}" == "1" ]]; then
  python -m model.generate_multimodal \
    --experiment_dir "${SFT_DIR}" \
    --max_visits "${MAX_VISITS}" \
    --top_p "${TOP_P}" \
    --temperature "${TEMPERATURE}" \
    --use_hard_demo_dx_constraints
fi

python -m evaluation.realism_fidelity \
  --data_path "${DATA_PATH}" \
  --log_dir "${LOG_DIR}" \
  --max_visits "${MAX_VISITS}" \
  --output_dir "${TMP_DIR}/realism"

python -m evaluation.trajectory_note_relevance \
  --data_path "${DATA_PATH}" \
  --mapping_json "${MAP_JSON}" \
  --log_dir "${LOG_DIR}" \
  --max_cases "${MAX_VISITS}" \
  --output_dir "${TMP_DIR}/trajectory"

python -m evaluation.treatment_relation_fidelity \
  --data_path "${DATA_PATH}" \
  --log_dir "${LOG_DIR}" \
  --max_visits "${MAX_VISITS}" \
  --output_dir "${TMP_DIR}/treatment"

python -m evaluation.diagnosis_conflict_fidelity \
  --data_path "${DATA_PATH}" \
  --log_dir "${LOG_DIR}" \
  --max_visits "${MAX_VISITS}" \
  --output_dir "${TMP_DIR}/diag_conflict"

if [[ "${RUN_PRIVACY}" == "1" ]]; then
  python -m evaluation.privacy_visit_level \
    --data_path "${DATA_PATH}" \
    --log_dir "${LOG_DIR}" \
    --max_visits "${MAX_VISITS}" \
    --output_dir "${TMP_DIR}/privacy"
fi

python - "${TMP_DIR}" "${OUT_JSON}" "${DATA_PATH}" "${MAX_VISITS}" <<'PY'
import json
import pathlib
import sys


def fmt_mean_sd(mean_value, sd_value):
    return f"{mean_value:.2f} (SD: {sd_value:.2f})"


def fmt_median_iqi(median_value, q25_value, q75_value):
    return f"{median_value:.2f} (IQI: {q25_value:.2f}-{q75_value:.2f})"


def fmt_mean_sd3(mean_value, sd_value):
    return f"{mean_value:.3f} (SD: {sd_value:.3f})"


def fmt_median_iqi3(median_value, q25_value, q75_value):
    return f"{median_value:.3f} (IQI: {q25_value:.3f}-{q75_value:.3f})"


def round_float3(value):
    return round(float(value), 3)


tmp_dir = pathlib.Path(sys.argv[1])
out_json = pathlib.Path(sys.argv[2])
data_path = sys.argv[3]
max_visits = int(sys.argv[4])

def load_summary(path):
    with path.open() as f:
        payload = json.load(f)
    return payload.get("summary", payload)

realism = load_summary(tmp_dir / "realism" / "evaluation.json")
trajectory = load_summary(tmp_dir / "trajectory" / "evaluation.json")
treatment = load_summary(tmp_dir / "treatment" / "summary.json")
diag_conflict = load_summary(tmp_dir / "diag_conflict" / "evaluation.json")
privacy_path = tmp_dir / "privacy" / "evaluation.json"
privacy = load_summary(privacy_path) if privacy_path.exists() else None

realism["visit_density_mean_sd_display"] = fmt_mean_sd(
    realism["mean_visit_length"],
    realism["std_visit_length"],
)
realism["visit_density_median_iqi_display"] = fmt_median_iqi(
    realism["median_visit_length"],
    realism["q25_visit_length"],
    realism["q75_visit_length"],
)

for key in [
    "mean_record_length",
    "std_record_length",
    "median_record_length",
    "p90_record_length",
    "mean_visit_length",
    "std_visit_length",
    "median_visit_length",
    "q25_visit_length",
    "q75_visit_length",
    "iqr_visit_length",
]:
    realism.pop(key, None)

trajectory["precision_mean_sd_display"] = fmt_mean_sd(
    trajectory["mean_precision"],
    trajectory["std_precision"],
)
trajectory["precision_median_iqi_display"] = fmt_median_iqi(
    trajectory["median_precision"],
    trajectory["q25_precision"],
    trajectory["q75_precision"],
)
trajectory["recall_mean_sd_display"] = fmt_mean_sd(
    trajectory["mean_recall"],
    trajectory["std_recall"],
)
trajectory["recall_median_iqi_display"] = fmt_median_iqi(
    trajectory["median_recall"],
    trajectory["q25_recall"],
    trajectory["q75_recall"],
)
trajectory["f1_mean_sd_display"] = fmt_mean_sd3(
    trajectory["mean_f1"],
    trajectory["std_f1"],
)
trajectory["f1_median_iqi_display"] = fmt_median_iqi3(
    trajectory["median_f1"],
    trajectory["q25_f1"],
    trajectory["q75_f1"],
)

for key in [
    "mean_precision",
    "std_precision",
    "median_precision",
    "q25_precision",
    "q75_precision",
    "mean_recall",
    "std_recall",
    "median_recall",
    "q25_recall",
    "q75_recall",
    "mean_f1",
    "std_f1",
    "median_f1",
    "q25_f1",
    "q75_f1",
]:
    trajectory.pop(key, None)

treatment["clean_supported_mean_sd_display"] = fmt_mean_sd(
    treatment["mean_clean_supported_score"],
    treatment["std_clean_supported_score"],
)
treatment["treatment_omission_mean_sd_display"] = fmt_mean_sd(
    treatment["mean_treatment_omission_score"],
    treatment["std_treatment_omission_score"],
)

for key in [
    "mean_clean_supported_score",
    "std_clean_supported_score",
    "mean_treatment_omission_score",
    "std_treatment_omission_score",
]:
    treatment.pop(key, None)

high_contra = treatment.pop("high_contradiction_rate_tcs_ge_0_50", None)
treatment["high_contradiction_rate_tcs_ge_0_50_display"] = round_float3(high_contra)
adjusted_high_contra = treatment.pop(
    "high_contradiction_rate_tcs_adjusted_ge_0_50",
    None,
)
treatment["high_contradiction_rate_tcs_adjusted_ge_0_50_display"] = round_float3(
    adjusted_high_contra
)

diag_conflict["hard_visit_conflict_rate_display"] = round_float3(
    diag_conflict.get("hard_visit_conflict_rate", 0.0)
)
diag_conflict["soft_visit_conflict_rate_display"] = round_float3(
    diag_conflict.get("soft_visit_conflict_rate", 0.0)
)

if privacy is not None:
    privacy["mia_f1_display"] = round_float3(privacy.get("mia_f1"))
    privacy["aia_attack_f1_synthetic_ref_display"] = round_float3(
        privacy.get("aia_attack_f1_synthetic_ref")
    )
    privacy["aia_baseline_f1_test_ref_display"] = round_float3(
        privacy.get("aia_baseline_f1_test_ref")
    )

for key in [
    "hard_record_conflict_rate",
    "soft_record_conflict_rate",
    "hard_record_conflict_rate_display",
    "soft_record_conflict_rate_display",
]:
    diag_conflict.pop(key, None)

summary = {
    "data_path": data_path,
    "max_visits": max_visits,
    "realism_fidelity": realism,
    "trajectory_note_relevance": trajectory,
    "treatment_relation_fidelity": treatment,
    "diagnosis_conflict_fidelity": diag_conflict,
}

if privacy is not None:
    summary["privacy"] = privacy

out_json.parent.mkdir(parents=True, exist_ok=True)
with out_json.open("w") as f:
    json.dump(summary, f, indent=2)
    f.write("\n")
PY

echo "Merged summary written to: ${OUT_JSON}"
