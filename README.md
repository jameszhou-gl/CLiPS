# Simulating the Patient, Not Just the Population: Aligning Autoregressive Patient Simulators for Clinical Faithfulness

![Overview of CLiPS](Figures/clips-overview.png)

**CLiPS** (**CLi**nically-faithful **P**atient **S**imulation) aligns an autoregressive patient simulator at three stages: a clinical-text prefix, PrimeKG-guided fine-tuning, and a demographic mask at decoding.

This code is built on the [Coogee](https://github.com/jameszhou-gl/Coogee) repository.

---

## Data

Download the MIMIC-IV v2.2 dataset from [Physionet](https://physionet.org/content/mimiciv/2.2/) and save it to `dataset/mimiciv/2.2`.
The `dataset/mimiciv/2.2` directory should contain `hosp` and `icu` directories.

Download [MIMIC-IV-Note v2.2](https://www.physionet.org/content/mimic-iv-note/2.2/) to `dataset/mimiciv/2.2/note`, and [PrimeKG](https://github.com/mims-harvard/PrimeKG) for the fine-tuning step.

MIMIC-IV is credentialed-access, so this repository contains code only.

## Install
1. We need to setup a separate environment to convert MIMIC-IV to [MEDS format](https://github.com/Medical-Event-Data-Standard) first:
```bash
conda create -n meds-etl-env python==3.10.0 -y
conda activate meds-etl-env
git submodule update --init --recursive
pip install -e external/meds_etl
meds_etl_mimic dataset/mimiciv/2.2 dataset/mimiciv/2.2_meds 2.2
```
There'll be a `dataset/mimiciv/2.2_meds` directory containing the MEDS-formatted data. You will then use the data for the following steps in [Quick Start](#quick-start).


2. Setup and change to the main python environment:
```bash
conda create -n clips python==3.13.0 -y
conda activate clips
pip install -r requirements.txt
```

---

## Quick Start

`pbs_cmd/` holds PBS wrappers for the heavier steps, numbered to match the steps below.

### 1. tokenization
```bash
TIMESTAMP=$(date '+%Y-%m-%d_%H_%M_%S')
LOG_DIR="output/${TIMESTAMP}"
mkdir -p "$LOG_DIR"
mkdir -p "$LOG_DIR/logs"
python -m scripts.process_mimiciv_meds --LOG_DIR $LOG_DIR --icd10cm_top_n -1 --icd10pcs_top_n -1 --atc_top_n -1 --lab_top_n -1
python -m scripts.token_processor_complete \
  --config "configs/coogee.yaml" \
  --LOG_DIR $LOG_DIR
python -m scripts.map_concept_label --LOG_DIR $LOG_DIR
```
The pre-processing and tokenization steps need 80GB RAM. Some files are generated as below:
1. `cohort_stat`: contains the statistics of the cohort;
2. `logs`: `process_mimiciv_meds.log` and `token_processor_complete.log`;
3. `raw_sequences`: contains the untokenized medical event sequences splited into train/val/test;
4. `tokenized_sequences`: contains the tokenized sequences splited into train/val/test;
5. `tokenizer`: contains vocab.csv;

Unlike Coogee, each admission is an independent sequence and only admissions with a discharge note are kept: 143,480 patients and 322,103 admissions, split by patient into train/val/test (81/9/10).

### 2. patient context extraction
Three stages, all driven by `Qwen3-4B`:
```bash
# 2a. extract chief-complaint and past-medical-history terms from the discharge summary
python -m clips_add_scripts.note_to_icd10cm.extract_note_terms_two_step_llm \
    --model_name Qwen/Qwen3-4B-Instruct-2507

# 2b. map the extracted terms to ICD-10-CM categories
python -m clips_add_scripts.note_to_icd10cm.map_terms_to_icd10cm \
    --model_name Qwen/Qwen3-4B-Instruct-2507

# 2c. phrase the terms into the context paragraph the generator sees
python -m clips_add_scripts.note_to_icd10cm.prepare_clinical_context \
    --model_name Qwen/Qwen3-4B-Instruct-2507
```
This writes `clinical_context-two-step-llm-qwen3-4b.parquet` (the `CLINICAL_CONTEXT_PARQUET` of step 4) and `map_terms_to_icd10cm-two-step-llm-qwen3-4b.json` (the `MAP_JSON` of steps 7–8, and the context-only mapping reference) under `output/artifacts/note_to_icd10cm/`.

<details>
<summary>Why two steps rather than summarizing the note directly.</summary>

Stage 2a takes the discharge summary with the largest `note_seq` and extracts terms restricted to chief complaint, past medical history, and recorded sex, then locates each term in the source text. Discharge diagnoses, labs, imaging, procedures, medications, timing, and hospital course are excluded. Stage 2c phrases only those extracted terms, so the generator never sees the source summary.
</details>

### 3. knowledge-aware representation
Same as Coogee. Download `code2tokens.json`, `all_codes_mappings.parquet`, `code2embeddings.json` and `kg.csv` from [MedTok](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/7XNT3M) into `artifacts/medtok_files`, then:
```bash
python -m scripts.map_vocab_to_medtok --LOG_DIR $LOG_DIR
python -m scripts.construct_knowledge_embd --LOG_DIR $LOG_DIR
```
The GNN training might take a few hours to complete.

### 4. multimodal pretraining
```bash
python -m model.pretraining \
  --LOG_DIR "$OUTPUT_LOG_DIR" \
  --DATA_LOG_DIR "$LOG_DIR" \
  --clinical_context_parquet "$CLINICAL_CONTEXT_PARQUET" \
  --batch_size 32 \
  --lr 3e-4 \
  --max_text_tokens 128 \
  --wandb_log
```
Text is encoded by a frozen `Bio_ClinicalBERT` and mapped into the decoder space by a trainable residual adapter.

### 5. curate the fine-tuning subset
```bash
# build the disease-drug relation tables from PrimeKG's kg.csv
python -m clips_add_scripts.extract_care_fidelity_from_primekg.load_kg

python -m clips_add_scripts.extract_care_fidelity_from_primekg.map_icd10cm_category_to_primekg_disease_hybrid
python -m clips_add_scripts.extract_care_fidelity_from_primekg.map_atc_to_primekg_drug_hybrid
python -m clips_add_scripts.extract_care_fidelity_from_primekg.build_icd10cm_category_to_atc_relations

python -m clips_add_scripts.build_curated_sft_dataset \
  --log_dir "$LOG_DIR" \
  --mapping_json "$MAP_JSON" \
  --relation_json "$RELATION_JSON" \
  --step_a_quantile 0.25 \
  --subset_sizes 2500 \
  --output_dir "$SFT_PARQUET_DIR"
```

<details>
<summary>The selection cascade behind the 2,500-admission subset.</summary>

1. Keep admissions with >100 structured events and at least one diagnosis;
2. Map diagnoses and medications onto PrimeKG;
3. Among admissions with at least three mapped medications, drop those where at least half have a `contradicted_with` relation to any recorded diagnosis;
4. Rank the rest by curation score — the fraction of mapped medications with a `treated_by` relation to some recorded diagnosis and no `contradicted_with` relation to any — and keep the top quartile;
5. The highest-ranked 2,500 of 260,705 training admissions form the fine-tuning set.
</details>

### 6. demographic conflict dictionary
```bash
python -m clips_add_scripts.output_demo_diag_conflicts \
  --log_dir "$LOG_DIR" \
  --vocab_csv "$LOG_DIR/tokenizer/vocab.csv" \
  --output_json artifacts/demo_conflicts.json
```
`Qwen3-4B` proposes candidate rules over the ICD-10-CM/PCS vocabulary, restricted to hard demographic incompatibilities. The result covers 1,191 diagnosis and 400 procedure tokens, compiled into a static lookup mask.

### 7. fine-tuning and generation
```bash
LOG_DIR=... PRETRAIN_DIR=... TOP_FRACTION=0.25 SUBSET_SIZE=2500 \
TOP_P=0.98 TEMPERATURE=1.0 MAX_VISITS=1000 \
RUN_SFT=1 RUN_GENERATE=1 RUN_PRIVACY=1 \
bash pbs_cmd/7-sft-gen-eval-driver.sh
```
which runs, in turn:
```bash
python -m model.sft_multimodal \
  --pretrain_dir "$PRETRAIN_DIR" --sft_train_parquet "$SFT_PARQUET" \
  --output_dir "$SFT_DIR" --data_log_dir "$LOG_DIR" \
  --epochs 3 --batch_size 32 --lr 3e-4

python -m model.generate_multimodal \
  --experiment_dir "$SFT_DIR" --max_visits "$MAX_VISITS" \
  --top_p 0.98 --temperature 1.0 \
  --use_hard_demo_dx_constraints
```
`--use_hard_demo_dx_constraints` applies the step-6 mask before sampling; drop it for the unmasked ablation arm.

### 8. evaluation
Fidelity, relevance, coherence and privacy run from the script above. The remaining endpoints:
```bash
# patient-context grounding
python -m evaluation.context_consistency --LOG_DIR "$LOG_DIR"

# diagnosis-treatment coherence
python -m evaluation.coherence_llm_judge --LOG_DIR "$LOG_DIR"
python -m evaluation.treatment_omission_judge --LOG_DIR "$LOG_DIR"

# demographic validity
python -m evaluation.demographic_validity_judge --LOG_DIR "$LOG_DIR"
```
The judges call `gemini-3.5-flash-lite`, `kimi-k2.5` and `deepseek-v4-pro` through OpenAI-compatible endpoints; put your keys in a local `.env`. Judge outputs are not deterministic, so the reported percentages will not reproduce exactly.

## Citation (to be updated)

If you find our work useful in your research, please consider citing:

```tex
@misc{zhou2026simulatingpatientjustpopulation,
      title={Simulating the Patient, Not Just the Population: Aligning Autoregressive Patient Simulators for Clinical Faithfulness}, 
      author={Guanglin Zhou and Chaiquan Li and Jinghui Liu and Sebastiano Barbieri},
      year={2026},
      eprint={2612.09457},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.09457}, 
}
```

## License (to be updated)

---
