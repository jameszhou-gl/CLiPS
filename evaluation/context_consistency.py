#!/usr/bin/env python
"""
Context Consistency Evaluation for CLiPS-generated patient trajectories.

Evaluates whether generated trajectories are consistent with the conditioning
clinical note context by:
  1. Extracting structured clinical concepts from notes and trajectories (LLM)
  2. Normalizing concepts into a comparable schema (deterministic)
  3. Computing a Context Consistency Score (CCS) (deterministic)

The LLM is used only as a structured extractor; final scoring is deterministic,
making results stable, interpretable, and reproducible.

Usage:
    python -m evaluation.context_consistency \
        --LOG_DIR output/2026-03-24_11_12_54 \
        --syn_dir_name synthetic_data_clips_topp_0.98_temperature_1.0 \
        --model_name Qwen/Qwen3-4B-Instruct-2507
"""

import argparse
import csv
import json
import os
import re

import numpy as np
import polars as pl


# ═══════════════════════════════════════════════════════════════════════════════
# Section 1: Loading evaluation cases from parquet
# ═══════════════════════════════════════════════════════════════════════════════

def load_evaluation_cases(log_dir, syn_dir_name, ehr_tokenizer):
    """Load evaluation cases by joining synthetic parquet with clinical context
    and real (ground truth) test trajectories.

    Reads:
      - {log_dir}/{syn_dir_name}/synthetic_data.parquet
        columns: subject_id, [visit_id], synthetic_sequence (list[int])
      - {log_dir}/clinical_context/clinical_context.parquet
        columns: subject_id, visit_id, clinical_context (str)
      - {log_dir}/tokenized_sequences/test.parquet
        columns: subject_id, visit_id, concept_token_ids (list[int])

    When the synthetic data has ``visit_id`` (CLiPS), cases are joined 1-to-1
    with clinical context.  When ``visit_id`` is absent (baseline model), each
    subject's single generated trajectory is paired with **every** clinical-
    context visit for that subject so the evaluation covers the same set of
    (subject, visit) pairs.

    Returns a list of dicts with keys:
        subject_id, visit_id, clinical_note,
        generated (pipe-separated tokens),
        ground_truth (pipe-separated tokens or empty string)
    """
    syn_path = os.path.join(log_dir, syn_dir_name, "synthetic_data.parquet")
    cc_path = os.path.join(log_dir, "clinical_context", "clinical_context.parquet")
    test_path = os.path.join(log_dir, "tokenized_sequences", "test.parquet")

    df_syn = pl.read_parquet(syn_path)
    df_cc = pl.read_parquet(cc_path)

    has_visit_id = "visit_id" in df_syn.columns

    if has_visit_id:
        df = df_syn.join(df_cc, on=["subject_id", "visit_id"], how="inner")
    else:
        # Baseline model: one trajectory per subject, no visit_id.
        # Pair each subject's trajectory with all of that subject's clinical
        # context entries so evaluation covers the same (subject, visit) set.
        df = df_cc.filter(
            pl.col("subject_id").is_in(df_syn["subject_id"])
        ).join(df_syn, on="subject_id", how="inner")

    # Join with real test trajectories as ground truth reference
    df_test = None
    if os.path.exists(test_path):
        df_test = pl.read_parquet(test_path).select(
            ["subject_id", "visit_id", "concept_token_ids"]
        )
        df = df.join(df_test, on=["subject_id", "visit_id"], how="left")

    mode_label = "visit-level (CLiPS)" if has_visit_id else "subject-level (baseline)"
    print(
        f"  Mode: {mode_label}\n"
        f"  Synthetic sequences: {len(df_syn)}, "
        f"clinical contexts: {len(df_cc)}, "
        f"real test trajectories: {len(df_test) if df_test is not None else 'N/A'}, "
        f"joined: {len(df)}"
    )

    cases = []
    for row in df.iter_rows(named=True):
        clinical_note = row.get("clinical_context")
        if not clinical_note:
            continue

        gen_tokens = ehr_tokenizer.decode(row["synthetic_sequence"])

        gt_ids = row.get("concept_token_ids")
        gt_tokens = ehr_tokenizer.decode(gt_ids) if gt_ids else ""

        cases.append(
            {
                "subject_id": str(row["subject_id"]),
                "visit_id": str(row["visit_id"]),
                "clinical_note": clinical_note,
                "generated": gen_tokens,
                "ground_truth": gt_tokens,
            }
        )
    return cases


# ═══════════════════════════════════════════════════════════════════════════════
# Section 2: Code-to-text conversion
# ═══════════════════════════════════════════════════════════════════════════════

def build_code_label_map(vocab_path):
    """Build concept_code -> human-readable label mapping from vocab CSV."""
    mapping = {}
    with open(vocab_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            code = row["concept_code"].strip()
            label = row.get("concept_label", "").strip()
            if label:
                mapping[code] = label
    return mapping


def _clean_code(code, prefix):
    """Fallback: convert a raw code string into readable text."""
    name = code[len(prefix) :]
    name = name.replace("__", ", ").replace("_", " ")
    return name.strip()


def trajectory_tokens_to_text(token_string, code_label_map):
    """Convert pipe-separated trajectory tokens into a readable clinical summary.

    Extracts demographics, diagnoses (ICD10CM), procedures (ICD10PCS),
    medications (ATC), and lab tests (LAB) from the token sequence.
    """
    tokens = [t.strip() for t in token_string.split("|")]

    demographics = []
    diagnoses = []
    procedures = []
    medications = []
    lab_tests = set()
    has_death = False

    seen_diag, seen_proc, seen_med = set(), set(), set()

    for tok in tokens:
        if tok.startswith("AGE_"):
            demographics.append(tok.replace("_", " "))
        elif tok.startswith("SEX_"):
            demographics.append(tok.replace("SEX_", "Sex: "))
        elif tok == "DEATH":
            has_death = True
        elif tok.startswith("ICD10CM_"):
            if tok == "ICD10CM_NoDx":
                continue
            label = code_label_map.get(tok, _clean_code(tok, "ICD10CM_"))
            if label not in seen_diag:
                seen_diag.add(label)
                diagnoses.append(label)
        elif tok.startswith("ICD10PCS_"):
            label = code_label_map.get(tok, _clean_code(tok, "ICD10PCS_"))
            if label not in seen_proc:
                seen_proc.add(label)
                procedures.append(label)
        elif tok.startswith("ATC_"):
            label = code_label_map.get(tok, _clean_code(tok, "ATC_"))
            if label not in seen_med:
                seen_med.add(label)
                medications.append(label)
        elif tok.startswith("LAB_"):
            raw = tok[4:]
            raw = raw.replace("_NO_UNIT", "")
            raw = raw.replace("__", ", ").replace("_", " ")
            lab_tests.add(raw.strip())

    parts = []
    if demographics:
        parts.append(f"Patient: {', '.join(demographics)}")
    if diagnoses:
        parts.append(f"Diagnoses: {'; '.join(diagnoses)}")
    if procedures:
        parts.append(f"Procedures: {'; '.join(procedures)}")
    if medications:
        parts.append(f"Medications: {'; '.join(medications)}")
    if lab_tests:
        parts.append(f"Lab tests ordered: {'; '.join(sorted(lab_tests))}")
    if has_death:
        parts.append("Outcome: Death")

    return "\n".join(parts) if parts else "No structured clinical content found."


# ═══════════════════════════════════════════════════════════════════════════════
# Section 3: LLM-based structured extraction
# ═══════════════════════════════════════════════════════════════════════════════

NOTE_EXTRACTION_PROMPT = """\
You are extracting structured clinical context from a hospital visit note \
for evaluation of a patient simulator.

Read the clinical context text and output a JSON object with exactly these fields:

{{
  "main_problems": [],
  "symptoms_or_presentation": [],
  "major_chronic_conditions": [],
  "care_pathway": "",
  "important_medication_context": [],
  "important_risk_context": []
}}

Rules:
- Keep only the most important clinical concepts.
- Use short clinical phrases, not full sentences.
- The care_pathway must be a short coarse label summarizing the main pathway \
of care.
- Do not include information that is not clearly supported by the text.
- Output JSON only.

Clinical context text:
{text}"""

TRAJECTORY_EXTRACTION_PROMPT = """\
You are extracting structured clinical concepts from a generated patient \
trajectory for evaluation of a patient simulator.

The trajectory has already been converted into human-readable diagnosis, \
finding, and procedure information.

Output a JSON object with exactly these fields:

{{
  "generated_major_diagnoses": [],
  "generated_key_findings": [],
  "generated_major_context": [],
  "generated_care_pathway": "",
  "off_context_domains": []
}}

Rules:
- Keep only the major diagnostic and pathway concepts.
- The generated_care_pathway must be a short coarse label summarizing the \
dominant pathway implied by the trajectory.
- off_context_domains should contain major unrelated domains if they are \
strongly present; otherwise use an empty list.
- Output JSON only.

Generated trajectory summary:
{traj_text}"""


def load_extraction_model(model_name, device_map="auto"):
    """Load the LLM used for structured concept extraction."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype="auto", device_map=device_map
    )
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    # Clear sampling parameters from generation_config so that greedy
    # decoding (do_sample=False) does not trigger spurious warnings about
    # temperature / top_p / top_k being set.
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    return model, tokenizer


def _build_chat_input(prompt_text, llm_tokenizer):
    """Format a prompt as a chat message for the LLM."""
    messages = [{"role": "user", "content": prompt_text}]
    return llm_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _generate_single(model, llm_tokenizer, prompt_text, max_new_tokens=512):
    """Run a single greedy generation through the extraction LLM."""
    import torch

    chat_input = _build_chat_input(prompt_text, llm_tokenizer)
    inputs = llm_tokenizer(chat_input, return_tensors="pt").to(model.device)
    input_len = inputs.input_ids.shape[1]

    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False
        )
    generated_ids = output_ids[0][input_len:]
    return llm_tokenizer.decode(generated_ids, skip_special_tokens=True)


def _parse_json_response(text):
    """Best-effort extraction of a JSON object from LLM output."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    for source in [cleaned, text]:
        code_block = re.search(
            r"```(?:json)?\s*(\{.*?\})\s*```", source, re.DOTALL
        )
        if code_block:
            try:
                return json.loads(code_block.group(1))
            except json.JSONDecodeError:
                pass

        json_match = re.search(
            r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", source, re.DOTALL
        )
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass

        try:
            return json.loads(source.strip())
        except json.JSONDecodeError:
            pass

    return None


_NOTE_DEFAULTS = {
    "main_problems": [],
    "symptoms_or_presentation": [],
    "major_chronic_conditions": [],
    "care_pathway": "",
    "important_medication_context": [],
    "important_risk_context": [],
}

_TRAJ_DEFAULTS = {
    "generated_major_diagnoses": [],
    "generated_key_findings": [],
    "generated_major_context": [],
    "generated_care_pathway": "",
    "off_context_domains": [],
}


def _extract_with_defaults(prompt, model, llm_tokenizer, defaults):
    """Run LLM extraction and fill missing fields with defaults."""
    response = _generate_single(model, llm_tokenizer, prompt)
    parsed = _parse_json_response(response)

    if parsed is None:
        result = dict(defaults)
        result["_parse_error"] = True
        result["_raw_response"] = response
        return result

    for k, v in defaults.items():
        if k not in parsed:
            parsed[k] = v
    return parsed


def extract_note_concepts(note_text, model, llm_tokenizer):
    """Extract structured concepts from a clinical note."""
    prompt = NOTE_EXTRACTION_PROMPT.format(text=note_text)
    return _extract_with_defaults(prompt, model, llm_tokenizer, _NOTE_DEFAULTS)


def extract_trajectory_concepts(traj_text, model, llm_tokenizer):
    """Extract structured concepts from a human-readable trajectory summary."""
    prompt = TRAJECTORY_EXTRACTION_PROMPT.format(traj_text=traj_text)
    return _extract_with_defaults(
        prompt, model, llm_tokenizer, _TRAJ_DEFAULTS
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Section 4: Normalization
# ═══════════════════════════════════════════════════════════════════════════════

SYNONYM_MAP = {
    "suicidality": "suicidal_ideation",
    "suicidal ideation": "suicidal_ideation",
    "biliary tract cancer": "cholangiocarcinoma",
    "metastatic cancer": "metastatic_malignancy",
    "metastatic disease": "metastatic_malignancy",
    "htn": "hypertension",
    "high blood pressure": "hypertension",
    "dm": "diabetes_mellitus",
    "dm2": "type_2_diabetes",
    "type 2 diabetes": "type_2_diabetes",
    "type ii diabetes": "type_2_diabetes",
    "type 2 diabetes mellitus": "type_2_diabetes",
    "dm1": "type_1_diabetes",
    "type 1 diabetes": "type_1_diabetes",
    "type i diabetes": "type_1_diabetes",
    "cad": "coronary_artery_disease",
    "coronary artery disease": "coronary_artery_disease",
    "mi": "myocardial_infarction",
    "heart attack": "myocardial_infarction",
    "myocardial infarction": "myocardial_infarction",
    "chf": "heart_failure",
    "congestive heart failure": "heart_failure",
    "heart failure": "heart_failure",
    "copd": "chronic_obstructive_pulmonary_disease",
    "chronic obstructive pulmonary disease": "chronic_obstructive_pulmonary_disease",
    "ckd": "chronic_kidney_disease",
    "chronic kidney disease": "chronic_kidney_disease",
    "esrd": "end_stage_renal_disease",
    "end stage renal disease": "end_stage_renal_disease",
    "sah": "subarachnoid_hemorrhage",
    "subarachnoid hemorrhage": "subarachnoid_hemorrhage",
    "subarachnoid haemorrhage": "subarachnoid_hemorrhage",
    "traumatic brain injury": "traumatic_brain_injury",
    "tbi": "traumatic_brain_injury",
    "icu": "intensive_care",
    "intensive care": "intensive_care",
    "icu admission": "intensive_care",
    "atrial fibrillation": "atrial_fibrillation",
    "afib": "atrial_fibrillation",
    "a fib": "atrial_fibrillation",
    "sepsis": "sepsis",
    "septic shock": "septic_shock",
    "pneumonia": "pneumonia",
    "uti": "urinary_tract_infection",
    "urinary tract infection": "urinary_tract_infection",
    "dvt": "deep_vein_thrombosis",
    "deep vein thrombosis": "deep_vein_thrombosis",
    "pe": "pulmonary_embolism",
    "pulmonary embolism": "pulmonary_embolism",
    "gi bleed": "gastrointestinal_bleeding",
    "gastrointestinal bleeding": "gastrointestinal_bleeding",
    "gib": "gastrointestinal_bleeding",
    "aki": "acute_kidney_injury",
    "acute kidney injury": "acute_kidney_injury",
    "acute renal failure": "acute_kidney_injury",
    "stroke": "cerebrovascular_accident",
    "cva": "cerebrovascular_accident",
    "cerebrovascular accident": "cerebrovascular_accident",
    "aortic stenosis": "aortic_stenosis",
    "hypernatremia": "hypernatremia",
    "hyperglycemia": "hyperglycemia",
    "metabolic acidosis": "metabolic_acidosis",
    "diabetes insipidus": "diabetes_insipidus",
    "central diabetes insipidus": "central_diabetes_insipidus",
    "prolactinoma": "prolactinoma",
    "microprolactinoma": "prolactinoma",
    "aortic valve replacement": "aortic_valve_replacement",
    "avr": "aortic_valve_replacement",
    "valve replacement": "valve_replacement",
    "cabg": "coronary_artery_bypass_graft",
    "coronary artery bypass": "coronary_artery_bypass_graft",
    "cardiac catheterization": "cardiac_catheterization",
    "cardiac cath": "cardiac_catheterization",
}

PATHWAY_ALIASES = {
    "surgical": "surgery",
    "surgical management": "surgery",
    "surgical intervention": "surgery",
    "operative": "surgery",
    "operative management": "surgery",
    "conservative": "conservative_management",
    "conservative management": "conservative_management",
    "medical": "medical_management",
    "medical management": "medical_management",
    "icu": "intensive_care",
    "icu care": "intensive_care",
    "intensive care": "intensive_care",
    "critical care": "intensive_care",
    "palliative": "palliative_care",
    "palliative care": "palliative_care",
    "cardiac surgery": "cardiac_surgery",
    "cardiac surgical": "cardiac_surgery",
    "cardiac procedure": "cardiac_procedure",
    "cardiac catheterization": "cardiac_catheterization",
    "neurological monitoring": "neurological_monitoring",
    "neuro monitoring": "neurological_monitoring",
    "observation": "observation",
    "monitoring": "monitoring",
    "acute medical": "acute_medical_management",
    "acute medical management": "acute_medical_management",
    "workup": "diagnostic_workup",
    "diagnostic workup": "diagnostic_workup",
    "evaluation": "diagnostic_workup",
    "emergency care": "emergency_care",
    "emergency management": "emergency_care",
    "trauma care": "trauma_care",
    "trauma management": "trauma_care",
    "electrolyte correction": "electrolyte_management",
    "electrolyte management": "electrolyte_management",
    "fluid resuscitation": "fluid_management",
    "fluid management": "fluid_management",
}


def normalize_concept(concept):
    """Map a concept string to its canonical form."""
    if not concept or not isinstance(concept, str):
        return ""
    c = concept.lower().strip()
    c = re.sub(r"[^\w\s]", "", c)
    c = re.sub(r"\s+", " ", c).strip()
    return SYNONYM_MAP.get(c, c.replace(" ", "_"))


def normalize_pathway(pathway):
    """Map a care-pathway label to its canonical form."""
    if not pathway or not isinstance(pathway, str):
        return ""
    p = pathway.lower().strip()
    p = re.sub(r"[^\w\s]", "", p)
    p = re.sub(r"\s+", " ", p).strip()
    return PATHWAY_ALIASES.get(p, p.replace(" ", "_"))


def normalize_extraction(extracted):
    """Normalize every concept/pathway field in an extraction dict."""
    result = dict(extracted)
    list_fields = [
        "main_problems",
        "symptoms_or_presentation",
        "major_chronic_conditions",
        "important_medication_context",
        "important_risk_context",
        "generated_major_diagnoses",
        "generated_key_findings",
        "generated_major_context",
        "off_context_domains",
    ]
    for field in list_fields:
        if field in result and isinstance(result[field], list):
            result[field] = [normalize_concept(c) for c in result[field] if c]

    if "care_pathway" in result:
        result["care_pathway"] = normalize_pathway(result["care_pathway"])
    if "generated_care_pathway" in result:
        result["generated_care_pathway"] = normalize_pathway(
            result["generated_care_pathway"]
        )
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Section 5: Deterministic scoring
# ═══════════════════════════════════════════════════════════════════════════════

def _fuzzy_match(a, b, threshold=0.6):
    """Return True if two normalized concepts are similar enough to match.

    Uses token-level overlap and substring containment.
    """
    if a == b:
        return True
    if not a or not b:
        return False

    tokens_a = set(a.split("_"))
    tokens_b = set(b.split("_"))
    if tokens_a and tokens_b:
        overlap = len(tokens_a & tokens_b) / min(len(tokens_a), len(tokens_b))
        if overlap >= threshold:
            return True

    if len(a) > 3 and len(b) > 3 and (a in b or b in a):
        return True
    return False


def compute_concept_recall(note_concepts, gen_concepts):
    """Fraction of note concepts reflected in the generated trajectory."""
    if not note_concepts:
        return 1.0
    matched = sum(
        1
        for nc in note_concepts
        if any(_fuzzy_match(nc, gc) for gc in gen_concepts)
    )
    return matched / len(note_concepts)


def compute_pathway_match(note_pathway, gen_pathway):
    """Binary (with fuzzy fallback) match between note and generated pathway."""
    if not note_pathway or not gen_pathway:
        return 0.0
    if note_pathway == gen_pathway:
        return 1.0
    if _fuzzy_match(note_pathway, gen_pathway, threshold=0.5):
        return 1.0
    return 0.0


def compute_drift_rate(off_context_domains, gen_major_context):
    """Fraction of generated context that is off-topic."""
    n_off = len(off_context_domains) if off_context_domains else 0
    n_ctx = max(1, len(gen_major_context) if gen_major_context else 1)
    return n_off / n_ctx


def compute_ccs(note_extracted, traj_extracted, alpha=0.5, beta=0.3, gamma=0.2):
    """Compute the Context Consistency Score for a single case.

    CCS = alpha * ConceptRecall + beta * PathwayMatch - gamma * DriftRate
    """
    note_concepts = set()
    for field in [
        "main_problems",
        "symptoms_or_presentation",
        "major_chronic_conditions",
        "important_medication_context",
        "important_risk_context",
    ]:
        for c in note_extracted.get(field, []):
            if c:
                note_concepts.add(c)

    gen_concepts = set()
    for field in [
        "generated_major_diagnoses",
        "generated_key_findings",
        "generated_major_context",
    ]:
        for c in traj_extracted.get(field, []):
            if c:
                gen_concepts.add(c)

    concept_recall = compute_concept_recall(
        list(note_concepts), list(gen_concepts)
    )
    pathway_match = compute_pathway_match(
        note_extracted.get("care_pathway", ""),
        traj_extracted.get("generated_care_pathway", ""),
    )
    drift_rate = compute_drift_rate(
        traj_extracted.get("off_context_domains", []),
        traj_extracted.get("generated_major_context", []),
    )

    ccs = alpha * concept_recall + beta * pathway_match - gamma * drift_rate

    return {
        "concept_recall": round(concept_recall, 4),
        "pathway_match": round(pathway_match, 4),
        "drift_rate": round(drift_rate, 4),
        "ccs": round(ccs, 4),
        "note_concepts": sorted(note_concepts),
        "gen_concepts": sorted(gen_concepts),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Section 6: Pipeline driver
# ═══════════════════════════════════════════════════════════════════════════════

def _load_jsonl_cache(path):
    """Load a JSONL cache file into a dict keyed by subject_id + visit_id."""
    cache = {}
    if not os.path.exists(path):
        return cache
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = f"{rec['subject_id']}_{rec['visit_id']}"
            cache[key] = rec
    return cache


def run_extraction_phase(cases, code_label_map, output_dir, model_name):
    """Phase A: LLM extraction with caching and incremental checkpoints.

    Extracts structured concepts from:
      - clinical notes (shared between generated and real scoring)
      - generated trajectories
      - real (ground truth) trajectories (when available)

    Returns (note_cache, gen_cache, real_cache) dicts keyed by
    ``{subject_id}_{visit_id}``.
    """
    note_cache_path = os.path.join(output_dir, "note_context_extracted.jsonl")
    gen_cache_path = os.path.join(
        output_dir, "generated_context_extracted.jsonl"
    )
    real_cache_path = os.path.join(
        output_dir, "real_context_extracted.jsonl"
    )

    existing_note = _load_jsonl_cache(note_cache_path)
    existing_gen = _load_jsonl_cache(gen_cache_path)
    existing_real = _load_jsonl_cache(real_cache_path)

    has_gt = any(c.get("ground_truth") for c in cases)

    def _needs_work(c):
        key = f"{c['subject_id']}_{c['visit_id']}"
        if key not in existing_note or key not in existing_gen:
            return True
        if has_gt and c.get("ground_truth") and key not in existing_real:
            return True
        return False

    todo = [c for c in cases if _needs_work(c)]

    if not todo:
        print(
            f"All {len(cases)} cases already extracted. Loading from cache."
        )
        return existing_note, existing_gen, existing_real

    print(
        f"Extracting {len(todo)} cases "
        f"({len(cases) - len(todo)} cached)..."
    )
    print(f"Loading model: {model_name}")
    model, llm_tokenizer = load_extraction_model(model_name)

    note_f = open(note_cache_path, "a", encoding="utf-8")
    gen_f = open(gen_cache_path, "a", encoding="utf-8")
    real_f = open(real_cache_path, "a", encoding="utf-8")

    try:
        for i, case in enumerate(todo):
            key = f"{case['subject_id']}_{case['visit_id']}"
            print(
                f"  [{i + 1}/{len(todo)}] "
                f"subject {case['subject_id']} visit {case['visit_id']}"
            )

            if key not in existing_note:
                note_ext = extract_note_concepts(
                    case["clinical_note"], model, llm_tokenizer
                )
                note_ext["subject_id"] = case["subject_id"]
                note_ext["visit_id"] = case["visit_id"]
                note_f.write(json.dumps(note_ext, ensure_ascii=False) + "\n")
                note_f.flush()
                existing_note[key] = note_ext

            if key not in existing_gen:
                traj_text = trajectory_tokens_to_text(
                    case["generated"], code_label_map
                )
                gen_ext = extract_trajectory_concepts(
                    traj_text, model, llm_tokenizer
                )
                gen_ext["subject_id"] = case["subject_id"]
                gen_ext["visit_id"] = case["visit_id"]
                gen_ext["_trajectory_text"] = traj_text
                gen_f.write(
                    json.dumps(gen_ext, ensure_ascii=False) + "\n"
                )
                gen_f.flush()
                existing_gen[key] = gen_ext

            if case.get("ground_truth") and key not in existing_real:
                real_text = trajectory_tokens_to_text(
                    case["ground_truth"], code_label_map
                )
                real_ext = extract_trajectory_concepts(
                    real_text, model, llm_tokenizer
                )
                real_ext["subject_id"] = case["subject_id"]
                real_ext["visit_id"] = case["visit_id"]
                real_ext["_trajectory_text"] = real_text
                real_f.write(
                    json.dumps(real_ext, ensure_ascii=False) + "\n"
                )
                real_f.flush()
                existing_real[key] = real_ext
    finally:
        note_f.close()
        gen_f.close()
        real_f.close()

    import torch

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return existing_note, existing_gen, existing_real


def run_scoring_phase(
    cases, note_extractions, gen_extractions, real_extractions,
    alpha, beta, gamma,
):
    """Phase C: deterministic CCS computation over cached extractions.

    Scores both **generated** and **real** trajectories against the note so
    that the real CCS acts as a gold-standard upper bound.
    """
    results = []
    for case in cases:
        key = f"{case['subject_id']}_{case['visit_id']}"
        note_ext = note_extractions.get(key)
        gen_ext = gen_extractions.get(key)

        if not note_ext or not gen_ext:
            print(f"  Skipping {key}: missing extraction")
            continue

        note_norm = normalize_extraction(note_ext)

        gen_norm = normalize_extraction(gen_ext)
        gen_scores = compute_ccs(
            note_norm, gen_norm, alpha=alpha, beta=beta, gamma=gamma
        )

        entry = {
            "subject_id": case["subject_id"],
            "visit_id": case["visit_id"],
            "generated_ccs": gen_scores["ccs"],
            "generated_concept_recall": gen_scores["concept_recall"],
            "generated_pathway_match": gen_scores["pathway_match"],
            "generated_drift_rate": gen_scores["drift_rate"],
            "generated_note_concepts": gen_scores["note_concepts"],
            "generated_gen_concepts": gen_scores["gen_concepts"],
        }

        real_ext = real_extractions.get(key)
        if real_ext:
            real_norm = normalize_extraction(real_ext)
            real_scores = compute_ccs(
                note_norm, real_norm, alpha=alpha, beta=beta, gamma=gamma
            )
            entry["real_ccs"] = real_scores["ccs"]
            entry["real_concept_recall"] = real_scores["concept_recall"]
            entry["real_pathway_match"] = real_scores["pathway_match"]
            entry["real_drift_rate"] = real_scores["drift_rate"]
            entry["real_gen_concepts"] = real_scores["gen_concepts"]

        results.append(entry)

    return results


def _summarize_metric(values, prefix):
    """Helper: compute mean/std/median/min/max for a list of floats."""
    a = np.array(values)
    return {
        f"{prefix}_mean": round(float(np.mean(a)), 4),
        f"{prefix}_std": round(float(np.std(a)), 4),
        f"{prefix}_median": round(float(np.median(a)), 4),
        f"{prefix}_min": round(float(np.min(a)), 4),
        f"{prefix}_max": round(float(np.max(a)), 4),
    }


def compute_aggregate_statistics(results):
    """Aggregate per-case CCS results for both generated and real trajectories."""
    if not results:
        return {}

    stats = {"n_cases": len(results)}

    # Generated trajectory statistics (always present)
    stats.update(_summarize_metric(
        [r["generated_ccs"] for r in results], "generated_ccs"
    ))
    stats.update(_summarize_metric(
        [r["generated_concept_recall"] for r in results],
        "generated_concept_recall",
    ))
    stats.update(_summarize_metric(
        [r["generated_pathway_match"] for r in results],
        "generated_pathway_match",
    ))
    stats.update(_summarize_metric(
        [r["generated_drift_rate"] for r in results],
        "generated_drift_rate",
    ))

    # Real trajectory statistics (only for cases that have them)
    real_cases = [r for r in results if "real_ccs" in r]
    if real_cases:
        stats["n_cases_with_real"] = len(real_cases)
        stats.update(_summarize_metric(
            [r["real_ccs"] for r in real_cases], "real_ccs"
        ))
        stats.update(_summarize_metric(
            [r["real_concept_recall"] for r in real_cases],
            "real_concept_recall",
        ))
        stats.update(_summarize_metric(
            [r["real_pathway_match"] for r in real_cases],
            "real_pathway_match",
        ))
        stats.update(_summarize_metric(
            [r["real_drift_rate"] for r in real_cases],
            "real_drift_rate",
        ))

        # Per-case CCS gap: real - generated (positive = room for improvement)
        gaps = [
            r["real_ccs"] - r["generated_ccs"]
            for r in real_cases
        ]
        stats.update(_summarize_metric(gaps, "ccs_gap_real_minus_gen"))

        # Normalized metrics: generated / real (how close to the real ceiling)
        # Only computed for cases where the real value is positive to avoid
        # division issues.  A ratio of 1.0 means "as good as real data".
        def _safe_ratios(gen_key, real_key):
            return [
                r[gen_key] / r[real_key]
                for r in real_cases
                if r.get(real_key, 0) > 0
            ]

        cr_ratios = _safe_ratios("generated_concept_recall", "real_concept_recall")
        if cr_ratios:
            stats["n_cases_normalized_concept_recall"] = len(cr_ratios)
            stats.update(_summarize_metric(cr_ratios, "normalized_concept_recall"))

        ccs_ratios = _safe_ratios("generated_ccs", "real_ccs")
        if ccs_ratios:
            stats["n_cases_normalized_ccs"] = len(ccs_ratios)
            stats.update(_summarize_metric(ccs_ratios, "normalized_ccs"))

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Context Consistency Evaluation for CLiPS trajectories"
    )
    parser.add_argument(
        "--LOG_DIR",
        type=str,
        required=True,
        help="Root output directory (contains tokenizer/, clinical_context/, "
        "synthetic_data_clips_*/ subdirectories)",
    )
    parser.add_argument(
        "--syn_dir_name",
        type=str,
        default=None,
        help="Synthetic data subdirectory name "
        "(default: synthetic_data_clips_topp_{top_p}_temperature_{temp})",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.98,
        help="top_p used during generation (for default syn_dir_name)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Temperature used during generation (for default syn_dir_name)",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="LLM model for structured extraction",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Weight for concept recall in CCS",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.3,
        help="Weight for pathway match in CCS",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.2,
        help="Weight for drift penalty in CCS",
    )
    parser.add_argument(
        "--skip_extraction",
        action="store_true",
        help="Skip LLM extraction; use cached JSONL results only",
    )
    parser.add_argument(
        "--max_cases",
        type=int,
        default=None,
        help="Limit number of cases to evaluate (for testing)",
    )
    args = parser.parse_args()

    syn_dir_name = (
        args.syn_dir_name
        or f"synthetic_data_clips_topp_{args.top_p}_temperature_{args.temperature}"
    )
    output_dir = os.path.join(
        args.LOG_DIR, syn_dir_name, "context_consistency"
    )
    os.makedirs(output_dir, exist_ok=True)

    # ── Step 1: Load EHR tokenizer ──
    from model.local_tokenizer import LocalTokenizer

    vocab_csv = os.path.join(args.LOG_DIR, "tokenizer", "vocab.csv")
    vocab_label_csv = os.path.join(
        args.LOG_DIR, "tokenizer", "vocab_w_concept_label.csv"
    )
    print(f"Loading EHR tokenizer: {vocab_csv}")
    ehr_tokenizer = LocalTokenizer(vocab_csv)

    # ── Step 2: Load evaluation cases ──
    print(f"Loading evaluation cases from: {syn_dir_name}")
    cases = load_evaluation_cases(args.LOG_DIR, syn_dir_name, ehr_tokenizer)
    print(f"Found {len(cases)} evaluation cases")

    if args.max_cases is not None:
        cases = cases[: args.max_cases]
        print(f"  Limited to {len(cases)} cases")

    # ── Step 3: Vocabulary for code-to-text ──
    print(f"Loading concept labels: {vocab_label_csv}")
    code_label_map = build_code_label_map(vocab_label_csv)
    print(f"  {len(code_label_map)} codes with labels")

    # ── Step 4: Extraction ──
    if args.skip_extraction:
        print("Skipping extraction, loading from cache...")
        note_extractions = _load_jsonl_cache(
            os.path.join(output_dir, "note_context_extracted.jsonl")
        )
        gen_extractions = _load_jsonl_cache(
            os.path.join(output_dir, "generated_context_extracted.jsonl")
        )
        real_extractions = _load_jsonl_cache(
            os.path.join(output_dir, "real_context_extracted.jsonl")
        )
    else:
        note_extractions, gen_extractions, real_extractions = (
            run_extraction_phase(
                cases, code_label_map, output_dir, args.model_name
            )
        )

    # ── Step 5: Scoring ──
    print("Computing Context Consistency Scores...")
    results = run_scoring_phase(
        cases,
        note_extractions,
        gen_extractions,
        real_extractions,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
    )

    # ── Step 6: Aggregate ──
    stats = compute_aggregate_statistics(results)

    # ── Step 7: Save ──
    per_case_file = os.path.join(output_dir, "ccs_per_case.json")
    summary_file = os.path.join(output_dir, "ccs_summary.json")

    with open(per_case_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    summary = {
        "config": {
            "alpha": args.alpha,
            "beta": args.beta,
            "gamma": args.gamma,
            "model_name": args.model_name,
            "syn_dir_name": syn_dir_name,
        },
        "aggregate": stats,
    }
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 60}")
    print("Context Consistency Evaluation Results")
    print(f"{'=' * 60}")
    print(f"Cases evaluated:       {stats['n_cases']}")
    print()
    print("  Generated trajectories:")
    print(
        f"    CCS (mean +/- std):    "
        f"{stats['generated_ccs_mean']:.4f} +/- {stats['generated_ccs_std']:.4f}"
    )
    print(f"    Concept Recall (mean): {stats['generated_concept_recall_mean']:.4f}")
    print(f"    Pathway Match  (mean): {stats['generated_pathway_match_mean']:.4f}")
    print(f"    Drift Rate     (mean): {stats['generated_drift_rate_mean']:.4f}")

    if "real_ccs_mean" in stats:
        print()
        print(f"  Real trajectories (gold standard, n={stats['n_cases_with_real']}):")
        print(
            f"    CCS (mean +/- std):    "
            f"{stats['real_ccs_mean']:.4f} +/- {stats['real_ccs_std']:.4f}"
        )
        print(f"    Concept Recall (mean): {stats['real_concept_recall_mean']:.4f}")
        print(f"    Pathway Match  (mean): {stats['real_pathway_match_mean']:.4f}")
        print(f"    Drift Rate     (mean): {stats['real_drift_rate_mean']:.4f}")
        print()
        print(
            f"  CCS gap (real - gen):    "
            f"{stats['ccs_gap_real_minus_gen_mean']:.4f} +/- "
            f"{stats['ccs_gap_real_minus_gen_std']:.4f}"
        )

        if "normalized_concept_recall_mean" in stats:
            print()
            print(f"  Normalized to real ceiling (1.0 = as good as real):")
            print(
                f"    Concept Recall ratio:  "
                f"{stats['normalized_concept_recall_mean']:.4f} +/- "
                f"{stats['normalized_concept_recall_std']:.4f}  "
                f"(n={stats['n_cases_normalized_concept_recall']})"
            )
        if "normalized_ccs_mean" in stats:
            print(
                f"    CCS ratio:             "
                f"{stats['normalized_ccs_mean']:.4f} +/- "
                f"{stats['normalized_ccs_std']:.4f}  "
                f"(n={stats['n_cases_normalized_ccs']})"
            )

    print(f"{'=' * 60}")
    print(f"\nPer-case results: {per_case_file}")
    print(f"Summary:           {summary_file}")


if __name__ == "__main__":
    main()
