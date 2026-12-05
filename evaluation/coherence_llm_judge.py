#!/usr/bin/env python
"""Out-of-source LLM-judge coherence evaluator with an in-source PrimeKG gap.

This evaluator does NOT call any model. It aggregates the blinded Gemini
judgments produced by
``more_experiments.diagnosis_treatment_coherence.judge_gemini`` and compares
them, on the *identical* visits, against the in-source PrimeKG scores produced
by ``evaluation.treatment_relation_fidelity``.

Design contract (see coherence_judge_claude.md):

* Set construction is reused from the PrimeKG evaluator, not re-derived. The
  blinded pool already contains, per visit, the full deduplicated ATC set and
  the full ICD-10-CM set; those are exactly ``atc_total`` / the ICD tokens the
  PrimeKG evaluator extracts. A medication is "PrimeKG-mapped" iff its ATC code
  belongs to the relation library's universe (``all_atc_codes``), which is the
  same test PrimeKG uses to build ``atc_mapped``. This keeps the LLM and
  PrimeKG denominators comparable without the judge ever seeing PrimeKG data.
* Two independent booleans per medication mirror the PrimeKG definitions:
  ``supported`` (support.status == "supported") and ``contradicted``
  (contradiction.status == "definite"). The richer intermediate labels
  (``not_established`` / ``uncertain`` / ``none_identified``) are reported as
  uncertainty rates but, under the default policy, do not make a medication
  ``contradicted``.

Metrics per visit i (computed over two denominators, all judged meds M_i and
the PrimeKG-mapped subset M_i^map):

* clean_supported_i = #{supported and not contradicted} / |M|
* TCS_i            = #{contradicted} / |M|
* high_contradiction (visit-level flag) = TCS_i >= 0.5

The in-source vs out-of-source gap is computed on the mapped denominator, which
is the only denominator PrimeKG can score, using the paired per-visit
difference (PrimeKG clean_supported - judge clean_supported).

Usage:
    python -m evaluation.coherence_llm_judge \
        --run_dir more_experiments/diagnosis_treatment_coherence/runs/main
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from evaluation.treatment_relation_fidelity import load_relation_library


ATC_PREFIX = "ATC_"
# Default collapse of the 3-way judge labels onto the PrimeKG booleans.
# "definite_only": contradicted iff contradiction.status == "definite"
#   (an "uncertain" contradiction does NOT block clean-support).
UNCERTAIN_POLICIES = ("definite_only", "uncertain_blocks")


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}.") from exc
    return rows


def primekg_parquet_for(source_path: str) -> Path:
    """Locate the treatment_relation_fidelity output for a source parquet.

    Mirrors ``treatment_relation_fidelity.default_output_dir`` for a file path.
    """

    p = Path(source_path)
    return (
        p.parent
        / f"{p.stem}_treatment_relation_fidelity"
        / "visit_treatment_scores.parquet"
    )


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def bootstrap_mean_ci(
    values: list[float],
    iterations: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    if not array.size:
        return {"mean": float("nan"), "sd": float("nan"),
                "ci95_low": float("nan"), "ci95_high": float("nan"), "n": 0}
    mean = float(array.mean())
    sd = float(array.std(ddof=0))
    if array.size == 1 or iterations <= 0:
        return {"mean": mean, "sd": sd, "ci95_low": mean, "ci95_high": mean,
                "n": int(array.size)}
    samples = rng.choice(array, size=(iterations, array.size), replace=True)
    low, high = np.quantile(samples.mean(axis=1), [0.025, 0.975])
    return {"mean": mean, "sd": sd, "ci95_low": float(low),
            "ci95_high": float(high), "n": int(array.size)}


# --------------------------------------------------------------------------- #
# Per-medication / per-visit scoring
# --------------------------------------------------------------------------- #
def medication_booleans(
    support_status: str,
    contradiction_status: str,
    uncertain_policy: str,
) -> tuple[bool, bool]:
    """Collapse the 3-way judge labels onto (supported, contradicted)."""

    supported = support_status == "supported"
    if uncertain_policy == "uncertain_blocks":
        contradicted = contradiction_status in {"definite", "uncertain"}
    else:  # definite_only (default, brief-literal)
        contradicted = contradiction_status == "definite"
    return supported, contradicted


def score_visit(
    assessments: list[dict[str, Any]],
    med_code_by_id: dict[str, str],
    all_atc_codes: set[str],
    uncertain_policy: str,
) -> dict[str, Any]:
    """Return per-visit rates over the all-med and mapped-med denominators."""

    n_all = 0
    n_mapped = 0
    clean_all = tcs_all = 0
    clean_mapped = tcs_mapped = 0
    support_uncertain = contra_uncertain = any_uncertain = 0
    for item in assessments:
        code = med_code_by_id[item["medication_id"]]
        mapped = (ATC_PREFIX + code) in all_atc_codes
        s_status = item["support"]["status"]
        c_status = item["contradiction"]["status"]
        supported, contradicted = medication_booleans(
            s_status, c_status, uncertain_policy
        )
        clean = supported and not contradicted
        n_all += 1
        clean_all += int(clean)
        tcs_all += int(contradicted)
        s_unc = s_status == "uncertain"
        c_unc = c_status == "uncertain"
        support_uncertain += int(s_unc)
        contra_uncertain += int(c_unc)
        any_uncertain += int(s_unc or c_unc)
        if mapped:
            n_mapped += 1
            clean_mapped += int(clean)
            tcs_mapped += int(contradicted)

    row: dict[str, Any] = {
        "n_meds_all": n_all,
        "n_meds_mapped": n_mapped,
        "clean_supported_all": clean_all / n_all if n_all else None,
        "tcs_all": tcs_all / n_all if n_all else None,
        "support_uncertain_rate": support_uncertain / n_all if n_all else None,
        "contradiction_uncertain_rate": contra_uncertain / n_all if n_all else None,
        "any_uncertain_rate": any_uncertain / n_all if n_all else None,
        "clean_supported_mapped": clean_mapped / n_mapped if n_mapped else None,
        "tcs_mapped": tcs_mapped / n_mapped if n_mapped else None,
        "high_contradiction_mapped": (
            (tcs_mapped / n_mapped) >= 0.5 if n_mapped else None
        ),
        "high_contradiction_all": (tcs_all / n_all) >= 0.5 if n_all else None,
    }
    return row


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def aggregate_method(
    rows: list[dict[str, Any]],
    iterations: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    mapped_rows = [r for r in rows if r["n_meds_mapped"]]
    gap_rows = [
        r for r in rows
        if r["n_meds_mapped"]
        and r.get("primekg_eligible")
        and r.get("primekg_clean_supported") is not None
    ]
    judge_mapped = [r["clean_supported_mapped"] for r in mapped_rows]
    primekg_paired = [r["primekg_clean_supported"] for r in gap_rows]
    judge_paired = [r["clean_supported_mapped"] for r in gap_rows]
    paired_gap = [p - j for p, j in zip(primekg_paired, judge_paired)]

    return {
        "n_scored_visits": len(rows),
        "n_scored_medications": int(sum(r["n_meds_all"] for r in rows)),
        "n_visits_with_mapped_med": len(mapped_rows),
        "n_gap_paired_visits": len(gap_rows),
        # Judge, all-med denominator
        "judge_clean_supported_all": bootstrap_mean_ci(
            [r["clean_supported_all"] for r in rows], iterations, rng
        ),
        "judge_tcs_all": bootstrap_mean_ci(
            [r["tcs_all"] for r in rows], iterations, rng
        ),
        "judge_high_contradiction_rate_all": mean_or_none(
            [float(r["high_contradiction_all"]) for r in rows]
        ),
        # Judge, PrimeKG-mapped denominator (comparable to PrimeKG)
        "judge_clean_supported_mapped": bootstrap_mean_ci(
            judge_mapped, iterations, rng
        ),
        "judge_tcs_mapped": bootstrap_mean_ci(
            [r["tcs_mapped"] for r in mapped_rows], iterations, rng
        ),
        "judge_high_contradiction_rate_mapped": mean_or_none(
            [float(r["high_contradiction_mapped"]) for r in mapped_rows]
        ),
        # Uncertainty
        "any_uncertain_rate": bootstrap_mean_ci(
            [r["any_uncertain_rate"] for r in rows], iterations, rng
        ),
        # In-source vs out-of-source gap (paired, on the mapped denominator)
        "primekg_clean_supported_paired": bootstrap_mean_ci(
            primekg_paired, iterations, rng
        ),
        "judge_clean_supported_paired": bootstrap_mean_ci(
            judge_paired, iterations, rng
        ),
        "in_source_minus_out_of_source_gap": bootstrap_mean_ci(
            paired_gap, iterations, rng
        ),
    }


def format_ci(payload: dict[str, float], percent: bool = True) -> str:
    if payload.get("n", 0) == 0 or payload["mean"] != payload["mean"]:
        return "--"
    mult = 100 if percent else 1
    return (
        f"{payload['mean'] * mult:.1f} "
        f"[{payload['ci95_low'] * mult:.1f}, {payload['ci95_high'] * mult:.1f}]"
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    default_run = (
        here.parent
        / "more_experiments"
        / "diagnosis_treatment_coherence"
        / "runs"
        / "main"
    )
    default_sources = (
        here.parent
        / "more_experiments"
        / "diagnosis_treatment_coherence"
        / "sources.json"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", default=str(default_run))
    parser.add_argument(
        "--results",
        default=None,
        help="Judge results JSONL. Defaults to "
        "<run_dir>/gemini_3_5_flash_lite_v2.jsonl.",
    )
    parser.add_argument("--sources", default=str(default_sources))
    parser.add_argument(
        "--relation_json",
        default="output/artifacts/primekg/icd10cm_category_to_atc_relations.json",
    )
    parser.add_argument(
        "--uncertain_policy",
        choices=UNCERTAIN_POLICIES,
        default="definite_only",
    )
    parser.add_argument("--bootstrap_iters", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--out_dir", default=None,
                        help="Defaults to <run_dir>/llm_judge_analysis.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    pool_path = run_dir / "blind_pool.jsonl"
    mapping_path = run_dir / "private_mapping.json"
    results_path = Path(
        args.results or run_dir / "gemini_3_5_flash_lite_v2.jsonl"
    )
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "llm_judge_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in (pool_path, mapping_path, results_path):
        if not path.exists():
            raise FileNotFoundError(f"Required artifact not found: {path}")

    # Relation library universe (same test PrimeKG uses to form atc_mapped).
    relation_library = load_relation_library(Path(args.relation_json))
    all_atc_codes = relation_library["_all_atc_codes"]["all_atc_codes"]

    # Blinded pool: case -> {medication_id -> code}.
    pool = {row["case_id"]: row for row in load_jsonl(pool_path)}
    med_code_by_case = {
        case_id: {m["id"]: m["code"] for m in row.get("medications", [])}
        for case_id, row in pool.items()
    }

    # Private mapping: case -> source + join keys.
    mapping_payload = load_json(mapping_path)
    mapping = {row["case_id"]: row for row in mapping_payload["cases"]}

    # Source registry -> per-source PrimeKG per-visit table, keyed for join.
    sources = {
        s["source_id"]: s
        for s in load_json(Path(args.sources))["sources"]
        if s.get("enabled", True)
    }
    primekg_by_source: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}
    for source_id, source in sources.items():
        pk_path = primekg_parquet_for(source["path"])
        if not pk_path.exists():
            print(f"[warn] no PrimeKG output for {source_id}: {pk_path}")
            primekg_by_source[source_id] = {}
            continue
        pk = pl.read_parquet(pk_path)
        primekg_by_source[source_id] = {
            (r["source_row_index"], r["extracted_visit_index"]): r
            for r in pk.iter_rows(named=True)
        }

    # Latest valid judged result per case.
    result_rows = load_jsonl(results_path)
    valid: dict[str, dict[str, Any]] = {}
    for row in result_rows:
        if row.get("status") == "ok" and row.get("assessment"):
            valid[str(row["case_id"])] = row

    per_visit: list[dict[str, Any]] = []
    per_med: list[dict[str, Any]] = []
    for case_id, result in valid.items():
        if case_id not in mapping:
            raise ValueError(f"Judged case {case_id} absent from private mapping.")
        info = mapping[case_id]
        source_id = info["source_id"]
        assessments = result["assessment"]["assessments"]
        code_by_id = med_code_by_case[case_id]
        visit_row = score_visit(
            assessments, code_by_id, all_atc_codes, args.uncertain_policy
        )
        visit_row["case_id"] = case_id
        visit_row["source_id"] = source_id
        visit_row["subject_id"] = info.get("subject_id")
        visit_row["visit_id"] = info.get("visit_id")

        pk = primekg_by_source.get(source_id, {}).get(
            (info["source_row_index"], info["extracted_visit_index"])
        )
        if pk is not None:
            visit_row["primekg_eligible"] = bool(pk["eligible_for_treatment_metric"])
            visit_row["primekg_clean_supported"] = pk["clean_supported_score"]
            visit_row["primekg_tcs"] = pk["treatment_contradiction_score"]
            visit_row["primekg_n_atc_mapped"] = pk["n_atc_mapped"]
        else:
            visit_row["primekg_eligible"] = None
            visit_row["primekg_clean_supported"] = None
            visit_row["primekg_tcs"] = None
            visit_row["primekg_n_atc_mapped"] = None
        per_visit.append(visit_row)

        for item in assessments:
            code = code_by_id[item["medication_id"]]
            per_med.append({
                "case_id": case_id,
                "source_id": source_id,
                "medication_id": item["medication_id"],
                "medication_code": code,
                "primekg_mapped": (ATC_PREFIX + code) in all_atc_codes,
                "support_status": item["support"]["status"],
                "contradiction_status": item["contradiction"]["status"],
                "rationale": item.get("rationale", ""),
            })

    # Aggregate per method.
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_visit:
        grouped[row["source_id"]].append(row)

    rng = np.random.default_rng(args.seed)
    method_summaries: dict[str, Any] = {}
    for source_id, source in sources.items():
        rows = grouped.get(source_id, [])
        method_summaries[source_id] = {
            "display_name": source.get("display_name", source_id),
            "role": source.get("role"),
            **(aggregate_method(rows, args.bootstrap_iters, rng) if rows else {
                "n_scored_visits": 0}),
        }

    # Call / cost statistics.
    n_ok = sum(r.get("status") == "ok" for r in result_rows)
    n_failed = sum(r.get("status") != "ok" for r in result_rows)
    n_validation_error = sum(
        r.get("status") == "validation_error" for r in result_rows
    )
    n_rate_limited = sum(r.get("status") == "rate_limited" for r in result_rows)
    n_api_error = sum(r.get("status") == "api_error" for r in result_rows)
    # Cases the judge never scored, so they are absent from every metric.
    unscored = sorted(
        {r["case_id"] for r in result_rows if r.get("status") != "ok"}
        - set(valid)
    )
    total_cost = sum(float(r.get("estimated_cost_usd") or 0.0) for r in result_rows)
    call_stats = {
        "n_result_records": len(result_rows),
        "n_ok": n_ok,
        "n_failed": n_failed,
        "n_validation_error": n_validation_error,
        "n_rate_limited": n_rate_limited,
        "n_api_error": n_api_error,
        "n_unique_cases_scored": len(valid),
        "n_pool_cases": len(pool),
        "n_cases_attempted_but_unscored": len(unscored),
        "cases_attempted_but_unscored": unscored[:50],
        "estimated_api_cost_usd": total_cost,
    }

    summary = {
        "uncertain_policy": args.uncertain_policy,
        "bootstrap_iterations": args.bootstrap_iters,
        "bootstrap_seed": args.seed,
        "relation_json": args.relation_json,
        "n_atc_codes_in_library": len(all_atc_codes),
        "call_stats": call_stats,
        "methods": method_summaries,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    pl.DataFrame(per_visit).write_csv(out_dir / "per_visit_scores.csv")
    if per_visit:
        pl.DataFrame(per_visit).write_parquet(out_dir / "per_visit_scores.parquet")
    pl.DataFrame(per_med).write_csv(out_dir / "per_medication.csv")

    write_report(out_dir / "results.md", sources, method_summaries, call_stats, args)
    print(f"[coherence-judge] scored {len(valid)}/{len(pool)} cases; "
          f"wrote {out_dir}")


def write_report(
    path: Path,
    sources: dict[str, Any],
    method_summaries: dict[str, Any],
    call_stats: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    lines = [
        "# Out-of-source LLM-judge diagnosis--treatment coherence",
        "",
        f"Uncertain policy: `{args.uncertain_policy}` "
        "(contradicted := contradiction.status == \"definite\").",
        "",
        "Clean-supported and TCS are visit-level means with 95% "
        "visit-bootstrap CIs. The **mapped** columns restrict to "
        "PrimeKG-covered medications, the only denominator PrimeKG can score, "
        "so the gap is apples-to-apples.",
        "",
        "| Method | Scored visits | Judge clean-supported (all) | "
        "Judge clean-supported (mapped) | PrimeKG clean-supported (mapped) | "
        "In-source − out-of-source gap | High-contradiction (mapped) | "
        "Any-uncertain |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for source_id in sources:
        s = method_summaries.get(source_id, {})
        if not s.get("n_scored_visits"):
            lines.append(f"| {sources[source_id].get('display_name', source_id)} "
                         "| 0 | -- | -- | -- | -- | -- | -- |")
            continue
        hc = s["judge_high_contradiction_rate_mapped"]
        hc_cell = f"{hc * 100:.1f}" if hc is not None else "--"
        lines.append(
            f"| {s['display_name']} "
            f"| {s['n_scored_visits']} "
            f"| {format_ci(s['judge_clean_supported_all'])} "
            f"| {format_ci(s['judge_clean_supported_mapped'])} "
            f"| {format_ci(s['primekg_clean_supported_paired'])} "
            f"| {format_ci(s['in_source_minus_out_of_source_gap'])} "
            f"| {hc_cell} "
            f"| {format_ci(s['any_uncertain_rate'])} |"
        )
    lines.extend([
        "",
        "Positive gap ⇒ the in-source PrimeKG instrument reports higher "
        "clean-support than the independent judge on the same visits.",
        "",
        "## Call / cost statistics",
        "",
        f"- Result records: {call_stats['n_result_records']} "
        f"(ok={call_stats['n_ok']}, validation_error="
        f"{call_stats['n_validation_error']}, rate_limited="
        f"{call_stats['n_rate_limited']}, api_error="
        f"{call_stats['n_api_error']})",
        f"- Unique cases scored: {call_stats['n_unique_cases_scored']}"
        f"/{call_stats['n_pool_cases']}",
        f"- Attempted but never scored: "
        f"{call_stats['n_cases_attempted_but_unscored']}",
        f"- Estimated API cost: ${call_stats['estimated_api_cost_usd']:.4f}",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
