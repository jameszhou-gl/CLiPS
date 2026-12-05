#!/usr/bin/env python
"""Aggregate blinded demographic-validity verdicts and compare against the rules.

This evaluator makes no API calls. It joins the pooled (age band, sex,
diagnosis) verdicts produced by ``more_experiments.demographic_validity.judge``
back onto each method's visits, and contrasts them with the hand-written
``diag_conflicts.json`` rule check that the paper currently reports.

The comparison is a **rule-coverage** analysis, not an in-source vs
out-of-source one: the demographic rules were never used in curation (there is
no demographic filter in the SFT builder), so there is no circularity to
expose. The question is whether a 19-key rule list detects the demographic
implausibility an independent judge finds.

Metrics per method:

* diagnosis-level implausible rate (judge) and hard-conflict rate (rules)
* visit-level rate of >=1 implausible diagnosis, under each instrument
* rule recall against the judge, and the disagreement breakdown

Usage:
    python -m evaluation.demographic_validity_judge
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
DEFAULT_RUN_DIR = (
    PROJECT_ROOT / "more_experiments" / "demographic_validity" / "runs" / "main"
)
# diag_conflicts_hard.json (1851 entries) is the file the manuscript's
# "Demographic Conflict" column reproduces: it yields CLiPS 0.0% and ETHOS 5.3%,
# matching the reported values exactly. The larger diag_conflicts.json (2436
# entries) folds in softer conflicts and gives CLiPS 2.1%.
DEFAULT_RULES = (
    PROJECT_ROOT
    / "output" / "2026-04-16_11_12_00" / "tokenizer" / "diag_conflicts_hard.json"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def bootstrap_ci(
    values: list[float], iterations: int, rng: np.random.Generator
) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    if not a.size:
        return {"mean": float("nan"), "ci95_low": float("nan"),
                "ci95_high": float("nan"), "n": 0}
    mean = float(a.mean())
    if a.size == 1 or iterations <= 0:
        return {"mean": mean, "ci95_low": mean, "ci95_high": mean, "n": int(a.size)}
    samples = rng.choice(a, size=(iterations, a.size), replace=True)
    lo, hi = np.quantile(samples.mean(axis=1), [0.025, 0.975])
    return {"mean": mean, "ci95_low": float(lo), "ci95_high": float(hi),
            "n": int(a.size)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--results", default=None,
                        help="Defaults to <run_dir>/demographic_validity_v1.jsonl.")
    parser.add_argument("--rules", default=str(DEFAULT_RULES))
    parser.add_argument("--bootstrap_iters", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--out_dir", default=None,
                        help="Defaults to <run_dir>/analysis.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    results_path = Path(args.results or run_dir / "demographic_validity_v1.jsonl")
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    batches = {b["batch_id"]: b for b in load_jsonl(run_dir / "batches.jsonl")}
    index = json.load(open(run_dir / "visit_index.json", encoding="utf-8"))["methods"]
    rules_raw = json.load(open(args.rules, encoding="utf-8"))
    rules = {k: set(v) for k, v in rules_raw.items()}

    # triple key -> judge status
    verdict: dict[str, str] = {}
    rows = load_jsonl(results_path)
    for row in rows:
        if row.get("status") != "ok":
            continue
        batch = batches[row["batch_id"]]
        by_id = {d["id"]: d for d in batch["diagnoses"]}
        keys = batch["_triple_keys"]
        code_to_key = {
            k.split("|", 2)[2]: k for k in keys
        }
        for a in row["assessment"]["assessments"]:
            code = "ICD10CM_" + by_id[a["diagnosis_id"]]["code"]
            key = code_to_key.get(code)
            if key:
                verdict[key] = a["status"]

    n_ok = sum(r.get("status") == "ok" for r in rows)
    cost = sum(float(r.get("estimated_cost_usd") or 0.0) for r in rows)
    print(f"[demographic] {n_ok}/{len(batches)} batches scored; "
          f"{len(verdict)} triples with a verdict; ${cost:.3f}")

    rng = np.random.default_rng(args.seed)
    summary: dict[str, Any] = {}
    cross = collections.Counter()
    disagree_examples: list[dict[str, str]] = []

    for method, visits in index.items():
        dx_total = dx_implaus = dx_uncertain = dx_rule = 0
        v_judge: list[float] = []
        v_rule: list[float] = []
        v_judge_rate: list[float] = []
        for v in visits:
            age, sex = v["age_token"], v["sex_token"]
            rule_set = rules.get(age, set()) | rules.get(sex, set())
            n = 0
            imp = 0
            rul = 0
            for key in v["triple_keys"]:
                status = verdict.get(key)
                if status is None:
                    continue
                code = key.split("|", 2)[2]
                n += 1
                dx_total += 1
                is_imp = status == "implausible"
                is_rule = code in rule_set
                imp += int(is_imp)
                rul += int(is_rule)
                dx_implaus += int(is_imp)
                dx_uncertain += int(status == "uncertain")
                dx_rule += int(is_rule)
                cross[(is_imp, is_rule)] += 1
                if is_imp and not is_rule and len(disagree_examples) < 40:
                    disagree_examples.append(
                        {"method": method, "age": age, "sex": sex, "code": code}
                    )
            if not n:
                continue
            v_judge.append(float(imp > 0))
            v_rule.append(float(rul > 0))
            v_judge_rate.append(imp / n)
        summary[method] = {
            "n_visits": len(v_judge),
            "n_diagnoses": dx_total,
            "judge_implausible_dx_rate": dx_implaus / dx_total if dx_total else None,
            "rule_conflict_dx_rate": dx_rule / dx_total if dx_total else None,
            "judge_uncertain_dx_rate": dx_uncertain / dx_total if dx_total else None,
            "judge_visit_any_implausible": bootstrap_ci(
                v_judge, args.bootstrap_iters, rng),
            "rule_visit_any_conflict": bootstrap_ci(
                v_rule, args.bootstrap_iters, rng),
            "judge_visit_implausible_rate": bootstrap_ci(
                v_judge_rate, args.bootstrap_iters, rng),
        }

    both = cross[(True, True)]
    judge_only = cross[(True, False)]
    rule_only = cross[(False, True)]
    neither = cross[(False, False)]
    agreement = {
        "judge_implausible_and_rule_conflict": both,
        "judge_implausible_only": judge_only,
        "rule_conflict_only": rule_only,
        "neither": neither,
        "rule_recall_of_judge_implausible": (
            both / (both + judge_only) if (both + judge_only) else None
        ),
        "judge_recall_of_rule_conflict": (
            both / (both + rule_only) if (both + rule_only) else None
        ),
    }

    payload = {
        "framing": "rule-coverage analysis; demographic rules were not used in curation",
        "n_batches_scored": n_ok,
        "n_batches_total": len(batches),
        "n_triples_with_verdict": len(verdict),
        "estimated_api_cost_usd": cost,
        "agreement": agreement,
        "methods": summary,
        "judge_implausible_missed_by_rules_examples": disagree_examples,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as h:
        json.dump(payload, h, indent=2)

    def pct(x: float | None) -> str:
        return "--" if x is None else f"{x*100:.2f}"

    def ci(d: dict[str, float]) -> str:
        if d.get("n", 0) == 0:
            return "--"
        return (f"{d['mean']*100:.1f} [{d['ci95_low']*100:.1f}, "
                f"{d['ci95_high']*100:.1f}]")

    lines = [
        "# Demographic validity: independent judge vs rule-based check",
        "",
        "Judgment unit is one (age band, sex, diagnosis) triple, pooled and "
        "deduplicated across methods, so the judge never sees a "
        "method-associated grouping. Race is excluded from the judgment.",
        "",
        "The demographic rules were **not** used in curation, so this is a "
        "rule-coverage analysis rather than an in-source vs out-of-source one.",
        "",
        "| Method | Visits | Diagnoses | Judge implausible % (dx) | Rule conflict % (dx) "
        "| Judge: visits with >=1 implausible % | Rule: visits with >=1 conflict % "
        "| Judge uncertain % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, s in summary.items():
        lines.append(
            f"| {method} | {s['n_visits']} | {s['n_diagnoses']} "
            f"| {pct(s['judge_implausible_dx_rate'])} "
            f"| {pct(s['rule_conflict_dx_rate'])} "
            f"| {ci(s['judge_visit_any_implausible'])} "
            f"| {ci(s['rule_visit_any_conflict'])} "
            f"| {pct(s['judge_uncertain_dx_rate'])} |"
        )
    lines += [
        "",
        "## Instrument agreement (diagnosis level, pooled)",
        "",
        f"- Both flagged: {both}",
        f"- Judge only (missed by rules): {judge_only}",
        f"- Rules only (not flagged by judge): {rule_only}",
        f"- Neither: {neither}",
        f"- **Rule recall of judge-implausible: "
        f"{pct(agreement['rule_recall_of_judge_implausible'])}%**",
        f"- Judge recall of rule-conflict: "
        f"{pct(agreement['judge_recall_of_rule_conflict'])}%",
        "",
        f"Estimated API cost: ${cost:.3f}.",
    ]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[demographic] wrote {out_dir}")


if __name__ == "__main__":
    main()
