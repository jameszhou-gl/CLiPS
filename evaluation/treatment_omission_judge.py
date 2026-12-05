#!/usr/bin/env python
"""Aggregate blinded treatment-omission verdicts per method.

Makes no API calls. Reads the omission judge's per-diagnosis verdicts and
computes, per visit i:

* ``warrants_rate_i``  = #{warrants_treatment == yes} / |D_i|
    what fraction of generated diagnoses would ordinarily be treated at all;
    a characteristic of the codes a method emits, not of its prescribing.
* ``omission_i``       = #{warrants and not treated} / #{warrants}
    the primary endpoint. Restricting the denominator to treatment-warranting
    diagnoses mirrors the PrimeKG evaluator, which divides by categories
    carrying a ``treated_by`` edge, so in-source and out-of-source omission
    remain comparable. Without that restriction the metric would largely
    measure how many administrative and history codes a method generates.

Visits with no treatment-warranting diagnosis are excluded from the omission
mean and reported separately.

Usage:
    python -m evaluation.treatment_omission_judge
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
    PROJECT_ROOT / "more_experiments" / "diagnosis_treatment_coherence" / "runs" / "main"
)
DEFAULT_RESULTS = (
    "omission_deepseek_setA.jsonl",
    "omission_deepseek_setB.jsonl",
)
ORDER = (
    "real",
    "clips",
    "coogee_audited",
    "coogee_raw",
    "ethos",
    "clips_sft_no_demo_mask",
)
NAMES = {
    "real": "Real (reference)", "clips": "CLiPS",
    "coogee_audited": "Coogee (audited)", "coogee_raw": "Coogee (raw)",
    "ethos": "ETHOS",
    "clips_sft_no_demo_mask": "CLiPS w/o demo. mask",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def bootstrap_ci(
    values: list[float], iterations: int, rng: np.random.Generator
) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    if a.size < 2:
        m = float(a.mean()) if a.size else float("nan")
        return {"mean": m, "ci95_low": m, "ci95_high": m, "n": int(a.size)}
    b = rng.choice(a, size=(iterations, a.size), replace=True).mean(axis=1)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return {"mean": float(a.mean()), "ci95_low": float(lo),
            "ci95_high": float(hi), "n": int(a.size)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run_dir", default=str(DEFAULT_RUN_DIR))
    p.add_argument("--results", action="append", default=None,
                   help="Repeatable. Defaults to the two DeepSeek omission files.")
    p.add_argument("--bootstrap_iters", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--out_dir", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    paths = [Path(r) for r in (args.results or [run_dir / n for n in DEFAULT_RESULTS])]
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "omission_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    mapping = {
        r["case_id"]: r
        for r in json.load(open(run_dir / "private_mapping.json", encoding="utf-8"))["cases"]
    }

    per_visit: list[dict[str, Any]] = []
    n_rows = 0
    cost = 0.0
    status = collections.Counter()
    for path in paths:
        for row in load_jsonl(path):
            n_rows += 1
            status[row.get("status")] += 1
            cost += float(row.get("estimated_cost_usd") or 0.0)
            if row.get("status") != "ok":
                continue
            info = mapping.get(row["case_id"])
            if info is None:
                continue
            n = w = covered = omitted = unc_warranted = unc_any = 0
            for a in row["assessment"]["assessments"]:
                n += 1
                warrants, treated = a["warrants_treatment"], a["treated"]
                if warrants == "yes":
                    w += 1
                    if treated == "yes":
                        covered += 1
                    elif treated == "no":
                        omitted += 1
                    else:
                        unc_warranted += 1
                if "uncertain" in (warrants, treated):
                    unc_any += 1
            if not n:
                continue
            # Coverage, omission and treated-uncertainty partition the
            # treatment-warranting diagnoses exactly, so coverage is redundant
            # with omission and only one belongs in a results table. Both are
            # stored; zero_coverage is the severe failure mode -- a visit where
            # no warranted diagnosis received any treatment.
            per_visit.append({
                "case_id": row["case_id"], "source_id": info["source_id"],
                "n_diagnoses": n, "n_warrants": w,
                "n_covered": covered, "n_omitted": omitted,
                "warrants_rate": w / n,
                "uncertain_rate_all_diagnoses": unc_any / n,
                "coverage": (covered / w) if w else None,
                "omission": (omitted / w) if w else None,
                "uncertain_rate_warranted": (unc_warranted / w) if w else None,
                "zero_coverage": (covered == 0) if w else None,
            })

    rng = np.random.default_rng(args.seed)
    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in per_visit:
        grouped[r["source_id"]].append(r)

    summary: dict[str, Any] = {}
    print("TREATMENT OMISSION (independent judge, DeepSeek v4-pro, temperature 0)\n")
    print(f"{'method':18s} {'visits':>6s} {'dx':>6s} {'warrants%':>9s} "
          f"{'OMISSION %':>20s} {'zero-cov visits%':>18s} {'unc(warr)%':>7s}")
    for s in ORDER:
        rows = grouped.get(s, [])
        if not rows:
            continue
        elig = [r for r in rows if r["omission"] is not None]
        om = bootstrap_ci([r["omission"] for r in elig], args.bootstrap_iters, rng)
        cov = bootstrap_ci([r["coverage"] for r in elig], args.bootstrap_iters, rng)
        wr = bootstrap_ci([r["warrants_rate"] for r in rows], args.bootstrap_iters, rng)
        zc = bootstrap_ci([float(r["zero_coverage"]) for r in elig],
                          args.bootstrap_iters, rng)
        unw = bootstrap_ci([r["uncertain_rate_warranted"] for r in elig],
                           args.bootstrap_iters, rng)
        un = bootstrap_ci([r["uncertain_rate_all_diagnoses"] for r in rows],
                          args.bootstrap_iters, rng)
        summary[s] = {
            "n_visits": len(rows), "n_omission_eligible_visits": len(elig),
            "n_diagnoses": sum(r["n_diagnoses"] for r in rows),
            "n_warrants": sum(r["n_warrants"] for r in rows),
            "omission": om, "coverage": cov, "warrants_rate": wr,
            "zero_coverage_visit_rate": zc,
            "uncertain_rate_warranted": unw,
            "uncertain_rate_all_diagnoses": un,
            "partition_check": round(
                cov["mean"] + om["mean"] + unw["mean"], 6),
        }
        print(f"{NAMES[s]:18s} {len(rows):6d} {sum(r['n_diagnoses'] for r in rows):6d} "
              f"{wr['mean']*100:8.1f} "
              f"{om['mean']*100:7.1f} [{om['ci95_low']*100:5.1f},{om['ci95_high']*100:5.1f}] "
              f"{zc['mean']*100:6.1f} [{zc['ci95_low']*100:4.1f},{zc['ci95_high']*100:4.1f}] "
              f"{unw['mean']*100:6.2f}")

    print("\npairwise vs CLiPS (bootstrap 95% CI of the difference in omission):")
    base = [r["omission"] for r in grouped["clips"] if r["omission"] is not None]
    if not base:
        print("  unavailable (the supplied results contain no CLiPS reference)")
    else:
        for s in ORDER:
            if s == "clips" or s not in grouped:
                continue
            other = [r["omission"] for r in grouped[s] if r["omission"] is not None]
            x, y = np.array(base), np.array(other)
            d = np.array([
                rng.choice(x, x.size, True).mean()
                - rng.choice(y, y.size, True).mean()
                for _ in range(args.bootstrap_iters // 2)
            ]) * 100
            lo, hi = np.quantile(d, [0.025, 0.975])
            sig = "SIGNIFICANT" if (lo > 0 or hi < 0) else "not significant"
            print(
                f"  CLiPS - {NAMES[s]:18s} {d.mean():+6.1f} "
                f"[{lo:+6.1f},{hi:+6.1f}]  {sig}"
            )

    payload = {
        "endpoint": "omission = #{warrants and not treated} / #{warrants}",
        "denominator_note": (
            "Restricted to treatment-warranting diagnoses, mirroring the PrimeKG "
            "evaluator's treatable-category denominator."
        ),
        "n_result_rows": n_rows, "statuses": dict(status),
        "estimated_api_cost_usd": cost,
        "methods": summary,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as h:
        json.dump(payload, h, indent=2)
    print(f"\nresult rows {n_rows} {dict(status)} | est cost ${cost:.2f}")
    print(f"wrote {out_dir/'summary.json'}")


if __name__ == "__main__":
    main()
