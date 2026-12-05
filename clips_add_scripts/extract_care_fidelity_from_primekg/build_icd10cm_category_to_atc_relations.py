import argparse
import json
from pathlib import Path

import pandas as pd


DEFAULT_DISEASE_MAPPING_CSV = "output/artifacts/primekg/icd10cm_category_to_primekg_disease_high_confidence.csv"
DEFAULT_DRUG_MAPPING_CSV = "output/artifacts/primekg/atc_to_primekg_drug_high_confidence.csv"
DEFAULT_PRIMEKG_RELATIONS_CSV = "output/artifacts/primekg/primekg_disease_drug_relations.csv"
DEFAULT_OUTPUT_JSON = "output/artifacts/primekg/icd10cm_category_to_atc_relations.json"

RELATION_BUCKETS = [
    "treated_by",
    "contraindicated_with",
    "may_be_treated_by",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build direct ICD10CM category to ATC relations by joining high-confidence PrimeKG disease and drug mappings."
    )
    parser.add_argument("--disease_mapping_csv", default=DEFAULT_DISEASE_MAPPING_CSV)
    parser.add_argument("--drug_mapping_csv", default=DEFAULT_DRUG_MAPPING_CSV)
    parser.add_argument("--primekg_relations_csv", default=DEFAULT_PRIMEKG_RELATIONS_CSV)
    parser.add_argument("--output_json", default=DEFAULT_OUTPUT_JSON)
    return parser.parse_args()


def ensure_parent_dir(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def load_high_confidence_disease_mappings(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        usecols=[
            "category_code",
            "category_description",
            "primekg_disease_id",
            "primekg_disease_name",
            "confidence",
        ],
    ).copy()
    df = df[df["confidence"] == "high"].copy()
    df["category_code"] = df["category_code"].astype(str)
    df["primekg_disease_id"] = df["primekg_disease_id"].astype(str)

    duplicates = df[df.duplicated(subset=["category_code"], keep=False)]
    if not duplicates.empty:
        raise ValueError(
            "Expected one high-confidence PrimeKG disease mapping per ICD10CM category. "
            f"Found duplicates for: {sorted(duplicates['category_code'].unique().tolist())[:10]}"
        )

    return df.sort_values("category_code").reset_index(drop=True)


def load_high_confidence_drug_mappings(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        usecols=[
            "concept_code",
            "concept_label",
            "primekg_drug_id",
            "primekg_drug_name",
            "confidence",
        ],
    ).copy()
    df = df[df["confidence"] == "high"].copy()
    df["concept_code"] = df["concept_code"].astype(str)
    df["primekg_drug_id"] = df["primekg_drug_id"].astype(str)

    duplicates = df[df.duplicated(subset=["concept_code"], keep=False)]
    if not duplicates.empty:
        raise ValueError(
            "Expected one high-confidence PrimeKG drug mapping per ATC code. "
            f"Found duplicates for: {sorted(duplicates['concept_code'].unique().tolist())[:10]}"
        )

    return df.sort_values("concept_code").reset_index(drop=True)


def load_primekg_relations(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        usecols=["task_relation", "x_id", "y_id"],
    ).copy()
    df["x_id"] = df["x_id"].astype(str)
    df["y_id"] = df["y_id"].astype(str)
    df = df[df["task_relation"].isin(RELATION_BUCKETS)].copy()
    return df.drop_duplicates().reset_index(drop=True)


def build_flat_bridge(
    disease_mapping_df: pd.DataFrame,
    drug_mapping_df: pd.DataFrame,
    relations_df: pd.DataFrame,
) -> pd.DataFrame:
    bridge_df = relations_df.merge(
        disease_mapping_df[
            ["category_code", "category_description", "primekg_disease_id", "primekg_disease_name"]
        ],
        left_on="x_id",
        right_on="primekg_disease_id",
        how="inner",
    )
    bridge_df = bridge_df.merge(
        drug_mapping_df[
            ["concept_code", "concept_label", "primekg_drug_id", "primekg_drug_name"]
        ],
        left_on="y_id",
        right_on="primekg_drug_id",
        how="inner",
    )

    unknown_relations = sorted(set(bridge_df["task_relation"]) - set(RELATION_BUCKETS))
    if unknown_relations:
        raise ValueError(f"Unexpected relation labels after join: {unknown_relations}")

    bridge_df = bridge_df[
        [
            "category_code",
            "category_description",
            "primekg_disease_id",
            "primekg_disease_name",
            "task_relation",
            "concept_code",
            "concept_label",
            "primekg_drug_id",
            "primekg_drug_name",
        ]
    ].drop_duplicates()

    return bridge_df.sort_values(
        ["category_code", "task_relation", "concept_code", "primekg_drug_id"]
    ).reset_index(drop=True)


def build_relation_json(
    disease_mapping_df: pd.DataFrame,
    bridge_df: pd.DataFrame,
) -> dict[str, dict]:
    relation_index: dict[str, dict] = {}

    for disease_row in disease_mapping_df.itertuples(index=False):
        relation_index[disease_row.category_code] = {
            "description": disease_row.category_description,
            "primekg_disease_name": disease_row.primekg_disease_name,
            "treated_by": [],
            "contraindicated_with": [],
            "may_be_treated_by": [],
        }

    for row in bridge_df.itertuples(index=False):
        relation_index[row.category_code][row.task_relation].append(
            {
                "atc_code": row.concept_code,
                "atc_label": row.concept_label,
                "drugbank_id": row.primekg_drug_id,
                "drugbank_name": row.primekg_drug_name,
            }
        )

    return relation_index


def main() -> None:
    args = parse_args()

    disease_mapping_df = load_high_confidence_disease_mappings(args.disease_mapping_csv)
    drug_mapping_df = load_high_confidence_drug_mappings(args.drug_mapping_csv)
    relations_df = load_primekg_relations(args.primekg_relations_csv)
    bridge_df = build_flat_bridge(disease_mapping_df, drug_mapping_df, relations_df)
    relation_json = build_relation_json(disease_mapping_df, bridge_df)

    ensure_parent_dir(args.output_json)
    with open(args.output_json, "w") as f:
        json.dump(relation_json, f, indent=2)

    categories_with_any_relation = sum(
        1
        for value in relation_json.values()
        if value["treated_by"] or value["contraindicated_with"] or value["may_be_treated_by"]
    )

    print(f"High-confidence ICD10CM disease mappings: {len(disease_mapping_df):,}")
    print(f"High-confidence ATC drug mappings: {len(drug_mapping_df):,}")
    print(f"PrimeKG disease-drug relations: {len(relations_df):,}")
    print(f"Bridged ICD10CM-to-ATC relation rows: {len(bridge_df):,}")
    print(f"ICD10CM categories with at least one mapped ATC relation: {categories_with_any_relation:,}")
    print(f"Saved JSON -> {args.output_json}")


if __name__ == "__main__":
    main()
