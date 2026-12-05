import os
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import pyarrow.parquet as pq
import pyarrow.types as pa_types


ALL_CODES_MAPPINGS_PARQUET_PATH = Path(
    "output/artifacts/primekg"
    "all_codes_mappings.parquet"
)


def print_value_table(df: pd.DataFrame, column: str):
    counts = df[column].astype(str).value_counts(dropna=False)
    total = int(counts.sum())
    summary_df = pd.DataFrame({
        column: counts.index,
        "count": counts.values,
    })
    summary_df["percent"] = summary_df["count"] / total * 100

    print(f"[KG] {column} summary ({len(summary_df)} unique values):")
    print(summary_df.to_string(index=False, formatters={"percent": "{:.2f}%".format}))


def print_node_type_table(df: pd.DataFrame):
    node_types = pd.concat(
        [df["x_type"].astype(str), df["y_type"].astype(str)],
        ignore_index=True,
    )
    counts = node_types.value_counts(dropna=False)
    total = int(counts.sum())
    summary_df = pd.DataFrame({
        "node type": counts.index,
        "count": counts.values,
    })
    summary_df["percent"] = summary_df["count"] / total * 100

    print(f"[KG] node type summary ({len(summary_df)} unique values):")
    print(summary_df.to_string(index=False, formatters={"percent": "{:.2f}%".format}))


def print_section_header(title: str):
    print("\n" + "-" * 80)
    print(title)
    print("-" * 80)



def ensure_outdir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def normalize_treatment_relation(rel: str) -> Optional[str]:
    """
    Convert PrimeKG relation labels into a compact paper/task-specific schema.
    """
    mapping = {
        "indication": "treated_by",
        "contraindication": "contraindicated_with",
        "off-label use": "may_be_treated_by",
    }
    return mapping.get(rel)


def normalize_phenotype_relation(rel: str) -> Optional[str]:
    mapping = {
        "disease_phenotype_positive": "has_phenotype",
        "disease_phenotype_negative": "phenotype_absent",
    }
    return mapping.get(rel)


def normalize_drug_drug_relation(rel: str) -> Optional[str]:
    mapping = {
        "drug_drug": "drug_pair_relation",
    }
    return mapping.get(rel)


def normalize_disease_disease_relation(rel: str) -> str:
    """
    Keep the original PrimeKG disease-disease relation label for now.
    """
    return str(rel)


def keep_node_direction(
    df: pd.DataFrame,
    x_type: str,
    y_type: str,
    relation_values: Iterable[str],
) -> pd.DataFrame:
    return df[
        (df["x_type"] == x_type)
        & (df["y_type"] == y_type)
        & (df["relation"].isin(relation_values))
    ].copy()


def build_treatment_relations(filtered_kg_df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only disease -> drug treatment-related edges.
    """
    relation_values = {"indication", "contraindication", "off-label use"}

    treatment_df = keep_node_direction(
        filtered_kg_df,
        x_type="disease",
        y_type="drug",
        relation_values=relation_values,
    )

    treatment_df["task_relation"] = treatment_df["relation"].map(normalize_treatment_relation)

    # Keep the columns most useful for later mapping/evaluation
    treatment_df = treatment_df[
        [
            "relation",
            "display_relation",
            "task_relation",
            "x_index",
            "x_id",
            "x_type",
            "x_name",
            "x_source",
            "y_index",
            "y_id",
            "y_type",
            "y_name",
            "y_source",
        ]
    ].copy()

    return treatment_df


def build_phenotype_relations(filtered_kg_df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only disease -> phenotype edges.
    """
    relation_values = {
        "disease_phenotype_positive",
        "disease_phenotype_negative",
    }

    phenotype_df = keep_node_direction(
        filtered_kg_df,
        x_type="disease",
        y_type="effect/phenotype",
        relation_values=relation_values,
    )

    phenotype_df["task_relation"] = phenotype_df["relation"].map(normalize_phenotype_relation)

    phenotype_df = phenotype_df[
        [
            "relation",
            "display_relation",
            "task_relation",
            "x_index",
            "x_id",
            "x_type",
            "x_name",
            "x_source",
            "y_index",
            "y_id",
            "y_type",
            "y_name",
            "y_source",
        ]
    ].copy()

    return phenotype_df


def build_drug_drug_relations(filtered_kg_df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep drug-drug edges separately as an optional/secondary resource.
    """
    drug_drug_df = keep_node_direction(
        filtered_kg_df,
        x_type="drug",
        y_type="drug",
        relation_values={"drug_drug"},
    )

    drug_drug_df["task_relation"] = drug_drug_df["relation"].map(normalize_drug_drug_relation)

    drug_drug_df = drug_drug_df[
        [
            "relation",
            "display_relation",
            "task_relation",
            "x_index",
            "x_id",
            "x_type",
            "x_name",
            "x_source",
            "y_index",
            "y_id",
            "y_type",
            "y_name",
            "y_source",
        ]
    ].copy()

    return drug_drug_df


def build_disease_disease_relations(filtered_kg_df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep disease-disease edges as a separate library for later analysis.
    """
    disease_disease_df = filtered_kg_df[
        (filtered_kg_df["x_type"] == "disease")
        & (filtered_kg_df["y_type"] == "disease")
    ].copy()

    disease_disease_df["task_relation"] = disease_disease_df["relation"].map(
        normalize_disease_disease_relation
    )

    disease_disease_df = disease_disease_df[
        [
            "relation",
            "display_relation",
            "task_relation",
            "x_index",
            "x_id",
            "x_type",
            "x_name",
            "x_source",
            "y_index",
            "y_id",
            "y_type",
            "y_name",
            "y_source",
        ]
    ].copy()

    return disease_disease_df


def load_kg(kg_csv_path: str, outdir: str = "output/artifacts/primekg"):
    ensure_outdir(outdir)

    kg_df = pd.read_csv(kg_csv_path, low_memory=False)

    print_section_header("FULL KG")
    print_value_table(kg_df, "relation")
    print_value_table(kg_df, "display_relation")
    print_node_type_table(kg_df)

    target_node_types = {"drug", "disease", "effect/phenotype"}

    filtered_kg_df = kg_df[
        kg_df["x_type"].isin(target_node_types)
        & kg_df["y_type"].isin(target_node_types)
    ].copy()

    print_section_header("FILTERED KG: DRUG / DISEASE / PHENOTYPE")
    print(f"[KG] Filtered drug/disease/phenotype edges: {len(filtered_kg_df)}")
    print_value_table(filtered_kg_df, "relation")
    print_value_table(filtered_kg_df, "display_relation")
    print_node_type_table(filtered_kg_df)

    filtered_path = os.path.join(outdir, "primekg_drug_disease_phenotype.csv")
    filtered_kg_df.to_csv(filtered_path, index=False)
    print(f"[KG] Saved filtered KG -> {filtered_path}")

    # ------------------------------------------------------------------
    # 1) Treatment relation library: disease -> drug
    # ------------------------------------------------------------------
    treatment_df = build_treatment_relations(filtered_kg_df)

    print_section_header("TREATMENT RELATION LIBRARY: DISEASE -> DRUG")
    print(f"[KG] Treatment edges: {len(treatment_df)}")
    print_value_table(treatment_df, "relation")
    print_value_table(treatment_df, "task_relation")
    print_node_type_table(treatment_df)

    treatment_path = os.path.join(outdir, "primekg_disease_drug_relations.csv")
    treatment_df.to_csv(treatment_path, index=False)
    print(f"[KG] Saved treatment relations -> {treatment_path}")

    # ------------------------------------------------------------------
    # 2) Phenotype relation library: disease -> phenotype
    # ------------------------------------------------------------------
    phenotype_df = build_phenotype_relations(filtered_kg_df)

    print_section_header("PHENOTYPE RELATION LIBRARY: DISEASE -> PHENOTYPE")
    print(f"[KG] Phenotype edges: {len(phenotype_df)}")
    print_value_table(phenotype_df, "relation")
    print_value_table(phenotype_df, "task_relation")
    print_node_type_table(phenotype_df)

    phenotype_path = os.path.join(outdir, "primekg_disease_phenotype_relations.csv")
    phenotype_df.to_csv(phenotype_path, index=False)
    print(f"[KG] Saved phenotype relations -> {phenotype_path}")

    # ------------------------------------------------------------------
    # 3) Disease-disease relation library
    # ------------------------------------------------------------------
    disease_disease_df = build_disease_disease_relations(filtered_kg_df)

    print_section_header("DISEASE-DISEASE RELATION LIBRARY")
    print(f"[KG] Disease-disease edges: {len(disease_disease_df)}")
    if len(disease_disease_df):
        print_value_table(disease_disease_df, "relation")
        print_value_table(disease_disease_df, "display_relation")
        print_node_type_table(disease_disease_df)

    disease_disease_path = os.path.join(outdir, "primekg_disease_disease_relations.csv")
    disease_disease_df.to_csv(disease_disease_path, index=False)
    print(f"[KG] Saved disease-disease relations -> {disease_disease_path}")

    # ------------------------------------------------------------------
    # 4) Optional drug-drug library
    # ------------------------------------------------------------------
    drug_drug_df = build_drug_drug_relations(filtered_kg_df)

    print_section_header("OPTIONAL DRUG-DRUG RELATION LIBRARY")
    print(f"[KG] Drug-drug edges: {len(drug_drug_df)}")
    print_value_table(drug_drug_df, "relation")
    print_value_table(drug_drug_df, "display_relation")
    print_node_type_table(drug_drug_df)

    drug_drug_path = os.path.join(outdir, "primekg_drug_drug_relations.csv")
    drug_drug_df.to_csv(drug_drug_path, index=False)
    print(f"[KG] Saved drug-drug relations -> {drug_drug_path}")


if __name__ == "__main__":
    load_kg("output/artifacts/primekg/kg.csv")
