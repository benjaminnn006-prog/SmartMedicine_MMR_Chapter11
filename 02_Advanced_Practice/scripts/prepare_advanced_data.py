"""Prepare the lightweight dataset for the advanced smart medicine practice.

The supplied MMR archive contains nine functional-enrichment tables produced
from aggressive and non-aggressive breast-cancer co-expression modules. This
script extracts the genes reported in those tables, matches their TCGA
expression values, and joins the PAM50 subtype labels.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZIP = Path(__file__).resolve().parents[2] / "source_archive" / "MMR.zip"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed"
EXPRESSION_FILE = "MMR/AgilentG4502A_07_3.txt"
CLINICAL_FILE = "MMR/BRCA_clinicalMatrix.csv"


def module_table_names(zip_file: zipfile.ZipFile) -> list[str]:
    """Return the nine enrichment tables without relying on locale encoding."""
    names = [
        name
        for name in zip_file.namelist()
        if name.endswith(".txt") and name != EXPRESSION_FILE
    ]
    if len(names) != 9:
        raise RuntimeError(f"Expected nine module tables, but found {len(names)}.")
    return sorted(names)


def extract_candidate_genes(
    zip_file: zipfile.ZipFile,
) -> tuple[list[str], pd.DataFrame]:
    sources: dict[str, set[str]] = defaultdict(set)
    for table_name in module_table_names(zip_file):
        table = pd.read_csv(zip_file.open(table_name), sep="\t")
        if "Genes" not in table.columns:
            raise ValueError(f"The Genes column is missing from {table_name}.")
        module_name = Path(table_name).stem
        for value in table["Genes"].dropna().astype(str):
            for gene in value.split(","):
                clean_gene = gene.strip()
                if clean_gene:
                    sources[clean_gene].add(module_name)

    candidate_table = pd.DataFrame(
        {
            "gene": sorted(sources),
            "source_module_count": [len(sources[gene]) for gene in sorted(sources)],
            "source_modules": ["; ".join(sorted(sources[gene])) for gene in sorted(sources)],
        }
    )
    return candidate_table["gene"].tolist(), candidate_table


def read_candidate_expression(
    zip_file: zipfile.ZipFile,
    candidate_genes: set[str],
) -> pd.DataFrame:
    selected_chunks = []
    with zip_file.open(EXPRESSION_FILE) as handle:
        for chunk in pd.read_csv(handle, sep="\t", chunksize=2000):
            gene_column = chunk.columns[0]
            matched = chunk[chunk[gene_column].astype(str).isin(candidate_genes)]
            if not matched.empty:
                selected_chunks.append(matched)

    if not selected_chunks:
        raise RuntimeError("No candidate genes were found in the expression matrix.")

    gene_by_sample = pd.concat(selected_chunks, ignore_index=True)
    gene_column = gene_by_sample.columns[0]
    gene_by_sample = (
        gene_by_sample.groupby(gene_column, as_index=False)
        .mean(numeric_only=True)
        .rename(columns={gene_column: "gene"})
    )
    sample_by_gene = gene_by_sample.set_index("gene").T
    sample_by_gene.index.name = "sampleID"
    return sample_by_gene.reset_index()


def read_pam50_labels(zip_file: zipfile.ZipFile) -> pd.DataFrame:
    labels = pd.read_csv(
        zip_file.open(CLINICAL_FILE),
        usecols=["sampleID", "PAM50Call_RNAseq"],
    )
    labels = labels.dropna(subset=["PAM50Call_RNAseq"]).copy()
    labels["target"] = (labels["PAM50Call_RNAseq"] == "Basal").astype(int)
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the advanced MMR data.")
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP, help="Path to MMR.zip")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output folder")
    args = parser.parse_args()

    if not args.zip.is_file():
        raise FileNotFoundError(f"Cannot find archive: {args.zip}")
    args.output.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.zip) as zip_file:
        candidate_genes, candidate_table = extract_candidate_genes(zip_file)
        expression = read_candidate_expression(zip_file, set(candidate_genes))
        labels = read_pam50_labels(zip_file)

    dataset = expression.merge(labels, on="sampleID", how="inner")
    matched_samples_before_filter = len(dataset)

    # TCGA sample-type code 01 denotes a primary solid tumor. Restricting the
    # teaching task to this type removes adjacent normal and metastatic samples.
    dataset = dataset[dataset["sampleID"].str.slice(13, 15).eq("01")].copy()
    feature_columns = [
        column
        for column in expression.columns
        if column != "sampleID" and column in dataset.columns
    ]
    dataset = dataset.dropna(subset=feature_columns + ["target"]).reset_index(drop=True)
    patient_ids = dataset["sampleID"].str.slice(0, 12)
    if patient_ids.duplicated().any():
        raise ValueError("Primary-tumor data contain repeated patient identifiers.")

    candidate_table.to_csv(args.output / "module_candidate_genes.csv", index=False)
    dataset.to_csv(args.output / "advanced_subtype_dataset.csv", index=False)

    subtype_counts = {
        str(key): int(value)
        for key, value in dataset["PAM50Call_RNAseq"].value_counts().items()
    }
    summary = {
        "source_archive": str(args.zip),
        "module_enrichment_tables": 9,
        "module_candidate_genes": int(len(candidate_genes)),
        "matched_expression_genes": int(len(feature_columns)),
        "matched_samples_before_sample_type_filter": int(matched_samples_before_filter),
        "included_sample_type": "TCGA primary solid tumor (sample-type code 01)",
        "matched_samples": int(len(dataset)),
        "unique_patients": int(patient_ids.nunique()),
        "basal_samples": int(dataset["target"].sum()),
        "other_subtype_samples": int((dataset["target"] == 0).sum()),
        "pam50_subtype_counts": subtype_counts,
        "target_definition": (
            "Basal PAM50 subtype versus other PAM50 subtypes among primary tumors"
        ),
        "teaching_scope": (
            "Candidate genes are extracted from the supplied module enrichment "
            "tables; raw CEL files are not reprocessed in this lightweight practice."
        ),
    }
    (args.output / "data_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Prepared advanced-practice data:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
