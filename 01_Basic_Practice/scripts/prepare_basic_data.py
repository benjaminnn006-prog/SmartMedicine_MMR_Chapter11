"""Prepare lightweight data for the basic smart medicine practice.

The original MMR archive contains raw CEL files and several large tables. This
script extracts only the small set of files needed for the basic inference
experiment:

1. Cox coefficients supplied in the LMcox.csv file.
2. TCGA expression values for the selected Cox genes.
3. Matched clinical survival labels.

The output files are intentionally small so that undergraduate students can run
the following inference experiment on a normal laptop.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZIP = Path(__file__).resolve().parents[2] / "source_archive" / "MMR.zip"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed"


def read_cox_coefficients(zip_file: zipfile.ZipFile) -> pd.DataFrame:
    cox = pd.read_csv(zip_file.open("MMR/LMcox.csv"), index_col=0)
    cox.index.name = "gene"
    cox = cox.reset_index()
    cox = cox.rename(columns={"p-value": "p_value"})
    return cox


def read_selected_expression(
    zip_file: zipfile.ZipFile,
    selected_genes: list[str],
) -> pd.DataFrame:
    """Read only selected gene rows from the large TCGA expression matrix."""
    selected = []
    with zip_file.open("MMR/AgilentG4502A_07_3.txt") as handle:
        for chunk in pd.read_csv(handle, sep="\t", chunksize=2000):
            gene_column = chunk.columns[0]
            matched = chunk[chunk[gene_column].isin(selected_genes)]
            if not matched.empty:
                selected.append(matched)

    if not selected:
        raise RuntimeError("No selected Cox genes were found in the expression matrix.")

    expr_gene_by_sample = pd.concat(selected, ignore_index=True)
    expr_gene_by_sample = expr_gene_by_sample.rename(columns={expr_gene_by_sample.columns[0]: "gene"})
    expr_sample_by_gene = expr_gene_by_sample.set_index("gene").T
    expr_sample_by_gene.index.name = "sampleID"
    expr_sample_by_gene = expr_sample_by_gene.reset_index()

    ordered_columns = ["sampleID"] + [g for g in selected_genes if g in expr_sample_by_gene.columns]
    return expr_sample_by_gene[ordered_columns]


def read_clinical_data(zip_file: zipfile.ZipFile) -> pd.DataFrame:
    usecols = [
        "sampleID",
        "OS",
        "OS.time",
        "pathologic_stage",
        "PAM50Call_RNAseq",
    ]
    clinical = pd.read_csv(zip_file.open("MMR/BRCA_clinicalMatrix.csv"), usecols=usecols)
    clinical["OS"] = pd.to_numeric(clinical["OS"], errors="coerce")
    clinical["OS.time"] = pd.to_numeric(clinical["OS.time"], errors="coerce")
    return clinical


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare basic MMR inference data.")
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP, help="Path to MMR.zip")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output folder")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    if not args.zip.exists():
        raise FileNotFoundError(f"Cannot find archive: {args.zip}")

    with zipfile.ZipFile(args.zip) as zip_file:
        cox = read_cox_coefficients(zip_file)
        selected_genes = cox["gene"].tolist()
        expression = read_selected_expression(zip_file, selected_genes)
        clinical = read_clinical_data(zip_file)

    dataset = expression.merge(clinical, on="sampleID", how="inner")
    dataset = dataset.dropna(subset=["OS", "OS.time"]).reset_index(drop=True)

    cox.to_csv(args.output / "cox_coefficients.csv", index=False)
    expression.to_csv(args.output / "selected_gene_expression.csv", index=False)
    dataset.to_csv(args.output / "basic_inference_input.csv", index=False)

    summary = {
        "source_archive": str(args.zip),
        "fixed_model_source": "MMR/LMcox.csv",
        "selected_genes": selected_genes,
        "matched_samples": int(dataset.shape[0]),
        "expression_features": int(len(selected_genes)),
        "observed_os_events": int(dataset["OS"].sum()),
        "censored_observations": int((dataset["OS"] == 0).sum()),
        "teaching_note": (
            "The fixed coefficients are used for inference only. "
            "No model training is performed in the basic practice."
        ),
    }
    (args.output / "data_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Prepared basic practice data:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
