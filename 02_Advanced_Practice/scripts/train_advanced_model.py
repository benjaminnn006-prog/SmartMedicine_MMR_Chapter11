"""Select co-expression features and train the advanced classification model.

Feature selection and hyperparameter selection are restricted to the training
and validation subsets. The test subset is assigned here but is not used to fit
features, tune hyperparameters, or report performance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "advanced_subtype_dataset.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
DEFAULT_SEED = 2026
DEFAULT_VARIANCE_FEATURES = 150
DEFAULT_SELECTED_FEATURES = 20
DEFAULT_CORRELATION_THRESHOLD = 0.60
DEFAULT_C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]


def validate_dataset(data: pd.DataFrame) -> list[str]:
    required = {"sampleID", "PAM50Call_RNAseq", "target"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if data["sampleID"].duplicated().any():
        raise ValueError("Sample identifiers must be unique.")
    patient_ids = data["sampleID"].str.slice(0, 12)
    if patient_ids.duplicated().any():
        raise ValueError(
            "Patient identifiers must be unique so that one patient cannot "
            "appear in multiple data subsets."
        )
    if not data["sampleID"].str.slice(13, 15).eq("01").all():
        raise ValueError("Only TCGA primary solid tumor samples are allowed.")
    if not set(data["target"].astype(int).unique()).issubset({0, 1}):
        raise ValueError("The target column must contain only zero and one.")
    genes = [
        column
        for column in data.columns
        if column not in {"sampleID", "PAM50Call_RNAseq", "target"}
    ]
    if data[genes].isna().any().any():
        raise ValueError("Gene-expression values cannot contain missing data.")
    return genes


def create_split_assignments(data: pd.DataFrame, seed: int) -> pd.DataFrame:
    indices = np.arange(len(data))
    train_validation, test = train_test_split(
        indices,
        test_size=0.20,
        random_state=seed,
        stratify=data["target"],
    )
    train, validation = train_test_split(
        train_validation,
        test_size=0.25,
        random_state=seed,
        stratify=data.loc[train_validation, "target"],
    )

    split_by_index = {}
    split_by_index.update({int(index): "train" for index in train})
    split_by_index.update({int(index): "validation" for index in validation})
    split_by_index.update({int(index): "test" for index in test})
    assignments = data[["sampleID", "PAM50Call_RNAseq", "target"]].copy()
    assignments["split"] = [split_by_index[index] for index in range(len(data))]
    return assignments


def training_feature_selection(
    train_data: pd.DataFrame,
    genes: list[str],
    variance_feature_count: int,
    selected_feature_count: int,
    correlation_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    variances = train_data[genes].var().sort_values(ascending=False)
    top_variance_genes = variances.head(min(variance_feature_count, len(variances))).index.tolist()

    selection_scaler = StandardScaler()
    standardized = selection_scaler.fit_transform(train_data[top_variance_genes])
    correlation = np.nan_to_num(np.corrcoef(standardized, rowvar=False))
    adjacency = np.abs(correlation) >= correlation_threshold
    np.fill_diagonal(adjacency, False)
    degree = adjacency.sum(axis=0).astype(int)

    target = train_data["target"].to_numpy(dtype=int)
    class_effect = np.abs(
        standardized[target == 1].mean(axis=0)
        - standardized[target == 0].mean(axis=0)
    )
    degree_percentile = rankdata(degree, method="average") / len(degree)
    effect_percentile = rankdata(class_effect, method="average") / len(class_effect)
    combined_score = 0.5 * degree_percentile + 0.5 * effect_percentile

    feature_table = pd.DataFrame(
        {
            "gene": top_variance_genes,
            "expression_variance": [float(variances[gene]) for gene in top_variance_genes],
            "network_degree": degree,
            "class_effect": class_effect,
            "degree_percentile": degree_percentile,
            "effect_percentile": effect_percentile,
            "combined_score": combined_score,
        }
    ).sort_values("combined_score", ascending=False)

    network_genes = feature_table.head(selected_feature_count)["gene"].tolist()
    variance_genes = top_variance_genes[:selected_feature_count]
    feature_table["selected_by_network"] = feature_table["gene"].isin(network_genes)
    feature_table["selected_by_variance"] = feature_table["gene"].isin(variance_genes)

    edge_rows = []
    for left_index in range(len(top_variance_genes) - 1):
        for right_index in range(left_index + 1, len(top_variance_genes)):
            if adjacency[left_index, right_index]:
                edge_rows.append(
                    {
                        "source": top_variance_genes[left_index],
                        "target": top_variance_genes[right_index],
                        "correlation": float(correlation[left_index, right_index]),
                        "absolute_correlation": float(abs(correlation[left_index, right_index])),
                    }
                )
    edge_table = pd.DataFrame(
        edge_rows,
        columns=["source", "target", "correlation", "absolute_correlation"],
    )
    return feature_table, edge_table, network_genes, variance_genes


def tune_logistic_model(
    train_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    genes: list[str],
    c_grid: list[float],
    seed: int,
    model_name: str,
) -> tuple[float, pd.DataFrame]:
    scaler = StandardScaler().fit(train_data[genes])
    train_features = scaler.transform(train_data[genes])
    validation_features = scaler.transform(validation_data[genes])
    records = []

    for c_value in c_grid:
        model = LogisticRegression(
            C=c_value,
            class_weight="balanced",
            solver="liblinear",
            max_iter=2000,
            random_state=seed,
        )
        model.fit(train_features, train_data["target"])
        probability = model.predict_proba(validation_features)[:, 1]
        records.append(
            {
                "model": model_name,
                "C": c_value,
                "validation_roc_auc": float(
                    roc_auc_score(validation_data["target"], probability)
                ),
            }
        )

    tuning = pd.DataFrame(records)
    best_row = tuning.sort_values(
        ["validation_roc_auc", "C"],
        ascending=[False, True],
    ).iloc[0]
    return float(best_row["C"]), tuning


def fit_final_model(
    development_data: pd.DataFrame,
    genes: list[str],
    best_c: float,
    seed: int,
    model_name: str,
    selection_parameters: dict[str, float | int],
) -> dict:
    scaler = StandardScaler().fit(development_data[genes])
    model = LogisticRegression(
        C=best_c,
        class_weight="balanced",
        solver="liblinear",
        max_iter=2000,
        random_state=seed,
    )
    model.fit(scaler.transform(development_data[genes]), development_data["target"])
    return {
        "model_name": model_name,
        "target_definition": (
            "Basal PAM50 subtype versus other PAM50 subtypes among primary tumors"
        ),
        "positive_class": "Basal",
        "selected_genes": genes,
        "scaler": scaler,
        "classifier": model,
        "probability_threshold": 0.5,
        "best_C": best_c,
        "random_seed": seed,
        "selection_parameters": selection_parameters,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the advanced MMR model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--tables", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--variance-features", type=int, default=DEFAULT_VARIANCE_FEATURES)
    parser.add_argument("--selected-features", type=int, default=DEFAULT_SELECTED_FEATURES)
    parser.add_argument(
        "--correlation-threshold",
        type=float,
        default=DEFAULT_CORRELATION_THRESHOLD,
    )
    args = parser.parse_args()

    args.models.mkdir(parents=True, exist_ok=True)
    args.tables.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.data)
    genes = validate_dataset(data)

    assignments = create_split_assignments(data, args.seed)
    split_data = data.merge(assignments[["sampleID", "split"]], on="sampleID")
    train_data = split_data[split_data["split"] == "train"].copy()
    validation_data = split_data[split_data["split"] == "validation"].copy()
    development_data = split_data[split_data["split"].isin(["train", "validation"])].copy()

    feature_table, edge_table, network_genes, variance_genes = training_feature_selection(
        train_data=train_data,
        genes=genes,
        variance_feature_count=args.variance_features,
        selected_feature_count=args.selected_features,
        correlation_threshold=args.correlation_threshold,
    )

    network_c, network_tuning = tune_logistic_model(
        train_data,
        validation_data,
        network_genes,
        DEFAULT_C_GRID,
        args.seed,
        "Network-informed model",
    )
    baseline_c, baseline_tuning = tune_logistic_model(
        train_data,
        validation_data,
        variance_genes,
        DEFAULT_C_GRID,
        args.seed,
        "Variance baseline",
    )

    selection_parameters = {
        "variance_feature_count": args.variance_features,
        "selected_feature_count": args.selected_features,
        "absolute_correlation_threshold": args.correlation_threshold,
        "degree_weight": 0.5,
        "class_effect_weight": 0.5,
    }
    network_artifact = fit_final_model(
        development_data,
        network_genes,
        network_c,
        args.seed,
        "Network-informed model",
        selection_parameters,
    )
    baseline_artifact = fit_final_model(
        development_data,
        variance_genes,
        baseline_c,
        args.seed,
        "Variance baseline",
        {
            "selected_feature_count": args.selected_features,
            "selection_rule": "highest expression variance in the training set",
        },
    )

    joblib.dump(network_artifact, args.models / "network_logistic_model.joblib")
    joblib.dump(baseline_artifact, args.models / "variance_baseline_model.joblib")
    assignments.to_csv(args.tables / "split_assignments.csv", index=False)
    feature_table.to_csv(args.tables / "feature_selection.csv", index=False)
    edge_table.to_csv(args.tables / "coexpression_edges.csv", index=False)
    pd.concat([network_tuning, baseline_tuning], ignore_index=True).to_csv(
        args.tables / "validation_tuning.csv",
        index=False,
    )

    split_summary = (
        assignments.groupby("split", sort=False)["target"]
        .agg(sample_count="size", basal_count="sum")
        .reset_index()
    )
    split_summary["other_subtype_count"] = (
        split_summary["sample_count"] - split_summary["basal_count"]
    )
    split_summary.to_csv(args.tables / "split_summary.csv", index=False)

    metadata = {
        "random_seed": args.seed,
        "data_split": (
            "Primary tumors from unique patients; 60% train, 20% validation, "
            "20% test with class stratification"
        ),
        "patient_level_overlap_allowed": False,
        "test_set_used_during_training": False,
        "network_model_best_C": network_c,
        "baseline_model_best_C": baseline_c,
        "network_selected_genes": network_genes,
        "baseline_selected_genes": variance_genes,
        "selection_parameters": selection_parameters,
        "training_samples": int(len(train_data)),
        "validation_samples": int(len(validation_data)),
        "test_samples_reserved": int((assignments["split"] == "test").sum()),
    }
    (args.models / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Advanced model training finished.")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
