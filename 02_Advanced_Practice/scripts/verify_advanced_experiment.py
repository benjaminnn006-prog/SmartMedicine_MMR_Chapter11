"""Verify data boundaries, saved-model inference, and generated outputs."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"


def require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"Missing or empty output: {path}")


def main() -> None:
    expected_files = [
        DATA_DIR / "advanced_subtype_dataset.csv",
        DATA_DIR / "module_candidate_genes.csv",
        DATA_DIR / "data_summary.json",
        MODEL_DIR / "network_logistic_model.joblib",
        MODEL_DIR / "variance_baseline_model.joblib",
        MODEL_DIR / "model_metadata.json",
        TABLE_DIR / "split_assignments.csv",
        TABLE_DIR / "split_summary.csv",
        TABLE_DIR / "feature_selection.csv",
        TABLE_DIR / "coexpression_edges.csv",
        TABLE_DIR / "validation_tuning.csv",
        TABLE_DIR / "advanced_classification_metrics.csv",
        TABLE_DIR / "advanced_classification_metrics.json",
        TABLE_DIR / "test_predictions.csv",
        TABLE_DIR / "network_confusion_matrix.csv",
        TABLE_DIR / "network_model_coefficients.csv",
        TABLE_DIR / "roc_curve_data.csv",
        TABLE_DIR / "precision_recall_curve_data.csv",
        TABLE_DIR / "experiment_provenance.json",
        TABLE_DIR / "overfitting_audit_repeated_splits.csv",
        TABLE_DIR / "pam50_gene_exclusion_sensitivity.csv",
        TABLE_DIR / "random_label_control.csv",
        TABLE_DIR / "paired_model_comparison.csv",
        TABLE_DIR / "overfitting_audit_summary.json",
        FIGURE_DIR / "test_performance.png",
        FIGURE_DIR / "model_comparison.png",
        FIGURE_DIR / "coexpression_network.png",
        FIGURE_DIR / "model_coefficients.png",
        FIGURE_DIR / "overfitting_audit.png",
        PROJECT_ROOT / "OVERFITTING_AUDIT.md",
        PROJECT_ROOT / "RESULT_AUDIT_REPORT.md",
        PROJECT_ROOT / "VALIDATION_REPORT.md",
    ]
    for path in expected_files:
        require_file(path)

    data = pd.read_csv(DATA_DIR / "advanced_subtype_dataset.csv")
    candidates = pd.read_csv(DATA_DIR / "module_candidate_genes.csv")
    assignments = pd.read_csv(TABLE_DIR / "split_assignments.csv")
    features = pd.read_csv(TABLE_DIR / "feature_selection.csv")
    predictions = pd.read_csv(TABLE_DIR / "test_predictions.csv")
    metrics = pd.read_csv(TABLE_DIR / "advanced_classification_metrics.csv")
    metadata = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    network_artifact = joblib.load(MODEL_DIR / "network_logistic_model.joblib")

    assert len(candidates) == 893, "The module tables should yield 893 unique candidates."
    assert len(data) == 510, "The archive should yield 510 labeled primary tumors."
    assert int(data["target"].sum()) == 92, "The data should contain 92 Basal samples."
    assert data["sampleID"].is_unique
    assert data["sampleID"].str.slice(0, 12).is_unique
    assert data["sampleID"].str.slice(13, 15).eq("01").all()
    assert len(assignments) == len(data)
    assert assignments["sampleID"].is_unique
    assert set(assignments["split"]) == {"train", "validation", "test"}
    assert assignments.groupby("sampleID")["split"].nunique().max() == 1
    assert assignments.assign(
        patient_id=assignments["sampleID"].str.slice(0, 12)
    ).groupby("patient_id")["split"].nunique().max() == 1
    assert int((assignments["split"] == "train").sum()) == 306
    assert int((assignments["split"] == "validation").sum()) == 102
    assert int((assignments["split"] == "test").sum()) == 102
    assert metadata["test_set_used_during_training"] is False
    assert len(network_artifact["selected_genes"]) == 20
    assert int(features["selected_by_network"].sum()) == 20

    test_ids = set(assignments.loc[assignments["split"] == "test", "sampleID"])
    assert set(predictions["sampleID"]) == test_ids
    assert len(predictions) == len(test_ids)
    assert predictions["network_basal_probability"].between(0, 1).all()

    test_data = data[data["sampleID"].isin(test_ids)].copy()
    test_data = test_data.set_index("sampleID").loc[predictions["sampleID"]].reset_index()
    reloaded_probability = network_artifact["classifier"].predict_proba(
        network_artifact["scaler"].transform(
            test_data[network_artifact["selected_genes"]]
        )
    )[:, 1]
    assert np.allclose(
        reloaded_probability,
        predictions["network_basal_probability"],
    ), "Saved predictions do not match reloaded-model inference."

    network_metrics = metrics.loc[metrics["model"] == "Network-informed model"].iloc[0]
    baseline_metrics = metrics.loc[metrics["model"] == "Variance baseline"].iloc[0]
    assert np.isfinite(network_metrics["roc_auc"])
    assert np.isfinite(network_metrics["average_precision"])
    assert network_metrics["roc_auc"] >= 0.90
    assert network_metrics["balanced_accuracy"] >= baseline_metrics["balanced_accuracy"]
    assert network_metrics["false_negative"] == 0

    for prefix, artifact_path, model_name in [
        ("network", MODEL_DIR / "network_logistic_model.joblib", "Network-informed model"),
        ("baseline", MODEL_DIR / "variance_baseline_model.joblib", "Variance baseline"),
    ]:
        artifact = joblib.load(artifact_path)
        probability = predictions[f"{prefix}_basal_probability"].to_numpy()
        prediction = predictions[f"{prefix}_prediction"].to_numpy(dtype=int)
        target = predictions["target"].to_numpy(dtype=int)
        stored = metrics.loc[metrics["model"] == model_name].iloc[0]
        tn, fp, fn, tp = confusion_matrix(target, prediction, labels=[0, 1]).ravel()
        independently_recomputed = {
            "roc_auc": roc_auc_score(target, probability),
            "average_precision": average_precision_score(target, probability),
            "balanced_accuracy": balanced_accuracy_score(target, prediction),
            "f1_score": f1_score(target, prediction),
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        }
        for metric_name, value in independently_recomputed.items():
            assert np.isclose(
                stored[metric_name], value
            ), f"Stored {model_name} {metric_name} does not match recomputation."
        assert set(artifact["selected_genes"]).issubset(set(data.columns))

    audit = json.loads(
        (TABLE_DIR / "overfitting_audit_summary.json").read_text(encoding="utf-8")
    )
    assert audit["data_integrity"]["patients_crossing_subsets"] == 0
    assert audit["random_label_control"]["mean_test_roc_auc"] < 0.60
    assert audit["repeated_primary_tumor_splits"]["minimum_test_roc_auc"] > 0.90
    assert audit["pam50_gene_exclusion_sensitivity"]["minimum_test_roc_auc"] > 0.90
    assert audit["paired_model_comparison"]["split_count"] == 20
    assert (
        0.0
        <= audit["paired_model_comparison"]["fixed_split"]["exact_mcnemar_p"]
        <= 1.0
    )
    bounded_columns = [
        "roc_auc",
        "roc_auc_ci_lower",
        "roc_auc_ci_upper",
        "average_precision",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "sensitivity",
        "specificity",
        "f1_score",
    ]
    assert metrics[bounded_columns].apply(
        lambda column: column.between(0, 1).all()
    ).all()

    print("All advanced-practice verification checks passed.")
    print(
        f"Samples={len(data)}, test={len(predictions)}, "
        f"ROC AUC={network_metrics['roc_auc']:.3f}, "
        f"AP={network_metrics['average_precision']:.3f}, "
        f"balanced accuracy={network_metrics['balanced_accuracy']:.3f}, "
        f"F1={network_metrics['f1_score']:.3f}"
    )


if __name__ == "__main__":
    main()
