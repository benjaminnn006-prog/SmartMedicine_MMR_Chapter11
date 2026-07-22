"""Reload saved models, evaluate the untouched test set, and create figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "advanced_subtype_dataset.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
DEFAULT_FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
NETWORK_COLOR = "#167D91"
BASELINE_COLOR = "#D17A22"
POSITIVE_COLOR = "#B33A3A"
NEGATIVE_COLOR = "#3E78B2"
GRID_COLOR = "#D8DEE4"


def predict_with_artifact(artifact: dict, data: pd.DataFrame) -> np.ndarray:
    genes = artifact["selected_genes"]
    features = artifact["scaler"].transform(data[genes])
    return artifact["classifier"].predict_proba(features)[:, 1]


def bootstrap_auc_interval(
    target: np.ndarray,
    probability: np.ndarray,
    seed: int,
    repetitions: int = 1000,
) -> tuple[float, float]:
    generator = np.random.default_rng(seed)
    values = []
    for _ in range(repetitions):
        indices = generator.integers(0, len(target), len(target))
        sampled_target = target[indices]
        if len(np.unique(sampled_target)) < 2:
            continue
        values.append(roc_auc_score(sampled_target, probability[indices]))
    lower = float(np.percentile(values, 2.5))
    upper = float(np.percentile(values, 97.5))
    return float(np.clip(lower, 0.0, 1.0)), float(np.clip(upper, 0.0, 1.0))


def classification_metrics(
    model_name: str,
    target: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    seed: int,
) -> tuple[dict[str, float | int | str], np.ndarray]:
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(target, prediction, labels=[0, 1]).ravel()
    auc_lower, auc_upper = bootstrap_auc_interval(target, probability, seed)
    unit_interval_metrics = {
        "roc_auc": roc_auc_score(target, probability),
        "average_precision": average_precision_score(target, probability),
        "accuracy": accuracy_score(target, prediction),
        "balanced_accuracy": balanced_accuracy_score(target, prediction),
        "precision": precision_score(target, prediction, zero_division=0),
        "sensitivity": recall_score(target, prediction, zero_division=0),
        "specificity": tn / (tn + fp),
        "f1_score": f1_score(target, prediction, zero_division=0),
    }
    metrics = {
        "model": model_name,
        "sample_count": int(len(target)),
        "basal_count": int(target.sum()),
        "roc_auc": float(np.clip(unit_interval_metrics["roc_auc"], 0.0, 1.0)),
        "roc_auc_ci_lower": auc_lower,
        "roc_auc_ci_upper": auc_upper,
        "average_precision": float(
            np.clip(unit_interval_metrics["average_precision"], 0.0, 1.0)
        ),
        "accuracy": float(np.clip(unit_interval_metrics["accuracy"], 0.0, 1.0)),
        "balanced_accuracy": float(
            np.clip(unit_interval_metrics["balanced_accuracy"], 0.0, 1.0)
        ),
        "precision": float(np.clip(unit_interval_metrics["precision"], 0.0, 1.0)),
        "sensitivity": float(
            np.clip(unit_interval_metrics["sensitivity"], 0.0, 1.0)
        ),
        "specificity": float(
            np.clip(unit_interval_metrics["specificity"], 0.0, 1.0)
        ),
        "f1_score": float(np.clip(unit_interval_metrics["f1_score"], 0.0, 1.0)),
        "matthews_correlation": float(matthews_corrcoef(target, prediction)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "probability_threshold": float(threshold),
    }
    return metrics, prediction


def style_axis(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(color=GRID_COLOR, linewidth=0.7, alpha=0.65)


def plot_test_performance(
    target: np.ndarray,
    probabilities: dict[str, np.ndarray],
    network_prediction: np.ndarray,
    figure_dir: Path,
    table_dir: Path,
) -> None:
    colors = {
        "Network-informed model": NETWORK_COLOR,
        "Variance baseline": BASELINE_COLOR,
    }
    line_styles = {
        "Network-informed model": "-",
        "Variance baseline": "--",
    }
    line_widths = {
        "Network-informed model": 2.0,
        "Variance baseline": 3.2,
    }
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=200)
    roc_rows = []
    pr_rows = []

    # Draw the wider dashed baseline first so coincident curves remain visible.
    draw_order = ["Variance baseline", "Network-informed model"]
    for model_name in draw_order:
        probability = probabilities[model_name]
        false_positive, true_positive, roc_threshold = roc_curve(target, probability)
        precision, recall, pr_threshold = precision_recall_curve(target, probability)
        roc_auc = roc_auc_score(target, probability)
        average_precision = average_precision_score(target, probability)
        axes[0].plot(
            false_positive,
            true_positive,
            linestyle=line_styles[model_name],
            linewidth=line_widths[model_name],
            color=colors[model_name],
            label=f"{model_name} (AUC={roc_auc:.3f})",
        )
        axes[1].plot(
            recall,
            precision,
            linestyle=line_styles[model_name],
            linewidth=line_widths[model_name],
            color=colors[model_name],
            label=f"{model_name} (AP={average_precision:.3f})",
        )
        roc_rows.extend(
            {
                "model": model_name,
                "false_positive_rate": float(fpr),
                "true_positive_rate": float(tpr),
                "threshold": float(roc_threshold[index]),
            }
            for index, (fpr, tpr) in enumerate(zip(false_positive, true_positive))
        )
        pr_rows.extend(
            {
                "model": model_name,
                "recall": float(rec),
                "precision": float(pre),
                "threshold": (
                    float(pr_threshold[index])
                    if index < len(pr_threshold)
                    else float("nan")
                ),
            }
            for index, (rec, pre) in enumerate(zip(recall, precision))
        )

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#6B747C", linewidth=1)
    axes[0].set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="A  ROC curves",
    )
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    style_axis(axes[0])

    prevalence = float(target.mean())
    axes[1].axhline(
        prevalence,
        linestyle="--",
        color="#6B747C",
        linewidth=1,
        label=f"Basal prevalence ({prevalence:.3f})",
    )
    axes[1].set(xlabel="Recall", ylabel="Precision", title="B  Precision-recall curves")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    style_axis(axes[1])
    fig.text(
        0.345,
        0.015,
        "The two ranking curves overlap at the displayed scale; "
        "threshold-based errors are compared in panel C and the model comparison figure.",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#4B5563",
    )

    matrix = confusion_matrix(target, network_prediction, labels=[0, 1])
    image = axes[2].imshow(matrix, cmap="Blues", vmin=0)
    for row in range(2):
        for column in range(2):
            axes[2].text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                fontsize=13,
                color="white" if matrix[row, column] > matrix.max() / 2 else "#1F2933",
            )
    axes[2].set_xticks([0, 1], ["Other", "Basal"])
    axes[2].set_yticks([0, 1], ["Other", "Basal"])
    axes[2].set(
        xlabel="Predicted subtype",
        ylabel="Observed subtype",
        title="C  Network model confusion matrix",
    )
    axes[2].spines[:].set_visible(False)
    fig.colorbar(image, ax=axes[2], fraction=0.045, pad=0.04)

    fig.tight_layout()
    fig.savefig(figure_dir / "test_performance.png", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(roc_rows).to_csv(table_dir / "roc_curve_data.csv", index=False)
    pd.DataFrame(pr_rows).to_csv(table_dir / "precision_recall_curve_data.csv", index=False)


def plot_model_comparison(
    tuning: pd.DataFrame,
    metrics: pd.DataFrame,
    figure_dir: Path,
) -> None:
    colors = {
        "Network-informed model": NETWORK_COLOR,
        "Variance baseline": BASELINE_COLOR,
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), dpi=200)

    for model_name, group in tuning.groupby("model", sort=False):
        axes[0].plot(
            group["C"],
            group["validation_roc_auc"],
            marker="o",
            linewidth=2,
            color=colors[model_name],
            label=model_name,
        )
    axes[0].set_xscale("log")
    axes[0].set(
        xlabel="Inverse regularization strength (C)",
        ylabel="Validation ROC AUC",
        title="A  Validation-based model selection",
    )
    axes[0].set_ylim(0.95, 1.005)
    axes[0].legend(frameon=False, fontsize=8)
    style_axis(axes[0])

    metric_names = ["roc_auc", "average_precision", "balanced_accuracy", "f1_score"]
    display_names = ["ROC AUC", "Average\nprecision", "Balanced\naccuracy", "F1 score"]
    positions = np.arange(len(metric_names))
    width = 0.34
    for offset, model_name in [(-width / 2, "Variance baseline"), (width / 2, "Network-informed model")]:
        row = metrics.loc[metrics["model"] == model_name].iloc[0]
        axes[1].bar(
            positions + offset,
            [row[name] for name in metric_names],
            width=width,
            color=colors[model_name],
            label=model_name,
        )
    axes[1].set_xticks(positions, display_names)
    axes[1].set_ylim(0, 1.05)
    axes[1].set(ylabel="Test-set metric", title="B  Test performance")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    style_axis(axes[1])
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.3f", fontsize=7, padding=2)

    fig.tight_layout()
    fig.savefig(figure_dir / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_coexpression_network(
    feature_table: pd.DataFrame,
    edge_table: pd.DataFrame,
    artifact: dict,
    figure_dir: Path,
) -> None:
    selected = artifact["selected_genes"]
    selected_set = set(selected)
    selected_edges = edge_table[
        edge_table["source"].isin(selected_set) & edge_table["target"].isin(selected_set)
    ].copy()
    graph = nx.Graph()
    graph.add_nodes_from(selected)
    for row in selected_edges.itertuples(index=False):
        graph.add_edge(
            row.source,
            row.target,
            weight=row.absolute_correlation,
            correlation=row.correlation,
        )

    score_map = feature_table.set_index("gene")["combined_score"].to_dict()
    effect_map = feature_table.set_index("gene")["class_effect"].to_dict()
    position = nx.spring_layout(graph, seed=2026, weight="weight", k=0.9)
    isolated_nodes = list(nx.isolates(graph))
    connected_nodes = [node for node in graph.nodes if node not in isolated_nodes]
    if isolated_nodes and connected_nodes:
        maximum_x = max(position[node][0] for node in connected_nodes)
        for index, node in enumerate(isolated_nodes):
            position[node] = np.array([maximum_x + 0.55, 0.55 - 0.35 * index])
    node_sizes = [460 + 1250 * score_map.get(node, 0) for node in graph.nodes]
    node_colors = [effect_map.get(node, 0) for node in graph.nodes]
    edge_colors = [
        POSITIVE_COLOR if graph.edges[edge]["correlation"] >= 0 else NEGATIVE_COLOR
        for edge in graph.edges
    ]
    edge_widths = [1.0 + 2.5 * graph.edges[edge]["weight"] for edge in graph.edges]

    fig, axis = plt.subplots(figsize=(9.0, 6.5), dpi=200)
    nodes = nx.draw_networkx_nodes(
        graph,
        position,
        node_size=node_sizes,
        node_color=node_colors,
        cmap="YlGnBu",
        edgecolors="white",
        linewidths=1.2,
        ax=axis,
    )
    nx.draw_networkx_edges(
        graph,
        position,
        width=edge_widths,
        edge_color=edge_colors,
        alpha=0.58,
        ax=axis,
    )
    nx.draw_networkx_labels(graph, position, font_size=8, font_weight="bold", ax=axis)
    colorbar = fig.colorbar(nodes, ax=axis, fraction=0.035, pad=0.02)
    colorbar.set_label("Absolute training-set class effect")
    axis.set_title("Selected genes in the training co-expression network", pad=12)
    axis.text(
        0.01,
        0.01,
        "Red edges: positive correlation   Blue edges: negative correlation\n"
        "Isolated nodes have no selected-feature edge at |r| >= 0.60.",
        transform=axis.transAxes,
        fontsize=8,
        color="#4B5563",
    )
    axis.axis("off")
    fig.tight_layout()
    fig.savefig(figure_dir / "coexpression_network.png", bbox_inches="tight")
    plt.close(fig)


def plot_model_coefficients(artifact: dict, figure_dir: Path) -> None:
    coefficients = pd.DataFrame(
        {
            "gene": artifact["selected_genes"],
            "coefficient": artifact["classifier"].coef_[0],
        }
    ).sort_values("coefficient")
    colors = np.where(
        coefficients["coefficient"] >= 0,
        POSITIVE_COLOR,
        NEGATIVE_COLOR,
    )
    fig, axis = plt.subplots(figsize=(7.4, 6.2), dpi=200)
    axis.barh(coefficients["gene"], coefficients["coefficient"], color=colors, alpha=0.9)
    axis.axvline(0, color="#4B5563", linewidth=1)
    axis.set(
        xlabel="Standardized logistic regression coefficient",
        ylabel="Selected gene",
        title="Coefficients of the network-informed subtype classifier",
    )
    axis.text(
        0.99,
        0.02,
        "Positive: higher Basal probability\nNegative: lower Basal probability",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#4B5563",
    )
    style_axis(axis)
    fig.tight_layout()
    fig.savefig(figure_dir / "model_coefficients.png", bbox_inches="tight")
    plt.close(fig)
    return coefficients


def main() -> None:
    parser = argparse.ArgumentParser(description="Run advanced MMR test inference.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--tables", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURE_DIR)
    args = parser.parse_args()

    args.tables.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.data)
    assignments = pd.read_csv(args.tables / "split_assignments.csv")
    test_data = data.merge(assignments[["sampleID", "split"]], on="sampleID")
    test_data = test_data[test_data["split"] == "test"].copy().reset_index(drop=True)

    network_artifact = joblib.load(args.models / "network_logistic_model.joblib")
    baseline_artifact = joblib.load(args.models / "variance_baseline_model.joblib")
    network_probability = predict_with_artifact(network_artifact, test_data)
    baseline_probability = predict_with_artifact(baseline_artifact, test_data)
    target = test_data["target"].to_numpy(dtype=int)

    network_metrics, network_prediction = classification_metrics(
        "Network-informed model",
        target,
        network_probability,
        network_artifact["probability_threshold"],
        network_artifact["random_seed"],
    )
    baseline_metrics, baseline_prediction = classification_metrics(
        "Variance baseline",
        target,
        baseline_probability,
        baseline_artifact["probability_threshold"],
        baseline_artifact["random_seed"] + 1,
    )
    metrics = pd.DataFrame([baseline_metrics, network_metrics])
    metrics.to_csv(args.tables / "advanced_classification_metrics.csv", index=False)
    (args.tables / "advanced_classification_metrics.json").write_text(
        json.dumps(
            {"models": [baseline_metrics, network_metrics]},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    predictions = test_data[["sampleID", "PAM50Call_RNAseq", "target"]].copy()
    predictions["network_basal_probability"] = network_probability
    predictions["network_prediction"] = network_prediction
    predictions["baseline_basal_probability"] = baseline_probability
    predictions["baseline_prediction"] = baseline_prediction
    predictions.to_csv(args.tables / "test_predictions.csv", index=False)

    confusion = pd.DataFrame(
        confusion_matrix(target, network_prediction, labels=[0, 1]),
        index=["Observed other", "Observed Basal"],
        columns=["Predicted other", "Predicted Basal"],
    )
    confusion.to_csv(args.tables / "network_confusion_matrix.csv")

    feature_table = pd.read_csv(args.tables / "feature_selection.csv")
    edge_table = pd.read_csv(args.tables / "coexpression_edges.csv")
    tuning = pd.read_csv(args.tables / "validation_tuning.csv")
    coefficients = plot_model_coefficients(network_artifact, args.figures)
    coefficients.to_csv(args.tables / "network_model_coefficients.csv", index=False)
    plot_test_performance(
        target,
        {
            "Network-informed model": network_probability,
            "Variance baseline": baseline_probability,
        },
        network_prediction,
        args.figures,
        args.tables,
    )
    plot_model_comparison(tuning, metrics, args.figures)
    plot_coexpression_network(feature_table, edge_table, network_artifact, args.figures)

    provenance = {
        "task": "PAM50 Basal subtype classification",
        "positive_class": "Basal",
        "negative_class": "other available PAM50 subtypes",
        "feature_source": (
            "Genes reported in nine functional-enrichment tables associated with "
            "the supplied aggressive and non-aggressive co-expression modules"
        ),
        "feature_selection_data": "training set only",
        "candidate_pool_limit": (
            "The candidate-gene pool comes from enrichment tables supplied with "
            "the original MMR study. Those upstream modules were not reconstructed "
            "inside each split, so this experiment is not a fully nested discovery "
            "analysis."
        ),
        "hyperparameter_selection_data": "validation set only",
        "final_evaluation_data": "reserved test set from the same TCGA data source",
        "model_reload_verified_by_workflow": True,
        "clinical_limit": (
            "This is a teaching experiment on a public research dataset and is "
            "not intended for clinical diagnosis."
        ),
        "label_dependency_limit": (
            "PAM50 is an expression-defined molecular subtype and the model also "
            "uses gene-expression inputs. High discrimination therefore reflects "
            "recovery of subtype expression patterns, not independent clinical "
            "outcome prediction."
        ),
    }
    (args.tables / "experiment_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Advanced test inference finished.")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
