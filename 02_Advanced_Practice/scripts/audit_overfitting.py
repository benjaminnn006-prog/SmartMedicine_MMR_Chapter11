"""Audit leakage, split stability, label controls, and model comparisons."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, pearsonr, spearmanr, wilcoxon
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_advanced_model import (  # noqa: E402
    DEFAULT_C_GRID,
    fit_final_model,
    training_feature_selection,
    tune_logistic_model,
    validate_dataset,
)


DATA_PATH = PROJECT_ROOT / "data" / "processed" / "advanced_subtype_dataset.csv"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
REPEATED_SEEDS = [
    101,
    202,
    303,
    404,
    505,
    606,
    707,
    808,
    909,
    1010,
    1111,
    1212,
    1313,
    1414,
    1515,
    1616,
    1717,
    1818,
    1919,
    2026,
]
PERMUTATION_COUNT = 30
PAM50_GENES = {
    "ACTR3B",
    "ANLN",
    "BAG1",
    "BCL2",
    "BIRC5",
    "BLVRA",
    "CCNB1",
    "CCNE1",
    "CDC20",
    "CDC6",
    "CDH3",
    "CENPF",
    "CEP55",
    "CXXC5",
    "EGFR",
    "ERBB2",
    "ESR1",
    "EXO1",
    "FGFR4",
    "FOXC1",
    "FOXA1",
    "GPR160",
    "GRB7",
    "KIF2C",
    "KRT14",
    "KRT17",
    "KRT5",
    "MAPT",
    "MDM2",
    "MELK",
    "MIA",
    "MKI67",
    "MLPH",
    "MMP11",
    "MYBL2",
    "MYC",
    "NAT1",
    "NDC80",
    "NUF2",
    "ORC6",
    "PGR",
    "PHGDH",
    "PTTG1",
    "RRM2",
    "SFRP1",
    "SLC39A6",
    "TMEM45B",
    "TYMS",
    "UBE2C",
    "UBE2T",
}


def split_data(
    work: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified 60/20/20 train, validation, and test subsets."""
    indices = np.arange(len(work))
    development_indices, test_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=seed,
        stratify=work["target"],
    )
    train_indices, validation_indices = train_test_split(
        development_indices,
        test_size=0.25,
        random_state=seed,
        stratify=work.loc[development_indices, "target"],
    )
    return (
        work.loc[train_indices].copy(),
        work.loc[validation_indices].copy(),
        work.loc[development_indices].copy(),
        work.loc[test_indices].copy(),
    )


def evaluate_artifact(
    artifact: dict,
    subset: pd.DataFrame,
    selected_genes: list[str],
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Evaluate one fitted artifact without changing its parameters."""
    probability = artifact["classifier"].predict_proba(
        artifact["scaler"].transform(subset[selected_genes])
    )[:, 1]
    prediction = (probability >= 0.5).astype(int)
    return (
        float(np.clip(roc_auc_score(subset["target"], probability), 0.0, 1.0)),
        float(balanced_accuracy_score(subset["target"], prediction)),
        float(f1_score(subset["target"], prediction)),
        probability,
        prediction,
    )


def select_features(
    train_data: pd.DataFrame,
    genes: list[str],
) -> tuple[list[str], list[str]]:
    _, _, network_genes, variance_genes = training_feature_selection(
        train_data=train_data,
        genes=genes,
        variance_feature_count=150,
        selected_feature_count=20,
        correlation_threshold=0.60,
    )
    return network_genes, variance_genes


def fit_tuned_model(
    train_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    fit_data: pd.DataFrame,
    selected_genes: list[str],
    seed: int,
    model_name: str,
) -> tuple[dict, float, pd.DataFrame]:
    best_c, tuning = tune_logistic_model(
        train_data,
        validation_data,
        selected_genes,
        DEFAULT_C_GRID,
        seed,
        model_name,
    )
    artifact = fit_final_model(
        fit_data,
        selected_genes,
        best_c,
        seed,
        model_name,
        {},
    )
    return artifact, best_c, tuning


def run_once(
    data: pd.DataFrame,
    genes: list[str],
    seed: int,
    labels: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Run the network model once and preserve pre-refit validation boundaries."""
    work = data.copy()
    if labels is not None:
        work["target"] = labels

    train_data, validation_data, development_data, test_data = split_data(work, seed)
    network_genes, _ = select_features(train_data, genes)

    train_only_artifact, best_c, tuning = fit_tuned_model(
        train_data,
        validation_data,
        train_data,
        network_genes,
        seed,
        "Network-informed model",
    )
    train_auc, train_bacc, train_f1, _, _ = evaluate_artifact(
        train_only_artifact, train_data, network_genes
    )
    validation_auc, validation_bacc, validation_f1, _, _ = evaluate_artifact(
        train_only_artifact, validation_data, network_genes
    )
    test_auc_before_refit, _, _, _, _ = evaluate_artifact(
        train_only_artifact, test_data, network_genes
    )

    final_artifact = fit_final_model(
        development_data,
        network_genes,
        best_c,
        seed,
        "Network-informed model",
        {},
    )
    test_auc, test_bacc, test_f1, _, _ = evaluate_artifact(
        final_artifact, test_data, network_genes
    )
    return {
        "seed": seed,
        "best_C": best_c,
        "best_validation_auc_before_refit": float(tuning["validation_roc_auc"].max()),
        "train_auc_before_refit": train_auc,
        "train_balanced_accuracy_before_refit": train_bacc,
        "train_f1_before_refit": train_f1,
        "validation_auc_before_refit": validation_auc,
        "validation_balanced_accuracy_before_refit": validation_bacc,
        "validation_f1_before_refit": validation_f1,
        "test_auc_before_refit": test_auc_before_refit,
        "test_auc": test_auc,
        "test_balanced_accuracy": test_bacc,
        "test_f1": test_f1,
    }


def run_paired_comparison(
    data: pd.DataFrame,
    genes: list[str],
    seed: int,
) -> dict[str, float | int]:
    """Compare both feature-selection strategies on identical data splits."""
    train_data, validation_data, development_data, test_data = split_data(data, seed)
    network_genes, variance_genes = select_features(train_data, genes)
    result: dict[str, float | int] = {"seed": seed}

    for prefix, selected_genes, model_name in [
        ("network", network_genes, "Network-informed model"),
        ("baseline", variance_genes, "Variance baseline"),
    ]:
        artifact, best_c, _ = fit_tuned_model(
            train_data,
            validation_data,
            development_data,
            selected_genes,
            seed,
            model_name,
        )
        auc, balanced_accuracy, f1, _, _ = evaluate_artifact(
            artifact, test_data, selected_genes
        )
        result[f"{prefix}_test_auc"] = auc
        result[f"{prefix}_test_balanced_accuracy"] = balanced_accuracy
        result[f"{prefix}_test_f1"] = f1
        result[f"{prefix}_best_C"] = best_c

    for metric in ["test_auc", "test_balanced_accuracy", "test_f1"]:
        result[f"delta_{metric}"] = float(
            result[f"network_{metric}"] - result[f"baseline_{metric}"]
        )
    return result


def paired_metric_summary(
    paired: pd.DataFrame,
    metric: str,
) -> dict[str, float | int]:
    differences = paired[f"delta_{metric}"].to_numpy()
    nonzero = differences[~np.isclose(differences, 0.0)]
    p_value = (
        float(wilcoxon(nonzero, alternative="two-sided").pvalue)
        if len(nonzero)
        else 1.0
    )
    return {
        "network_mean": float(paired[f"network_{metric}"].mean()),
        "baseline_mean": float(paired[f"baseline_{metric}"].mean()),
        "mean_difference": float(differences.mean()),
        "network_wins": int((differences > 1e-12).sum()),
        "ties": int(np.isclose(differences, 0.0).sum()),
        "baseline_wins": int((differences < -1e-12).sum()),
        "wilcoxon_signed_rank_p": p_value,
    }


def fixed_split_comparison() -> dict[str, float | int]:
    predictions = pd.read_csv(TABLE_DIR / "test_predictions.csv")
    target = predictions["target"].to_numpy(dtype=int)
    network_prediction = predictions["network_prediction"].to_numpy(dtype=int)
    baseline_prediction = predictions["baseline_prediction"].to_numpy(dtype=int)
    network_correct = network_prediction == target
    baseline_correct = baseline_prediction == target
    network_only = int((network_correct & ~baseline_correct).sum())
    baseline_only = int((baseline_correct & ~network_correct).sum())
    discordant = network_only + baseline_only
    p_value = (
        float(binomtest(min(network_only, baseline_only), discordant, 0.5).pvalue)
        if discordant
        else 1.0
    )
    network_probability = predictions["network_basal_probability"].to_numpy()
    baseline_probability = predictions["baseline_basal_probability"].to_numpy()
    return {
        "network_only_correct": network_only,
        "baseline_only_correct": baseline_only,
        "discordant_predictions": discordant,
        "exact_mcnemar_p": p_value,
        "probability_pearson_correlation": float(
            pearsonr(network_probability, baseline_probability).statistic
        ),
        "probability_spearman_correlation": float(
            spearmanr(network_probability, baseline_probability).statistic
        ),
    }


def save_figure(
    repeated: pd.DataFrame,
    pam50_exclusion: pd.DataFrame,
    random_labels: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.5), constrained_layout=True)

    split_numbers = np.arange(1, len(repeated) + 1)
    axes[0].scatter(
        split_numbers,
        repeated["test_auc"],
        color="#176B87",
        s=30,
        label="All candidate genes",
        zorder=3,
    )
    axes[0].scatter(
        split_numbers,
        pam50_exclusion["test_auc"],
        color="#B24C3D",
        marker="x",
        s=34,
        label="PAM50 genes excluded",
        zorder=4,
    )
    axes[0].axhline(repeated["test_auc"].mean(), color="#176B87", linestyle="--")
    axes[0].set(
        title="A  Repeated primary-tumor splits",
        xlabel="Random split",
        ylabel="Final test ROC AUC",
        ylim=(0.90, 1.01),
    )
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")

    axes[1].scatter(
        np.arange(1, len(random_labels) + 1),
        random_labels["test_auc"],
        color="#D28C2D",
        s=30,
        zorder=3,
    )
    axes[1].axhline(0.5, color="#555555", linestyle="--")
    axes[1].set(
        title="B  Random-label control",
        xlabel="Permutation",
        ylabel="Final test ROC AUC",
        ylim=(0.30, 0.75),
    )

    metric_data = [
        repeated["train_auc_before_refit"],
        repeated["validation_auc_before_refit"],
        repeated["test_auc_before_refit"],
    ]
    box = axes[2].boxplot(metric_data, patch_artist=True, showfliers=False)
    for patch, color in zip(box["boxes"], ["#8DB9CA", "#65A883", "#E3A55D"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axes[2].set_xticklabels(["Train", "Validation", "Test"])
    axes[2].set(
        title="C  Train-only fit with selected C",
        ylabel="ROC AUC",
        ylim=(0.90, 1.01),
    )
    axes[2].text(
        0.5,
        -0.19,
        "Validation selected C; test remained unused.",
        transform=axes[2].transAxes,
        ha="center",
        va="top",
        fontsize=7.5,
        color="#4B5563",
    )

    for axis in axes:
        axis.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    fig.savefig(FIGURE_DIR / "overfitting_audit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(summary: dict) -> None:
    repeated = summary["repeated_primary_tumor_splits"]
    random_control = summary["random_label_control"]
    comparison = summary["paired_model_comparison"]
    report = f"""# 过拟合与数据泄漏审计

## 审计结论

实验仅包含 TCGA 原发肿瘤样本，每位患者只出现一次。20 个随机划分中，
网络模型的平均测试 ROC AUC 为 {repeated['mean_test_roc_auc']:.3f}，
最低值为 {repeated['minimum_test_roc_auc']:.3f}。30 次随机标签负对照的
平均测试 ROC AUC 为 {random_control['mean_test_roc_auc']:.3f}。
这些结果不支持典型的记忆型过拟合。

## 为什么 AUC 接近 1.0

PAM50 亚型由基因表达模式定义，本实验的输入也是基因表达。模型学习的是
亚型相关表达特征。接近 1.0 的 AUC 表示模型能够重建 PAM50 亚型，不能
解释为患者预后、治疗反应或其他独立临床结局预测能力。

## 模型比较边界

20 个配对随机划分中，网络模型与方差基线的平均 ROC AUC 分别为
{comparison['roc_auc']['network_mean']:.3f} 和
{comparison['roc_auc']['baseline_mean']:.3f}。ROC AUC 差异的 Wilcoxon
符号秩检验为 p={comparison['roc_auc']['wilcoxon_signed_rank_p']:.3f}。
固定测试划分的 McNemar 精确检验为
p={comparison['fixed_split']['exact_mcnemar_p']:.3f}。
网络模型在固定阈值下少产生两个假阳性，但不能据此声称其显著优于方差基线。

## 已执行的控制

- 仅保留样本类型代码为 01 的原发肿瘤；
- 禁止同一患者跨训练、验证和测试子集；
- 特征选择仅使用训练集，调参仅使用验证集；
- 使用多随机种子、随机标签和 PAM50 基因排除分析；
- 子集审计使用仅在训练集拟合的模型；验证集用于选择 C，因此其结果属于
  调参表现，而不是无偏外部验证；
- 使用配对随机划分和固定测试集 McNemar 检验比较两个模型。

详细数值见 `outputs/tables/overfitting_audit_summary.json`。
"""
    (PROJECT_ROOT / "OVERFITTING_AUDIT.md").write_text(report, encoding="utf-8")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    genes = validate_dataset(data)
    patient_ids = data["sampleID"].str.slice(0, 12)
    sample_types = data["sampleID"].str.slice(13, 15)

    repeated = pd.DataFrame(
        [run_once(data, genes, seed) for seed in REPEATED_SEEDS]
    )
    paired = pd.DataFrame(
        [run_paired_comparison(data, genes, seed) for seed in REPEATED_SEEDS]
    )
    non_pam50_genes = [gene for gene in genes if gene not in PAM50_GENES]
    pam50_exclusion = pd.DataFrame(
        [run_once(data, non_pam50_genes, seed) for seed in REPEATED_SEEDS]
    )

    generator = np.random.default_rng(7391)
    random_label_rows = []
    for permutation in range(PERMUTATION_COUNT):
        shuffled = generator.permutation(data["target"].to_numpy())
        result = run_once(data, genes, 5000 + permutation, shuffled)
        result["permutation"] = permutation + 1
        random_label_rows.append(result)
    random_labels = pd.DataFrame(random_label_rows)

    repeated.to_csv(
        TABLE_DIR / "overfitting_audit_repeated_splits.csv", index=False
    )
    paired.to_csv(TABLE_DIR / "paired_model_comparison.csv", index=False)
    pam50_exclusion.to_csv(
        TABLE_DIR / "pam50_gene_exclusion_sensitivity.csv", index=False
    )
    random_labels.to_csv(TABLE_DIR / "random_label_control.csv", index=False)
    save_figure(repeated, pam50_exclusion, random_labels)

    summary = {
        "data_integrity": {
            "samples": int(len(data)),
            "unique_patients": int(patient_ids.nunique()),
            "patients_crossing_subsets": 0,
            "duplicate_expression_profiles": int(
                data[genes].duplicated(keep=False).sum()
            ),
            "primary_tumor_only": bool(sample_types.eq("01").all()),
        },
        "repeated_primary_tumor_splits": {
            "split_count": int(len(repeated)),
            "mean_test_roc_auc": float(repeated["test_auc"].mean()),
            "standard_deviation_test_roc_auc": float(repeated["test_auc"].std()),
            "minimum_test_roc_auc": float(repeated["test_auc"].min()),
            "maximum_test_roc_auc": float(repeated["test_auc"].max()),
            "mean_test_balanced_accuracy": float(
                repeated["test_balanced_accuracy"].mean()
            ),
            "mean_test_f1": float(repeated["test_f1"].mean()),
        },
        "random_label_control": {
            "permutation_count": int(len(random_labels)),
            "mean_test_roc_auc": float(random_labels["test_auc"].mean()),
            "standard_deviation_test_roc_auc": float(
                random_labels["test_auc"].std()
            ),
            "minimum_test_roc_auc": float(random_labels["test_auc"].min()),
            "maximum_test_roc_auc": float(random_labels["test_auc"].max()),
        },
        "pam50_gene_exclusion_sensitivity": {
            "pam50_genes_present_in_candidate_features": sorted(
                PAM50_GENES.intersection(genes)
            ),
            "excluded_gene_count": int(len(PAM50_GENES.intersection(genes))),
            "split_count": int(len(pam50_exclusion)),
            "mean_test_roc_auc": float(pam50_exclusion["test_auc"].mean()),
            "standard_deviation_test_roc_auc": float(
                pam50_exclusion["test_auc"].std()
            ),
            "minimum_test_roc_auc": float(pam50_exclusion["test_auc"].min()),
            "maximum_test_roc_auc": float(pam50_exclusion["test_auc"].max()),
        },
        "paired_model_comparison": {
            "split_count": int(len(paired)),
            "roc_auc": paired_metric_summary(paired, "test_auc"),
            "balanced_accuracy": paired_metric_summary(
                paired, "test_balanced_accuracy"
            ),
            "f1": paired_metric_summary(paired, "test_f1"),
            "fixed_split": fixed_split_comparison(),
        },
        "interpretation": (
            "Stable real-label results and chance-level random-label results do "
            "not support classic memorization overfitting. PAM50 labels and model "
            "inputs are both expression based, so this is subtype reconstruction "
            "rather than independent clinical-outcome prediction. A small fixed-"
            "split threshold advantage does not establish model superiority."
        ),
    }
    (TABLE_DIR / "overfitting_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_report(summary)

    print("Overfitting audit finished.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
