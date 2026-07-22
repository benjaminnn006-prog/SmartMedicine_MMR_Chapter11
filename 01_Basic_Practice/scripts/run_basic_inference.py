"""Run the fixed-model survival inference experiment for the basic practice.

The experiment uses Cox coefficients supplied in the MMR archive. It does not
fit a new gene model. The script calculates a risk score for each sample,
assigns risk groups with the mean-score rule used by the reference R workflow,
and evaluates the groups with standard survival-analysis methods.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from statsmodels.duration.hazard_regression import PHReg


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "basic_inference_input.csv"
DEFAULT_COEF = PROJECT_ROOT / "data" / "processed" / "cox_coefficients.csv"
DEFAULT_TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
DEFAULT_FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

LOW_RISK_COLOR = "#277DA1"
HIGH_RISK_COLOR = "#D1495B"
NEUTRAL_COLOR = "#59636E"


def validate_inputs(data: pd.DataFrame, coef: pd.DataFrame) -> list[str]:
    """Validate the columns and values required by the fixed Cox model."""
    required_data = {"sampleID", "OS", "OS.time"}
    required_coef = {"gene", "coef"}
    missing_data = sorted(required_data.difference(data.columns))
    missing_coef = sorted(required_coef.difference(coef.columns))
    if missing_data:
        raise ValueError(f"Missing required data columns: {missing_data}")
    if missing_coef:
        raise ValueError(f"Missing required coefficient columns: {missing_coef}")

    genes = coef["gene"].astype(str).tolist()
    missing_genes = [gene for gene in genes if gene not in data.columns]
    if missing_genes:
        raise ValueError(f"Missing genes in input data: {missing_genes}")
    if data["sampleID"].duplicated().any():
        raise ValueError("Sample identifiers must be unique.")
    if data[["OS", "OS.time", *genes]].isna().any().any():
        raise ValueError("Survival outcomes and model gene values cannot contain missing data.")
    if not set(data["OS"].astype(int).unique()).issubset({0, 1}):
        raise ValueError("OS must contain only 0 (censored) and 1 (event).")
    if (data["OS.time"] <= 0).any():
        raise ValueError("OS.time must be positive.")
    return genes


def kaplan_meier_estimate(time: np.ndarray, event: np.ndarray) -> pd.DataFrame:
    """Return a Kaplan-Meier curve with Greenwood 95% confidence intervals."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    rows = [
        {
            "time": 0.0,
            "survival_probability": 1.0,
            "ci_lower": 1.0,
            "ci_upper": 1.0,
            "at_risk": int(len(time)),
            "events": 0,
            "censored": 0,
        }
    ]
    survival = 1.0
    greenwood_sum = 0.0

    for current_time in np.sort(np.unique(time)):
        at_risk = int((time >= current_time).sum())
        events = int(((time == current_time) & (event == 1)).sum())
        censored = int(((time == current_time) & (event == 0)).sum())

        if events:
            survival *= 1.0 - events / at_risk
            if at_risk > events:
                greenwood_sum += events / (at_risk * (at_risk - events))

        standard_error = survival * math.sqrt(greenwood_sum)
        ci_lower = max(0.0, survival - 1.96 * standard_error)
        ci_upper = min(1.0, survival + 1.96 * standard_error)
        rows.append(
            {
                "time": float(current_time),
                "survival_probability": float(survival),
                "ci_lower": float(ci_lower),
                "ci_upper": float(ci_upper),
                "at_risk": at_risk,
                "events": events,
                "censored": censored,
            }
        )

    return pd.DataFrame(rows)


def survival_probability_at(km_curve: pd.DataFrame, time_point: float) -> float:
    eligible = km_curve.loc[km_curve["time"] <= time_point, "survival_probability"]
    return float(eligible.iloc[-1]) if not eligible.empty else 1.0


def km_median_survival(km_curve: pd.DataFrame) -> float:
    reached = km_curve.loc[km_curve["survival_probability"] <= 0.5, "time"]
    return float(reached.iloc[0]) if not reached.empty else float("nan")


def logrank_test(
    time: np.ndarray,
    event: np.ndarray,
    high_risk: np.ndarray,
) -> dict[str, float]:
    """Calculate the two-group log-rank statistic with one degree of freedom."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    high_risk = np.asarray(high_risk, dtype=bool)
    observed_high = 0.0
    expected_high = 0.0
    variance = 0.0

    for current_time in np.sort(np.unique(time[event == 1])):
        at_risk = time >= current_time
        n_total = int(at_risk.sum())
        n_high = int((at_risk & high_risk).sum())
        events_now = (time == current_time) & (event == 1)
        d_total = int(events_now.sum())
        d_high = int((events_now & high_risk).sum())

        observed_high += d_high
        expected_high += d_total * n_high / n_total
        if n_total > 1:
            variance += (
                n_high
                * (n_total - n_high)
                * d_total
                * (n_total - d_total)
                / (n_total**2 * (n_total - 1))
            )

    statistic = (observed_high - expected_high) ** 2 / variance if variance > 0 else float("nan")
    p_value = float(chi2.sf(statistic, df=1)) if np.isfinite(statistic) else float("nan")
    return {
        "logrank_statistic": float(statistic),
        "logrank_p_value": p_value,
        "observed_high_risk_events": float(observed_high),
        "expected_high_risk_events": float(expected_high),
    }


def harrell_c_index(time: np.ndarray, event: np.ndarray, risk_score: np.ndarray) -> float:
    """Calculate Harrell's C-index; larger scores indicate higher risk."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    risk_score = np.asarray(risk_score, dtype=float)
    concordant = 0.0
    comparable = 0

    for i in range(len(time) - 1):
        for j in range(i + 1, len(time)):
            if time[i] < time[j] and event[i] == 1:
                earlier, later = i, j
            elif time[j] < time[i] and event[j] == 1:
                earlier, later = j, i
            else:
                continue

            comparable += 1
            if risk_score[earlier] > risk_score[later]:
                concordant += 1.0
            elif risk_score[earlier] == risk_score[later]:
                concordant += 0.5

    return float(concordant / comparable) if comparable else float("nan")


def fit_group_cox_model(
    time: np.ndarray,
    event: np.ndarray,
    high_risk: np.ndarray,
) -> dict[str, float]:
    """Estimate the high-vs-low risk-group hazard ratio using PHReg."""
    model = PHReg(
        endog=np.asarray(time, dtype=float),
        exog=np.asarray(high_risk, dtype=float).reshape(-1, 1),
        status=np.asarray(event, dtype=int),
        ties="breslow",
    )
    result = model.fit(disp=0)
    coefficient = float(result.params[0])
    standard_error = float(result.bse[0])
    return {
        "group_cox_coefficient": coefficient,
        "group_hazard_ratio": float(np.exp(coefficient)),
        "group_hr_ci_lower": float(np.exp(coefficient - 1.96 * standard_error)),
        "group_hr_ci_upper": float(np.exp(coefficient + 1.96 * standard_error)),
        "group_cox_p_value": float(result.pvalues[0]),
    }


def build_group_summary(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries = []
    curves = []
    for group in ["Low risk", "High risk"]:
        subset = predictions.loc[predictions["risk_group"] == group].copy()
        curve = kaplan_meier_estimate(subset["OS.time"], subset["OS"])
        curve.insert(0, "risk_group", group)
        curves.append(curve)
        summaries.append(
            {
                "risk_group": group,
                "sample_count": int(len(subset)),
                "event_count": int(subset["OS"].sum()),
                "censored_count": int((subset["OS"] == 0).sum()),
                "event_rate": float(subset["OS"].mean()),
                "mean_risk_score": float(subset["risk_score"].mean()),
                "median_follow_up_days": float(subset["OS.time"].median()),
                "km_median_survival_days": km_median_survival(curve),
                "km_survival_at_3_years": survival_probability_at(curve, 365.25 * 3),
                "km_survival_at_5_years": survival_probability_at(curve, 365.25 * 5),
            }
        )
    return pd.DataFrame(summaries), pd.concat(curves, ignore_index=True)


def plot_kaplan_meier(
    km_curves: pd.DataFrame,
    group_summary: pd.DataFrame,
    metrics: dict[str, float],
    fig_dir: Path,
) -> None:
    fig, (ax, risk_ax) = plt.subplots(
        2,
        1,
        figsize=(7.4, 6.1),
        dpi=180,
        gridspec_kw={"height_ratios": [4.6, 1.0]},
    )
    colors = {"Low risk": LOW_RISK_COLOR, "High risk": HIGH_RISK_COLOR}
    for group in ["Low risk", "High risk"]:
        curve = km_curves[km_curves["risk_group"] == group]
        sample_count = int(
            group_summary.loc[group_summary["risk_group"] == group, "sample_count"].iloc[0]
        )
        ax.step(
            curve["time"] / 365.25,
            curve["survival_probability"],
            where="post",
            linewidth=2.2,
            color=colors[group],
            label=f"{group} (n={sample_count})",
        )
        ax.fill_between(
            curve["time"] / 365.25,
            curve["ci_lower"],
            curve["ci_upper"],
            step="post",
            color=colors[group],
            alpha=0.14,
            linewidth=0,
        )
        censored = curve[curve["censored"] > 0]
        ax.plot(
            censored["time"] / 365.25,
            censored["survival_probability"],
            linestyle="none",
            marker="|",
            markersize=6,
            markeredgewidth=1.0,
            color=colors[group],
            alpha=0.8,
        )

    annotation = (
        f"Log-rank p = {metrics['logrank_p_value']:.3g}\n"
        f"HR = {metrics['group_hazard_ratio']:.2f} "
        f"(95% CI {metrics['group_hr_ci_lower']:.2f}-{metrics['group_hr_ci_upper']:.2f})\n"
        f"C-index = {metrics['harrell_c_index']:.3f}"
    )
    ax.text(
        0.98,
        0.05,
        annotation,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#B8BEC5"},
    )
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Overall survival probability")
    ax.set_ylim(0, 1.03)
    ax.set_xlim(left=0)
    ax.set_title("Kaplan-Meier survival curves")
    ax.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")

    risk_times = np.arange(0, 21, 5, dtype=float)
    table_rows = []
    for group in ["Low risk", "High risk"]:
        curve = km_curves[km_curves["risk_group"] == group]
        counts = []
        for year in risk_times:
            later_rows = curve[curve["time"] >= year * 365.25]
            counts.append(int(later_rows.iloc[0]["at_risk"]) if not later_rows.empty else 0)
        table_rows.append(counts)

    risk_ax.axis("off")
    risk_ax.text(
        0.0,
        0.96,
        "Number at risk",
        transform=risk_ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        fontweight="bold",
    )
    risk_table = risk_ax.table(
        cellText=table_rows,
        rowLabels=["Low risk", "High risk"],
        colLabels=[f"{int(year)} y" for year in risk_times],
        cellLoc="center",
        rowLoc="right",
        loc="center",
        edges="open",
    )
    risk_table.auto_set_font_size(False)
    risk_table.set_fontsize(8.5)
    risk_table.scale(1.0, 1.15)
    fig.tight_layout()
    fig.savefig(fig_dir / "kaplan_meier_curve.png", bbox_inches="tight")
    plt.close(fig)


def plot_risk_distribution(predictions: pd.DataFrame, threshold: float, fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=180)
    for group, color in [("Low risk", LOW_RISK_COLOR), ("High risk", HIGH_RISK_COLOR)]:
        values = predictions.loc[predictions["risk_group"] == group, "risk_score"]
        ax.hist(values, bins=24, alpha=0.74, label=group, color=color, edgecolor="white")
    ax.axvline(
        threshold,
        color=NEUTRAL_COLOR,
        linestyle="--",
        linewidth=1.5,
        label=f"Mean threshold = {threshold:.3f}",
    )
    ax.set_xlabel("Fixed-model risk score")
    ax.set_ylabel("Number of samples")
    ax.set_title("Distribution of inferred risk scores")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "risk_score_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_model_coefficients(coef: pd.DataFrame, fig_dir: Path) -> None:
    ordered = coef.sort_values("coef").copy()
    colors = np.where(ordered["coef"] >= 0, HIGH_RISK_COLOR, LOW_RISK_COLOR)
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=180)
    ax.barh(ordered["gene"], ordered["coef"], color=colors, alpha=0.88)
    ax.axvline(0, color=NEUTRAL_COLOR, linewidth=1)
    ax.set_xlabel("Cox coefficient supplied in MMR.zip")
    ax.set_ylabel("Gene")
    ax.set_title("Coefficients used by the fixed risk model")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fixed_model_coefficients.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fixed-model MMR survival inference.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Prepared input data")
    parser.add_argument("--coef", type=Path, default=DEFAULT_COEF, help="Fixed Cox coefficients")
    parser.add_argument("--tables", type=Path, default=DEFAULT_TABLE_DIR, help="Output table folder")
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIG_DIR, help="Output figure folder")
    args = parser.parse_args()

    args.tables.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.data)
    coef = pd.read_csv(args.coef)
    genes = validate_inputs(data, coef)

    risk_score = data[genes].to_numpy(dtype=float) @ coef["coef"].to_numpy(dtype=float)
    threshold = float(np.mean(risk_score))
    standardized_score = (risk_score - threshold) / np.std(risk_score, ddof=0)
    high_risk = risk_score > threshold
    event = data["OS"].astype(int).to_numpy()
    time = data["OS.time"].astype(float).to_numpy()

    optional_columns = [
        column
        for column in ["pathologic_stage", "PAM50Call_RNAseq"]
        if column in data.columns
    ]
    predictions = data[["sampleID", "OS", "OS.time", *optional_columns]].copy()
    predictions["risk_score"] = risk_score
    predictions["standardized_risk_score"] = standardized_score
    predictions["risk_group"] = np.where(high_risk, "High risk", "Low risk")

    group_summary, km_curves = build_group_summary(predictions)
    metrics = {
        "analysis_type": "fixed-model survival inference",
        "sample_count": int(len(data)),
        "event_count": int(event.sum()),
        "censored_count": int((event == 0).sum()),
        "risk_threshold_rule": "risk score greater than the sample mean",
        "risk_threshold": threshold,
        "harrell_c_index": harrell_c_index(time, event, risk_score),
        **logrank_test(time, event, high_risk),
        **fit_group_cox_model(time, event, high_risk),
    }

    predictions.to_csv(args.tables / "basic_survival_predictions.csv", index=False)
    group_summary.to_csv(args.tables / "risk_group_summary.csv", index=False)
    km_curves.to_csv(args.tables / "kaplan_meier_curve_data.csv", index=False)
    pd.DataFrame([metrics]).to_csv(args.tables / "basic_survival_metrics.csv", index=False)
    (args.tables / "basic_survival_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    provenance = {
        "model_source": "MMR/LMcox.csv in the supplied MMR.zip archive",
        "model_training_performed": False,
        "selected_genes": genes,
        "risk_score": "sum(gene expression multiplied by the supplied Cox coefficient)",
        "risk_group_rule": "High risk if raw risk score is greater than its sample mean",
        "outcome": "Overall survival with censoring",
        "primary_statistics": [
            "Kaplan-Meier estimates",
            "two-sided log-rank test",
            "Cox hazard ratio for high versus low risk",
            "Harrell C-index",
        ],
        "interpretation_limit": (
            "This is a teaching reproduction on data from the supplied archive, "
            "not an independent clinical validation."
        ),
    }
    (args.tables / "experiment_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    plot_kaplan_meier(km_curves, group_summary, metrics, args.figures)
    plot_risk_distribution(predictions, threshold, args.figures)
    plot_model_coefficients(coef, args.figures)

    print("Fixed-model survival inference finished.")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("\nRisk group summary:")
    print(group_summary.to_string(index=False))


if __name__ == "__main__":
    main()
