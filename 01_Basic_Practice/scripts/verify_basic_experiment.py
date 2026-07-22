"""Verify the generated files and numerical consistency of the basic practice."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.duration.survfunc import survdiff


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"


def require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"Missing or empty output: {path}")


def main() -> None:
    expected_files = [
        DATA_DIR / "basic_inference_input.csv",
        DATA_DIR / "cox_coefficients.csv",
        TABLE_DIR / "basic_survival_predictions.csv",
        TABLE_DIR / "basic_survival_metrics.csv",
        TABLE_DIR / "basic_survival_metrics.json",
        TABLE_DIR / "risk_group_summary.csv",
        TABLE_DIR / "kaplan_meier_curve_data.csv",
        TABLE_DIR / "experiment_provenance.json",
        FIGURE_DIR / "kaplan_meier_curve.png",
        FIGURE_DIR / "risk_score_distribution.png",
        FIGURE_DIR / "fixed_model_coefficients.png",
    ]
    for path in expected_files:
        require_file(path)

    data = pd.read_csv(DATA_DIR / "basic_inference_input.csv")
    coef = pd.read_csv(DATA_DIR / "cox_coefficients.csv")
    predictions = pd.read_csv(TABLE_DIR / "basic_survival_predictions.csv")
    metrics = json.loads((TABLE_DIR / "basic_survival_metrics.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(TABLE_DIR / "risk_group_summary.csv")

    assert len(data) == 580, "The supplied archive should yield 580 matched samples."
    assert int(data["OS"].sum()) == 101, "The supplied archive should yield 101 OS events."
    assert data["sampleID"].is_unique, "Sample identifiers must be unique."
    assert len(coef) == 10, "LMcox.csv should provide ten model genes."
    assert len(predictions) == len(data), "Every input sample must receive one prediction."
    assert int(summary["sample_count"].sum()) == len(data), "Risk-group counts must cover all samples."

    genes = coef["gene"].tolist()
    recomputed = data[genes].to_numpy(float) @ coef["coef"].to_numpy(float)
    assert np.allclose(
        recomputed,
        predictions["risk_score"].to_numpy(float),
    ), "Saved risk scores do not match the fixed Cox formula."

    threshold = float(recomputed.mean())
    expected_groups = np.where(recomputed > threshold, "High risk", "Low risk")
    assert np.array_equal(
        expected_groups,
        predictions["risk_group"].to_numpy(),
    ), "Risk groups do not follow the mean-score rule."

    assert np.isfinite(metrics["harrell_c_index"])
    assert np.isfinite(metrics["logrank_p_value"])
    assert np.isfinite(metrics["group_hazard_ratio"])
    assert metrics["group_hazard_ratio"] > 0

    logrank_statistic, logrank_p_value = survdiff(
        predictions["OS.time"],
        predictions["OS"],
        predictions["risk_group"] == "High risk",
    )
    assert np.isclose(logrank_statistic, metrics["logrank_statistic"])
    assert np.isclose(logrank_p_value, metrics["logrank_p_value"])

    print("All basic-practice verification checks passed.")
    print(
        f"Samples={len(data)}, events={int(data['OS'].sum())}, "
        f"log-rank p={metrics['logrank_p_value']:.4g}, "
        f"HR={metrics['group_hazard_ratio']:.3f}, "
        f"C-index={metrics['harrell_c_index']:.3f}"
    )


if __name__ == "__main__":
    main()
