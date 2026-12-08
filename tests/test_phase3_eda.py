"""
Phase 3 Exit Check Test Suite: Exploratory Data Analysis (EDA).
Verifies training-split EDA computations, segment patterns,
generated visualization PNGs, and EDA report artifacts.
"""

import json

from src.config import NOTEBOOKS_DIR
from src.data.eda import (
    FIGURES_DIR,
    PHASE3_JSON_PATH,
    PHASE3_MD_PATH,
    analyze_demographics_and_account,
    analyze_numerical_churn_patterns,
    analyze_segment_churn_patterns,
    compute_correlations,
    load_training_data,
    run_eda_pipeline,
)


def test_eda_runs_on_training_split_only():
    """Verify EDA loads only the 4,577-row training split to avoid test leakage."""
    df = load_training_data()
    assert len(df) == 4577
    assert set(df["Churn"].unique()) == {0, 1}


def test_eda_captures_core_churn_patterns():
    """Verify numerical, demographic, and segment churn patterns match expected domain behavior."""
    df = load_training_data()

    num_patterns = analyze_numerical_churn_patterns(df)
    assert num_patterns["tenure"]["churned"]["median"] < num_patterns["tenure"]["retained"]["median"]
    assert num_patterns["MonthlyCharges"]["churned"]["median"] > num_patterns["MonthlyCharges"]["retained"]["median"]
    assert num_patterns["tenure"]["correlation_with_churn"] < 0

    demo_acc = analyze_demographics_and_account(df)
    contract_rates = {row["category"]: row["churn_rate_pct"] for row in demo_acc["account_and_services"]["Contract"]}
    assert contract_rates["Month-to-month"] > contract_rates["One year"] > contract_rates["Two year"]

    segments = analyze_segment_churn_patterns(df)
    cohort_rates = {row["category"]: row["churn_rate_pct"] for row in segments["tenure_cohorts"]}
    assert cohort_rates["0-12 months"] > cohort_rates["49-72 months"]

    corr = compute_correlations(df)
    assert corr["Churn"]["Churn"] == 1.0


def test_phase3_artifacts_figures_and_notebook_exist():
    """Verify Phase 3 JSON summary, Markdown report, 4 PNG figures, and notebook are generated."""
    summary = run_eda_pipeline()

    assert PHASE3_JSON_PATH.exists()
    assert PHASE3_MD_PATH.exists()
    assert (NOTEBOOKS_DIR / "03_exploratory_data_analysis.ipynb").exists()

    assert len(summary["figures"]) == 4
    for fig_name in summary["figures"]:
        fig_path = FIGURES_DIR / fig_name
        assert fig_path.exists(), f"Missing EDA figure: {fig_path}"
        assert fig_path.stat().st_size > 10_000, f"EDA figure appears empty: {fig_path}"

    with open(PHASE3_JSON_PATH, "r", encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["train_rows"] == 4577

    md_text = PHASE3_MD_PATH.read_text(encoding="utf-8")
    assert "Contract" in md_text and "tenure" in md_text and "MonthlyCharges" in md_text
