"""
Phase 1 Exit Check Test Suite: Data Collection & Understanding.
Verifies dataset profiling, column classification, target distribution analysis,
and generated documentation artifacts.
"""

import json

from src.config import (
    CATEGORICAL_COLS,
    ID_COL,
    NOTEBOOKS_DIR,
    NUMERICAL_COLS,
    TARGET_COL,
)
from src.data.inspect_data import (
    PHASE1_JSON_PATH,
    PHASE1_MD_PATH,
    analyze_target_distribution,
    generate_reports,
    identify_column_types,
    load_raw_data,
    profile_dataset,
)


def test_column_type_identification():
    """Verify identifier, target, numerical, and categorical columns are all classified."""
    df = load_raw_data()
    col_types = identify_column_types(df)

    assert col_types["identifier"] == [ID_COL]
    assert col_types["target"] == [TARGET_COL]
    assert set(col_types["semantic_numerical"]) == set(NUMERICAL_COLS)
    assert set(col_types["semantic_categorical"]) == set(CATEGORICAL_COLS)

    total_classified = (
        len(col_types["identifier"])
        + len(col_types["target"])
        + len(col_types["semantic_numerical"])
        + len(col_types["semantic_categorical"])
    )
    assert total_classified == 21


def test_target_distribution_analysis():
    """Verify Churn distribution counts, percentages, and imbalance ratio."""
    df = load_raw_data()
    dist = analyze_target_distribution(df)

    assert dist["total_records"] == 7043
    assert dist["counts"] == {"No": 5174, "Yes": 1869}
    assert dist["percentages"]["No"] == 73.46
    assert dist["percentages"]["Yes"] == 26.54
    assert dist["imbalance_ratio"] == 2.77


def test_profile_captures_total_charges_blanks():
    """Verify inspection detects the 11 blank string values in TotalCharges."""
    df = load_raw_data()
    profile = profile_dataset(df)

    assert profile["dimensions"]["rows"] == 7043
    assert profile["dimensions"]["columns"] == 21
    assert profile["dimensions"]["duplicate_rows"] == 0
    assert profile["dimensions"]["duplicate_ids"] == 0

    total_charges_num = profile["numerical_summary"]["TotalCharges"]
    assert total_charges_num["raw_dtype"] == "object"
    assert total_charges_num["coerced_nan_count"] == 11

    schema_map = {item["column"]: item for item in profile["schema"]}
    assert schema_map["TotalCharges"]["blank_string_count"] == 11


def test_phase1_artifacts_and_exit_check():
    """Verify JSON profile, Markdown report, and Phase 1 notebook exist and document all 21 features."""
    generate_reports()

    assert PHASE1_JSON_PATH.exists()
    assert PHASE1_MD_PATH.exists()
    assert (NOTEBOOKS_DIR / "01_data_collection_and_understanding.ipynb").exists()

    with open(PHASE1_JSON_PATH, "r", encoding="utf-8") as f:
        saved_profile = json.load(f)
    assert len(saved_profile["schema"]) == 21

    md_text = PHASE1_MD_PATH.read_text(encoding="utf-8")
    for col in [ID_COL, TARGET_COL] + NUMERICAL_COLS + CATEGORICAL_COLS:
        assert f"`{col}`" in md_text, f"Column {col} missing from Phase 1 Markdown report"
