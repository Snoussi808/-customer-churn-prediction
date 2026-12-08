"""
Phase 2 Exit Check Test Suite: Data Cleaning & Preprocessing.
Verifies cleaning, type corrections, leakage-free stratified splitting,
sklearn preprocessing pipeline reproducibility, and persisted artifacts.
"""

import json

import joblib
import numpy as np
import pandas as pd

from src.config import ID_COL, NUMERICAL_COLS, PROCESSED_DATA_DIR, TARGET_COL
from src.data.inspect_data import load_raw_data
from src.data.preprocess import (
    PHASE2_JSON_PATH,
    PHASE2_MD_PATH,
    PREPROCESSOR_PATH,
    clean_dataset,
    run_preprocessing_pipeline,
    split_dataset,
)


def test_clean_dataset_handles_blanks_duplicates_and_types():
    """Verify cleaning drops customerID, removes duplicates, coerces TotalCharges, and maps Churn."""
    raw_df = load_raw_data()
    # Inject a duplicate row to verify deduplication
    df_with_dup = pd.concat([raw_df, raw_df.iloc[[0]]], ignore_index=True)

    cleaned, stats = clean_dataset(df_with_dup)

    assert stats["duplicates_removed"] == 1
    assert len(cleaned) == 7043
    assert ID_COL not in cleaned.columns
    assert pd.api.types.is_float_dtype(cleaned["TotalCharges"])
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert set(cleaned[TARGET_COL].unique()) == {0, 1}
    assert set(cleaned["SeniorCitizen"].unique()) == {"No", "Yes"}


def test_split_dataset_is_stratified_and_leakage_free():
    """Verify train/val/test splits have zero index overlap and preserve churn distribution."""
    raw_df = load_raw_data()
    cleaned, _ = clean_dataset(raw_df)

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(cleaned)

    assert len(X_train) + len(X_val) + len(X_test) == len(cleaned)
    assert len(set(X_train.index) & set(X_val.index)) == 0
    assert len(set(X_train.index) & set(X_test.index)) == 0
    assert len(set(X_val.index) & set(X_test.index)) == 0

    overall_rate = cleaned[TARGET_COL].mean()
    for y_part in (y_train, y_val, y_test):
        assert abs(y_part.mean() - overall_rate) < 0.005


def test_preprocessing_pipeline_outputs_and_reproducibility():
    """Verify saved artifacts, zero NaNs/Infs, scaling, and joblib reload equivalence."""
    report = run_preprocessing_pipeline()

    assert PREPROCESSOR_PATH.exists()
    assert PHASE2_JSON_PATH.exists()
    assert PHASE2_MD_PATH.exists()

    for fname in (
        "train_clean.csv",
        "val_clean.csv",
        "test_clean.csv",
        "X_train.csv",
        "X_val.csv",
        "X_test.csv",
        "y_train.csv",
        "y_val.csv",
        "y_test.csv",
    ):
        assert (PROCESSED_DATA_DIR / fname).exists(), f"Missing processed artifact: {fname}"

    X_train = pd.read_csv(PROCESSED_DATA_DIR / "X_train.csv")
    X_val = pd.read_csv(PROCESSED_DATA_DIR / "X_val.csv")
    X_test = pd.read_csv(PROCESSED_DATA_DIR / "X_test.csv")

    assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1]
    assert X_train.shape[1] == report["encoding"]["encoded_feature_count"]
    assert not X_train.isna().any().any()
    assert not X_val.isna().any().any()
    assert not X_test.isna().any().any()
    assert np.isfinite(X_train.to_numpy()).all()

    # Numerical features in X_train should be standardized (~0 mean, ~1 std)
    for col in NUMERICAL_COLS:
        assert abs(X_train[col].mean()) < 1e-6
        assert abs(X_train[col].std(ddof=0) - 1.0) < 1e-6

    # Reloaded preprocessor must reproduce X_val identically
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    val_clean = pd.read_csv(PROCESSED_DATA_DIR / "val_clean.csv").drop(columns=[TARGET_COL])
    retransformed = preprocessor.transform(val_clean)
    assert np.allclose(retransformed, X_val.to_numpy())

    with open(PHASE2_JSON_PATH, "r", encoding="utf-8") as f:
        saved_report = json.load(f)
    assert saved_report["splits"]["train"]["rows"] == len(X_train)
