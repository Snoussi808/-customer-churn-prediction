"""
Phase 0 Exit Check & Environment Verification Test Suite.
Verifies project directories, Python runtime, installed libraries, and dataset integrity.
"""

import sys
from pathlib import Path
import pytest
import pandas as pd

from src.config import (
    PROJECT_ROOT,
    RAW_DATA_PATH,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    NOTEBOOKS_DIR,
    DOCS_DIR,
    TARGET_COL,
    ID_COL,
    NUMERICAL_COLS,
    CATEGORICAL_COLS,
    RANDOM_STATE,
)


def test_python_version():
    """Verify Python version is 3.11 or higher."""
    assert sys.version_info >= (3, 11), f"Expected Python >= 3.11, got {sys.version}"


def test_core_dependencies_importable():
    """Verify all required ML and deployment packages are installed and importable."""
    import numpy as np
    import pandas as pd
    import sklearn
    import xgboost as xgb
    import shap
    import joblib
    import matplotlib
    import seaborn as sns
    import fastapi
    import pydantic

    assert np.__version__ is not None
    assert pd.__version__ is not None
    assert sklearn.__version__ is not None
    assert xgb.__version__ is not None
    assert shap.__version__ is not None
    assert joblib.__version__ is not None
    assert matplotlib.__version__ is not None
    assert sns.__version__ is not None
    assert fastapi.__version__ is not None
    assert pydantic.__version__ is not None


def test_project_structure():
    """Verify all required directories and governance documents exist."""
    assert PROJECT_ROOT.exists()
    assert RAW_DATA_DIR.exists()
    assert PROCESSED_DATA_DIR.exists()
    assert NOTEBOOKS_DIR.exists()
    assert DOCS_DIR.exists()

    # Required docs
    assert (DOCS_DIR / "project_charter.md").exists()
    assert (DOCS_DIR / "dataset_info.md").exists()
    assert (PROJECT_ROOT / "README.md").exists()
    assert (PROJECT_ROOT / "requirements.txt").exists()
    assert (PROJECT_ROOT / "pyproject.toml").exists()
    assert (PROJECT_ROOT / ".gitignore").exists()


def test_dataset_integrity():
    """Verify the raw IBM Telco Customer Churn dataset meets all specifications."""
    assert RAW_DATA_PATH.exists(), f"Dataset not found at {RAW_DATA_PATH}"
    assert RAW_DATA_PATH.stat().st_size > 500_000, "Dataset file seems incomplete"

    df = pd.read_csv(RAW_DATA_PATH)

    # Dimensional check
    assert df.shape == (7043, 21), f"Expected shape (7043, 21), got {df.shape}"

    # Target variable check
    assert TARGET_COL in df.columns
    target_counts = df[TARGET_COL].value_counts().to_dict()
    assert "Yes" in target_counts and "No" in target_counts
    assert target_counts["Yes"] == 1869, f"Expected 1869 Yes, got {target_counts['Yes']}"
    assert target_counts["No"] == 5174, f"Expected 5174 No, got {target_counts['No']}"

    # ID uniqueness check
    assert ID_COL in df.columns
    assert df[ID_COL].nunique() == 7043, "customerID must be unique across all rows"

    # Feature completeness check
    all_expected = {ID_COL, TARGET_COL} | set(NUMERICAL_COLS) | set(CATEGORICAL_COLS)
    assert all_expected.issubset(set(df.columns)), f"Missing columns: {all_expected - set(df.columns)}"


def test_reproducibility_config():
    """Verify central configuration defines deterministic random seeds."""
    assert isinstance(RANDOM_STATE, int)
    assert RANDOM_STATE == 42
