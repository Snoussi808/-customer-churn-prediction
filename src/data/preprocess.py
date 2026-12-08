"""
Phase 2: Data Cleaning & Preprocessing module.
Handles missing/blank values, duplicate removal, data type corrections,
leakage-free stratified train/val/test splitting, and a reproducible
scikit-learn ColumnTransformer preprocessing pipeline.
"""

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_COLS,
    DOCS_DIR,
    ID_COL,
    MODELS_DIR,
    NUMERICAL_COLS,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    REPORTS_DIR,
    TARGET_COL,
    TEST_SIZE,
    VAL_SIZE,
)
from src.data.inspect_data import load_raw_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
PHASE2_JSON_PATH = REPORTS_DIR / "phase2_preprocessing_report.json"
PHASE2_MD_PATH = DOCS_DIR / "preprocessing_report.md"


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Clean raw Telco Customer Churn DataFrame:
    - Remove exact duplicate rows
    - Drop unique identifier column (customerID)
    - Strip whitespace on string columns
    - Coerce TotalCharges to float64 and impute tenure==0 blanks with 0.0
    - Normalize SeniorCitizen to 'No'/'Yes' string categories
    - Encode target Churn ('Yes' -> 1, 'No' -> 0)
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_rows - len(cleaned)

    if ID_COL in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COL])

    obj_cols = cleaned.select_dtypes(include=["object"]).columns
    for col in obj_cols:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # Coerce TotalCharges from object to numeric; blank strings become NaN
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    total_charges_nans = int(cleaned["TotalCharges"].isna().sum())

    # Customers with tenure == 0 have accrued $0.00 in TotalCharges
    zero_tenure_mask = cleaned["TotalCharges"].isna() & (cleaned["tenure"] == 0)
    cleaned.loc[zero_tenure_mask, "TotalCharges"] = 0.0

    # Normalize SeniorCitizen (0/1 int) to match binary categorical string convention
    if "SeniorCitizen" in cleaned.columns:
        cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].map(
            {0: "No", 1: "Yes", "0": "No", "1": "Yes", "No": "No", "Yes": "Yes"}
        )

    if TARGET_COL in cleaned.columns:
        cleaned[TARGET_COL] = cleaned[TARGET_COL].map({"No": 0, "Yes": 1}).astype(int)

    stats = {
        "initial_rows": initial_rows,
        "cleaned_rows": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "total_charges_blanks_imputed": total_charges_nans,
    }
    logger.info(f"Data cleaning complete: {stats}")
    return cleaned, stats


def split_dataset(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Perform leakage-free stratified split into train, validation, and test sets.
    Default proportions: 65% train, 15% validation, 20% test.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    val_relative_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_relative_size,
        stratify=y_train_val,
        random_state=random_state,
    )

    logger.info(
        f"Stratified split complete — train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessing_pipeline(
    numerical_cols: list[str] = NUMERICAL_COLS,
    categorical_cols: list[str] = CATEGORICAL_COLS,
) -> ColumnTransformer:
    """
    Build a reproducible scikit-learn ColumnTransformer:
    - Numerical: median imputation + StandardScaler
    - Categorical: most_frequent imputation + OneHotEncoder(drop='if_binary', handle_unknown='ignore')
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def _to_feature_dataframe(transformed: np.ndarray, feature_names: np.ndarray, index: pd.Index) -> pd.DataFrame:
    """Convert transformed numpy array into a named DataFrame preserving index."""
    return pd.DataFrame(transformed, columns=list(feature_names), index=index)


def render_preprocessing_markdown(report: dict[str, Any]) -> str:
    """Format Phase 2 preprocessing summary into Markdown documentation."""
    cleaning = report["cleaning"]
    splits = report["splits"]
    encoding = report["encoding"]

    lines = [
        "# Phase 2: Data Cleaning & Preprocessing Report",
        "",
        "> **Status:** Clean, reproducible preprocessing pipeline ready for modeling.",
        "",
        "---",
        "",
        "## 1. Data Cleaning Summary",
        "",
        f"- **Initial Rows:** {cleaning['initial_rows']:,}",
        f"- **Cleaned Rows:** {cleaning['cleaned_rows']:,}",
        f"- **Duplicates Removed:** {cleaning['duplicates_removed']}",
        f"- **Identifier Dropped:** `{ID_COL}`",
        f"- **`TotalCharges` Blanks Imputed (`tenure == 0` → `0.0`):** {cleaning['total_charges_blanks_imputed']}",
        "- **Target (`Churn`) Mapping:** `No → 0`, `Yes → 1`",
        "- **`SeniorCitizen` Normalization:** `0 → No`, `1 → Yes`",
        "",
        "---",
        "",
        "## 2. Leakage-Free Stratified Splits",
        "",
        "| Split | Rows | Share | Churn Rate |",
        "|---|---:|---:|---:|",
    ]
    for name in ("train", "val", "test"):
        info = splits[name]
        lines.append(
            f"| `{name}` | {info['rows']:,} | {info['share_pct']}% | {info['churn_rate_pct']}% |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Feature Encoding & Scaling",
            "",
            f"- **Raw Feature Count:** {encoding['raw_feature_count']}",
            f"- **Encoded Feature Count:** {encoding['encoded_feature_count']}",
            f"- **Numerical Scaling:** `SimpleImputer(strategy='median')` + `StandardScaler` on `{', '.join(NUMERICAL_COLS)}`",
            "- **Categorical Encoding:** `SimpleImputer(strategy='most_frequent')` + `OneHotEncoder(drop='if_binary', handle_unknown='ignore')`",
            "- **Fit Policy:** Fitted strictly on `X_train`; `X_val` and `X_test` transformed only.",
            f"- **Saved Preprocessor Artifact:** `{PREPROCESSOR_PATH.name}`",
            "",
        ]
    )
    return "\n".join(lines)


def run_preprocessing_pipeline(
    raw_path: Path = RAW_DATA_PATH,
    processed_dir: Path = PROCESSED_DATA_DIR,
    preprocessor_path: Path = PREPROCESSOR_PATH,
    json_out: Path = PHASE2_JSON_PATH,
    md_out: Path = PHASE2_MD_PATH,
) -> dict[str, Any]:
    """Execute end-to-end Phase 2 cleaning, splitting, fitting, and persistence."""
    raw_df = load_raw_data(raw_path)
    cleaned_df, cleaning_stats = clean_dataset(raw_df)

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(cleaned_df)

    processed_dir.mkdir(parents=True, exist_ok=True)
    preprocessor_path.parent.mkdir(parents=True, exist_ok=True)

    # Save cleaned un-encoded splits for Phase 3 EDA (without test leakage)
    for name, X_part, y_part in [
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        part_df = X_part.copy()
        part_df[TARGET_COL] = y_part
        part_df.to_csv(processed_dir / f"{name}_clean.csv", index=False)

    # Fit preprocessor strictly on training features
    preprocessor = build_preprocessing_pipeline()
    X_train_arr = preprocessor.fit_transform(X_train)
    X_val_arr = preprocessor.transform(X_val)
    X_test_arr = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()
    X_train_proc = _to_feature_dataframe(X_train_arr, feature_names, X_train.index)
    X_val_proc = _to_feature_dataframe(X_val_arr, feature_names, X_val.index)
    X_test_proc = _to_feature_dataframe(X_test_arr, feature_names, X_test.index)

    X_train_proc.to_csv(processed_dir / "X_train.csv", index=False)
    X_val_proc.to_csv(processed_dir / "X_val.csv", index=False)
    X_test_proc.to_csv(processed_dir / "X_test.csv", index=False)
    y_train.to_frame(name=TARGET_COL).to_csv(processed_dir / "y_train.csv", index=False)
    y_val.to_frame(name=TARGET_COL).to_csv(processed_dir / "y_val.csv", index=False)
    y_test.to_frame(name=TARGET_COL).to_csv(processed_dir / "y_test.csv", index=False)

    joblib.dump(preprocessor, preprocessor_path)
    logger.info(f"Saved fitted preprocessor to: {preprocessor_path}")

    total_rows = len(cleaned_df)
    report: dict[str, Any] = {
        "cleaning": cleaning_stats,
        "splits": {
            "train": {
                "rows": len(X_train),
                "share_pct": round(len(X_train) / total_rows * 100, 2),
                "churn_rate_pct": round(float(y_train.mean()) * 100, 2),
            },
            "val": {
                "rows": len(X_val),
                "share_pct": round(len(X_val) / total_rows * 100, 2),
                "churn_rate_pct": round(float(y_val.mean()) * 100, 2),
            },
            "test": {
                "rows": len(X_test),
                "share_pct": round(len(X_test) / total_rows * 100, 2),
                "churn_rate_pct": round(float(y_test.mean()) * 100, 2),
            },
        },
        "encoding": {
            "raw_feature_count": int(X_train.shape[1]),
            "encoded_feature_count": int(X_train_proc.shape[1]),
            "encoded_feature_names": list(feature_names),
        },
    }

    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(md_out, "w", encoding="utf-8") as f:
        f.write(render_preprocessing_markdown(report))

    logger.info(
        f"Phase 2 preprocessing complete: {X_train_proc.shape[1]} encoded features | "
        f"Saved artifacts to {processed_dir}"
    )
    return report


def main() -> dict[str, Any]:
    """CLI entrypoint for Phase 2 data cleaning & preprocessing."""
    return run_preprocessing_pipeline()


if __name__ == "__main__":
    main()
