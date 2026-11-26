"""
Phase 1: Data Collection & Understanding module.
Loads the raw Telco Customer Churn dataset, profiles dimensions, data types,
numerical/categorical columns, missing/blank values, and target distribution,
and generates structured JSON and Markdown documentation artifacts.
"""

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    CATEGORICAL_COLS,
    DOCS_DIR,
    ID_COL,
    NUMERICAL_COLS,
    RAW_DATA_PATH,
    REPORTS_DIR,
    TARGET_COL,
)
from src.data.download_data import download_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PHASE1_JSON_PATH = REPORTS_DIR / "phase1_data_profile.json"
PHASE1_MD_PATH = DOCS_DIR / "data_understanding_report.md"

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "customerID": "Unique customer identifier",
    "gender": "Customer gender (Female, Male)",
    "SeniorCitizen": "Whether the customer is a senior citizen (1 = Yes, 0 = No)",
    "Partner": "Whether the customer has a partner (Yes, No)",
    "Dependents": "Whether the customer has dependents (Yes, No)",
    "tenure": "Number of months the customer has stayed with the company",
    "PhoneService": "Whether the customer has a phone service (Yes, No)",
    "MultipleLines": "Whether the customer has multiple lines (Yes, No, No phone service)",
    "InternetService": "Customer internet service provider (DSL, Fiber optic, No)",
    "OnlineSecurity": "Whether the customer has online security add-on (Yes, No, No internet service)",
    "OnlineBackup": "Whether the customer has online backup add-on (Yes, No, No internet service)",
    "DeviceProtection": "Whether the customer has device protection add-on (Yes, No, No internet service)",
    "TechSupport": "Whether the customer has tech support add-on (Yes, No, No internet service)",
    "StreamingTV": "Whether the customer has streaming TV add-on (Yes, No, No internet service)",
    "StreamingMovies": "Whether the customer has streaming movies add-on (Yes, No, No internet service)",
    "Contract": "The contract term of the customer (Month-to-month, One year, Two year)",
    "PaperlessBilling": "Whether the customer has paperless billing (Yes, No)",
    "PaymentMethod": "The customer payment method (Electronic check, Mailed check, Bank transfer, Credit card)",
    "MonthlyCharges": "The amount charged to the customer monthly ($)",
    "TotalCharges": "The total amount charged to the customer ($)",
    "Churn": "Target variable: whether the customer churned within the last month (Yes, No)",
}


def load_raw_data(file_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Ensure raw dataset exists and load it into a DataFrame."""
    if not file_path.exists():
        download_dataset()
    return pd.read_csv(file_path)


def identify_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """
    Identify raw pandas dtypes alongside semantic column groupings
    (identifier, numerical, categorical, target).
    """
    pandas_numeric = df.select_dtypes(include=["number"]).columns.tolist()
    pandas_categorical = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    return {
        "identifier": [ID_COL] if ID_COL in df.columns else [],
        "target": [TARGET_COL] if TARGET_COL in df.columns else [],
        "semantic_numerical": [c for c in NUMERICAL_COLS if c in df.columns],
        "semantic_categorical": [c for c in CATEGORICAL_COLS if c in df.columns],
        "pandas_numeric": pandas_numeric,
        "pandas_object": pandas_categorical,
    }


def analyze_target_distribution(df: pd.DataFrame, target_col: str = TARGET_COL) -> dict[str, Any]:
    """Compute counts, percentages, and imbalance ratio for the target variable."""
    counts = df[target_col].value_counts(dropna=False).to_dict()
    total = len(df)
    percentages = {str(k): round(v / total * 100, 2) for k, v in counts.items()}
    majority = max(counts.values())
    minority = min(counts.values())
    imbalance_ratio = round(majority / minority, 2) if minority > 0 else None

    return {
        "target_column": target_col,
        "total_records": total,
        "counts": {str(k): int(v) for k, v in counts.items()},
        "percentages": percentages,
        "imbalance_ratio": imbalance_ratio,
    }


def inspect_columns(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Build per-column metadata including dtype, nulls, blanks, and cardinality."""
    records: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        blank_count = int(series.astype(str).str.strip().eq("").sum()) if series.dtype == object else 0
        nunique = int(series.nunique(dropna=True))

        if col == ID_COL:
            semantic_role = "identifier"
        elif col == TARGET_COL:
            semantic_role = "target"
        elif col in NUMERICAL_COLS:
            semantic_role = "numerical"
        else:
            semantic_role = "categorical"

        sample_values = [str(v) for v in series.dropna().unique()[:4]]
        records.append(
            {
                "column": col,
                "pandas_dtype": str(series.dtype),
                "semantic_role": semantic_role,
                "non_null_count": int(series.notna().sum()),
                "null_count": null_count,
                "blank_string_count": blank_count,
                "unique_values": nunique,
                "sample_values": sample_values,
                "description": FEATURE_DESCRIPTIONS.get(col, ""),
            }
        )
    return records


def summarize_numerical_features(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute descriptive statistics for semantic numerical columns (coercing TotalCharges)."""
    summary: dict[str, dict[str, Any]] = {}
    for col in NUMERICAL_COLS:
        if col not in df.columns:
            continue
        coerced = pd.to_numeric(df[col], errors="coerce")
        coerced_na = int(coerced.isna().sum())
        desc = coerced.describe()
        summary[col] = {
            "raw_dtype": str(df[col].dtype),
            "coerced_nan_count": coerced_na,
            "count": int(desc["count"]),
            "mean": round(float(desc["mean"]), 4),
            "std": round(float(desc["std"]), 4),
            "min": round(float(desc["min"]), 4),
            "q25": round(float(desc["25%"]), 4),
            "median": round(float(desc["50%"]), 4),
            "q75": round(float(desc["75%"]), 4),
            "max": round(float(desc["max"]), 4),
        }
    return summary


def summarize_categorical_features(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute cardinality and value distributions for semantic categorical columns."""
    summary: dict[str, dict[str, Any]] = {}
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        vc = df[col].value_counts(dropna=False)
        summary[col] = {
            "raw_dtype": str(df[col].dtype),
            "cardinality": int(df[col].nunique(dropna=True)),
            "value_counts": {str(k): int(v) for k, v in vc.to_dict().items()},
        }
    return summary


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Run full Phase 1 data understanding profile on the raw DataFrame."""
    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df[ID_COL].duplicated().sum()) if ID_COL in df.columns else 0
    memory_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 4)

    return {
        "dimensions": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "duplicate_rows": duplicate_rows,
            "duplicate_ids": duplicate_ids,
            "memory_usage_mb": memory_mb,
        },
        "column_types": identify_column_types(df),
        "target_distribution": analyze_target_distribution(df),
        "schema": inspect_columns(df),
        "numerical_summary": summarize_numerical_features(df),
        "categorical_summary": summarize_categorical_features(df),
    }


def render_markdown_report(profile: dict[str, Any]) -> str:
    """Format the Phase 1 profile dictionary into a Markdown documentation report."""
    dims = profile["dimensions"]
    col_types = profile["column_types"]
    target = profile["target_distribution"]

    lines = [
        "# Phase 1: Data Collection & Understanding Report",
        "",
        "> **Dataset:** IBM Telco Customer Churn (`data/raw/Telco-Customer-Churn.csv`)  ",
        "> **Exit Check Status:** Dataset structure and all 21 features documented.",
        "",
        "---",
        "",
        "## 1. Dataset Dimensions & Integrity",
        "",
        f"- **Rows:** {dims['rows']:,}",
        f"- **Columns:** {dims['columns']}",
        f"- **Duplicate Rows:** {dims['duplicate_rows']}",
        f"- **Duplicate `{ID_COL}`:** {dims['duplicate_ids']}",
        f"- **In-Memory Footprint:** {dims['memory_usage_mb']} MB",
        "",
        "---",
        "",
        "## 2. Target Variable (`Churn`) Distribution",
        "",
        "| Class | Count | Percentage |",
        "|---|---:|---:|",
    ]
    for cls, cnt in target["counts"].items():
        pct = target["percentages"][cls]
        lines.append(f"| `{cls}` | {cnt:,} | {pct}% |")

    lines.extend(
        [
            "",
            f"- **Class Imbalance Ratio (Majority : Minority):** `{target['imbalance_ratio']} : 1`",
            "",
            "---",
            "",
            "## 3. Column Type Classification",
            "",
            f"- **Identifier ({len(col_types['identifier'])}):** {', '.join(f'`{c}`' for c in col_types['identifier'])}",
            f"- **Target ({len(col_types['target'])}):** {', '.join(f'`{c}`' for c in col_types['target'])}",
            f"- **Semantic Numerical ({len(col_types['semantic_numerical'])}):** {', '.join(f'`{c}`' for c in col_types['semantic_numerical'])}",
            f"- **Semantic Categorical ({len(col_types['semantic_categorical'])}):** {', '.join(f'`{c}`' for c in col_types['semantic_categorical'])}",
            "",
            "> [!NOTE]",
            "> In raw pandas dtypes, `SeniorCitizen` is stored as `int64` (binary `0`/`1`), while `TotalCharges` is stored as `object` due to 11 whitespace (`\" \"`) entries for `tenure == 0` customers.",
            "",
            "---",
            "",
            "## 4. Complete Feature Schema & Data Types",
            "",
            "| # | Column | Raw Dtype | Semantic Role | Nulls | Blanks | Unique | Sample Values | Description |",
            "|---:|---|---|---|---:|---:|---:|---|---|",
        ]
    )

    for idx, col_info in enumerate(profile["schema"], start=1):
        samples = ", ".join(f"`{s}`" for s in col_info["sample_values"][:3])
        lines.append(
            f"| {idx} | `{col_info['column']}` | `{col_info['pandas_dtype']}` | "
            f"{col_info['semantic_role']} | {col_info['null_count']} | "
            f"{col_info['blank_string_count']} | {col_info['unique_values']} | "
            f"{samples} | {col_info['description']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Numerical Feature Summary",
            "",
            "| Feature | Raw Dtype | Coerced NaNs | Mean | Std | Min | Median | Max |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for col, stats in profile["numerical_summary"].items():
        lines.append(
            f"| `{col}` | `{stats['raw_dtype']}` | {stats['coerced_nan_count']} | "
            f"{stats['mean']} | {stats['std']} | {stats['min']} | "
            f"{stats['median']} | {stats['max']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Categorical Feature Cardinality & Distributions",
            "",
            "| Feature | Raw Dtype | Cardinality | Value Counts |",
            "|---|---|---:|---|",
        ]
    )
    for col, info in profile["categorical_summary"].items():
        vc_str = ", ".join(f"`{k}`: {v:,}" for k, v in info["value_counts"].items())
        lines.append(f"| `{col}` | `{info['raw_dtype']}` | {info['cardinality']} | {vc_str} |")

    lines.append("")
    return "\n".join(lines)


def generate_reports(
    file_path: Path = RAW_DATA_PATH,
    json_out: Path = PHASE1_JSON_PATH,
    md_out: Path = PHASE1_MD_PATH,
) -> dict[str, Any]:
    """Execute Phase 1 inspection and persist JSON and Markdown reports."""
    df = load_raw_data(file_path)
    profile = profile_dataset(df)

    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    logger.info(f"Saved Phase 1 JSON profile to: {json_out}")

    md_content = render_markdown_report(profile)
    with open(md_out, "w", encoding="utf-8") as f:
        f.write(md_content)
    logger.info(f"Saved Phase 1 Markdown report to: {md_out}")

    return profile


def main() -> dict[str, Any]:
    """CLI entrypoint for Phase 1 data collection & understanding inspection."""
    profile_result = generate_reports()
    dims = profile_result["dimensions"]
    target = profile_result["target_distribution"]
    logger.info(
        f"Phase 1 inspection complete: {dims['rows']} rows x {dims['columns']} cols | "
        f"Churn counts: {target['counts']}"
    )
    return profile_result


if __name__ == "__main__":
    main()
