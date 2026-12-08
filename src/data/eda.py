"""
Phase 3: Exploratory Data Analysis (EDA) module.
Analyzes training-split customer demographics, account characteristics,
numerical distributions, segment churn patterns, and correlations,
and generates visual figures alongside JSON and Markdown EDA reports.
"""

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    DOCS_DIR,
    NUMERICAL_COLS,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    TARGET_COL,
)
from src.data.preprocess import run_preprocessing_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

TRAIN_CLEAN_PATH = PROCESSED_DATA_DIR / "train_clean.csv"
FIGURES_DIR = REPORTS_DIR / "figures"
PHASE3_JSON_PATH = REPORTS_DIR / "phase3_eda_summary.json"
PHASE3_MD_PATH = DOCS_DIR / "eda_report.md"

DEMOGRAPHIC_COLS = ["gender", "SeniorCitizen", "Partner", "Dependents"]
ACCOUNT_SERVICE_COLS = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "PaperlessBilling",
    "OnlineSecurity",
    "TechSupport",
    "OnlineBackup",
    "DeviceProtection",
    "StreamingTV",
    "StreamingMovies",
    "PhoneService",
    "MultipleLines",
]


def load_training_data(train_path: Path = TRAIN_CLEAN_PATH) -> pd.DataFrame:
    """Load cleaned training split (running Phase 2 preprocessing if missing)."""
    if not train_path.exists():
        logger.info("Cleaned training split not found. Running Phase 2 preprocessing...")
        run_preprocessing_pipeline()
    return pd.read_csv(train_path)


def _churn_rate_by_column(df: pd.DataFrame, col: str, target_col: str = TARGET_COL) -> list[dict[str, Any]]:
    """Compute count, churn count, and churn rate (%) per category of `col`."""
    grouped = (
        df.groupby(col, observed=True)[target_col]
        .agg(total="count", churned="sum", churn_rate="mean")
        .reset_index()
        .sort_values(by="churn_rate", ascending=False)
    )
    return [
        {
            "category": str(row[col]),
            "total": int(row["total"]),
            "churned": int(row["churned"]),
            "churn_rate_pct": round(float(row["churn_rate"]) * 100, 2),
        }
        for _, row in grouped.iterrows()
    ]


def analyze_demographics_and_account(df: pd.DataFrame) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Compute churn rate breakdowns across demographic and account/service attributes."""
    demographics = {col: _churn_rate_by_column(df, col) for col in DEMOGRAPHIC_COLS if col in df.columns}
    account_services = {col: _churn_rate_by_column(df, col) for col in ACCOUNT_SERVICE_COLS if col in df.columns}
    return {
        "demographics": demographics,
        "account_and_services": account_services,
    }


def analyze_numerical_churn_patterns(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compare numerical feature distributions across retained (0) and churned (1) customers."""
    results: dict[str, dict[str, Any]] = {}
    for col in NUMERICAL_COLS:
        if col not in df.columns:
            continue
        retained = df.loc[df[TARGET_COL] == 0, col]
        churned = df.loc[df[TARGET_COL] == 1, col]
        corr = float(df[col].corr(df[TARGET_COL]))
        results[col] = {
            "correlation_with_churn": round(corr, 4),
            "retained": {
                "mean": round(float(retained.mean()), 2),
                "median": round(float(retained.median()), 2),
                "std": round(float(retained.std()), 2),
            },
            "churned": {
                "mean": round(float(churned.mean()), 2),
                "median": round(float(churned.median()), 2),
                "std": round(float(churned.std()), 2),
            },
        }
    return results


def analyze_segment_churn_patterns(df: pd.DataFrame) -> dict[str, Any]:
    """Explore multi-dimensional churn patterns across tenure cohorts and Contract x InternetService."""
    work = df.copy()
    work["tenure_cohort"] = pd.cut(
        work["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12 months", "13-24 months", "25-48 months", "49-72 months"],
    )
    tenure_cohorts = _churn_rate_by_column(work, "tenure_cohort")

    contract_internet = (
        work.groupby(["Contract", "InternetService"], observed=True)[TARGET_COL]
        .agg(total="count", churn_rate="mean")
        .reset_index()
        .sort_values(by="churn_rate", ascending=False)
    )
    cross_segments = [
        {
            "contract": str(row["Contract"]),
            "internet_service": str(row["InternetService"]),
            "total": int(row["total"]),
            "churn_rate_pct": round(float(row["churn_rate"]) * 100, 2),
        }
        for _, row in contract_internet.iterrows()
    ]

    return {
        "tenure_cohorts": tenure_cohorts,
        "contract_x_internet": cross_segments,
    }


def compute_correlations(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute Pearson correlation matrix for numerical features and Churn."""
    cols = [c for c in NUMERICAL_COLS if c in df.columns] + [TARGET_COL]
    corr_df = df[cols].corr().round(4)
    return {
        row_name: {col_name: float(corr_df.loc[row_name, col_name]) for col_name in corr_df.columns}
        for row_name in corr_df.index
    }


def generate_eda_visualizations(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> list[Path]:
    """Generate and save Phase 3 EDA visualizations to `figures_dir`."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")
    saved_paths: list[Path] = []

    plot_df = df.copy()
    plot_df["ChurnLabel"] = plot_df[TARGET_COL].map({0: "No (Retained)", 1: "Yes (Churned)"})

    # 1. Churn Overview & Demographics
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    churn_counts = plot_df["ChurnLabel"].value_counts()
    axes[0, 0].bar(churn_counts.index, churn_counts.values, color=["#2e7d32", "#c62828"])
    axes[0, 0].set_title("Overall Churn Distribution (Train Split)")
    axes[0, 0].set_ylabel("Customer Count")

    for ax, col in zip(axes.flat[1:5], DEMOGRAPHIC_COLS):
        rates = (plot_df.groupby(col)[TARGET_COL].mean() * 100).sort_values(ascending=False)
        sns.barplot(x=rates.index, y=rates.values, ax=ax, hue=rates.index, legend=False)
        ax.set_title(f"Churn Rate by {col}")
        ax.set_ylabel("Churn Rate (%)")
        ax.set_ylim(0, max(50, float(rates.max()) + 8))

    axes[1, 2].axis("off")
    fig.suptitle("Phase 3 EDA: Churn Overview & Customer Demographics", fontsize=14, fontweight="bold")
    fig.tight_layout()
    p1 = figures_dir / "01_churn_overview_and_demographics.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Numerical Distributions by Churn
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for idx, col in enumerate(NUMERICAL_COLS):
        sns.histplot(
            data=plot_df,
            x=col,
            hue="ChurnLabel",
            kde=True,
            stat="density",
            common_norm=False,
            ax=axes[0, idx],
        )
        axes[0, idx].set_title(f"{col} Distribution by Churn")

        sns.boxplot(data=plot_df, x="ChurnLabel", y=col, hue="ChurnLabel", legend=False, ax=axes[1, idx])
        axes[1, idx].set_title(f"{col} Boxplot by Churn")
        axes[1, idx].set_xlabel("")

    fig.suptitle("Phase 3 EDA: Numerical Features vs. Churn", fontsize=14, fontweight="bold")
    fig.tight_layout()
    p2 = figures_dir / "02_numerical_distributions_by_churn.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Key Account & Service Churn Drivers
    key_account_cols = [
        "Contract",
        "InternetService",
        "PaymentMethod",
        "OnlineSecurity",
        "TechSupport",
        "PaperlessBilling",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, col in zip(axes.flat, key_account_cols):
        rates = (plot_df.groupby(col)[TARGET_COL].mean() * 100).sort_values(ascending=False)
        sns.barplot(x=rates.values, y=rates.index, ax=ax, hue=rates.index, legend=False)
        ax.set_title(f"Churn Rate by {col}")
        ax.set_xlabel("Churn Rate (%)")
        ax.set_xlim(0, 55)

    fig.suptitle("Phase 3 EDA: Account & Service Churn Drivers", fontsize=14, fontweight="bold")
    fig.tight_layout()
    p3 = figures_dir / "03_account_and_service_churn_rates.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Correlation Matrix & Contract x InternetService Segment Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    corr_cols = [c for c in NUMERICAL_COLS if c in plot_df.columns] + [TARGET_COL]
    sns.heatmap(plot_df[corr_cols].corr(), annot=True, fmt=".3f", cmap="RdBu_r", center=0, ax=axes[0])
    axes[0].set_title("Numerical Feature & Churn Correlation")

    pivot = plot_df.pivot_table(index="Contract", columns="InternetService", values=TARGET_COL, aggfunc="mean") * 100
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", ax=axes[1])
    axes[1].set_title("Churn Rate (%) — Contract vs. InternetService")

    fig.suptitle("Phase 3 EDA: Correlations & High-Risk Customer Segments", fontsize=14, fontweight="bold")
    fig.tight_layout()
    p4 = figures_dir / "04_correlation_and_segment_heatmap.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    logger.info(f"Saved {len(saved_paths)} EDA figures to {figures_dir}")
    return saved_paths


def render_eda_markdown(summary: dict[str, Any]) -> str:
    """Format Phase 3 EDA findings into a Markdown report."""
    num = summary["numerical_patterns"]
    segments = summary["segments"]
    demo_account = summary["demographics_and_account"]

    lines = [
        "# Phase 3: Exploratory Data Analysis (EDA) Report",
        "",
        f"> **Source Split:** `data/processed/train_clean.csv` ({summary['train_rows']:,} rows, leakage-free)  ",
        f"> **Overall Training Churn Rate:** {summary['overall_churn_rate_pct']}%",
        "",
        "---",
        "",
        "## 1. Key Churn Patterns & Business Takeaways",
        "",
        "1. **Contract Commitment is the Strongest Structural Driver:** Month-to-month subscribers churn at a dramatically higher rate than 1-year or 2-year contract holders.",
        "2. **Tenure & Early Lifecycle Risk:** Customers in their first `0-12 months` exhibit the highest attrition; retained customers have substantially higher median tenure.",
        "3. **Pricing & Fiber Optic Segment:** Churned customers pay higher median `MonthlyCharges`, driven heavily by `Fiber optic` internet subscribers without add-on protections.",
        "4. **Security & Support Add-ons Reduce Churn:** Subscribers lacking `OnlineSecurity` or `TechSupport` churn far more frequently than those enrolled in those services.",
        "5. **Billing & Demographics:** `Electronic check` payment users, `PaperlessBilling` customers, and `SeniorCitizen` subscribers show elevated churn rates, while `Partner` and `Dependents` correlate with higher retention.",
        "",
        "---",
        "",
        "## 2. Numerical Features vs. Churn",
        "",
        "| Feature | Corr w/ Churn | Retained Mean (Median) | Churned Mean (Median) |",
        "|---|---:|---:|---:|",
    ]
    for col, stats in num.items():
        ret = stats["retained"]
        chu = stats["churned"]
        lines.append(
            f"| `{col}` | {stats['correlation_with_churn']} | "
            f"{ret['mean']} ({ret['median']}) | {chu['mean']} ({chu['median']}) |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Churn by Tenure Cohort",
            "",
            "| Tenure Cohort | Customers | Churned | Churn Rate |",
            "|---|---:|---:|---:|",
        ]
    )
    for item in segments["tenure_cohorts"]:
        lines.append(
            f"| {item['category']} | {item['total']:,} | {item['churned']:,} | {item['churn_rate_pct']}% |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Key Demographic & Account Breakdowns",
            "",
        ]
    )
    for section_title, group_key in [
        ("Demographics", "demographics"),
        ("Account & Service Characteristics", "account_and_services"),
    ]:
        lines.append(f"### {section_title}")
        lines.append("")
        lines.append("| Attribute | Top-Risk Category | Top Churn Rate | Lowest-Risk Category | Lowest Churn Rate |")
        lines.append("|---|---|---:|---|---:|")
        for col, rows in demo_account[group_key].items():
            top = rows[0]
            low = rows[-1]
            lines.append(
                f"| `{col}` | `{top['category']}` | {top['churn_rate_pct']}% | "
                f"`{low['category']}` | {low['churn_rate_pct']}% |"
            )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 5. High-Risk Segment Matrix (`Contract` × `InternetService`)",
            "",
            "| Contract | Internet Service | Customers | Churn Rate |",
            "|---|---|---:|---:|",
        ]
    )
    for seg in segments["contract_x_internet"]:
        lines.append(
            f"| {seg['contract']} | {seg['internet_service']} | {seg['total']:,} | {seg['churn_rate_pct']}% |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Generated Visualizations",
            "",
            "1. ![Churn Overview and Demographics](../reports/figures/01_churn_overview_and_demographics.png)",
            "2. ![Numerical Distributions by Churn](../reports/figures/02_numerical_distributions_by_churn.png)",
            "3. ![Account and Service Churn Rates](../reports/figures/03_account_and_service_churn_rates.png)",
            "4. ![Correlation and Segment Heatmap](../reports/figures/04_correlation_and_segment_heatmap.png)",
            "",
        ]
    )
    return "\n".join(lines)


def run_eda_pipeline(
    train_path: Path = TRAIN_CLEAN_PATH,
    figures_dir: Path = FIGURES_DIR,
    json_out: Path = PHASE3_JSON_PATH,
    md_out: Path = PHASE3_MD_PATH,
) -> dict[str, Any]:
    """Execute Phase 3 EDA analysis, generate visualizations, and persist reports."""
    df = load_training_data(train_path)

    demographics_and_account = analyze_demographics_and_account(df)
    numerical_patterns = analyze_numerical_churn_patterns(df)
    segments = analyze_segment_churn_patterns(df)
    correlations = compute_correlations(df)
    figure_paths = generate_eda_visualizations(df, figures_dir=figures_dir)

    summary: dict[str, Any] = {
        "train_rows": int(len(df)),
        "overall_churn_rate_pct": round(float(df[TARGET_COL].mean()) * 100, 2),
        "demographics_and_account": demographics_and_account,
        "numerical_patterns": numerical_patterns,
        "segments": segments,
        "correlations": correlations,
        "figures": [p.name for p in figure_paths],
    }

    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(md_out, "w", encoding="utf-8") as f:
        f.write(render_eda_markdown(summary))

    logger.info(f"Saved Phase 3 EDA JSON summary to {json_out} and Markdown report to {md_out}")
    return summary


def main() -> dict[str, Any]:
    """CLI entrypoint for Phase 3 Exploratory Data Analysis."""
    return run_eda_pipeline()


if __name__ == "__main__":
    main()
