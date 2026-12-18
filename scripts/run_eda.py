"""Exploratory Data Analysis (EDA) script for TelcoChurn Intelligence."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.data.preprocessing import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
)

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "eda"

NUMERICAL_COLS = NUMERICAL_FEATURES
CATEGORICAL_COLS = CATEGORICAL_FEATURES


def load_eda_data(dataset_path: Path = DEFAULT_DATASET_PATH) -> tuple[pd.DataFrame, int]:
    """Load raw CSV into an in-memory copy and safely coerce TotalCharges to numeric."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    df = pd.read_csv(dataset_path).copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    total_charges_missing = int(df["TotalCharges"].isna().sum())
    return df, total_charges_missing


def compute_target_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Churn counts and percentages."""
    counts = df["Churn"].value_counts()
    pcts = df["Churn"].value_counts(normalize=True) * 100
    return pd.DataFrame({"count": counts, "percentage": pcts.round(2)})


def compute_numerical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics and missing counts for numerical columns."""
    stats = df[NUMERICAL_COLS].describe().T
    stats["median"] = df[NUMERICAL_COLS].median()
    stats["missing"] = df[NUMERICAL_COLS].isna().sum()
    cols = ["count", "mean", "median", "std", "min", "25%", "50%", "75%", "max", "missing"]
    return stats[cols].round(2)


def compute_categorical_churn_rates(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Compute category frequencies, churn counts, and churn rates (%) for a feature."""
    grouped = (
        df.groupby(column, dropna=False)["Churn"]
        .agg(
            total="count",
            churn_count=lambda s: int((s == "Yes").sum()),
        )
        .reset_index()
    )
    grouped["churn_rate_pct"] = (grouped["churn_count"] / grouped["total"] * 100).round(2)
    return grouped.sort_values("churn_rate_pct", ascending=False).reset_index(drop=True)


def generate_eda_charts(df: pd.DataFrame, figures_dir: Path = DEFAULT_FIGURES_DIR) -> list[Path]:
    """Generate and save high-resolution EDA charts as PNG files."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")
    saved_paths: list[Path] = []

    # 1. Overall Churn Distribution (Count & Percentage)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    counts = df["Churn"].value_counts()
    pcts = df["Churn"].value_counts(normalize=True) * 100
    sns.barplot(x=counts.index, y=counts.values, ax=axes[0], hue=counts.index, legend=False)
    axes[0].set_title("Overall Churn Count")
    axes[0].set_xlabel("Churn")
    axes[0].set_ylabel("Customer Count")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 80, f"{v:,}", ha="center", fontweight="bold")

    sns.barplot(x=pcts.index, y=pcts.values, ax=axes[1], hue=pcts.index, legend=False)
    axes[1].set_title("Overall Churn Percentage")
    axes[1].set_xlabel("Churn")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, 85)
    for i, v in enumerate(pcts.values):
        axes[1].text(i, v + 1.5, f"{v:.2f}%", ha="center", fontweight="bold")
    fig.tight_layout()
    p1 = figures_dir / "01_churn_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Numerical Distributions by Churn
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, col in zip(axes, NUMERICAL_COLS, strict=True):
        sns.histplot(data=df, x=col, hue="Churn", kde=True, element="step", ax=ax)
        ax.set_title(f"{col} Distribution by Churn")
    fig.tight_layout()
    p2 = figures_dir / "02_numerical_distributions_by_churn.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Numerical Boxplots by Churn
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, col in zip(axes, NUMERICAL_COLS, strict=True):
        sns.boxplot(data=df, x="Churn", y=col, ax=ax, hue="Churn", legend=False)
        ax.set_title(f"{col} by Churn")
    fig.tight_layout()
    p3 = figures_dir / "03_numerical_boxplots_by_churn.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    # 4-7. Key Categorical Features vs Churn
    cat_charts = [
        ("Contract", "04_contract_vs_churn.png", "Churn Rate by Contract Type", 0),
        ("PaymentMethod", "05_payment_method_vs_churn.png", "Churn Rate by Payment Method", 15),
        (
            "InternetService",
            "06_internet_service_vs_churn.png",
            "Churn Rate by Internet Service",
            0,
        ),
        ("SeniorCitizen", "07_senior_citizen_vs_churn.png", "Churn Rate by Senior Citizen", 0),
    ]
    for col, filename, title, rot in cat_charts:
        summary = compute_categorical_churn_rates(df, col)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(data=summary, x=col, y="churn_rate_pct", ax=ax, hue=col, legend=False)
        ax.set_title(title)
        ax.set_ylabel("Churn Rate (%)")
        ax.set_ylim(0, max(summary["churn_rate_pct"]) + 10)
        if rot:
            ax.tick_params(axis="x", rotation=rot)
        for i, v in enumerate(summary["churn_rate_pct"]):
            ax.text(i, v + 1.0, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
        fig.tight_layout()
        p = figures_dir / filename
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved_paths.append(p)

    # 8. Correlation Heatmap for Numerical Features
    corr_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Numerical Feature Correlation Heatmap")
    fig.tight_layout()
    p8 = figures_dir / "08_correlation_heatmap.png"
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    saved_paths.append(p8)

    return saved_paths


def main() -> int:
    """Run full EDA pipeline and print summary."""
    df, tc_missing = load_eda_data()
    print(f"Loaded dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"TotalCharges missing after numeric coercion: {tc_missing}\n")

    print("--- Target Distribution ---")
    print(compute_target_distribution(df), "\n")

    print("--- Numerical Summary ---")
    print(compute_numerical_summary(df), "\n")

    print("--- Numerical Summary by Churn (Mean / Median) ---")
    print(df.groupby("Churn")[NUMERICAL_COLS].agg(["mean", "median"]).round(2), "\n")

    print("--- Categorical Churn Rates ---")
    for col in CATEGORICAL_COLS:
        print(f"\n[{col}]")
        print(compute_categorical_churn_rates(df, col).to_string(index=False))

    charts = generate_eda_charts(df)
    print(f"\nGenerated {len(charts)} EDA charts in {DEFAULT_FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
