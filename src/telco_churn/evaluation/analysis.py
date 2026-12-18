"""Error analysis, coefficient interpretation, and detailed evaluation visualizations."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

from telco_churn.evaluation.metrics import (
    save_confusion_matrix_plot,
    save_pr_curve_plot,
    save_roc_curve_plot,
    save_threshold_comparison_plot,
)


def extract_feature_coefficients(
    model: LogisticRegression,
    preprocessor: ColumnTransformer,
) -> pd.DataFrame:
    """Extract feature names and Logistic Regression log-odds coefficients."""
    feature_names = preprocessor.get_feature_names_out()
    coefs = model.coef_.ravel()
    if len(feature_names) != len(coefs):
        raise ValueError(
            f"Feature count mismatch: {len(feature_names)} names vs {len(coefs)} coefficients."
        )
    df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": np.round(coefs, 4),
            "abs_coefficient": np.round(np.abs(coefs), 4),
            "odds_ratio": np.round(np.exp(coefs), 4),
        }
    )
    return df.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def analyze_prediction_errors(
    X_test_raw: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.60,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach predictions and error types (TP, TN, FP, FN) to test records."""
    df = X_test_raw.copy()
    y_pred = (y_prob >= threshold).astype(int)
    df["y_true"] = y_true
    df["y_prob"] = np.round(y_prob, 4)
    df["y_pred"] = y_pred

    conditions = [
        (df["y_true"] == 1) & (df["y_pred"] == 1),
        (df["y_true"] == 0) & (df["y_pred"] == 0),
        (df["y_true"] == 0) & (df["y_pred"] == 1),
        (df["y_true"] == 1) & (df["y_pred"] == 0),
    ]
    df["outcome"] = np.select(conditions, ["TP", "TN", "FP", "FN"], default="UNKNOWN")

    summary: dict[str, Any] = {}
    for outcome in ["TP", "TN", "FP", "FN"]:
        sub = df[df["outcome"] == outcome]
        summary[outcome] = {
            "count": int(len(sub)),
            "mean_tenure": float(round(sub["tenure"].mean(), 2)) if len(sub) else 0.0,
            "median_tenure": float(round(sub["tenure"].median(), 2)) if len(sub) else 0.0,
            "mean_monthly_charges": (
                float(round(sub["MonthlyCharges"].mean(), 2)) if len(sub) else 0.0
            ),
            "mean_total_charges": (
                float(round(sub["TotalCharges"].mean(), 2)) if len(sub) else 0.0
            ),
        }
    return df, summary


def generate_detailed_evaluation_figures(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold_df: pd.DataFrame,
    coef_df: pd.DataFrame,
    error_df: pd.DataFrame,
    figures_dir: Path,
    selected_threshold: float = 0.60,
) -> list[Path]:
    """Generate all 7 evaluation figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    saved.append(
        save_confusion_matrix_plot(
            y_true, y_prob, 0.50, figures_dir / "01_confusion_matrix_0_50.png"
        )
    )
    saved.append(
        save_confusion_matrix_plot(
            y_true, y_prob, selected_threshold, figures_dir / "02_confusion_matrix_0_60.png"
        )
    )
    saved.append(
        save_roc_curve_plot(
            y_true, y_prob, figures_dir / "03_roc_curve.png", title="ROC Curve (Untouched Test Set)"
        )
    )
    saved.append(
        save_pr_curve_plot(
            y_true,
            y_prob,
            figures_dir / "04_precision_recall_curve.png",
            title="Precision-Recall Curve (Untouched Test Set)",
            include_prevalence=True,
        )
    )
    saved.append(
        save_threshold_comparison_plot(
            threshold_df,
            selected_threshold,
            figures_dir / "05_threshold_metrics_comparison.png",
            title="Validation Metrics Across Decision Thresholds",
            include_accuracy=True,
        )
    )

    # 6. Feature Coefficient Chart (Top 15 by |coefficient|)
    top_coef = coef_df.head(15).sort_values("coefficient", ascending=True)
    colors = ["#dc2626" if c > 0 else "#2563eb" for c in top_coef["coefficient"]]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_coef["feature"], top_coef["coefficient"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Top 15 Logistic Regression Coefficients (Log-Odds)")
    ax.set_xlabel("Coefficient (Log-Odds)")
    fig.tight_layout()
    p6 = figures_dir / "06_feature_coefficients.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    # 7. Error Analysis: FP vs FN on tenure and MonthlyCharges
    fp_fn = error_df[error_df["outcome"].isin(["FP", "FN"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.boxplot(data=fp_fn, x="outcome", y="tenure", ax=axes[0], hue="outcome", legend=False)
    axes[0].set_title("Tenure: False Positives vs False Negatives")
    sns.boxplot(
        data=fp_fn, x="outcome", y="MonthlyCharges", ax=axes[1], hue="outcome", legend=False
    )
    axes[1].set_title("MonthlyCharges: False Positives vs False Negatives")
    fig.tight_layout()
    p7 = figures_dir / "07_error_analysis_fp_vs_fn.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved.append(p7)

    return saved
