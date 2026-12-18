"""Classification metrics and visualization utilities."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_detailed_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.60,
) -> dict[str, Any]:
    """Compute binary classification metrics including specificity, balanced accuracy, and MCC."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "accuracy": float(round(accuracy_score(y_true, y_pred), 4)),
        "precision": float(round(precision_score(y_true, y_pred, zero_division=0), 4)),
        "recall": float(round(recall_score(y_true, y_pred, zero_division=0), 4)),
        "specificity": float(round(specificity, 4)),
        "f1_score": float(round(f1_score(y_true, y_pred, zero_division=0), 4)),
        "roc_auc": float(round(roc_auc_score(y_true, y_prob), 4)),
        "pr_auc": float(round(average_precision_score(y_true, y_prob), 4)),
        "fpr": float(round(fpr, 4)),
        "fnr": float(round(fnr, 4)),
        "balanced_accuracy": float(round(balanced_accuracy_score(y_true, y_pred), 4)),
        "mcc": float(round(matthews_corrcoef(y_true, y_pred), 4)),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary classification summary metrics, confusion matrix, and report."""
    y_pred = (y_prob >= threshold).astype(int)
    detailed = compute_detailed_metrics(y_true, y_prob, threshold=threshold)
    return {
        "threshold": detailed["threshold"],
        "accuracy": detailed["accuracy"],
        "precision": detailed["precision"],
        "recall": detailed["recall"],
        "f1_score": detailed["f1_score"],
        "roc_auc": detailed["roc_auc"],
        "pr_auc": detailed["pr_auc"],
        "confusion_matrix": {
            "tn": detailed["tn"],
            "fp": detailed["fp"],
            "fn": detailed["fn"],
            "tp": detailed["tp"],
        },
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
    }


def save_roc_curve_plot(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    out_path: Path,
    title: str = "ROC Curve (Test Set)",
) -> Path:
    """Save ROC curve figure to out_path."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f"Logistic Regression (AUC = {roc_auc:.4f})", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier")
    ax.set_title(title)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_pr_curve_plot(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    out_path: Path,
    title: str = "Precision-Recall Curve (Test Set)",
    include_prevalence: bool = False,
) -> Path:
    """Save Precision-Recall curve figure to out_path."""
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(rec, prec, label=f"Logistic Regression (PR-AUC = {pr_auc:.4f})", linewidth=2)
    if include_prevalence:
        prevalence = float(np.mean(y_true))
        ax.axhline(
            prevalence,
            linestyle="--",
            color="gray",
            label=f"Baseline Prevalence ({prevalence:.4f})",
        )
    ax.set_title(title)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    out_path: Path,
) -> Path:
    """Save annotated confusion matrix heatmap to out_path."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn (0)", "Churn (1)"],
        yticklabels=["No Churn (0)", "Churn (1)"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix (Threshold = {threshold:.2f})")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_threshold_comparison_plot(
    threshold_df: pd.DataFrame,
    selected_threshold: float,
    out_path: Path,
    title: str = "Validation Metrics vs. Decision Threshold",
    include_accuracy: bool = False,
) -> Path:
    """Save precision/recall/F1 comparison across decision thresholds."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(threshold_df["threshold"], threshold_df["precision"], marker="o", label="Precision")
    ax.plot(threshold_df["threshold"], threshold_df["recall"], marker="s", label="Recall")
    ax.plot(threshold_df["threshold"], threshold_df["f1_score"], marker="^", label="F1-Score")
    if include_accuracy and "accuracy" in threshold_df.columns:
        ax.plot(threshold_df["threshold"], threshold_df["accuracy"], marker="d", label="Accuracy")
    ax.axvline(
        selected_threshold,
        color="red",
        linestyle="--",
        label=f"Selected ({selected_threshold:.2f})",
    )
    ax.set_title(title)
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_evaluation_charts(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    threshold_df: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Generate ROC, PR, Confusion Matrix, Sigmoid, and Threshold charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    saved.append(save_roc_curve_plot(y_true, y_prob, figures_dir / "01_roc_curve.png"))
    saved.append(save_pr_curve_plot(y_true, y_prob, figures_dir / "02_precision_recall_curve.png"))
    saved.append(
        save_confusion_matrix_plot(
            y_true, y_prob, threshold, figures_dir / "03_confusion_matrix_heatmap.png"
        )
    )

    z = np.linspace(-8, 8, 400)
    sigmoid = 1.0 / (1.0 + np.exp(-z))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(z, sigmoid, linewidth=2.5, color="#2563eb", label=r"$\sigma(z) = \frac{1}{1 + e^{-z}}$")
    ax.axhline(
        threshold,
        color="#dc2626",
        linestyle="--",
        label=f"Decision Threshold ({threshold:.2f})",
    )
    ax.axvline(0, color="gray", linestyle=":", alpha=0.7)
    ax.set_title("Sigmoid Activation Function")
    ax.set_xlabel("Linear Combination (z)")
    ax.set_ylabel("Predicted Churn Probability")
    ax.legend(loc="upper left")
    fig.tight_layout()
    p4 = figures_dir / "04_sigmoid_function.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    saved.append(
        save_threshold_comparison_plot(
            threshold_df, threshold, figures_dir / "05_threshold_comparison.png"
        )
    )
    return saved
