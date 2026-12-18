"""Visualization utilities for Phase 7 hyperparameter optimization."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def generate_optimization_figures(
    results_df: pd.DataFrame,
    baseline_oof: np.ndarray,
    optimized_oof: np.ndarray,
    y_train: np.ndarray,
    baseline_metrics: dict[str, float],
    optimized_metrics: dict[str, float],
    threshold_df: pd.DataFrame,
    selected_threshold: float,
    figures_dir: Path,
) -> list[Path]:
    """Generate all 8 Phase 7 optimization charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    # 1. Top 15 Hyperparameter Search Performance
    top15 = results_df.head(15).copy()
    top15["penalty_label"] = top15["param_classifier__l1_ratio"].map(
        lambda v: "l1" if float(v) == 1.0 else "l2"
    )
    top15["label"] = top15.apply(
        lambda r: (
            f"C={r['param_classifier__C']} | {r['penalty_label']} | "
            f"{r['param_classifier__solver']} | cw={r['param_classifier__class_weight']}"
        ),
        axis=1,
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=top15, y="label", x="mean_test_pr_auc", ax=ax, color="#2563eb")
    ax.set_title("Top 15 Configurations by Mean CV PR-AUC")
    ax.set_xlabel("Mean CV PR-AUC")
    ax.set_ylabel("Configuration")
    fig.tight_layout()
    p1 = figures_dir / "01_hyperparameter_search_performance.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. C Regularization Comparison
    c_summary = (
        results_df.groupby("param_classifier__C")[["mean_test_pr_auc", "mean_test_roc_auc"]]
        .max()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(
        c_summary["param_classifier__C"].astype(str),
        c_summary["mean_test_pr_auc"],
        marker="o",
        label="Max Mean CV PR-AUC",
    )
    ax.plot(
        c_summary["param_classifier__C"].astype(str),
        c_summary["mean_test_roc_auc"],
        marker="s",
        label="Max Mean CV ROC-AUC",
    )
    ax.set_title("Regularization Strength (C) Comparison")
    ax.set_xlabel("C")
    ax.set_ylabel("Score")
    ax.legend()
    fig.tight_layout()
    p2 = figures_dir / "02_c_regularization_comparison.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Penalty Comparison
    pen_df = results_df.copy()
    pen_df["penalty"] = pen_df["param_classifier__l1_ratio"].map(
        lambda v: "l1" if float(v) == 1.0 else "l2"
    )
    pen_summary = (
        pen_df.groupby("penalty")[["mean_test_pr_auc", "mean_test_roc_auc"]]
        .max()
        .reset_index()
        .melt(id_vars="penalty", var_name="Metric", value_name="Score")
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=pen_summary, x="penalty", y="Score", hue="Metric", ax=ax)
    ax.set_title("Penalty Comparison (L1 vs L2)")
    ax.set_xlabel("Penalty")
    fig.tight_layout()
    p3 = figures_dir / "03_penalty_comparison.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Class-Weight Comparison
    cw_df = results_df.copy()
    cw_df["cw"] = cw_df["param_classifier__class_weight"].fillna("None").astype(str)
    cw_summary = (
        cw_df.groupby("cw")[["mean_test_pr_auc", "mean_test_f1", "mean_test_recall"]]
        .max()
        .reset_index()
        .melt(id_vars="cw", var_name="Metric", value_name="Score")
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.barplot(data=cw_summary, x="cw", y="Score", hue="Metric", ax=ax)
    ax.set_title("Class Weight Comparison (None vs Balanced)")
    ax.set_xlabel("class_weight")
    fig.tight_layout()
    p4 = figures_dir / "04_class_weight_comparison.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Baseline vs Optimized Validation Metrics
    metrics_names = ["roc_auc", "pr_auc", "precision", "recall", "f1_score"]
    comp_df = pd.DataFrame(
        {
            "Metric": metrics_names * 2,
            "Score": [baseline_metrics[m] for m in metrics_names]
            + [optimized_metrics[m] for m in metrics_names],
            "Model": ["Baseline"] * len(metrics_names) + ["Optimized"] * len(metrics_names),
        }
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=comp_df, x="Metric", y="Score", hue="Model", ax=ax)
    ax.set_title("Baseline vs Optimized OOF Validation Metrics")
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    p5 = figures_dir / "05_baseline_vs_optimized_metrics.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # 6. Threshold Performance Comparison
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(threshold_df["threshold"], threshold_df["precision"], marker="o", label="Precision")
    ax.plot(threshold_df["threshold"], threshold_df["recall"], marker="s", label="Recall")
    ax.plot(threshold_df["threshold"], threshold_df["f1_score"], marker="^", label="F1-Score")
    ax.axvline(
        selected_threshold,
        color="red",
        linestyle="--",
        label=f"Selected ({selected_threshold:.2f})",
    )
    ax.set_title("Optimized Model: Validation Metrics vs Threshold")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.legend()
    fig.tight_layout()
    p6 = figures_dir / "06_threshold_performance_comparison.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    # 7. Validation ROC Comparison
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, probs in [("Baseline OOF", baseline_oof), ("Optimized OOF", optimized_oof)]:
        fpr, tpr, _ = roc_curve(y_train, probs)
        auc = roc_auc_score(y_train, probs)
        ax.plot(fpr, tpr, linewidth=2, label=f"{label} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_title("Validation ROC Curve Comparison")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    p7 = figures_dir / "07_validation_roc_comparison.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved.append(p7)

    # 8. Validation PR Comparison
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, probs in [("Baseline OOF", baseline_oof), ("Optimized OOF", optimized_oof)]:
        prec, rec, _ = precision_recall_curve(y_train, probs)
        ap = average_precision_score(y_train, probs)
        ax.plot(rec, prec, linewidth=2, label=f"{label} (AP = {ap:.4f})")
    ax.set_title("Validation Precision-Recall Curve Comparison")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right")
    fig.tight_layout()
    p8 = figures_dir / "08_validation_pr_comparison.png"
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    saved.append(p8)

    return saved
