"""Model explainability, odds ratios, permutation importance, and local explanations."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from telco_churn.data.preprocessing import apply_zero_tenure_total_charges_rule


def extract_global_feature_importance(
    model: LogisticRegression,
    preprocessor: ColumnTransformer,
) -> pd.DataFrame:
    """Extract aligned coefficients, directions, categories, odds ratios, and ranks."""
    feature_names = preprocessor.get_feature_names_out()
    coefs = model.coef_.ravel()
    if len(feature_names) != len(coefs):
        raise ValueError(
            f"Feature count mismatch: {len(feature_names)} names vs {len(coefs)} coefficients."
        )

    clipped_coefs = np.clip(coefs, -50.0, 50.0)
    directions = np.where(
        coefs > 0,
        "increases_churn",
        np.where(coefs < 0, "decreases_churn", "zero"),
    )
    categories = [
        "numerical" if str(name).startswith("num__") else "categorical" for name in feature_names
    ]

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": np.round(coefs, 6),
            "abs_coefficient": np.round(np.abs(coefs), 6),
            "direction": directions,
            "feature_category": categories,
            "odds_ratio": np.round(np.exp(clipped_coefs), 6),
        }
    )
    df = df.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def compute_training_permutation_importance(
    X_train_raw: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    model: LogisticRegression,
    preprocessor: ColumnTransformer,
    n_repeats: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute exploratory permutation importance on original training columns."""
    pipe = Pipeline([("preprocessor", preprocessor), ("classifier", model)])
    result = permutation_importance(
        pipe,
        X_train_raw,
        y_train,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    df = pd.DataFrame(
        {
            "feature": X_train_raw.columns.tolist(),
            "importance_mean": np.round(result.importances_mean, 6),
            "importance_std": np.round(result.importances_std, 6),
        }
    )
    return df.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def explain_individual_prediction(
    record: dict[str, Any] | pd.DataFrame,
    model: LogisticRegression,
    preprocessor: ColumnTransformer,
    threshold: float = 0.30,
    top_k: int = 5,
) -> dict[str, Any]:
    """Explain a single customer prediction with exact logit contribution reconciliation."""
    if isinstance(record, dict):
        df = pd.DataFrame([record])
    else:
        df = record.copy().iloc[[0]]

    if "TotalCharges" in df.columns:
        df, _, _ = apply_zero_tenure_total_charges_rule(df)

    X_trans = preprocessor.transform(df)
    x_vec = X_trans[0]
    coefs = model.coef_.ravel()
    intercept = float(model.intercept_[0])
    contributions = x_vec * coefs
    reconciled_logit = float(intercept + np.sum(contributions))
    model_logit = float(model.decision_function(X_trans)[0])
    prob = float(model.predict_proba(X_trans)[0, 1])
    pred_class = int(prob >= threshold)

    feature_names = preprocessor.get_feature_names_out()
    contrib_df = pd.DataFrame(
        {
            "feature": feature_names,
            "transformed_value": np.round(x_vec, 6),
            "coefficient": np.round(coefs, 6),
            "contribution": np.round(contributions, 6),
        }
    )
    pos_df = (
        contrib_df[contrib_df["contribution"] > 0]
        .sort_values("contribution", ascending=False)
        .head(top_k)
    )
    neg_df = (
        contrib_df[contrib_df["contribution"] < 0]
        .sort_values("contribution", ascending=True)
        .head(top_k)
    )

    return {
        "predicted_class": pred_class,
        "decision_label": "Churn" if pred_class == 1 else "No Churn",
        "predicted_probability": round(prob, 6),
        "selected_threshold": float(threshold),
        "intercept": round(intercept, 6),
        "reconciled_logit": round(reconciled_logit, 6),
        "model_decision_function": round(model_logit, 6),
        "reconciliation_diff": float(abs(reconciled_logit - model_logit)),
        "top_positive_contributors": pos_df.to_dict(orient="records"),
        "top_negative_contributors": neg_df.to_dict(orient="records"),
    }


def generate_explainability_figures(
    coef_df: pd.DataFrame,
    perm_df: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Generate all 7 Phase 8 explainability figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    # 1. Top 20 churn-increasing features
    pos = coef_df[coef_df["coefficient"] > 0].head(20).sort_values("coefficient", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(pos["feature"], pos["coefficient"], color="#dc2626")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Top Churn-Increasing Features (Positive Log-Odds)")
    ax.set_xlabel("Coefficient")
    fig.tight_layout()
    p1 = figures_dir / "01_top20_churn_increasing.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Top 20 churn-decreasing features
    neg = coef_df[coef_df["coefficient"] < 0].head(20).sort_values("coefficient", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(neg["feature"], neg["coefficient"], color="#2563eb")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Top Churn-Decreasing Features (Negative Log-Odds)")
    ax.set_xlabel("Coefficient")
    fig.tight_layout()
    p2 = figures_dir / "02_top20_churn_decreasing.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Overall top 20 by |coefficient|
    top20 = coef_df.head(20).sort_values("coefficient", ascending=True)
    colors = ["#dc2626" if c > 0 else "#2563eb" for c in top20["coefficient"]]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top20["feature"], top20["coefficient"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Top 20 Features by Absolute Coefficient")
    ax.set_xlabel("Coefficient (Log-Odds)")
    fig.tight_layout()
    p3 = figures_dir / "03_top20_abs_coefficients.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Coefficient distribution
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.histplot(coef_df["coefficient"], bins=20, kde=True, ax=ax, color="#475569")
    ax.axvline(0, color="red", linestyle="--")
    ax.set_title("Distribution of Logistic Regression Coefficients")
    ax.set_xlabel("Coefficient (Log-Odds)")
    fig.tight_layout()
    p4 = figures_dir / "04_coefficient_distribution.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Odds ratio visualization (Top 20)
    top20_or = coef_df.head(20).sort_values("odds_ratio", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top20_or["feature"], top20_or["odds_ratio"], color="#0f766e")
    ax.axvline(1.0, color="red", linestyle="--", label="No Effect (OR = 1.0)")
    ax.set_title("Top 20 Features by Odds Ratio")
    ax.set_xlabel("Odds Ratio = exp(coefficient)")
    ax.legend()
    fig.tight_layout()
    p5 = figures_dir / "05_odds_ratios_top20.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # 6. Numerical vs categorical importance
    cat_comp = (
        coef_df.groupby("feature_category")["abs_coefficient"]
        .agg(["mean", "max", "sum"])
        .reset_index()
        .melt(id_vars="feature_category", var_name="Statistic", value_name="Abs Coefficient")
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.barplot(data=cat_comp, x="feature_category", y="Abs Coefficient", hue="Statistic", ax=ax)
    ax.set_title("Numerical vs Categorical Feature Importance")
    fig.tight_layout()
    p6 = figures_dir / "06_numerical_vs_categorical_importance.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    # 7. Permutation importance
    top_perm = perm_df.head(15).sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(
        top_perm["feature"],
        top_perm["importance_mean"],
        xerr=top_perm["importance_std"],
        color="#7c3aed",
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Exploratory Permutation Importance (Training Set, PR-AUC)")
    ax.set_xlabel("Mean Decrease in PR-AUC")
    fig.tight_layout()
    p7 = figures_dir / "07_permutation_importance.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved.append(p7)

    return saved
