"""Run Phase 8 model explainability, permutation importance, and local explanation."""

import json
import sys
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.data.preprocessing import load_and_clean_raw  # noqa: E402
from telco_churn.data.splitting import (  # noqa: E402
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    stratified_split,
)
from telco_churn.evaluation.explainability import (  # noqa: E402
    compute_training_permutation_importance,
    explain_individual_prediction,
    extract_global_feature_importance,
    generate_explainability_figures,
)

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "explainability"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "explainability"


def main() -> int:
    """Execute Phase 8 explainability pipeline using Phase 7 optimized artifacts."""
    model = joblib.load(MODELS_DIR / "optimized_logistic_regression.joblib")
    preprocessor = joblib.load(MODELS_DIR / "optimized_preprocessor.joblib")
    model_config = json.loads((MODELS_DIR / "optimized_model_config.json").read_text("utf-8"))
    thresh_config = json.loads((MODELS_DIR / "optimized_threshold_config.json").read_text("utf-8"))
    threshold = float(thresh_config["new_threshold"])

    X_raw, y_raw, _ = load_and_clean_raw(RAW_PATH)
    X_train_raw, X_test_raw, y_train, _ = stratified_split(
        X_raw, y_raw, test_size=DEFAULT_TEST_SIZE, random_state=DEFAULT_RANDOM_STATE
    )

    coef_df = extract_global_feature_importance(model, preprocessor)
    perm_df = compute_training_permutation_importance(
        X_train_raw,
        y_train.to_numpy(),
        model,
        preprocessor,
        n_repeats=5,
        random_state=DEFAULT_RANDOM_STATE,
    )

    example_record = X_test_raw.iloc[[0]]
    example_explanation = explain_individual_prediction(
        example_record, model, preprocessor, threshold=threshold, top_k=5
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    coef_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    coef_df[["feature", "coefficient", "odds_ratio", "direction", "rank"]].to_csv(
        OUTPUT_DIR / "odds_ratio_analysis.csv", index=False
    )
    perm_df.to_csv(OUTPUT_DIR / "permutation_importance.csv", index=False)

    top_drivers = {
        "top_10_churn_increasing": coef_df[coef_df["coefficient"] > 0]
        .head(10)
        .to_dict(orient="records"),
        "top_10_churn_decreasing": coef_df[coef_df["coefficient"] < 0]
        .head(10)
        .to_dict(orient="records"),
    }
    (OUTPUT_DIR / "top_churn_drivers.json").write_text(
        json.dumps(top_drivers, indent=2), encoding="utf-8"
    )

    summary = {
        "model_config": model_config,
        "selected_threshold": threshold,
        "total_features": int(len(coef_df)),
        "nonzero_features": int((coef_df["coefficient"] != 0).sum()),
        "positive_features": int((coef_df["coefficient"] > 0).sum()),
        "negative_features": int((coef_df["coefficient"] < 0).sum()),
        "top_5_permutation_features": perm_df.head(5).to_dict(orient="records"),
    }
    (OUTPUT_DIR / "explainability_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "individual_prediction_example.json").write_text(
        json.dumps(example_explanation, indent=2), encoding="utf-8"
    )

    figures = generate_explainability_figures(coef_df, perm_df, FIGURES_DIR)

    print("=== Phase 8 Explainability Complete ===")
    print(f"Threshold          : {threshold:.2f}")
    print(
        f"Features           : {summary['total_features']} total, "
        f"{summary['nonzero_features']} non-zero"
    )
    top_inc = coef_df[coef_df["coefficient"] > 0].head(3).to_string(index=False)
    top_dec = coef_df[coef_df["coefficient"] < 0].head(3).to_string(index=False)
    print(f"Top 3 increasing   :\n{top_inc}")
    print(f"Top 3 decreasing   :\n{top_dec}")
    print(f"Top 3 permutation  :\n{perm_df.head(3).to_string(index=False)}")
    print(
        f"Example prediction : prob={example_explanation['predicted_probability']}, "
        f"decision={example_explanation['decision_label']}, "
        f"reconciliation_diff={example_explanation['reconciliation_diff']:.2e}"
    )
    print(f"Generated {len(figures)} figures in {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
