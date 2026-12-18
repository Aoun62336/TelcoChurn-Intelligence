"""Run comprehensive model evaluation on the untouched holdout test set."""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.data.preprocessing import load_and_clean_raw  # noqa: E402
from telco_churn.data.splitting import (  # noqa: E402
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    stratified_split,
)
from telco_churn.evaluation.analysis import (  # noqa: E402
    analyze_prediction_errors,
    extract_feature_coefficients,
    generate_detailed_evaluation_figures,
)
from telco_churn.evaluation.metrics import compute_detailed_metrics  # noqa: E402
from telco_churn.models.inference import ChurnPredictor  # noqa: E402
from telco_churn.models.packaging import DEFAULT_PACKAGE_DIR  # noqa: E402

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures" / "evaluation"


def main() -> int:
    """Evaluate both baseline and packaged v1.0.0 models on untouched test data."""
    model = joblib.load(MODELS_DIR / "logistic_regression_model.joblib")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    model_config = json.loads((MODELS_DIR / "model_config.json").read_text("utf-8"))
    val_thresholds_df = pd.read_json(MODELS_DIR / "validation_thresholds.json")
    selected_threshold = float(model_config["selected_threshold"])

    X_raw, y_raw, _ = load_and_clean_raw(RAW_PATH)
    _, X_test_raw, _, y_test = stratified_split(
        X_raw, y_raw, test_size=DEFAULT_TEST_SIZE, random_state=DEFAULT_RANDOM_STATE
    )

    X_test_processed = preprocessor.transform(X_test_raw)
    y_prob = model.predict_proba(X_test_processed)[:, 1]
    y_true = y_test.to_numpy()

    metrics_0_50 = compute_detailed_metrics(y_true, y_prob, threshold=0.50)
    metrics_selected = compute_detailed_metrics(y_true, y_prob, threshold=selected_threshold)

    coef_df = extract_feature_coefficients(model, preprocessor)
    error_df, error_summary = analyze_prediction_errors(
        X_test_raw, y_true, y_prob, threshold=selected_threshold
    )

    figures = generate_detailed_evaluation_figures(
        y_true=y_true,
        y_prob=y_prob,
        threshold_df=val_thresholds_df,
        coef_df=coef_df,
        error_df=error_df,
        figures_dir=FIGURES_DIR,
        selected_threshold=selected_threshold,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "selected_threshold": selected_threshold,
        "metrics_at_0_50": metrics_0_50,
        "metrics_at_selected_threshold": metrics_selected,
        "error_summary": error_summary,
        "top_10_coefficients": coef_df.head(10).to_dict(orient="records"),
    }
    (REPORTS_DIR / "baseline_evaluation_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    # Read-only holdout evaluation of the packaged v1.0.0 optimized model
    predictor = ChurnPredictor.from_package(DEFAULT_PACKAGE_DIR)
    pkg_probs = predictor.pipeline.predict_proba(X_test_raw)[:, 1]
    pkg_metrics_0_50 = compute_detailed_metrics(y_true, pkg_probs, threshold=0.50)
    pkg_metrics_selected = compute_detailed_metrics(
        y_true, pkg_probs, threshold=predictor.threshold
    )
    _, pkg_error_summary = analyze_prediction_errors(
        X_test_raw, y_true, pkg_probs, threshold=predictor.threshold
    )
    pkg_summary = {
        "model_name": predictor.model_name,
        "model_version": predictor.model_version,
        "hyperparameters": predictor.manifest["hyperparameters"],
        "test_rows": int(len(y_true)),
        "selected_threshold": predictor.threshold,
        "metrics_at_0_50": pkg_metrics_0_50,
        "metrics_at_selected_threshold": pkg_metrics_selected,
        "error_summary": pkg_error_summary,
    }
    (REPORTS_DIR / "v1_0_0_evaluation_summary.json").write_text(
        json.dumps(pkg_summary, indent=2), encoding="utf-8"
    )

    print("=== Evaluation Complete ===")
    print(f"Baseline threshold: {selected_threshold:.2f}")
    print(f"Baseline @ {selected_threshold:.2f} : {metrics_selected}")
    print(f"v1.0.0 @ {predictor.threshold:.2f}   : {pkg_metrics_selected}")
    print(f"Generated {len(figures)} baseline figures in {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
