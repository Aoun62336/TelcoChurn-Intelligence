"""Run Phase 7 leakage-free hyperparameter optimization for Logistic Regression."""

import json
import sys
from pathlib import Path

import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_predict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.data.preprocessing import (  # noqa: E402
    build_preprocessor,
    load_and_clean_raw,
)
from telco_churn.data.splitting import (  # noqa: E402
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    stratified_split,
)
from telco_churn.evaluation.metrics import compute_detailed_metrics  # noqa: E402
from telco_churn.evaluation.optimization_plots import generate_optimization_figures  # noqa: E402
from telco_churn.evaluation.thresholding import select_optimal_threshold  # noqa: E402
from telco_churn.models.optimizer import (  # noqa: E402
    build_tuning_pipeline,
    run_hyperparameter_search,
)
from telco_churn.models.trainer import get_leakage_free_oof_probabilities  # noqa: E402

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "optimization"


def main() -> int:
    """Execute baseline OOF evaluation, GridSearchCV, threshold re-optimization, and saving."""
    X_raw, y_raw, _ = load_and_clean_raw(RAW_PATH)
    X_train_raw, _, y_train, _ = stratified_split(
        X_raw, y_raw, test_size=DEFAULT_TEST_SIZE, random_state=DEFAULT_RANDOM_STATE
    )
    y_train_np = y_train.to_numpy()

    # 1. Baseline OOF (C=1.0, l2, lbfgs, balanced, threshold=0.60)
    baseline_oof = get_leakage_free_oof_probabilities(
        X_train_raw,
        y_train,
        preprocessor_factory=build_preprocessor,
        class_weight="balanced",
        C=1.0,
        random_state=DEFAULT_RANDOM_STATE,
    )
    baseline_oof_metrics = compute_detailed_metrics(y_train_np, baseline_oof, threshold=0.60)

    # 2. Hyperparameter search on X_train_raw only
    search, results_df = run_hyperparameter_search(
        X_train_raw, y_train_np, random_state=DEFAULT_RANDOM_STATE
    )
    best_params = search.best_params_
    best_C = float(best_params["classifier__C"])
    best_l1_ratio = float(best_params["classifier__l1_ratio"])
    best_penalty = "l1" if best_l1_ratio == 1.0 else "l2"
    best_solver = str(best_params["classifier__solver"])
    best_cw = best_params["classifier__class_weight"]

    # 3. Leakage-free OOF probabilities for best tuned configuration
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
    best_pipe = build_tuning_pipeline(
        C=best_C,
        l1_ratio=best_l1_ratio,
        solver=best_solver,
        class_weight=best_cw,
        random_state=DEFAULT_RANDOM_STATE,
    )
    optimized_oof = cross_val_predict(
        best_pipe, X_train_raw, y_train_np, cv=cv, method="predict_proba"
    )[:, 1]
    new_threshold, threshold_df = select_optimal_threshold(y_train_np, optimized_oof)
    optimized_oof_metrics = compute_detailed_metrics(
        y_train_np, optimized_oof, threshold=new_threshold
    )

    # 4. Fit final optimized preprocessor and model on complete X_train_raw
    best_pipe.fit(X_train_raw, y_train_np)
    opt_preprocessor = best_pipe.named_steps["preprocessor"]
    opt_model = best_pipe.named_steps["classifier"]

    # 5. Save Phase 7 artifacts separately from Phase 5 baseline
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(opt_model, MODELS_DIR / "optimized_logistic_regression.joblib")
    joblib.dump(opt_preprocessor, MODELS_DIR / "optimized_preprocessor.joblib")

    opt_config = {
        "model_type": "LogisticRegression",
        "C": best_C,
        "penalty": best_penalty,
        "solver": best_solver,
        "class_weight": best_cw,
        "max_iter": 1000,
        "random_state": DEFAULT_RANDOM_STATE,
    }
    (MODELS_DIR / "optimized_model_config.json").write_text(
        json.dumps(opt_config, indent=2), encoding="utf-8"
    )

    thresh_config = {
        "old_threshold": 0.60,
        "new_threshold": new_threshold,
        "selection_criterion": "max_oof_f1_score",
    }
    (MODELS_DIR / "optimized_threshold_config.json").write_text(
        json.dumps(thresh_config, indent=2), encoding="utf-8"
    )

    results_df.to_csv(MODELS_DIR / "hyperparameter_search_results.csv", index=False)

    opt_metadata = {
        "train_rows": int(X_train_raw.shape[0]),
        "feature_count": int(len(opt_preprocessor.get_feature_names_out())),
        "baseline_oof_metrics": baseline_oof_metrics,
        "optimized_oof_metrics": optimized_oof_metrics,
        "total_combinations_evaluated": int(len(results_df)),
    }
    (MODELS_DIR / "optimization_metadata.json").write_text(
        json.dumps(opt_metadata, indent=2), encoding="utf-8"
    )

    # 6. Generate 8 optimization figures
    figures = generate_optimization_figures(
        results_df=results_df,
        baseline_oof=baseline_oof,
        optimized_oof=optimized_oof,
        y_train=y_train_np,
        baseline_metrics=baseline_oof_metrics,
        optimized_metrics=optimized_oof_metrics,
        threshold_df=threshold_df,
        selected_threshold=new_threshold,
        figures_dir=FIGURES_DIR,
    )

    print("=== Phase 7 Optimization Complete ===")
    print(f"Best params        : {opt_config}")
    print(f"Baseline OOF @0.60 : {baseline_oof_metrics}")
    print(f"Optimized OOF @{new_threshold:.2f}: {optimized_oof_metrics}")
    print(f"Generated {len(figures)} figures in {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
