"""Train, validate, tune threshold, and evaluate Logistic Regression on TelcoChurn."""

import json
import sys
from pathlib import Path

import joblib
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.data.preprocessing import (  # noqa: E402
    build_preprocessor,
    load_and_clean_raw,
)
from telco_churn.data.splitting import (  # noqa: E402
    DEFAULT_TEST_SIZE,
    stratified_split,
)
from telco_churn.evaluation.metrics import (  # noqa: E402
    compute_classification_metrics,
    generate_evaluation_charts,
)
from telco_churn.evaluation.thresholding import select_optimal_threshold  # noqa: E402
from telco_churn.models.trainer import (  # noqa: E402
    DEFAULT_MAX_ITER,
    DEFAULT_RANDOM_STATE,
    get_leakage_free_oof_probabilities,
    train_logistic_regression,
)

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures" / "modeling"


def main() -> int:
    """Run baseline training, leakage-free validation, threshold tuning, and test evaluation."""
    X_raw, y_raw, _ = load_and_clean_raw(RAW_PATH)
    X_train_raw, X_test_raw, y_train, y_test = stratified_split(
        X_raw, y_raw, test_size=DEFAULT_TEST_SIZE, random_state=DEFAULT_RANDOM_STATE
    )

    # 1. Compare unweighted vs balanced Logistic Regression on leakage-free 5-fold CV (train only)
    candidates = {}
    for name, cw in [("baseline_unweighted", None), ("balanced", "balanced")]:
        oof_probs = get_leakage_free_oof_probabilities(
            X_train_raw,
            y_train,
            preprocessor_factory=build_preprocessor,
            class_weight=cw,
            random_state=DEFAULT_RANDOM_STATE,
        )
        opt_t, thresh_df = select_optimal_threshold(y_train.to_numpy(), oof_probs)
        val_metrics = compute_classification_metrics(y_train.to_numpy(), oof_probs, threshold=opt_t)
        candidates[name] = {
            "class_weight": cw,
            "oof_roc_auc": float(round(roc_auc_score(y_train, oof_probs), 4)),
            "optimal_threshold": opt_t,
            "val_f1_at_optimal": val_metrics["f1_score"],
            "val_recall_at_optimal": val_metrics["recall"],
            "val_precision_at_optimal": val_metrics["precision"],
            "threshold_df": thresh_df,
        }

    # Select candidate with highest validation F1-score
    best_name = max(candidates, key=lambda k: candidates[k]["val_f1_at_optimal"])
    best_cfg = candidates[best_name]
    selected_cw = best_cfg["class_weight"]
    selected_threshold = best_cfg["optimal_threshold"]

    # 2. Fit final preprocessor and model on complete X_train_raw
    final_preprocessor = build_preprocessor()
    X_train_processed = final_preprocessor.fit_transform(X_train_raw)
    X_test_processed = final_preprocessor.transform(X_test_raw)

    model = train_logistic_regression(
        X_train_processed,
        y_train.to_numpy(),
        class_weight=selected_cw,
        max_iter=DEFAULT_MAX_ITER,
        random_state=DEFAULT_RANDOM_STATE,
    )

    # 3. Evaluate once on untouched X_test_processed
    test_probs = model.predict_proba(X_test_processed)[:, 1]
    test_default = compute_classification_metrics(y_test.to_numpy(), test_probs, threshold=0.50)
    test_selected = compute_classification_metrics(
        y_test.to_numpy(), test_probs, threshold=selected_threshold
    )

    # 4. Save artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "logistic_regression_model.joblib")
    joblib.dump(final_preprocessor, MODELS_DIR / "preprocessor.joblib")

    model_config = {
        "model_type": "LogisticRegression",
        "selected_candidate": best_name,
        "class_weight": selected_cw,
        "C": 1.0,
        "solver": "lbfgs",
        "max_iter": DEFAULT_MAX_ITER,
        "random_state": DEFAULT_RANDOM_STATE,
        "selected_threshold": selected_threshold,
        "default_threshold": 0.50,
    }
    (MODELS_DIR / "model_config.json").write_text(json.dumps(model_config, indent=2), "utf-8")

    eval_payload = {
        "validation_comparison": {
            k: {m: v for m, v in cfg.items() if m != "threshold_df"}
            for k, cfg in candidates.items()
        },
        "test_at_default_0_50": test_default,
        "test_at_selected_threshold": test_selected,
    }
    (MODELS_DIR / "evaluation_metrics.json").write_text(json.dumps(eval_payload, indent=2), "utf-8")

    best_cfg["threshold_df"].to_json(
        MODELS_DIR / "validation_thresholds.json", orient="records", indent=2
    )

    feature_names = final_preprocessor.get_feature_names_out().tolist()
    model_metadata = {
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "train_rows": int(X_train_processed.shape[0]),
        "test_rows": int(X_test_processed.shape[0]),
        "n_iter_": int(model.n_iter_[0]),
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(model_metadata, indent=2), "utf-8")

    # 5. Generate evaluation charts
    charts = generate_evaluation_charts(
        y_true=y_test,
        y_prob=test_probs,
        threshold=selected_threshold,
        threshold_df=best_cfg["threshold_df"],
        figures_dir=FIGURES_DIR,
    )

    print("=== Baseline Model Training & Evaluation Complete ===")
    print(f"Selected candidate : {best_name} (class_weight={selected_cw})")
    print(f"Selected threshold : {selected_threshold:.2f}")
    print(f"Test ROC-AUC       : {test_selected['roc_auc']:.4f}")
    print(f"Test PR-AUC        : {test_selected['pr_auc']:.4f}")
    print(
        f"Test @ 0.50        : Acc={test_default['accuracy']:.4f}, "
        f"Prec={test_default['precision']:.4f}, Rec={test_default['recall']:.4f}, "
        f"F1={test_default['f1_score']:.4f}, CM={test_default['confusion_matrix']}"
    )
    print(
        f"Test @ {selected_threshold:.2f}        : Acc={test_selected['accuracy']:.4f}, "
        f"Prec={test_selected['precision']:.4f}, Rec={test_selected['recall']:.4f}, "
        f"F1={test_selected['f1_score']:.4f}, CM={test_selected['confusion_matrix']}"
    )
    print(f"Generated {len(charts)} charts in {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
