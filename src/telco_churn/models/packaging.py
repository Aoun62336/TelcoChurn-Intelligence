"""Model packaging and manifest generation for TelcoChurn Intelligence."""

import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from telco_churn.data.preprocessing import INPUT_SCHEMA

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_PACKAGE_DIR = DEFAULT_MODELS_DIR / "packaged" / "v1.0.0"
DEFAULT_RAW_DATASET = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def package_optimized_model(
    models_dir: Path = DEFAULT_MODELS_DIR,
    package_dir: Path = DEFAULT_PACKAGE_DIR,
    raw_dataset_path: Path = DEFAULT_RAW_DATASET,
) -> Path:
    """Package existing Phase 7 optimized model and preprocessor without refitting."""
    model = joblib.load(models_dir / "optimized_logistic_regression.joblib")
    preprocessor = joblib.load(models_dir / "optimized_preprocessor.joblib")
    model_config = json.loads((models_dir / "optimized_model_config.json").read_text("utf-8"))
    thresh_config = json.loads((models_dir / "optimized_threshold_config.json").read_text("utf-8"))

    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", model)])

    package_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = package_dir / "model_pipeline.joblib"
    joblib.dump(pipeline, pipeline_path)

    import sklearn

    manifest = {
        "model_name": "TelcoChurn-LogisticRegression",
        "model_version": "1.0.0",
        "algorithm": model_config["model_type"],
        "hyperparameters": model_config,
        "decision_threshold": float(thresh_config["new_threshold"]),
        "artifact_filename": "model_pipeline.joblib",
        "artifact_sha256": compute_sha256(pipeline_path),
        "raw_dataset_reference": "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv",
        "raw_dataset_sha256": (
            compute_sha256(raw_dataset_path) if raw_dataset_path.exists() else None
        ),
        "input_schema": INPUT_SCHEMA,
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "joblib_version": joblib.__version__,
        },
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    manifest_path = package_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return package_dir
