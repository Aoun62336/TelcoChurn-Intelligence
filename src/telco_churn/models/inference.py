"""Reusable, validated inference module for packaged TelcoChurn model."""

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from telco_churn.data.preprocessing import apply_zero_tenure_total_charges_rule
from telco_churn.evaluation.explainability import explain_individual_prediction
from telco_churn.models.packaging import DEFAULT_PACKAGE_DIR, INPUT_SCHEMA, compute_sha256

logger = logging.getLogger(__name__)


class InputValidationError(ValueError):
    """Raised when inference input fails schema or type validation."""


class ChurnPredictor:
    """Validated inference wrapper around the packaged Logistic Regression pipeline."""

    def __init__(self, pipeline: Any, manifest: dict[str, Any]) -> None:
        self.pipeline = pipeline
        self.manifest = manifest
        self.threshold = float(manifest["decision_threshold"])
        self.model_name = str(manifest["model_name"])
        self.model_version = str(manifest["model_version"])
        self.expected_columns = list(INPUT_SCHEMA.keys())

    @classmethod
    def from_package(cls, package_dir: Path = DEFAULT_PACKAGE_DIR) -> "ChurnPredictor":
        """Load packaged pipeline and manifest with SHA-256 integrity verification."""
        manifest_path = package_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Package manifest not found at {manifest_path}")

        manifest = json.loads(manifest_path.read_text("utf-8"))
        pipeline_path = package_dir / manifest["artifact_filename"]
        if not pipeline_path.exists():
            raise FileNotFoundError(f"Packaged model artifact not found at {pipeline_path}")

        actual_sha = compute_sha256(pipeline_path)
        if actual_sha != manifest["artifact_sha256"]:
            raise ValueError(
                f"Artifact integrity check failed for {pipeline_path}: "
                f"expected {manifest['artifact_sha256']}, got {actual_sha}"
            )

        import sklearn

        expected_sklearn = manifest.get("environment", {}).get("scikit_learn_version")
        if expected_sklearn and expected_sklearn != sklearn.__version__:
            logger.warning(
                "Runtime scikit-learn (%s) differs from packaged artifact version (%s).",
                sklearn.__version__,
                expected_sklearn,
            )

        pipeline = joblib.load(pipeline_path)
        return cls(pipeline=pipeline, manifest=manifest)

    def validate_input(
        self, records: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame
    ) -> pd.DataFrame:
        """Validate and normalize incoming customer records."""
        if isinstance(records, dict):
            df = pd.DataFrame([records])
        elif isinstance(records, list):
            if len(records) == 0:
                raise InputValidationError("Input list is empty.")
            df = pd.DataFrame(records)
        elif isinstance(records, pd.DataFrame):
            if records.empty:
                raise InputValidationError("Input DataFrame is empty.")
            df = records.copy()
        else:
            raise InputValidationError(
                f"Unsupported input type: {type(records).__name__}. "
                "Expected dict, list[dict], or DataFrame."
            )

        missing = [c for c in self.expected_columns if c not in df.columns]
        if missing:
            raise InputValidationError(f"Missing required columns: {missing}")

        extra = [c for c in df.columns if c not in self.expected_columns]
        if extra:
            raise InputValidationError(f"Unexpected extra columns: {extra}")

        df = df[self.expected_columns].copy()

        for col, spec in INPUT_SCHEMA.items():
            if spec["type"] == "numeric":
                if col == "TotalCharges":
                    df[col] = df[col].replace(r"^\s*$", pd.NA, regex=True)
                non_null = df[col].dropna()
                converted = pd.to_numeric(non_null, errors="coerce")
                if converted.isna().any():
                    raise InputValidationError(f"Column '{col}' contains non-numeric values.")
                numeric_col = pd.to_numeric(df[col], errors="coerce")
                valid_vals = numeric_col.dropna().to_numpy(dtype=float)
                if not np.isfinite(valid_vals).all():
                    raise InputValidationError(f"Column '{col}' contains non-finite values.")
                if (valid_vals < spec["min"]).any():
                    raise InputValidationError(
                        f"Column '{col}' contains values below {spec['min']}."
                    )
                df[col] = numeric_col
            elif spec["type"] == "categorical":
                allowed = set(spec["allowed"])
                non_null_vals = set(df[col].dropna().unique().tolist())
                invalid = non_null_vals - allowed
                if invalid:
                    raise InputValidationError(
                        f"Column '{col}' contains invalid values {sorted(invalid)}. "
                        f"Allowed: {spec['allowed']}"
                    )

        df, _, _ = apply_zero_tenure_total_charges_rule(df)
        return df

    def predict(
        self, records: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame
    ) -> list[dict[str, Any]]:
        """Run validated churn prediction on one or more customer records."""
        df = self.validate_input(records)
        probs = self.pipeline.predict_proba(df)[:, 1]
        results: list[dict[str, Any]] = []
        for prob in probs:
            rounded_prob = round(float(prob), 6)
            pred = int(rounded_prob >= self.threshold)
            results.append(
                {
                    "prediction": pred,
                    "prediction_label": "Churn" if pred == 1 else "No Churn",
                    "churn_probability": rounded_prob,
                    "decision_threshold": self.threshold,
                    "model_name": self.model_name,
                    "model_version": self.model_version,
                }
            )
        return results

    def predict_one(self, record: dict[str, Any]) -> dict[str, Any]:
        """Run validated churn prediction on a single customer dict."""
        return self.predict(record)[0]

    def explain_one(self, record: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
        """Validate a single record and return its prediction with logit contribution drivers."""
        df = self.validate_input(record)
        preprocessor = self.pipeline.named_steps["preprocessor"]
        classifier = self.pipeline.named_steps["classifier"]
        explanation = explain_individual_prediction(
            df,
            model=classifier,
            preprocessor=preprocessor,
            threshold=self.threshold,
            top_k=top_k,
        )
        rounded_prob = round(float(explanation["predicted_probability"]), 6)
        pred = int(rounded_prob >= self.threshold)
        return {
            "prediction": pred,
            "prediction_label": "Churn" if pred == 1 else "No Churn",
            "churn_probability": rounded_prob,
            "decision_threshold": self.threshold,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "intercept": explanation["intercept"],
            "reconciled_logit": explanation["reconciled_logit"],
            "top_positive_contributors": explanation["top_positive_contributors"],
            "top_negative_contributors": explanation["top_negative_contributors"],
        }
