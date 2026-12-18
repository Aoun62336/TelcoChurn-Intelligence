import json
import shutil
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.api.config import ApiSettings  # noqa: E402
from telco_churn.api.main import create_app  # noqa: E402
from telco_churn.models.packaging import DEFAULT_PACKAGE_DIR  # noqa: E402


def _valid_customer() -> dict:
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 48,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 60.0,
        "TotalCharges": 2880.0,
    }


def test_corrupted_manifest_and_checksum_mismatch_return_503(tmp_path: Path) -> None:
    """Verify checksum mismatch and corrupted manifest fail safely with 503."""
    pkg_copy = tmp_path / "pkg"
    shutil.copytree(DEFAULT_PACKAGE_DIR, pkg_copy)

    # Corrupt checksum in manifest
    manifest_path = pkg_copy / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest["artifact_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    bad_app = create_app(ApiSettings(package_dir=pkg_copy))
    with TestClient(bad_app) as client:
        h = client.get("/health").json()
        assert h["status"] == "degraded"
        assert h["model_loaded"] is False
        assert client.get("/api/v1/model/info").status_code == 503
        p = client.post("/api/v1/predict", json=_valid_customer())
        assert p.status_code == 503
        assert "Traceback" not in p.text


def test_missing_model_artifact_and_invalid_manifest_return_503(tmp_path: Path) -> None:
    """Verify missing model_pipeline.joblib and invalid manifest.json return 503."""
    pkg_missing = tmp_path / "pkg_missing"
    shutil.copytree(DEFAULT_PACKAGE_DIR, pkg_missing)
    (pkg_missing / "model_pipeline.joblib").unlink()

    with TestClient(create_app(ApiSettings(package_dir=pkg_missing))) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.post("/api/v1/predict", json=_valid_customer()).status_code == 503

    pkg_bad_json = tmp_path / "pkg_bad_json"
    shutil.copytree(DEFAULT_PACKAGE_DIR, pkg_bad_json)
    (pkg_bad_json / "manifest.json").write_text("{not valid json", encoding="utf-8")

    with TestClient(create_app(ApiSettings(package_dir=pkg_bad_json))) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.post("/api/v1/predict", json=_valid_customer()).status_code == 503


def test_threshold_boundary_behavior() -> None:
    """Verify decision threshold 0.30 boundary behavior."""
    from unittest.mock import MagicMock

    import numpy as np

    from telco_churn.models.inference import ChurnPredictor

    mock_pipe = MagicMock()
    mock_pipe.predict_proba.return_value = np.array(
        [[0.700001, 0.299999], [0.7000001, 0.2999999], [0.700000, 0.300000]]
    )
    predictor = ChurnPredictor(
        pipeline=mock_pipe,
        manifest={
            "decision_threshold": 0.30,
            "model_name": "TelcoChurn-LogisticRegression",
            "model_version": "1.0.0",
        },
    )
    res = predictor.predict([_valid_customer(), _valid_customer(), _valid_customer()])
    assert res[0]["prediction"] == 0
    assert res[0]["prediction_label"] == "No Churn"
    assert res[1]["churn_probability"] == 0.3
    assert res[1]["prediction"] == 1
    assert res[1]["prediction_label"] == "Churn"
    assert res[2]["prediction"] == 1
    assert res[2]["prediction_label"] == "Churn"


def test_sequential_and_batch_reliability_timing() -> None:
    """Verify 20 sequential single requests and 5 batch requests succeed consistently."""
    rec = _valid_customer()
    app = create_app()
    with TestClient(app) as client:
        t0 = time.perf_counter()
        probs = [
            client.post("/api/v1/predict", json=rec).json()["churn_probability"] for _ in range(20)
        ]
        elapsed_single = time.perf_counter() - t0
        assert len(set(probs)) == 1
        assert elapsed_single < 10.0

        t1 = time.perf_counter()
        for _ in range(5):
            res = client.post("/api/v1/predict/batch", json={"records": [rec] * 10})
            assert res.status_code == 200
            assert res.json()["successful_predictions"] == 10
        elapsed_batch = time.perf_counter() - t1
        assert elapsed_batch < 10.0
