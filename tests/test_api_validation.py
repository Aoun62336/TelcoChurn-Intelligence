import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.api.main import app  # noqa: E402
from telco_churn.models.inference import ChurnPredictor  # noqa: E402


def _valid_customer() -> dict:
    return {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 89.5,
        "TotalCharges": 179.0,
    }


def test_single_validation_edge_cases() -> None:
    """Verify 422 on malformed JSON, empty body, negative numbers, and missing fields."""
    rec = _valid_customer()
    with TestClient(app) as client:
        assert client.post("/api/v1/predict", content=b"{bad json").status_code == 422
        assert client.post("/api/v1/predict", json={}).status_code == 422

        neg_tenure = dict(rec, tenure=-1)
        assert client.post("/api/v1/predict", json=neg_tenure).status_code == 422

        neg_charges = dict(rec, MonthlyCharges=-5.0)
        assert client.post("/api/v1/predict", json=neg_charges).status_code == 422

        multi_missing = dict(rec)
        del multi_missing["Contract"]
        del multi_missing["tenure"]
        assert client.post("/api/v1/predict", json=multi_missing).status_code == 422


def test_batch_mixed_valid_and_invalid_rejected() -> None:
    """Verify a batch with one invalid record is rejected with 422 (no partial results)."""
    valid = _valid_customer()
    invalid = dict(valid, Contract="InvalidContract")
    with TestClient(app) as client:
        res = client.post("/api/v1/predict/batch", json={"records": [valid, invalid]})
        assert res.status_code == 422


def test_prediction_consistency_between_single_batch_and_phase9() -> None:
    """Verify single, batch, repeated, and direct ChurnPredictor results match."""
    rec1 = _valid_customer()
    rec2 = dict(rec1, tenure=60, Contract="Two year", InternetService="DSL")
    direct = ChurnPredictor.from_package().predict([rec1, rec2])

    with TestClient(app) as client:
        s1 = client.post("/api/v1/predict", json=rec1).json()
        s2 = client.post("/api/v1/predict", json=rec2).json()
        b = client.post("/api/v1/predict/batch", json={"records": [rec1, rec2]}).json()

        assert s1 == direct[0]
        assert s2 == direct[1]
        assert b["predictions"] == [s1, s2]
        assert 0.0 <= s1["churn_probability"] <= 1.0
        assert 0.0 <= s2["churn_probability"] <= 1.0
