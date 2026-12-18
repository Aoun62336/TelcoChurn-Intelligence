import sys
from pathlib import Path

from fastapi.testclient import TestClient
from pytest import MonkeyPatch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.api.config import ApiSettings  # noqa: E402
from telco_churn.api.main import _InMemoryRateLimiter, app, create_app  # noqa: E402
from telco_churn.models.inference import ChurnPredictor, InputValidationError  # noqa: E402


def _sample_customer() -> dict:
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


def test_health_and_openapi() -> None:
    """Verify /health reports healthy with model loaded and OpenAPI schema generates."""
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        assert data["model_name"] == "TelcoChurn-LogisticRegression"
        assert data["model_version"] == "1.0.0"

        openapi = client.get("/openapi.json")
        assert openapi.status_code == 200
        paths = openapi.json()["paths"]
        assert "/api/v1/predict" in paths
        assert "/api/v1/predict/explain" in paths
        assert "/api/v1/predict/batch" in paths


def test_model_info_matches_manifest() -> None:
    """Verify /api/v1/model/info returns manifest metadata."""
    with TestClient(app) as client:
        res = client.get("/api/v1/model/info")
        assert res.status_code == 200
        data = res.json()
        assert data["model_version"] == "1.0.0"
        assert data["decision_threshold"] == 0.30
        assert data["expected_feature_count"] == 19


def test_single_prediction_and_explanation_match_phase9() -> None:
    """Verify /api/v1/predict and /api/v1/predict/explain match direct ChurnPredictor."""
    rec = _sample_customer()
    predictor = ChurnPredictor.from_package()
    direct = predictor.predict_one(rec)
    direct_exp = predictor.explain_one(rec, top_k=4)
    with TestClient(app) as client:
        res = client.post("/api/v1/predict", json=rec)
        assert res.status_code == 200
        assert res.json() == direct

        exp_res = client.post("/api/v1/predict/explain?top_k=4", json=rec)
        assert exp_res.status_code == 200
        exp_data = exp_res.json()
        assert exp_data["prediction"] == direct_exp["prediction"]
        assert exp_data["churn_probability"] == direct_exp["churn_probability"]
        assert exp_data["intercept"] == direct_exp["intercept"]
        assert exp_data["reconciled_logit"] == direct_exp["reconciled_logit"]
        assert len(exp_data["top_positive_contributors"]) <= 4
        assert len(exp_data["top_negative_contributors"]) <= 4


def test_api_settings_reads_dotenv_file(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Verify ApiSettings reads TELCO_API_* values from .env files."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "TELCO_API_ENVIRONMENT=staging\nTELCO_API_DEBUG=true\nTELCO_API_MAX_BATCH_SIZE=25\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    cfg = ApiSettings()
    assert cfg.environment == "staging"
    assert cfg.debug is True
    assert cfg.max_batch_size == 25
    created = create_app(cfg)
    assert created.debug is True


def test_batch_prediction_and_limits() -> None:
    """Verify /api/v1/predict/batch, empty batch rejection, and max_batch_size."""
    rec = _sample_customer()
    with TestClient(app) as client:
        res = client.post("/api/v1/predict/batch", json={"records": [rec, rec]})
        assert res.status_code == 200
        data = res.json()
        assert data["total_records"] == 2
        assert data["successful_predictions"] == 2
        assert len(data["predictions"]) == 2

        empty_res = client.post("/api/v1/predict/batch", json={"records": []})
        assert empty_res.status_code == 422

    small_app = create_app(ApiSettings(max_batch_size=1))
    with TestClient(small_app) as client:
        over_res = client.post("/api/v1/predict/batch", json={"records": [rec, rec]})
        assert over_res.status_code == 422


def test_validation_errors_and_valid_missing_values() -> None:
    """Verify 422 on invalid inputs and 200 on valid None values."""
    rec = _sample_customer()
    with TestClient(app) as client:
        missing = dict(rec)
        del missing["Contract"]
        assert client.post("/api/v1/predict", json=missing).status_code == 422

        extra = dict(rec)
        extra["extra_field"] = "bad"
        assert client.post("/api/v1/predict", json=extra).status_code == 422

        bad_cat = dict(rec)
        bad_cat["Contract"] = "Five year"
        assert client.post("/api/v1/predict", json=bad_cat).status_code == 422

        bad_num = dict(rec)
        bad_num["MonthlyCharges"] = "abc"
        assert client.post("/api/v1/predict", json=bad_num).status_code == 422

        valid_none = dict(rec)
        valid_none["TotalCharges"] = None
        valid_none["Contract"] = None
        assert client.post("/api/v1/predict", json=valid_none).status_code == 200


def test_model_unavailable_returns_degraded_and_503(tmp_path: Path) -> None:
    """Verify invalid package_dir results in degraded /health and 503 on /predict."""
    broken_app = create_app(ApiSettings(package_dir=tmp_path / "nonexistent"))
    with TestClient(broken_app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "degraded"
        assert h.json()["model_loaded"] is False

        p = client.post("/api/v1/predict", json=_sample_customer())
        assert p.status_code == 503

        pe = client.post("/api/v1/predict/explain", json=_sample_customer())
        assert pe.status_code == 503


def test_api_key_authentication_and_rate_limiting() -> None:
    """Verify optional X-API-Key enforcement, per-IP rate limiting, and rate-limit disable."""
    rec = _sample_customer()
    auth_app = create_app(ApiSettings(api_key="test-secret-key", rate_limit_per_minute=4))
    with TestClient(auth_app) as client:
        # Health remains accessible without API key and exempt from rate limit
        assert client.get("/health").status_code == 200

        # Protected endpoints reject missing or wrong API key (counts toward brute-force quota)
        assert client.get("/api/v1/model/info").status_code == 401
        assert (
            client.post("/api/v1/predict", json=rec, headers={"X-API-Key": "wrong"}).status_code
            == 401
        )

        # Valid API key succeeds for remaining 2 requests in 4/min window
        headers = {"X-API-Key": "test-secret-key"}
        assert client.get("/api/v1/model/info", headers=headers).status_code == 200
        assert client.post("/api/v1/predict", json=rec, headers=headers).status_code == 200

        # Fifth /api/ call within minute triggers 429 with Retry-After; /health stays 200
        limited = client.post("/api/v1/predict", json=rec, headers=headers)
        assert limited.status_code == 429
        assert int(limited.headers["Retry-After"]) >= 1
        assert client.get("/health").status_code == 200

    # rate_limit_per_minute=0 disables rate limiting
    unlimited_app = create_app(ApiSettings(rate_limit_per_minute=0))
    with TestClient(unlimited_app) as client:
        for _ in range(5):
            assert client.get("/api/v1/model/info").status_code == 200


def test_rate_limiter_evicts_expired_timestamps(monkeypatch: MonkeyPatch) -> None:
    """Verify timestamps older than 60s are evicted so quota recovers."""
    now = 100.0
    monkeypatch.setattr("telco_churn.api.main.time.monotonic", lambda: now)
    limiter = _InMemoryRateLimiter(max_per_minute=2)

    assert limiter.check("client-1") == (True, 0)
    assert limiter.check("client-1") == (True, 0)
    allowed, retry_after = limiter.check("client-1")
    assert allowed is False
    assert retry_after >= 1

    now += 61.0
    assert limiter.check("client-1") == (True, 0)


def test_input_validation_error_handler_returns_422(monkeypatch: MonkeyPatch) -> None:
    """Verify downstream InputValidationError is mapped cleanly to HTTP 422."""

    def _raise_validation_error(self: ChurnPredictor, record: dict) -> dict:
        raise InputValidationError("Domain validation failure")

    monkeypatch.setattr(ChurnPredictor, "predict_one", _raise_validation_error)
    with TestClient(create_app()) as client:
        res = client.post("/api/v1/predict", json=_sample_customer())
        assert res.status_code == 422
        assert res.json() == {"detail": "Domain validation failure"}
