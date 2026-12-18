import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from telco_churn.api.main import app  # noqa: E402


def test_openapi_and_docs_routes_accessible() -> None:
    """Verify /openapi.json, /docs, and /redoc are accessible and document all routes."""
    with TestClient(app) as client:
        openapi_res = client.get("/openapi.json")
        assert openapi_res.status_code == 200
        assert openapi_res.headers["content-type"].startswith("application/json")
        paths = openapi_res.json()["paths"]
        assert "/health" in paths
        assert "/api/v1/model/info" in paths
        assert "/api/v1/predict" in paths
        assert "/api/v1/predict/batch" in paths

        assert client.get("/docs").status_code == 200
        assert client.get("/redoc").status_code == 200


def test_health_and_model_info_contracts() -> None:
    """Verify /health and /api/v1/model/info response types and values."""
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["status"] == "healthy"
        assert h_json["model_loaded"] is True
        assert isinstance(h_json["api_version"], str)

        m = client.get("/api/v1/model/info")
        assert m.status_code == 200
        m_json = m.json()
        assert m_json["algorithm"] == "LogisticRegression"
        assert m_json["decision_threshold"] == 0.30
        assert m_json["expected_feature_count"] == 19
        assert "C" in m_json["hyperparameters"]
