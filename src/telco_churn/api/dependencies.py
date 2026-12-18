"""FastAPI dependency providers for authentication and model inference."""

import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

from telco_churn.models.inference import ChurnPredictor

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(
    request: Request,
    provided_key: Annotated[str | None, Depends(_api_key_header)],
) -> None:
    """Enforce X-API-Key authentication when TELCO_API_API_KEY is configured."""
    expected_key: str | None = request.app.state.settings.api_key
    if not expected_key:
        return
    if not provided_key or not secrets.compare_digest(provided_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )


def get_predictor(request: Request) -> ChurnPredictor:
    """Return the loaded ChurnPredictor or raise 503 if unavailable."""
    predictor: ChurnPredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is unavailable.",
        )
    return predictor
