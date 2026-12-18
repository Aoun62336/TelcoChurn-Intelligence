"""Health check endpoint."""

from fastapi import APIRouter, Request

from telco_churn.api.schemas import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """Report API and packaged model availability."""
    predictor = getattr(request.app.state, "predictor", None)
    settings = request.app.state.settings
    if predictor is None:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            api_version=settings.api_version,
        )
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        api_version=settings.api_version,
        model_name=predictor.model_name,
        model_version=predictor.model_version,
    )
