"""Model metadata endpoint."""

from typing import Annotated

from fastapi import APIRouter, Depends

from telco_churn.api.dependencies import get_predictor, verify_api_key
from telco_churn.api.schemas import ModelInfoResponse
from telco_churn.models.inference import ChurnPredictor

router = APIRouter(
    prefix="/api/v1/model",
    tags=["Model"],
    dependencies=[Depends(verify_api_key)],
)


@router.get("/info", response_model=ModelInfoResponse)
def get_model_info(
    predictor: Annotated[ChurnPredictor, Depends(get_predictor)],
) -> ModelInfoResponse:
    """Return verified metadata from the packaged model manifest."""
    m = predictor.manifest
    return ModelInfoResponse(
        model_name=m["model_name"],
        model_version=m["model_version"],
        algorithm=m["algorithm"],
        hyperparameters=m["hyperparameters"],
        decision_threshold=float(m["decision_threshold"]),
        expected_feature_count=len(m["input_schema"]),
        input_schema=m["input_schema"],
    )
