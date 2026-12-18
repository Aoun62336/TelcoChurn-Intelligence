"""Single, explained, and batch churn prediction endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from telco_churn.api.dependencies import get_predictor, verify_api_key
from telco_churn.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerRecord,
    PredictionExplanationResponse,
    PredictionResponse,
)
from telco_churn.models.inference import ChurnPredictor

router = APIRouter(
    prefix="/api/v1",
    tags=["Predictions"],
    dependencies=[Depends(verify_api_key)],
)


@router.post("/predict", response_model=PredictionResponse)
def predict_single(
    record: CustomerRecord,
    predictor: Annotated[ChurnPredictor, Depends(get_predictor)],
) -> PredictionResponse:
    """Predict churn for a single customer record."""
    result = predictor.predict_one(record.model_dump())
    return PredictionResponse(**result)


@router.post("/predict/explain", response_model=PredictionExplanationResponse)
def predict_and_explain(
    record: CustomerRecord,
    predictor: Annotated[ChurnPredictor, Depends(get_predictor)],
    top_k: int = Query(5, ge=1, le=20),
) -> PredictionExplanationResponse:
    """Predict churn for a single customer and return top logit contribution drivers."""
    result = predictor.explain_one(record.model_dump(), top_k=top_k)
    return PredictionExplanationResponse(**result)


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
    predictor: Annotated[ChurnPredictor, Depends(get_predictor)],
) -> BatchPredictionResponse:
    """Predict churn for a batch of customer records."""
    max_batch = request.app.state.settings.max_batch_size
    if len(payload.records) > max_batch:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Batch size {len(payload.records)} exceeds maximum allowed ({max_batch}).",
        )
    results = predictor.predict([r.model_dump() for r in payload.records])
    preds = [PredictionResponse(**r) for r in results]
    return BatchPredictionResponse(
        total_records=len(payload.records),
        successful_predictions=len(preds),
        predictions=preds,
        model_name=predictor.model_name,
        model_version=predictor.model_version,
        decision_threshold=predictor.threshold,
    )
