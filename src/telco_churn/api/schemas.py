"""Pydantic request and response schemas for TelcoChurn Intelligence API."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerRecord(BaseModel):
    """Input schema matching the 19 original Telco Customer Churn features."""

    model_config = ConfigDict(extra="forbid")

    gender: Literal["Female", "Male"] | None
    SeniorCitizen: Literal[0, 1] | None
    Partner: Literal["No", "Yes"] | None
    Dependents: Literal["No", "Yes"] | None
    tenure: int = Field(..., ge=0)
    PhoneService: Literal["No", "Yes"] | None
    MultipleLines: Literal["No", "No phone service", "Yes"] | None
    InternetService: Literal["DSL", "Fiber optic", "No"] | None
    OnlineSecurity: Literal["No", "No internet service", "Yes"] | None
    OnlineBackup: Literal["No", "No internet service", "Yes"] | None
    DeviceProtection: Literal["No", "No internet service", "Yes"] | None
    TechSupport: Literal["No", "No internet service", "Yes"] | None
    StreamingTV: Literal["No", "No internet service", "Yes"] | None
    StreamingMovies: Literal["No", "No internet service", "Yes"] | None
    Contract: Literal["Month-to-month", "One year", "Two year"] | None
    PaperlessBilling: Literal["No", "Yes"] | None
    PaymentMethod: (
        Literal[
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check",
        ]
        | None
    )
    MonthlyCharges: float = Field(..., ge=0.0, allow_inf_nan=False)
    TotalCharges: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | str | None


class PredictionResponse(BaseModel):
    """Single customer churn prediction response."""

    prediction: Literal[0, 1]
    prediction_label: Literal["No Churn", "Churn"]
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    decision_threshold: float
    model_name: str
    model_version: str


class FeatureContribution(BaseModel):
    """Single feature contribution toward the customer's log-odds score."""

    feature: str
    transformed_value: float
    coefficient: float
    contribution: float


class PredictionExplanationResponse(PredictionResponse):
    """Single customer churn prediction accompanied by top logit contribution drivers."""

    intercept: float
    reconciled_logit: float
    top_positive_contributors: list[FeatureContribution]
    top_negative_contributors: list[FeatureContribution]


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""

    model_config = ConfigDict(extra="forbid")

    records: list[CustomerRecord] = Field(..., min_length=1)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""

    total_records: int
    successful_predictions: int
    predictions: list[PredictionResponse]
    model_name: str
    model_version: str
    decision_threshold: float


class HealthResponse(BaseModel):
    """API and model health status."""

    status: Literal["healthy", "degraded"]
    model_loaded: bool
    api_version: str
    model_name: str | None = None
    model_version: str | None = None


class ModelInfoResponse(BaseModel):
    """Packaged model metadata response."""

    model_name: str
    model_version: str
    algorithm: str
    hyperparameters: dict[str, Any]
    decision_threshold: float
    expected_feature_count: int
    input_schema: dict[str, Any]
