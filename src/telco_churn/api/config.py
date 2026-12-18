"""Centralized configuration for the TelcoChurn Intelligence FastAPI backend."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from telco_churn.models.packaging import DEFAULT_PACKAGE_DIR


class ApiSettings(BaseSettings):
    """API settings loaded from environment variables with safe defaults."""

    api_title: str = "TelcoChurn Intelligence API"
    api_description: str = "Customer Churn Prediction API powered by packaged Logistic Regression."
    api_version: str = "1.0.0"
    environment: str = "production"
    debug: bool = False
    log_level: str = "INFO"
    package_dir: Path = DEFAULT_PACKAGE_DIR
    max_batch_size: int = 100
    api_key: str | None = None
    rate_limit_per_minute: int = 120
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="TELCO_API_",
        extra="ignore",
    )
