# TelcoChurn Intelligence — System Architecture

## 1. High-Level Overview

```mermaid
flowchart LR
    U[User / Browser] -->|HTTP / Nginx Proxy| FE[React 19 + TypeScript + Tailwind CSS v4]
    FE -->|REST / JSON| API[FastAPI Backend\nsrc/telco_churn/api/]
    API -->|Lifespan SHA-256 Verified| PKG[Packaged Pipeline v1.0.0\nmodels/packaged/v1.0.0/]
    ML[ML Pipeline\nsrc/telco_churn/ & scripts/] -->|Trains, Tunes, Explains, Packages| PKG
    DATA[IBM Telco CSV\ndata/raw/] --> ML
```

## 2. Module Responsibilities

- **Data & Preprocessing (`src/telco_churn/data/`):** Canonical 19-feature `INPUT_SCHEMA`, raw CSV loader, zero-tenure `TotalCharges` normalization, stratified 80/20 split, and `ColumnTransformer` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`).
- **Modeling & Packaging (`src/telco_churn/models/`):** Leakage-free 5-fold cross-validation (`trainer.py`), `GridSearchCV` hyperparameter search (`optimizer.py`), SHA-256-verified bundling (`packaging.py`), and `ChurnPredictor` inference + per-record explanation wrapper (`inference.py`).
- **Evaluation & Explainability (`src/telco_churn/evaluation/`):** Classification metrics (`metrics.py`), threshold tuning (`thresholding.py`), error/coefficient analysis (`analysis.py`), optimization plots (`optimization_plots.py`), and global/local logit explainability (`explainability.py`).
- **REST API (`src/telco_churn/api/`):** `create_app()` factory with lifespan model loading, `.env` configuration (`ApiSettings`, prefix `TELCO_API_`), structured package/request logging, and routes:
  - `GET /health` — Reports `"healthy"` or `"degraded"` and `model_loaded` flag.
  - `GET /api/v1/model/info` — Returns algorithm, hyperparameters, threshold (`0.30`), and 19-feature `input_schema` (`503` if model unavailable).
  - `POST /api/v1/predict` — Single customer prediction (`200`, `422` validation failure, `503` unavailable).
  - `POST /api/v1/predict/explain` — Single customer prediction plus top-k churn-increasing and churn-decreasing logit contribution drivers.
  - `POST /api/v1/predict/batch` — Batch scoring for `1` to `max_batch_size` (`100`) customer records with all-or-nothing validation.
  - `GET /docs`, `GET /redoc`, `GET /openapi.json` — Interactive API documentation.
- **Web Frontend (`frontend/src/`):**
  - `HomePage` (`/`) — Platform overview and quick navigation.
  - `DashboardPage` (`/dashboard`) — Live `/health` + conditional `/api/v1/model/info` status (supporting healthy, degraded, and offline states), verified `v1.0.0` holdout test and 5-fold CV benchmarks, global drivers, and permutation importance.
  - `PredictionsPage` (`/predictions`) — Complete 19-feature single prediction form with dependent service synchronization (`PhoneService` → `MultipleLines`, `InternetService` → internet add-ons), live logit risk drivers, and a CSV/JSON batch scoring tab (`max 100` rows).
  - `NotFoundPage` (`*`) — 404 fallback route.

## 3. Request & Response Contracts

- **Input (`CustomerRecord`):** Strict schema (`extra="forbid"`) covering 19 original Telco attributes: `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure` (`int >= 0`), `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges` (`float >= 0`, finite), `TotalCharges` (`float >= 0` finite, numeric/blank string, or `null`).
- **Prediction Output:** `prediction` (`0` | `1`), `prediction_label` (`"No Churn"` | `"Churn"`), `churn_probability` (rounded to 6 decimals before threshold check), `decision_threshold` (`0.30`), `model_name`, and `model_version`.
- **Error Behavior:** Pydantic and `ChurnPredictor` validation errors return `HTTP 422` without stack traces; missing/corrupt packaged model returns `HTTP 503`.
