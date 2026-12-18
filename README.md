# TelcoChurn Intelligence

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An explainable customer churn prediction platform powered by L1 Logistic Regression, FastAPI, and React. It predicts subscriber churn risk from 19 customer account attributes, explains each score in log-odds feature contributions, and serves a SHA-256-verified model bundle behind a hardened web UI and REST API.

---

## Problem and Solution

Telecom retention teams struggle to act on black-box churn scores that hide *why* a subscriber is at risk, while ad-hoc ML scripts often leak preprocessing statistics across validation splits and skip runtime artifact verification.

TelcoChurn Intelligence solves both issues in one workflow:
- **Statistical transparency:** An L1-regularized Logistic Regression model trained with nested 5-fold cross-validation (`PR-AUC 0.6589`, holdout `ROC-AUC 0.8426`) exposes both global coefficients and per-customer risk drivers.
- **Production packaging:** The fitted preprocessor and classifier (`v1.0.0`) are bundled with `INPUT_SCHEMA`, threshold `0.30`, and SHA-256 checksums checked at API startup before serving requests.

---

## Key Features

- **Leakage-free ML pipeline:** Stratified 80/20 split (`5,634` train / `1,409` holdout test), zero-tenure `TotalCharges` rule, and in-fold `ColumnTransformer` preprocessing across `54` grid-search combinations.
- **Recall-oriented thresholding (`0.30`):** Tuned on 5-fold out-of-fold probabilities to maximize F1 while catching `75.67%` of holdout churners (`TP = 283`, `FN = 91`).
- **Global and individual explainability:** Inspect `30` non-zero L1 model drivers globally or retrieve reconciled per-customer logit contributors via `/api/v1/predict/explain`.
- **SHA-256 integrity verification:** `ChurnPredictor.from_package()` verifies model checksums on server boot and degrades cleanly (`HTTP 503`) if artifacts are missing or altered.
- **Validated FastAPI endpoints:** Enforces strict 19-feature schemas (`extra="forbid"`, `allow_inf_nan=False`), optional `X-API-Key` auth (`HTTP 401`), per-IP rate limiting (`HTTP 429`), and batch scoring up to `100` records.
- **Interactive React workbench:** Live backend health monitoring, benchmark summary cards, a full 19-feature prediction form with dependent service sync, and CSV/JSON batch scoring.
- **Container-ready stack:** Non-root Python API container paired with a multi-stage Nginx frontend reverse-proxying `/api/` and `/health`.

---

## Visual Demonstration

### Live Dashboard (`v1.0.0` Health, Benchmarks & Global Drivers)

![Churn Intelligence Dashboard showing healthy backend status, v1.0.0 holdout metrics, and global drivers](docs/assets/ui-dashboard.png)

### Interactive Prediction & Logit Explanation Workbench

![19-feature churn prediction form showing 70.79% churn probability and per-customer logit risk drivers](docs/assets/ui-predictions.png)

| Validation ROC Comparison (5-Fold CV) | Top 20 L1 Features by Absolute Log-Odds (`v1.0.0`) |
| :---: | :---: |
| ![Baseline vs optimized 5-fold validation ROC curves](docs/assets/validation-roc-comparison.png) | ![Top 20 global features ranked by absolute log-odds coefficient](docs/assets/top-feature-coefficients.png) |

---

## Architecture and Working Flow

```mermaid
flowchart LR
    U["Browser / Client"] -->|"HTTP / Nginx Proxy"| FE["React 19 + TypeScript UI"]
    FE -->|"REST JSON (/api/v1/*)"| API["FastAPI Backend (Auth, Rate Limit, Pydantic)"]
    API -->|"SHA-256 Verified Load"| PKG["Packaged Pipeline v1.0.0 (Threshold 0.30)"]
    ML["Offline Pipeline (scripts + src)"] -->|"Trains, Tunes & Bundles"| PKG
    DATA["IBM Telco CSV (data/raw)"] --> ML
```

1. **Offline pipeline:** Training scripts clean the IBM Telco dataset (`7,043` rows), tune `LogisticRegression(C=0.5, penalty='l1', solver='liblinear')` via 5-fold CV, select threshold `0.30`, and write the versioned `v1.0.0` bundle.
2. **Backend startup:** FastAPI loads environment config (`TELCO_API_*`), validates `model_pipeline.joblib` against `manifest.json`, and exposes `/health` and `/api/v1/*`.
3. **Live inference:** Users submit single or batch customer profiles through the React UI (or directly via REST). Requests pass rate limiting, optional `X-API-Key` verification, and Pydantic validation before `ChurnPredictor` returns churn probability, binary decision, and top logit drivers.

---

## Technology Stack

| Technology | Purpose in this project |
| --- | --- |
| Python 3.13 & scikit-learn | Preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`), L1 Logistic Regression, CV search, and `joblib` bundling |
| FastAPI & Pydantic Settings | REST API factory, strict request/response schemas, `.env` loading, API key dependency, and exception handling |
| Uvicorn | ASGI server running backend workers locally and in container builds |
| React 19, TypeScript & Vite | Multi-page SPA (`Home`, `Dashboard`, `Predictions`) with responsive charts and batch file parsing |
| Tailwind CSS v4 & Lucide Icons | Dashboard layout, form controls, status indicators, and risk bars |
| Pytest, Ruff, Vitest, Oxlint & Playwright | Backend test suite (`100%` API coverage), linting/formatting, frontend tests, and live browser E2E checks |
| Docker Compose & Nginx | Two-container production runtime with `/health` gating, reverse proxy, compression, and security headers |

---

## Getting Started

### Prerequisites

- **Python** `>=3.11` (`3.13.2` used for packaged artifact serialization)
- **Node.js** `>=22` and `npm`
- **Docker** (optional, for containerized execution)

### Installation and Configuration

```powershell
# 1. Create virtual environment and install Python packages (from repo root)
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install -e ".[dev,ml]"

# 2. Install frontend dependencies
cd frontend
npm ci
cd ..
```

Default configuration works out of the box. To customize API keys, CORS origins, batch limits, or Vite targets, copy `.env.example` to `.env` and `frontend/.env.example` to `frontend/.env`.

### Run Locally or via Docker

```powershell
# Option A: Local development servers (run in two terminals from repo root)
.\.venv\Scripts\python.exe -m uvicorn telco_churn.api.main:app --app-dir src --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — React UI (from repo root)
cd frontend
npm run dev

# Option B: Production containers (UI at http://localhost, API proxied at /api)
docker compose up --build -d
```

- **Local UI:** `http://localhost:5173`
- **Health & OpenAPI Docs:** `http://127.0.0.1:8000/health` · `http://127.0.0.1:8000/docs`

---

## Usage

Open the **Predictions** view (`http://localhost:5173/predictions`) or call `/api/v1/predict/explain` directly to score and explain a customer profile:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict/explain \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.0, "TotalCharges": 1020.0
  }'
```

For this profile, the `v1.0.0` model returns `prediction: 1` (`"Churn"`), `churn_probability: 0.707925`, and `decision_threshold: 0.30`, highlighting risk-increasing drivers (`tenure`, `InternetService: Fiber optic`, `PaymentMethod: Electronic check`) alongside risk-reducing offsets (`PhoneService: Yes`, `TotalCharges`).

---

## Verification and Quality

| Area | Verified result |
| --- | --- |
| Backend tests & API coverage | `pytest`: `48 passed` (`35 passed, 13 deselected` in CI subset without local-artifact tests); `100%` coverage (`221/221` statements) across `telco_churn.api` |
| Backend code checks | `ruff check .` passed; `ruff format --check .` clean (`45 files`); `pip check` found no broken requirements |
| Frontend checks & build | `oxlint` passed (`0` warnings/errors on `15 files`); `vitest` (`4 passed`); Prettier check clean; `tsc -b && vite build` succeeded |
| UI & container runtime | Playwright E2E (`1 passed`) verified live Dashboard & Predictions flows; Docker Compose returned `200` on UI, `/health`, and `/api/v1/predict` (`0.707925`); `0` secret matches found |
| Model holdout benchmark (`v1.0.0`) | `1,409` untouched test rows @ `0.30`: `0.8426` ROC-AUC, `0.6369` PR-AUC, `75.67%` recall, `0.6193` F1 (`5,634`-row 5-fold OOF PR-AUC: `0.6589`) |

---

## Documentation and License

- [System Architecture & API Reference](docs/ARCHITECTURE.md)
- [ML Pipeline, Optimization & Explainability](docs/ML_PIPELINE.md)
- [Deployment, Configuration & Security](docs/DEPLOYMENT.md)
- [Frontend Workspace Guide](frontend/README.md)
- Licensed under the [MIT License](LICENSE).
