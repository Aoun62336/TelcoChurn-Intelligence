# TelcoChurn Intelligence

**Production-oriented Customer Churn Prediction Platform** powered by **L1 Logistic Regression**, **FastAPI**, and **React + TypeScript + Tailwind CSS**.

---

## Key Capabilities

- **End-to-End ML Pipeline:** Reproducible data validation, EDA, leakage-free 5-fold cross-validation, hyperparameter tuning (`C=0.5`, L1, `liblinear`), and threshold optimization (`0.30`).
- **Model Explainability:** Global log-odds coefficients, odds ratios, exploratory permutation importance, and live per-customer logit contribution drivers via `/api/v1/predict/explain`.
- **Packaged Inference:** Versioned `models/packaged/v1.0.0/` pipeline with SHA-256 integrity verification, finite numeric guards, and strict 19-feature schema validation.
- **FastAPI Backend:** Lifespan-loaded model serving `/health`, `/api/v1/model/info`, `/api/v1/predict`, `/api/v1/predict/explain`, and `/api/v1/predict/batch` (max batch `100`), with `.env` configuration support and request timing logs.
- **React Dashboard & Prediction UI:** Live backend health/model status (including degraded-mode detection), verified holdout & CV benchmarks, an interactive **full 19-feature** churn prediction form with dependent service sync and risk driver charts, plus CSV/JSON batch scoring.
- **Containerization & CI Ready:** Multi-stage `frontend/Dockerfile` (hardened Nginx reverse proxy), non-root `Dockerfile.backend`, `docker-compose.yml`, and GitHub Actions CI (`.github/workflows/ci.yml`).

---

## Application Preview

### Churn Intelligence Dashboard (`v1.0.0` Live Health & Benchmarks)

![TelcoChurn Intelligence Dashboard](docs/assets/ui-dashboard.png)

### Interactive 19-Feature Prediction & Risk Driver Explanation

![TelcoChurn Prediction Result and Risk Drivers](docs/assets/ui-predictions.png)

---

## Verified Model Performance

| Evaluation Scope | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1-Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline Balanced L2 (Holdout Test, `1,409` rows)** | `0.60` | `0.8415` | `0.6325` | `0.5399` | `0.7059` | `0.6118` |
| **Packaged v1.0.0 L1 (5-Fold OOF CV, `5,634` rows)** | `0.30` | `0.8452` | `0.6589` | `0.5422` | `0.7652` | `0.6347` |
| **Packaged v1.0.0 L1 (Holdout Test, `1,409` rows)** | `0.30` | `0.8426` | `0.6369` | `0.5241` | `0.7567` | `0.6193` |

- **Dataset:** IBM Telco Customer Churn (`7,043` rows × `21` columns; `26.54%` churn prevalence).
- **Top Churn-Increasing Drivers:** `TotalCharges`, `InternetService: Fiber optic`, `PaymentMethod: Electronic check`.
- **Top Churn-Decreasing Drivers:** `Contract: Two year`, `tenure`, `Contract: One year`.

| Validation ROC Comparison (5-Fold CV) | Top 20 L1 Log-Odds Coefficients (`v1.0.0`) |
| :---: | :---: |
| ![Validation ROC Curve Comparison](docs/assets/validation-roc-comparison.png) | ![Top 20 Feature Coefficients](docs/assets/top-feature-coefficients.png) |

---

## Quick Start (Local Development)

Run commands from the repository root directory:

### 1. Start the FastAPI Backend
```powershell
.\.venv\Scripts\python.exe -m uvicorn telco_churn.api.main:app --app-dir src --host 127.0.0.1 --port 8000 --reload
```

### 2. Start the React Frontend
```powershell
cd frontend
npm run dev
```

- **Frontend UI:** `http://localhost:5173`
- **Backend Health:** `http://127.0.0.1:8000/health`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

### Docker Compose (Production)
```powershell
docker compose build
docker compose up -d
```

---

## Project Structure

```text
TelcoChurn Intelligence/
├── .github/workflows/     # Automated CI (Ruff, Pytest, Oxlint, Vitest, Vite build)
├── data/                  # Raw & processed datasets
├── docs/                  # Architecture, ML pipeline, deployment guides, & curated visuals
├── frontend/              # React 19 + Vite + TypeScript + Tailwind CSS v4
├── models/                # Packaged v1.0.0 pipeline & model config files
├── reports/               # Baseline & v1.0.0 holdout evaluation summaries
├── scripts/               # Reproducible ML & packaging CLI scripts
├── src/telco_churn/       # Core ML pipeline & FastAPI backend
├── tests/                 # Automated Pytest suite (ML & API)
├── Dockerfile.backend     # Non-root production backend image
├── docker-compose.yml     # Multi-service production orchestration
├── pyproject.toml         # Package metadata, Ruff, & Pytest configuration
└── requirements.txt       # Pinned backend runtime dependencies
```

---

## Testing & Quality

```powershell
# Backend lint, formatting, & tests
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pytest --cov=telco_churn.api --cov-report=term-missing

# Frontend lint, unit tests, Prettier, build, & Playwright E2E (with live servers)
cd frontend
npm run lint
npm run test
npx prettier --check "src/**/*.{ts,tsx,css}"
npm run build
npx playwright test
```

---

## Documentation Index

- [Architecture & API Reference](docs/ARCHITECTURE.md)
- [ML Pipeline, Optimization & Explainability](docs/ML_PIPELINE.md)
- [Deployment, Configuration & Security](docs/DEPLOYMENT.md)

---

## License

Licensed under the [MIT License](LICENSE).

