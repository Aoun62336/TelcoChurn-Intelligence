# TelcoChurn Intelligence — Verification & Benchmarks

## 1. Verified Model Evaluation Metrics

| Evaluation Scope | Threshold | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1-Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline L2 Balanced (Untouched Holdout Test, `1,409` rows)** | `0.60` | `0.8415` | `0.6325` | `0.7622` | `0.5399` | `0.7059` | `0.6118` |
| **Packaged v1.0.0 L1 Optimized (5-Fold OOF CV, `5,634` rows)** | `0.30` | `0.8452` | `0.6589` | `0.7662` | `0.5422` | `0.7652` | `0.6347` |
| **Packaged v1.0.0 L1 Optimized (Untouched Holdout Test, `1,409` rows)** | `0.30` | `0.8426` | `0.6369` | `0.7530` | `0.5241` | `0.7567` | `0.6193` |

- **v1.0.0 Holdout Confusion Matrix (`1,409` rows @ `0.30`):** `TP = 283`, `TN = 778`, `FP = 257`, `FN = 91` (`Balanced Accuracy = 0.7542`, `MCC = 0.4617`).
- **Artifacts:** `reports/phase6_evaluation_summary.json` (baseline) and `reports/v1_0_0_test_evaluation_summary.json` (`v1.0.0` holdout).

## 2. Automated Test Commands

```powershell
# Python lint, formatting, and full local test suite (including raw dataset & interim model checks)
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pytest --cov=telco_churn.api --cov-report=term-missing

# CI subset (runs without gitignored raw CSV or intermediate models)
.\.venv\Scripts\python.exe -m pytest -m "not requires_local_artifacts" --cov=telco_churn.api --cov-report=term-missing

# Frontend lint, unit tests, Prettier check, production build, and Playwright E2E
cd frontend
npm run lint
npm run test
npx prettier --check "src/**/*.{ts,tsx,css}"
npm run build
npx playwright test
```

## 3. Verified Container & End-to-End Runtime Checks

- **Docker Compose Build & Runtime:** Verified `docker compose config -q`, `docker compose build`, and `docker compose up -d` (`telcochurn-backend` healthy with 2 workers, `telcochurn-frontend` serving HTTP `200` on `/` with hardened Nginx security headers, and reverse proxy returning `200` on `/health`, `/api/v1/model/info`, `/api/v1/predict`, `/api/v1/predict/explain`, and `/api/v1/predict/batch`).
- **Browser E2E (Playwright):** Installed Playwright Chromium (`v1259`) and verified `npx playwright test` (`1 passed` in `7.1s`) against live local Uvicorn (`8000`) and Vite (`5173`), exercising Dashboard live health/model metadata and Predictions live inference, risk drivers, and client-side validation.
