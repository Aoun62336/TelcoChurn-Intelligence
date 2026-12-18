# TelcoChurn Intelligence — Deployment, Configuration & Security

## 1. Local Development Setup

### Prerequisites
- Python `>=3.11` (`3.13.2` used for packaged artifact serialization)
- Node.js `>=22` and npm

### Environment Setup (From Repository Root)

```powershell
# Python environment
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install -e ".[dev,ml]"

# Frontend dependencies
cd frontend
npm ci
```

Copy `.env.example` to `.env` (root) and `frontend/.env.example` to `frontend/.env` if customizing settings. `ApiSettings` loads `.env` automatically using the `TELCO_API_` prefix.

### Start Local Servers

```powershell
# Terminal 1 — FastAPI Backend (from repository root)
.\.venv\Scripts\python.exe -m uvicorn telco_churn.api.main:app --app-dir src --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — React Frontend
cd frontend
npm run dev
```

- **Web Application:** `http://localhost:5173`
- **API Health:** `http://127.0.0.1:8000/health`
- **Swagger UI:** `http://127.0.0.1:8000/docs`

---

## 2. Environment Variables

### Backend (`TELCO_API_` prefix)
| Variable | Default | Description |
| :--- | :--- | :--- |
| `TELCO_API_ENVIRONMENT` | `production` | Deployment environment label |
| `TELCO_API_DEBUG` | `false` | FastAPI debug flag |
| `TELCO_API_LOG_LEVEL` | `INFO` | Logging verbosity (`INFO`, `DEBUG`, `WARNING`) |
| `TELCO_API_MAX_BATCH_SIZE` | `100` | Maximum records allowed in `/api/v1/predict/batch` |
| `TELCO_API_API_KEY` | `None` (disabled) | Optional `X-API-Key` secret enforced on `/api/v1/*` routes |
| `TELCO_API_RATE_LIMIT_PER_MINUTE` | `120` | Max `/api/*` requests per minute per client IP (`0` disables) |
| `TELCO_API_CORS_ORIGINS` | `["http://localhost:5173","http://127.0.0.1:5173"]` | Allowed browser origins (JSON list) |

### Frontend (Vite Build-Time Variable)
| Variable | Default | Description |
| :--- | :--- | :--- |
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` (if unset) | Backend base URL; set to `""` for Nginx same-origin proxy |
| `VITE_API_KEY` | `undefined` | Optional `X-API-Key` header for private internal builds (avoid embedding public secrets in public SPAs) |

---

## 3. Docker & Production Orchestration

`docker-compose.yml` builds and wires two services on bridge network `telco_net`:

1. **`backend` (`Dockerfile.backend`):**
   - Base: `python:3.13-slim`, runs as non-root `appuser`.
   - Installs pinned runtime dependencies from `requirements.txt`.
   - Copies only `src/` and `models/packaged/` (excluded build noise via `.dockerignore`).
   - Runs `uvicorn telco_churn.api.main:app --app-dir src --host 0.0.0.0 --port 8000 --workers 2`.
   - Includes a `/health` probe (`30s` interval, `5s` timeout, `3` retries).
2. **`frontend` (`frontend/Dockerfile` + `frontend/nginx.conf`):**
   - Multi-stage build (`node:22-alpine` → `nginx:1.27-alpine`) with `VITE_API_BASE_URL=""`.
   - Excludes `node_modules/`, `dist/`, `.env*`, and `e2e/` via `frontend/.dockerignore`.
   - Nginx serves static files with gzip compression, `1y` cache headers on `/assets/`, security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`), `client_max_body_size 1m`, and reverse-proxies `/api/` and `/health` to `http://backend:8000`.
   - Waits for `backend` (`condition: service_healthy`).

```powershell
docker compose build
docker compose up -d
docker compose down
```

---

## 4. Security Posture & Limitations

### Implemented Controls
- Strict schema validation (`extra="forbid"`, `allow_inf_nan=False`, finite checks) returning `HTTP 422` without stack traces.
- Optional constant-time `X-API-Key` authentication (`TELCO_API_API_KEY`) on `/api/v1/*` endpoints.
- Built-in per-IP sliding-window rate limiting (`TELCO_API_RATE_LIMIT_PER_MINUTE`, returning `HTTP 429` + `Retry-After`).
- SHA-256 verification of `model_pipeline.joblib` at server startup (`HTTP 503` on failure).
- Non-root container user (`appuser`), `TELCO_API_DEBUG=false`, explicit CORS origins, Nginx `CSP`/`Permissions-Policy`/`nosniff`/`X-Frame-Options`, and payload-free request logging.

### Known Production Limitations
- **TLS/HTTPS Termination:** Containers serve plain HTTP (`80`/`8000`) because real CA certificates and private keys must never be committed to source control. Terminate HTTPS at an upstream load balancer or reverse proxy (e.g., Caddy, Traefik, AWS ALB, Cloudflare) in public deployments.
- **Distributed Rate Limiting / User Auth:** In-memory rate limiting is per worker process (`--workers 2`); for multi-node or user-session auth, place behind an API gateway or Redis-backed limiter.

---

## 5. Testing & CI Commands

```powershell
# Python lint, formatting, and full local test suite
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
