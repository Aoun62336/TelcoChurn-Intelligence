"""FastAPI application factory and lifespan management."""

import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from telco_churn.api.config import ApiSettings
from telco_churn.api.routes import health, model, predictions
from telco_churn.models.inference import ChurnPredictor, InputValidationError

logger = logging.getLogger(__name__)


class _InMemoryRateLimiter:
    """Thread-safe fixed-window sliding-timestamp rate limiter per client IP."""

    def __init__(self, max_per_minute: int) -> None:
        self.max_per_minute = max_per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for client_key."""
        if self.max_per_minute <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._hits[client_key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_per_minute:
                retry_after = max(1, int(60.0 - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0


def _configure_logging(log_level: str) -> None:
    """Configure package logging reliably even under Uvicorn's pre-existing handlers."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    pkg_logger = logging.getLogger("telco_churn")
    pkg_logger.setLevel(level)
    if not pkg_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        pkg_logger.addHandler(handler)
    pkg_logger.propagate = False


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or ApiSettings()
    _configure_logging(cfg.log_level)
    rate_limiter = _InMemoryRateLimiter(cfg.rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = cfg
        if cfg.environment == "production" and not cfg.api_key:
            logger.warning(
                "API key authentication is disabled (set TELCO_API_API_KEY in production)."
            )
        try:
            app.state.predictor = ChurnPredictor.from_package(cfg.package_dir)
            logger.info(
                "Loaded packaged model %s v%s (env=%s, debug=%s)",
                app.state.predictor.model_name,
                app.state.predictor.model_version,
                cfg.environment,
                cfg.debug,
            )
        except Exception as exc:
            logger.error("Failed to load packaged model: %s", exc)
            app.state.predictor = None
        yield
        app.state.predictor = None

    app = FastAPI(
        title=cfg.api_title,
        description=cfg.api_description,
        version=cfg.api_version,
        debug=cfg.debug,
        lifespan=lifespan,
    )
    app.state.settings = cfg

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def log_and_rate_limit_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        if request.url.path.startswith("/api/"):
            client_ip = request.client.host if request.client else "unknown"
            allowed, retry_after = rate_limiter.check(client_ip)
            if not allowed:
                logger.warning("Rate limit exceeded for %s on %s", client_ip, request.url.path)
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "Rate limit exceeded. Please retry shortly."},
                    headers={"Retry-After": str(retry_after)},
                )
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            "%s %s -> %s (%.1f ms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @app.exception_handler(InputValidationError)
    async def handle_input_validation_error(
        request: Request, exc: InputValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": str(exc)},
        )

    app.include_router(health.router)
    app.include_router(model.router)
    app.include_router(predictions.router)
    return app


app = create_app()
