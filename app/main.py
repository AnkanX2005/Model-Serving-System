"""FastAPI application: the HTTP surface of the service.

Run with:   uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import metrics
from app.batching import QueueFullError
from app.config import Settings
from app.schemas import (
    BatchPredictRequest, BatchPredictResponse, ModelInfo, PredictRequest, PredictResponse,
)
from app.service import InvalidInputError, ModelService


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Application factory: lets tests build an app with custom settings."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # --- STARTUP: runs once, before the first request ---
        service = ModelService(settings)
        await service.startup()
        app.state.service = service
        yield
        # --- SHUTDOWN: runs once, after the last request ---
        await service.shutdown()

    app = FastAPI(
        title="Model Serving System",
        description="Low-latency model inference with micro-batching, metrics and drift monitoring.",
        version="1.0.0",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------ middleware
    @app.middleware("http")
    async def observe_requests(request: Request, call_next):
        """Time every request and record count / latency / in-flight metrics."""
        metrics.IN_PROGRESS.inc()
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            elapsed = time.perf_counter() - started
            route = request.scope.get("route")
            path = route.path if route is not None else "unmatched"  # bounded label cardinality
            metrics.IN_PROGRESS.dec()
            metrics.REQUEST_COUNT.labels(request.method, path, str(status)).inc()
            metrics.REQUEST_LATENCY.labels(request.method, path).observe(elapsed)

    # ------------------------------------------------------------------ error mapping
    @app.exception_handler(InvalidInputError)
    async def invalid_input_handler(request: Request, exc: InvalidInputError):
        metrics.REJECTED.labels(reason="invalid_input").inc()
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(QueueFullError)
    async def overloaded_handler(request: Request, exc: QueueFullError):
        metrics.REJECTED.labels(reason="overloaded").inc()
        return JSONResponse(
            status_code=503, content={"detail": "server overloaded, retry shortly"},
            headers={"Retry-After": "1"},
        )

    # ------------------------------------------------------------------ dependency
    def get_service(request: Request) -> ModelService:
        service: Optional[ModelService] = getattr(request.app.state, "service", None)
        if service is None or not service.ready:
            raise HTTPException(status_code=503, detail="model not ready")
        return service

    # ------------------------------------------------------------------ health
    @app.get("/health/live", tags=["health"])
    async def live():
        """Liveness: the process is up.  Orchestrators restart us if this fails."""
        return {"status": "alive"}

    @app.get("/health/ready", tags=["health"])
    async def ready(request: Request):
        """Readiness: the model is loaded.  Load balancers send traffic only when 200."""
        service = getattr(request.app.state, "service", None)
        if service is None or not service.ready:
            return JSONResponse(status_code=503, content={"status": "not_ready"})
        return {"status": "ready", "model_version": service.metadata.version}

    # ------------------------------------------------------------------ inference
    @app.post("/predict", response_model=PredictResponse, tags=["inference"])
    async def predict(body: PredictRequest, service: ModelService = Depends(get_service)):
        started = time.perf_counter()
        result = await service.predict_one(body.features)
        return {**result, "model_version": service.metadata.version,
                "latency_ms": round((time.perf_counter() - started) * 1000, 3)}

    @app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
    async def predict_batch(body: BatchPredictRequest, service: ModelService = Depends(get_service)):
        if len(body.instances) > settings.max_request_batch:
            metrics.REJECTED.labels(reason="batch_too_large").inc()
            raise HTTPException(
                status_code=413,
                detail=f"at most {settings.max_request_batch} instances per request",
            )
        started = time.perf_counter()
        preds = await service.predict_batch(body.instances)
        return {"predictions": preds, "model_version": service.metadata.version,
                "latency_ms": round((time.perf_counter() - started) * 1000, 3)}

    # ------------------------------------------------------------------ introspection
    @app.get("/model/info", response_model=ModelInfo, tags=["model"])
    async def model_info(service: ModelService = Depends(get_service)):
        m, s = service.metadata, service.settings
        return ModelInfo(
            version=m.version, model_type=m.model_type, backend=service.predictor.backend,
            n_features=m.n_features, feature_names=m.feature_names, class_names=m.class_names,
            trained_at=m.trained_at, metrics=m.metrics, batching_enabled=s.batching_enabled,
            max_batch_size=s.max_batch_size, max_wait_ms=s.max_wait_ms,
            shadow_backend=s.shadow_backend,
        )

    @app.get("/drift", tags=["monitoring"])
    async def drift(refresh: bool = False, service: ModelService = Depends(get_service)):
        """Latest drift report. Add ?refresh=true to recompute right now."""
        return await service.drift_report(refresh=refresh)

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics():
        """Scrape endpoint for Prometheus."""
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


# Module-level instance so `uvicorn app.main:app` works.
app = create_app()
