"""Run: python -B -m uvicorn api.main:app --host 127.0.0.1 --port 8000

One artifact set per worker, CPU-only inference. Deploy behind authenticated
TLS/rate-limiting infrastructure; no authentication is provided by this local
service. Request-body limits and nonblocking work slots bound per-worker load.
Synthetic model performance is not production accuracy. DoWhy is intentionally
bounded to 2000 observations and 100 permutations for synchronous requests.
"""

from contextlib import asynccontextmanager
from datetime import timedelta
import json
import logging
import os
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import numpy as np
import pandas as pd
from starlette.types import ASGIApp, Receive, Scope, Send
import torch

from api.dependencies import ARTIFACTS, load_resources
from api.schemas import AttributionRequest, AttributionResponse, DetectionRequest, DetectionResponse
from src.causal.attribution import AttributionError, attribute_commit
from src.data.generator import FEATURE_NAMES


LOGGER = logging.getLogger(__name__)
MAX_BODY_BYTES = 2 * 1024 * 1024


class RequestContextMiddleware:
    """Attach a server-generated correlation ID and emit payload-free request logs."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        started = perf_counter()
        status_code = 500

        async def send_with_request_id(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode("ascii")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            LOGGER.info(json.dumps({
                "event": "http_request",
                "request_id": request_id,
                "method": scope["method"],
                "path": scope["path"],
                "status_code": status_code,
                "duration_ms": round((perf_counter() - started) * 1000, 3),
            }, separators=(",", ":")))


class BodyLimitMiddleware:
    """Bound actual bytes, including chunked requests, before JSON parsing."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > MAX_BODY_BYTES:
                response = JSONResponse({"detail": "Request body exceeds 2 MiB."}, status_code=413)
                await response(scope, receive, send)
                return
            if not message.get("more_body", False):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


class SecurityHeadersMiddleware:
    def __init__(self, app, *, strict_content_security_policy=False):
        self.app = app
        self.strict_content_security_policy = strict_content_security_policy

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_security_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                existing = {name.lower() for name, _ in headers}
                additions = [
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"cache-control", b"no-store"),
                ]
                if self.strict_content_security_policy:
                    additions.append((
                        b"content-security-policy",
                        b"default-src 'none'; frame-ancestors 'none'; base-uri 'none'",
                    ))
                headers.extend((name, value) for name, value in additions if name not in existing)
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_security_headers)


def create_app(artifact_dir=ARTIFACTS, *, app_env=None):
    environment = os.environ.get("APP_ENV", "development") if app_env is None else app_env
    environment = environment.strip().lower()
    if environment not in {"development", "test", "staging", "production"}:
        raise ValueError("APP_ENV must be development, test, staging, or production.")
    expose_docs = environment in {"development", "test"}

    @asynccontextmanager
    async def lifespan(application):
        if environment == "production":
            raise RuntimeError(
                "Production startup is disabled for this demonstration build. "
                "Replace and evaluate the synthetic model, verify signed artifact "
                "provenance, and complete the production release gates before enabling it."
            )
        # Process-wide tuning belongs at startup, never per request.
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            application.state.resources = load_resources(artifact_dir)
            LOGGER.info("Loaded inference artifact set %s", application.state.resources.artifact_version)
            yield
        finally:
            application.state.resources = None
            torch.set_num_threads(previous_threads)

    application = FastAPI(
        title="Cloud Cost Anomaly Service", version="1.0.0", lifespan=lifespan,
        docs_url="/docs" if expose_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if expose_docs else None,
        description=("Synthetic-model service. Detection accepts raw five-minute metrics. "
                     "Attribution estimates historical commit-exposure effects and separately "
                     "classifies signatures; neither class scores nor p-values prove a root cause. "
                     "The short attribution example intentionally abstains for insufficient history."),
    )
    application.add_middleware(BodyLimitMiddleware)
    application.add_middleware(RequestContextMiddleware)
    application.add_middleware(
        SecurityHeadersMiddleware,
        strict_content_security_policy=environment in {"staging", "production"},
    )

    @application.get("/health/live", include_in_schema=False)
    def liveness():
        return {"status": "ok"}

    @application.get("/health/ready", include_in_schema=False)
    def readiness(request: Request):
        if getattr(request.app.state, "resources", None) is None:
            return JSONResponse({"status": "not_ready"}, status_code=503)
        return {"status": "ready"}

    @application.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Do not echo entire telemetry/commit payloads or nonfinite JSON inputs.
        errors = [{"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]} for error in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    def resources(request):
        value = getattr(request.app.state, "resources", None)
        if value is None:
            raise HTTPException(503, "Inference artifacts are not ready.")
        return value

    @application.post("/api/v1/detect", response_model=DetectionResponse)
    def detect(payload: DetectionRequest, request: Request):
        loaded = resources(request)
        if not loaded.detection_slot.acquire(blocking=False):
            raise HTTPException(503, "Detection worker is busy; retry later.", headers={"Retry-After": "1"})
        try:
            raw = np.array([[getattr(row, name) for name in FEATURE_NAMES] for row in payload.window], dtype=float)
            scaled = loaded.scaler.transform(raw)
            values = torch.tensor(scaled, dtype=torch.float32).unsqueeze(0)
            with torch.inference_mode():
                squared_errors = (values - loaded.model(values)).square()
                feature_errors = squared_errors.mean(dim=1)[0].cpu().numpy()
                mse = float(feature_errors.mean())
            if not np.isfinite(mse):
                raise RuntimeError("Nonfinite model reconstruction error.")
            return DetectionResponse(
                is_anomaly=mse > loaded.threshold, mse=mse, reconstruction_mse=mse,
                threshold=loaded.threshold,
                feature_breakdown={
                    "cpu_error": float(feature_errors[0]),
                    "network_out_error": float(feature_errors[1]),
                    "disk_io_error": float(feature_errors[2]),
                    "burn_rate_error": float(feature_errors[3]),
                },
                window_start=payload.window_start,
                last_sample_at=payload.window_start + timedelta(minutes=55),
                artifact_version=loaded.artifact_version,
            )
        except Exception:
            LOGGER.exception("Detection inference failed")
            raise HTTPException(500, "Detection inference failed.") from None
        finally:
            loaded.detection_slot.release()

    @application.post("/api/v1/attribute", response_model=AttributionResponse)
    def attribute(payload: AttributionRequest, request: Request):
        loaded = resources(request)
        if not loaded.attribution_slot.acquire(blocking=False):
            raise HTTPException(503, "Attribution worker is busy; retry later.", headers={"Retry-After": "1"})
        try:
            episodes = pd.DataFrame([episode.model_dump() for episode in payload.metric_window])
            causal = attribute_commit(
                episodes, [commit.model_dump() for commit in payload.recent_git_commits],
                history_start=payload.history_start, history_end=payload.history_end,
                num_simulations=100, random_state=42,
            )
            signature = loaded.classifier.predict(payload.metric_deltas.model_dump())
            category = "DATA_EGRESS_SURGE" if signature["failure_label"] == "DATA_EGRESS" else signature["failure_label"]
            return AttributionResponse(
                causal=causal,
                attributed_commit=causal["attributed_commit"],
                status=causal["status"],
                category=category,
                **signature,
                artifact_version=loaded.artifact_version,
            )
        except AttributionError:
            LOGGER.exception("Causal estimation failed")
            raise HTTPException(500, "Causal estimation failed; no causal conclusion is available.") from None
        except Exception:
            LOGGER.exception("Attribution processing failed")
            raise HTTPException(500, "Attribution processing failed.") from None
        finally:
            loaded.attribution_slot.release()

    return application


app = create_app()
