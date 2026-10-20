# Cloud Cost Anomaly Service

FastAPI inference service for the Phase 6 anomaly-detection and attribution
workflow. Its models and training data are synthetic; passing tests does not
establish production accuracy or verified root-cause attribution.

## Run locally

From this directory, start the service bound to loopback:

```powershell
.\.venv\Scripts\python.exe -B -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.
Use `POST /api/v1/detect` for a 12-reading raw telemetry window and
`POST /api/v1/attribute` for historical episodes, deployed-commit timestamps,
and raw metric deltas. Attribution classification probabilities are not
calibrated, and causal results may abstain.

Detection responses include `reconstruction_mse` and a per-feature
`feature_breakdown`; the older `mse` field remains as an identical compatibility
field. Attribution responses expose `attributed_commit`, `status`, and
`category` at the top level while retaining the detailed `causal` object and
`failure_label`. For compatibility, the classifier's `failure_label` remains
`DATA_EGRESS`; the API `category` uses the checklist name `DATA_EGRESS_SURGE`.

## Operational endpoints and request logs

- `GET /health/live` reports whether the process is serving requests.
- `GET /health/ready` reports readiness only after the inference artifacts have
  loaded successfully; it returns HTTP 503 otherwise.
- Every HTTP response includes a server-generated `X-Request-ID`. The service
  emits one JSON request log containing that ID, method, path, status, and
  duration. Request bodies, query strings, and exception text are not included
  in this access log.

## Deployment boundary

This application does not implement authentication, authorization, tenant or
workload isolation, TLS, global rate limiting, or a hard execution deadline for
causal analysis. Do not expose it to untrusted clients directly. A deployment
must provide authenticated TLS ingress, request/connection limits, rate
limiting, timeouts, process supervision, monitoring, and workload scoping.
Each worker has its own inference artifacts and work slots; limits are not
global across workers or replicas. Swagger UI is enabled by default and uses
browser-accessible Swagger assets.