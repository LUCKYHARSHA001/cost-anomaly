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

- Set `APP_ENV=development` or `APP_ENV=test` for local interactive API docs.
  In `staging` and `production`, Swagger, ReDoc, and OpenAPI routes are disabled.
  All HTTP responses include `X-Content-Type-Options`, `X-Frame-Options`,
  `Referrer-Policy`, and `Cache-Control: no-store`; staging and production also
  receive a restrictive Content Security Policy. TLS termination and HSTS remain
  the responsibility of the trusted ingress.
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
global across workers or replicas. API documentation is enabled by default only
in development/test and uses browser-accessible Swagger assets there.

## Restricted AWS staging/demo preparation

An ECS Fargate staging/demo scaffold is in [`deploy/aws/`](deploy/aws/README.md).
It uses the checked-in synthetic model and is not suitable for real alerts or
production decisions. The task definition is a template: it does not create an
AWS VPC, load balancer, authentication, or other infrastructure. Review the
network and security prerequisites before running a task. Install test-only
dependencies separately with `pip install -r requirements-dev.txt`.

## Production release status

The current repository is **not approved for production use**. Its models and
training/evaluation data are synthetic, and the project has no authorized
representative telemetry or labeled incident evaluation. Passing tests and
readiness probes do not establish model quality. The service also has no
authenticated ingress, deployment-specific AWS configuration, signed artifact
provenance, global traffic controls, or operational monitoring configuration.
Keep the release blocked until the production-readiness checklist is completed
and signed off by the designated model, service, security, and operations owners.
Setting `APP_ENV=production` currently fails application startup by design; this
guard must not be removed until the synthetic model is replaced and the release
gates are genuinely complete.