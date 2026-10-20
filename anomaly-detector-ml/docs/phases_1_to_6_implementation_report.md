# Cloud Cost Anomaly Service
## Phases 1-6: Implementation and Verification Report

**Repository:** `LUCKYHARSHA001/const-anomaly`  
**Project:** `anomaly-detector-ml`  
**Report snapshot:** 20 October 2026  
**Status:** Implemented and tested synthetic-data demonstration; not a production-readiness certification.

## Executive summary

This project builds an end-to-end cloud-cost anomaly demonstration in six phases. It generates synthetic five-minute telemetry, fits a robust scaler on clean data, trains an LSTM autoencoder, calibrates a non-parametric reconstruction threshold, implements conservative DoWhy causal analysis and a separate XGBoost signature classifier, and serves inference through a FastAPI application.

The service loads a version-bound model, scaler, threshold, and classifier during application startup. It exposes separate detection and attribution endpoints, strict input contracts, request-size and per-worker concurrency limits, health probes, server-generated request IDs, and JSON access logs. Tests exercise data preparation, trained artifacts, causal estimation and refutation, classifier behavior, startup failures, and actual HTTP requests through Uvicorn.

The data and models are synthetic. The causal assumptions and classifier probabilities are not validated on real workloads. A successful test run is evidence of implementation behavior, not evidence of production accuracy, verified root cause, or safe exposure to untrusted clients.

## End-to-end flow

1. Generate deterministic, nominal five-minute rows in the order CPU, network out, disk I/O, and synthetic burn rate.
2. Fit `RobustScaler` on clean baseline rows only; transform those rows into overlapping 12-tick windows.
3. Train an LSTM autoencoder to reconstruct nominal one-hour windows.
4. Calculate validation-window reconstruction MSE and save a threshold equal to median plus three times the interquartile range.
5. For an incoming detection request, transform 12 raw readings with the saved scaler, reconstruct the sequence, and compare MSE with the saved threshold.
6. For an attribution request, analyze historical deployment exposure against burn-rate changes using DoWhy and separately classify raw incident metric deltas using XGBoost.

Detection and attribution are separate operations. Attribution does not check for or require a previous detection response. The caller is responsible for routing and correlating incidents.

## Phase 1 - Synthetic data and preprocessing

### Data generation

`generate_baseline(total_steps=2016)` returns a deterministic NumPy array of shape `(2016, 4)`, representing seven days at five-minute resolution. The features are:

| Feature | Units | Baseline |
|---|---|---|
| `cpu_percent` | Percent | `40 + 15 * sin(phase)` |
| `network_out_mb` | MB per five-minute tick | `100 + 30 * sin(phase + pi/6)` |
| `disk_io_mb` | MB per five-minute tick | `60 + 20 * sin(phase + pi/3)` |
| `burn_rate` | Synthetic cost units per hour | Derived from CPU, network, and disk |

The burn-rate formula is `0.02 + 0.10 * CPU/100 + 12 * (0.09 * network_out_mb + 0.01 * disk_io_mb)/1000`. It is illustrative synthetic pricing, not a cloud-provider billing calculation. Generated baseline values are finite and nonnegative.

`inject_cpu_spike` makes a copy of the input, sets CPU to 95 percent for exactly 24 ticks (two hours), recalculates burn rate over those ticks, and leaves network and disk unchanged. The clean baseline remains unchanged and the complete spike interval must fit in the input.

### Scaling and windows

`prepare_training_data` fits `RobustScaler` on the clean rows before creating windows. All evaluation and inference data must use `transform` with the saved scaler; refitting on test or incident data leaks information. `create_sliding_windows` advances one tick at a time and includes the final full window. For 2016 rows and a window size of 12, it produces `(2005, 12, 4)`.

Input shape, finite values, minimum length, positive integer window size, and spike bounds are validated. Robust scaling is more resistant to outliers than mean/standard-deviation scaling, but it does not eliminate heavy contamination.

**Implementation:** `src/data/generator.py`, `src/data/preprocessor.py`  
**Verification:** `tests/test_data_shapes.py`

## Phase 2 - LSTM autoencoder and training

`LSTMAutoencoder` accepts a tensor `(batch, 12, 4)`. Its first encoder LSTM maps four input features to 64 hidden values, and its second encoder LSTM maps 64 to 32. The final encoder hidden state `hidden[-1]` is the `(batch, 32)` latent representation. The decoder repeats that vector over 12 ticks, uses LSTMs with 32 and 64 hidden values, then applies an unbounded `Linear(64, 4)` projection. The output shape equals the input shape; there is no final ReLU or sigmoid, because robust-scaled values can be negative.

The training notebook builds clean-baseline windows, uses each window as its own target, and optimizes mean squared error using Adam with learning rate 0.001 for 30 epochs. The recorded run used seed 42. The training loss first falls below 0.005 at epoch 7; its recorded final epoch-average loss was approximately 0.00002171. The recorded full-baseline reconstruction MSE changed from approximately 0.25603133 before training to 0.00002289 afterward.

These are synthetic training measurements, not independent accuracy metrics. There are no anomaly labels in autoencoder training. The saved weight artifact is `artifacts/lstm_autoencoder.pt`. The current training notebook persists model weights; automated generation of a matched model/scaler/threshold release bundle remains a lifecycle improvement.

**Implementation:** `src/models/autoencoder.py`, `notebooks/02_lstm_autoencoder_training.ipynb`  
**Verification:** `tests/test_detection.py` checks tensor shapes, gradients, reconstruction, saved weights, and fresh-process artifact loading.

## Phase 3 - Non-parametric anomaly threshold

The threshold is calibrated from clean nominal validation windows using:

`threshold = median(MSE) + 3 * IQR(MSE)`

The saved `artifacts/dynamic_threshold.json` includes `q1`, `median`, `q3`, `iqr`, `multiplier`, `threshold`, and the validation-window count. The recorded calibration used 277 clean validation windows and saved a threshold of approximately `0.000051432042`.

`reconstruction_errors` calculates one mean squared error per window, averaged over the 12 time steps and four features. It runs in inference mode without gradients and restores the model's previous training/evaluation mode. `detect` accepts one already-scaled `(12, 4)` or `(1, 12, 4)` window. A score strictly greater than the threshold is anomalous; equality is nominal. The saved model and threshold are not modified during detection.

The recorded normal example at validation index 100 had MSE approximately `0.0000150607` and was not anomalous. A two-hour injected CPU spike at that position had MSE approximately `0.9901035428` and was anomalous. In the recorded nominal validation set, 3 of 277 windows exceeded the boundary (about 1.08 percent); this is a measured false-positive count on repeating synthetic patterns, not a promised false-positive rate.

The threshold does not update online. Recalibration must be deliberate and use trusted clean data. A new model, scaler, or baseline requires a matched threshold and artifact bundle.

**Implementation:** `src/models/threshold.py`, `artifacts/dynamic_threshold.json`  
**Verification:** `tests/test_detection.py` covers the formula, normal/spike behavior, equality boundary, zero-IQR case, invalid shapes, model mode restoration, and artifact integrity.

## Phase 4 - DoWhy causal attribution

The causal graph encodes an assumed relationship: recent-commit exposure (`T`) affects burn-rate change (`Y`), while pre-treatment ALB request load and time-of-day sine/cosine features (`Z`) affect both treatment and outcome. This is a domain assumption, not a graph learned from data.

`attribute_commit` receives historical 30-minute episodes, before/after burn rate, pre-treatment request counts, deployed-commit timestamps, and declared history coverage. It estimates the population average treatment effect of recent-commit exposure, not the effect of an individual commit. The latest incident episode is held out of estimation and is used for the candidate check. The engine includes minimum sample/arm sizes, overlap and design-matrix checks, significance and confidence-interval requirements, and a placebo-treatment permutation refutation. Ambiguous exposure, inadequate data or overlap, nonpositive latest burn change, nonsignificant evidence, or failed refutation results in abstention.

`causal_confidence` is always null: p-values and placebo results are not causal probabilities. `supported_candidate` is conditional exposure-level evidence under the supplied assumptions, not proof that an individual SHA caused an incident. Independent representative episodes, complete workload-scoped deployment history, pre-treatment traffic, no unmeasured confounding, no carryover/interference, and appropriate model specification are required for interpretation. The endpoint cannot verify the completeness or independence of caller-supplied data.

**Implementation:** `src/causal/dag_definition.py`, `src/causal/attribution.py`  
**Verification:** `tests/test_causal.py` contains 24 passing tests, including positive/null synthetic effects, placebo behavior, abstention cases, invalid inputs, and backend failures.

## Phase 5 - XGBoost failure-signature classifier

The separate three-class XGBoost classifier consumes exactly four raw, after-minus-before deltas: `cpu_delta` (percentage points), `network_out_delta` (MB per five-minute tick), `disk_io_delta` (MB per five-minute tick), and `burn_rate_delta` (synthetic cost units per hour). Feature engineering uses normalized deltas and dimensionless activity-to-cost ratios. Do not supply RobustScaler outputs or autoencoder errors as these deltas. The burn-rate increase must be greater than `0.000001` and must match the latest causal episode's burn-rate change in the API request.

The checked-in `artifacts/xgboost_classifier.json` is a synthetic 300-row, 100-per-class model. It reports among `COMPUTE_RUNAWAY`, `DATA_EGRESS`, and `STORAGE_ACCUMULATION`. It has no NORMAL or UNKNOWN class; it always chooses one of the three classes. `outside_training_range` is only a range warning, not comprehensive out-of-distribution detection. Probabilities are explicitly uncalibrated. Storage-like classification is a signature, not evidence of stored-volume accumulation.

For backward compatibility the classifier's `failure_label` and probability keys use `DATA_EGRESS`. The API's additive top-level `category` field maps this to `DATA_EGRESS_SURGE`, as used in the Phase 6 checklist. The other category names are unchanged.

**Implementation:** `src/models/classifier.py`, `artifacts/xgboost_classifier.json`  
**Verification:** `tests/test_detection.py` checks deterministic synthetic training, ratios, labels, model reload, invalid inputs, training-range flags, and artifact metadata.

## Phase 6 - FastAPI inference service

### Startup and operational behavior

FastAPI lifespan loading verifies model, scaler, threshold, and classifier artifacts once per worker. The scaler bundle contains feature/window metadata and SHA-256 bindings to the matching model and threshold. Missing, invalid, or mismatched artifacts fail startup. Hashes detect inconsistency; they are not signatures or proof of trusted provenance. Only deployment-controlled artifacts may be loaded because joblib/pickle is unsafe for untrusted files.

The application limits POST request bodies to 2 MiB and has one nonblocking detection work slot and one attribution work slot per worker. A busy work slot returns HTTP 503 with `Retry-After: 1`. These limits are local to each worker; they do not impose a global limit across workers or replicas.

`GET /health/live` returns HTTP 200 when the ASGI application responds. `GET /health/ready` returns HTTP 200 after artifacts are loaded into application state and HTTP 503 before readiness. Health routes are excluded from the OpenAPI schema.

Every HTTP response gets a server-generated `X-Request-ID`. The request middleware emits one JSON access-log record with request ID, method, path, status code, and duration in milliseconds. It does not log request bodies or query strings. The application also sanitizes request-validation and inference error responses.

### Endpoint: `POST /api/v1/detect`

Input: a timezone-aware `window_start` and exactly 12 ordered raw readings, each with `cpu_percent`, `network_out_mb`, `disk_io_mb`, and `burn_rate`. The API assumes five-minute spacing and derives the last sample time as `window_start + 55 minutes`; it does not receive or validate individual sample timestamps. Producers must handle missing, duplicate, or out-of-order telemetry before calling it.

The service applies the saved scaler and autoencoder, then compares reconstruction MSE with the saved threshold. Response fields include:

- `is_anomaly`
- `reconstruction_mse`
- `threshold`
- `feature_breakdown` with `cpu_error`, `network_out_error`, `disk_io_error`, and `burn_rate_error`
- `window_start`, `last_sample_at`, `artifact_version`, and `model_scope`
- Legacy `mse`, retained as a compatibility alias of `reconstruction_mse`

The four feature errors are mean squared errors over the time dimension; their average equals overall reconstruction MSE. A feature breakdown helps describe residual distribution; it does not alter the anomaly decision.

### Endpoint: `POST /api/v1/attribute`

Input: 1-2000 chronological, non-overlapping, timezone-aware 30-minute historical episodes; deployment commit records; declared history coverage; and four raw metric deltas. The request must describe a consistent workload and units, and history coverage must include every episode and commit. The endpoint runs DoWhy with 100 placebo permutations, then independently predicts an XGBoost signature. It does not derive deltas from a detection request and does not verify that detection previously found an anomaly.

Response includes detailed nested `causal` evidence and, at the top level:

- `attributed_commit` and `status` (`not_attributed` or `supported_candidate`), duplicated for convenient consumers
- `category` and existing `failure_label`
- `class_probabilities`, `outside_training_range`, `probabilities_calibrated: false`, `model_scope`, and `artifact_version`

Top-level commit and status mirror the nested causal values. A classification is not causal evidence; downstream consumers must preserve causal abstentions and interpret the two result types independently.

### HTTP and validation behavior

Inputs reject extra fields, booleans in numeric fields, numeric strings, non-finite values, naive timestamps, invalid ranges, malformed episodes, duplicate commit identifiers, and inconsistent burn-rate deltas. Oversized bodies return HTTP 413; schema violations return HTTP 422; a busy worker or unavailable artifacts returns HTTP 503. Internal inference/causal processing failures return sanitized HTTP 500 messages. Swagger documentation is available at `/docs` by default.

**Implementation:** `api/main.py`, `api/schemas.py`, `api/dependencies.py`  
**Verification:** `tests/test_detection.py` includes actual Uvicorn HTTP requests for `/docs`, `/openapi.json`, both endpoints, valid and invalid bodies, oversized requests, health probes, request IDs/log records, real DoWhy/classifier execution, startup loading, artifact mismatch, and busy-worker handling.

## Verification summary

The complete project test command used for this report:

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider --tb=long
```

Latest recorded run for this report: **99 passed, exit code 0**. It emitted 408 DoWhy/pandas deprecation warnings (`Pandas4Warning`) during causal tests. These are upstream warnings, not test failures, and are not suppressed. `git diff --check` passed for the report-related API changes.

The test suite validates implemented code paths and synthetic fixtures. It does not replace manual browser acceptance, workload integration, security review, load tests, or model validation on independent telemetry.

## Limitations and requirements before deployment

### Integration and data

- An upstream telemetry adapter must aggregate and order consecutive five-minute observations and handle missing ticks and duplicates.
- Attribution deltas must be extracted from comparable raw before/after observations; the caller must route from detection to attribution and correlate incidents.
- Provide correctly workload-scoped independent episodes, pre-treatment request load, complete deployed-commit timestamps, and a declared but externally verified history horizon.
- Establish workload/tenant identity and incident correlation. The API does not currently enforce workload scoping.
- Agree on downstream handling of busy, invalid, error, abstained, outside-training-range, and uncalibrated responses.

### Security and operations

The service does not implement authentication, authorization, tenant isolation, TLS, global rate limiting, connection limits, request-read deadlines, or a hard execution deadline for synchronous DoWhy work. Client cancellation does not necessarily stop analysis. Before accepting untrusted clients, deploy behind authenticated TLS ingress with appropriate proxy/gateway controls and define timeout, worker, and replica policies.

Configure deployment-specific probe thresholds, structured log collection and retention, request metrics, alerting, and monitoring for errors, latency, busy responses, memory, drift, and abstentions. Review exception logging and data-retention policies. Decide whether Swagger/OpenAPI should be exposed in production; Swagger UI assets require browser access to an external CDN by default. Provide process supervision and graceful restart behavior.

### Artifacts, model quality, and release

- Automate generation, versioning, provenance, immutable deployment, and rollback of a matched model/scaler/threshold/classifier release bundle. Current hashes detect mismatches but do not authenticate artifacts.
- Pin and reproduce the dependency environment; resolve or explicitly track the 408 upstream deprecation warnings.
- Run the full suite and fresh-process artifact smoke checks in CI/release workflows, including interrupted deployment and rollback tests.
- Evaluate anomaly sensitivity and false-alert behavior on independent representative telemetry. The synthetic normal pattern repeats daily; earlier jitter sensitivity checks flagged all 277 tested windows.
- Validate causal assumptions, overlap, serial dependence, carryover, and confounding on actual workload data. A passing placebo test does not prove a commit caused an incident.
- Evaluate and calibrate classifier probabilities on labeled real data. The model is trained on 300 synthetic vectors and has no NORMAL/UNKNOWN class; range flags are not full OOD detection.
- Choose and validate an abstention/OOD policy before automated triage. Verify storage classifications with volume or billing evidence.

**Deployment conclusion:** suitable as a local demonstration or a protected internal prototype when its synthetic-model limitations are understood. Not approved for public exposure, multi-tenant operation, production accuracy claims, or automated root-cause alerting without the controls and evidence above.

## Local run instructions

From the `anomaly-detector-ml` project root, start the service on loopback:

```powershell
.\.venv\Scripts\python.exe -B -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to inspect endpoint schemas and exercise requests. Automated HTTP tests cover the endpoints, but interactive browser acceptance and the consuming team's sample payload agreement remain separate acceptance tasks.

## Source and artifact map

| Area | Files |
|---|---|
| Synthetic generation and scaling | `src/data/generator.py`, `src/data/preprocessor.py` |
| Autoencoder and threshold | `src/models/autoencoder.py`, `src/models/threshold.py`, `notebooks/02_lstm_autoencoder_training.ipynb` |
| Causal analysis | `src/causal/dag_definition.py`, `src/causal/attribution.py` |
| Signature classifier | `src/models/classifier.py` |
| API and schemas | `api/main.py`, `api/schemas.py`, `api/dependencies.py` |
| Inference artifacts | `artifacts/lstm_autoencoder.pt`, `artifacts/scaler.pkl`, `artifacts/dynamic_threshold.json`, `artifacts/xgboost_classifier.json` |
| Tests | `tests/test_data_shapes.py`, `tests/test_causal.py`, `tests/test_detection.py` |
