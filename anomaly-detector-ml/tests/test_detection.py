"""Phases 2/3/5 and hand-off checks; generated test artifacts stay in OS temp."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
import xgboost as xgb

from src.data.generator import FEATURE_NAMES as RAW_FEATURE_NAMES, generate_baseline, inject_cpu_spike
from src.data.preprocessor import create_sliding_windows, prepare_training_data
from src.models.autoencoder import LSTMAutoencoder
from src.models import threshold
from src.models.classifier import (
    AnomalyClassifier, CLASS_LABELS, DELTA_NAMES, FEATURE_NAMES, METADATA_KEY,
    classify_deltas, engineer_features, synthesize_training_data, train_classifier,
)


@pytest.fixture(scope="module")
def artifact():
    with tempfile.TemporaryDirectory(prefix="phase5-tests-") as directory:
        path = Path(directory) / "classifier.json"
        metadata = train_classifier(path)
        yield path, metadata


def sample(cpu=50., network=2., disk=0., cost=.055):
    return dict(zip(DELTA_NAMES, (cpu, network, disk, cost)))


def test_synthetic_shape_balance_determinism_and_local_rng():
    state = np.random.get_state()
    deltas, labels = synthesize_training_data()
    repeated, repeated_labels = synthesize_training_data()
    assert deltas.shape == (300, 4)
    assert tuple(deltas.columns) == DELTA_NAMES
    np.testing.assert_array_equal(np.bincount(labels), [100, 100, 100])
    pd.testing.assert_frame_equal(deltas, repeated)
    np.testing.assert_array_equal(labels, repeated_labels)
    assert not synthesize_training_data(43)[0].equals(deltas)
    after = np.random.get_state()
    np.testing.assert_array_equal(state[1], after[1])
    assert state[0] == after[0] and state[2:] == after[2:]


def test_feature_ratios_order_and_immutability():
    data = pd.DataFrame([sample(cpu=50, network=10, disk=-2, cost=.05)])
    original = data.copy(deep=True)
    features = engineer_features(data[list(reversed(DELTA_NAMES))])
    assert tuple(features.columns) == FEATURE_NAMES
    np.testing.assert_allclose(features.iloc[0], [.5, .1, -.02, .5, 1., .2, -.04])
    pd.testing.assert_frame_equal(data, original)


def test_training_metadata_and_holdout(artifact):
    path, metadata = artifact
    assert path.stat().st_size > 0
    assert metadata["training_rows"] == 300 and metadata["rows_per_class"] == 100
    metrics = metadata["holdout_metrics"]
    assert metrics["evaluation_train_rows"] == 240 and metrics["holdout_rows"] == 60
    assert np.array(metrics["confusion_matrix"]).sum() == 60
    assert metrics["accuracy"] >= .85 and metrics["macro_f1"] >= .85
    assert np.isfinite(metrics["log_loss"])
    model = xgb.XGBClassifier()
    model.load_model(path)
    stored = json.loads(model.get_booster().attr(METADATA_KEY))
    assert stored == metadata


@pytest.mark.parametrize("deltas,label", [
    (sample(), "COMPUTE_RUNAWAY"),
    (sample(cpu=1., network=50.), "DATA_EGRESS"),
    (sample(cpu=.5, network=.5), "STORAGE_ACCUMULATION"),
])
def test_class_predictions_and_reload(artifact, deltas, label):
    path, _ = artifact
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    result = classify_deltas(deltas, classifier=AnomalyClassifier(path))
    assert result["failure_label"] == label
    assert result == AnomalyClassifier(path).predict(dict(reversed(list(deltas.items()))))
    assert tuple(result["class_probabilities"]) == CLASS_LABELS
    assert sum(result["class_probabilities"].values()) == pytest.approx(1., abs=1e-6)
    assert all(0 <= p <= 1 for p in result["class_probabilities"].values())
    assert not result["probabilities_calibrated"]
    json.dumps(result, allow_nan=False)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


@pytest.mark.parametrize("field,value", [
    ("cpu_delta", True), ("cpu_delta", "50"), ("cpu_delta", 101.),
    ("cpu_delta", -101.), ("network_out_delta", np.nan),
    ("disk_io_delta", np.inf), ("burn_rate_delta", 0.),
    ("burn_rate_delta", -1.), ("burn_rate_delta", 1e-6),
    ("disk_io_delta", complex(1, 2)), ("network_out_delta", 1e300),
])
def test_invalid_prediction_values(artifact, field, value):
    data = sample()
    data[field] = value
    with pytest.raises(ValueError):
        AnomalyClassifier(artifact[0]).predict(data)


@pytest.mark.parametrize("data", [{}, {**sample(), "extra": 1}, [50., 2., 0., .05]])
def test_invalid_prediction_schema(artifact, data):
    with pytest.raises(ValueError): AnomalyClassifier(artifact[0]).predict(data)


def test_outside_training_range_is_flagged(artifact):
    result = AnomalyClassifier(artifact[0]).predict(sample(cost=5.))
    assert result["outside_training_range"]


def test_bad_seed_and_output_directory():
    for seed in (True, -1, 1.5, 2**32):
        with pytest.raises(ValueError): synthesize_training_data(seed)
    with tempfile.TemporaryDirectory() as directory:
        with pytest.raises(ValueError): train_classifier(Path(directory) / "missing" / "model.json")
        with pytest.raises(ValueError): train_classifier(Path(directory) / "model.pkl")


def test_empty_corrupt_and_missing_artifact():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bad.json"
        with pytest.raises(ValueError): AnomalyClassifier(path)
        path.touch()
        with pytest.raises(ValueError): AnomalyClassifier(path)
        path.write_text("not json")
        with pytest.raises(ValueError): AnomalyClassifier(path)


def test_json_artifact_hash_ignores_line_endings():
    from api.dependencies import file_hash

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "threshold.json"
        path.write_bytes(b'{"threshold": 1}\n')
        lf_hash = file_hash(path)
        path.write_bytes(b'{"threshold": 1}\r\n')
        assert file_hash(path) == lf_hash


@pytest.mark.parametrize("change", ["classes", "scales", "bounds", "missing_metadata", "features"])
def test_tampered_metadata_rejected(artifact, change):
    model = xgb.XGBClassifier()
    model.load_model(artifact[0])
    booster = model.get_booster()
    metadata = json.loads(booster.attr(METADATA_KEY))
    if change == "classes": metadata["class_labels"].reverse()
    if change == "scales": metadata["reference_scales"][0] = 1.
    if change == "bounds": metadata["raw_min"] = [None] * 4
    booster.set_attr(**{METADATA_KEY: None if change == "missing_metadata" else json.dumps(metadata)})
    if change == "features": booster.feature_names = list(reversed(FEATURE_NAMES))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "tampered.json"
        model.save_model(path)
        with pytest.raises(ValueError): AnomalyClassifier(path)


def test_atomic_replacement_failure_preserves_previous_artifact():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.json"
        path.write_bytes(b"original")
        with patch("src.models.classifier.os.replace", side_effect=OSError("simulated disk failure")) as replace:
            with pytest.raises(OSError, match="simulated disk failure"): train_classifier(path)
            replace.assert_called_once()
        assert path.read_bytes() == b"original"
        assert list(Path(directory).iterdir()) == [path]


def test_invalid_model_probabilities_fail_closed(artifact):
    classifier = AnomalyClassifier(artifact[0])
    with patch.object(classifier._model, "predict_proba", return_value=np.array([[np.nan, 0., 1.]])):
        with pytest.raises(RuntimeError): classifier.predict(sample())


@pytest.fixture(scope="module")
def nominal_windows():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    baseline = generate_baseline(2304)
    training, scaler = prepare_training_data(baseline[:2016])
    validation = baseline[2016:]
    windows = create_sliding_windows(scaler.transform(validation))
    try:
        yield training, validation, windows, scaler
    finally:
        torch.set_num_threads(previous_threads)


def test_saved_autoencoder_shapes_gradients_and_reconstruction(nominal_windows):
    training, _, _, _ = nominal_windows
    model = LSTMAutoencoder()
    model.load_state_dict(torch.load(threshold.WEIGHTS_PATH, map_location="cpu", weights_only=True))
    inputs = torch.tensor(training[:2], dtype=torch.float32)
    assert model.encode(inputs).shape == (2, 32)
    assert model(inputs).shape == (2, 12, 4)
    assert model(inputs[:1]).shape == (1, 12, 4)
    loss = (model(inputs) - inputs).square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert threshold.reconstruction_errors(model, training).mean() < 1e-4
    with pytest.raises(ValueError): model(torch.zeros(2, 11, 4))
    with pytest.raises(ValueError): model.decode(torch.zeros(2, 31))


def test_threshold_formula_and_mode_restoration(nominal_windows):
    _, _, windows, _ = nominal_windows
    model = threshold._load_model()
    model.train()
    errors = threshold.reconstruction_errors(model, windows, batch_size=17)
    assert model.training
    assert all(p.grad is None for p in model.parameters())
    model.eval()
    with torch.no_grad():
        values = torch.tensor(windows, dtype=torch.float32)
        manual = (values - model(values)).square().sum(dim=(1, 2)) / 48
    np.testing.assert_allclose(errors, manual.numpy(), rtol=1e-4, atol=1e-9)
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "threshold.json"
        statistics = threshold.calibrate_threshold(model, windows, output)
        assert json.loads(output.read_text()) == statistics
    q1, median, q3 = np.percentile(errors, [25, 50, 75])
    assert statistics["median"] == pytest.approx(median, rel=1e-4)
    assert statistics["iqr"] == pytest.approx(q3 - q1, rel=1e-4)
    assert statistics["threshold"] == pytest.approx(median + 3 * (q3 - q1), rel=1e-4)
    saved = json.loads(threshold.THRESHOLD_PATH.read_text())
    assert saved["threshold"] == pytest.approx(statistics["threshold"], rel=1e-4)


def test_saved_threshold_normal_spike_and_boundary(nominal_windows):
    _, validation, windows, scaler = nominal_windows
    paths = (threshold.THRESHOLD_PATH, threshold.WEIGHTS_PATH)
    before = {path: path.read_bytes() for path in paths}
    normal = threshold.detect(windows[100])
    assert normal[0] is False
    assert threshold.detect(windows[100:101]) == normal
    injected = inject_cpu_spike(validation, 100)
    spiked = create_sliding_windows(scaler.transform(injected))
    assert threshold.detect(spiked[100])[0] is True
    with patch.object(threshold, "reconstruction_errors", return_value=np.array([normal[2]])):
        assert threshold.detect(windows[100])[0] is False
    assert all(path.read_bytes() == before[path] for path in paths)


@pytest.mark.parametrize("data", [np.zeros((2, 12, 4)), np.zeros((12, 3)), np.full((12, 4), np.nan)])
def test_threshold_invalid_single_window(data):
    with pytest.raises(ValueError): threshold.detect(data)


def test_zero_iqr_calibration(nominal_windows):
    with patch.object(threshold, "reconstruction_errors", return_value=np.full(20, .25)):
        with patch.object(threshold.Path, "write_text"):
            statistics = threshold.calibrate_threshold(threshold._load_model(), nominal_windows[2])
    assert statistics["iqr"] == 0 and statistics["threshold"] == .25


def test_raw_delta_mapping_into_saved_classifier(nominal_windows):
    """Specify the adapter contract, without pretending preprocessing emits it.

    Use equal-length raw, matched baseline/current aggregates for this controlled
    injection test. A real incident still needs a defensible baseline selection.
    Scaled model windows and MSE residuals are NOT classifier delta inputs.
    """
    _, validation, _, _ = nominal_windows
    injected = inject_cpu_spike(validation, 100)
    baseline_mean = validation[100:112].mean(axis=0)
    incident_mean = injected[100:112].mean(axis=0)
    mapping = {
        "cpu_percent": "cpu_delta", "network_out_mb": "network_out_delta",
        "disk_io_mb": "disk_io_delta", "burn_rate": "burn_rate_delta",
    }
    deltas = {mapping[name]: float(value) for name, value in zip(RAW_FEATURE_NAMES, incident_mean - baseline_mean)}
    assert tuple(deltas) == DELTA_NAMES
    result = AnomalyClassifier().predict(deltas)
    assert result["failure_label"] == "COMPUTE_RUNAWAY"
    assert set(result) == {
        "failure_label", "class_probabilities", "outside_training_range",
        "probabilities_calibrated", "model_scope",
    }
    assert set(result["class_probabilities"]) == set(CLASS_LABELS)
    json.dumps(result, allow_nan=False)


def test_saved_classifier_in_fresh_process_without_path_injection():
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment.pop("PYTHONSTARTUP", None)
    code = """
import json
from src.models.classifier import AnomalyClassifier
clf = AnomalyClassifier()
result = clf.predict({'cpu_delta': 50., 'network_out_delta': 2., 'disk_io_delta': 0., 'burn_rate_delta': .055})
assert result['failure_label'] == 'COMPUTE_RUNAWAY'
try:
    clf.predict({'cpu_delta': 0, 'network_out_delta': 0, 'disk_io_delta': 0, 'burn_rate_delta': 0})
except ValueError:
    pass
else:
    raise AssertionError('Zero-cost input must not be forced into a failure class')
print(json.dumps(result, allow_nan=False))
"""
    process = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=root, env=environment,
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert json.loads(process.stdout)["failure_label"] == "COMPUTE_RUNAWAY"


@pytest.fixture(scope="module")
def api_server():
    """Exercise real Uvicorn HTTP without adding an HTTPX dependency."""
    import socket
    import time
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    root = Path(__file__).resolve().parents[1]
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    listener.close()
    artifacts = {p: p.read_bytes() for p in (root / "artifacts").iterdir() if p.is_file()}
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)

    def call(route, payload=None, raw=None, include_headers=False):
        data = raw if raw is not None else (json.dumps(payload, allow_nan=False).encode() if payload is not None else None)
        request = Request(f"http://127.0.0.1:{port}{route}", data=data, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=60) as response:
                result = response.status, response.read()
                return (*result, response.headers) if include_headers else result
        except HTTPError as exc:
            result = exc.code, exc.read()
            return (*result, exc.headers) if include_headers else result

    with tempfile.TemporaryFile(mode="w+b") as log:
        process = subprocess.Popen(
            [sys.executable, "-B", "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    break
                try:
                    if call("/openapi.json")[0] == 200:
                        break
                except (URLError, TimeoutError, ConnectionError):
                    time.sleep(.1)
            else:
                pytest.fail("Uvicorn startup timed out")
            if process.poll() is not None:
                log.seek(0)
                pytest.fail(log.read().decode(errors="replace"))
            yield call
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            assert all(p.read_bytes() == content for p, content in artifacts.items())


def test_api_docs_and_openapi(api_server):
    status, body = api_server("/docs")
    assert status == 200 and b"swagger" in body.lower()
    status, body = api_server("/openapi.json")
    document = json.loads(body)
    assert status == 200
    assert set(document["paths"]) == {"/api/v1/detect", "/api/v1/attribute"}
    assert {"DetectionRequest", "DetectionResponse", "AttributionRequest", "AttributionResponse"} <= set(document["components"]["schemas"])


def test_production_configuration_hides_docs_and_adds_security_headers():
    import asyncio
    from api.main import create_app

    app = create_app(app_env="production")
    assert app.docs_url is None
    assert app.redoc_url is None
    assert app.openapi_url is None

    messages = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)

    asyncio.run(app({
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/health/live",
        "raw_path": b"/health/live",
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }, receive, send))

    response_start = next(message for message in messages if message["type"] == "http.response.start")
    headers = dict(response_start["headers"])
    assert response_start["status"] == 200
    assert headers[b"x-content-type-options"] == b"nosniff"
    assert headers[b"x-frame-options"] == b"DENY"
    assert headers[b"referrer-policy"] == b"no-referrer"
    assert headers[b"cache-control"] == b"no-store"
    assert headers[b"content-security-policy"] == b"default-src 'none'; frame-ancestors 'none'; base-uri 'none'"

    async def start_production():
        async with app.router.lifespan_context(app):
            pytest.fail("Production startup unexpectedly succeeded.")

    with pytest.raises(RuntimeError, match="Production startup is disabled"):
        asyncio.run(start_production())


def test_invalid_app_environment_is_rejected():
    from api.main import create_app

    with pytest.raises(ValueError, match="APP_ENV"):
        create_app(app_env="prod")


def test_api_health_probes_and_request_id(api_server):
    status, body, headers = api_server("/health/live", include_headers=True)
    assert status == 200
    assert json.loads(body) == {"status": "ok"}
    assert len(headers["x-request-id"]) == 32

    status, body, headers = api_server("/health/ready", include_headers=True)
    assert status == 200
    assert json.loads(body) == {"status": "ready"}
    assert len(headers["x-request-id"]) == 32


def test_api_readiness_fails_before_artifacts_are_loaded():
    from starlette.requests import Request
    from api.main import create_app

    app = create_app()
    readiness = next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/health/ready")
    response = readiness(Request({"type": "http", "app": app}))
    assert response.status_code == 503


def test_request_context_logs_json_without_payload(caplog):
    import asyncio
    import logging
    from api.main import RequestContextMiddleware

    async def downstream(scope, receive, send):
        await send({"type": "http.response.start", "status": 201, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    messages = []
    scope = {"type": "http", "method": "POST", "path": "/sample", "state": {}}
    middleware = RequestContextMiddleware(downstream)
    async def send(message):
        messages.append(message)

    with caplog.at_level(logging.INFO, logger="api.main"):
        asyncio.run(middleware(scope, lambda: None, send))

    start = messages[0]
    headers = dict(start["headers"])
    event = next(json.loads(record.message) for record in caplog.records if record.name == "api.main")
    assert event["event"] == "http_request"
    assert event["request_id"] == headers[b"x-request-id"].decode("ascii")
    assert event["method"] == "POST" and event["path"] == "/sample"
    assert event["status_code"] == 201
    assert "body" not in event


def detection_payload(rows):
    return {"window_start": "2026-01-01T00:00:00Z", "window": [dict(zip(RAW_FEATURE_NAMES, row)) for row in rows.tolist()]}


def test_api_detection_matches_saved_models(api_server, nominal_windows):
    _, validation, windows, _ = nominal_windows
    status, body = api_server("/api/v1/detect", detection_payload(validation[100:112]))
    normal = json.loads(body)
    assert status == 200, normal
    assert normal["is_anomaly"] is False
    assert normal["mse"] == pytest.approx(threshold.detect(windows[100])[1], rel=1e-5)
    assert normal["reconstruction_mse"] == pytest.approx(normal["mse"])
    assert sum(normal["feature_breakdown"].values()) / 4 == pytest.approx(normal["reconstruction_mse"])
    assert normal["last_sample_at"] == "2026-01-01T00:55:00Z"
    injected = inject_cpu_spike(validation, 100)
    status, body = api_server("/api/v1/detect", detection_payload(injected[100:112]))
    spike = json.loads(body)
    assert status == 200 and spike["is_anomaly"] is True
    assert spike["feature_breakdown"]["cpu_error"] == max(spike["feature_breakdown"].values())
    assert spike["artifact_version"] == normal["artifact_version"]


@pytest.mark.parametrize("issue", ["length", "string", "bool", "extra", "negative", "naive"])
def test_api_detection_rejects_invalid_json_contract(api_server, issue):
    payload = detection_payload(generate_baseline(12))
    if issue == "length": payload["window"].pop()
    if issue == "string": payload["window"][0]["cpu_percent"] = "50"
    if issue == "bool": payload["window"][0]["cpu_percent"] = True
    if issue == "extra": payload["unexpected"] = 1
    if issue == "negative": payload["window"][0]["network_out_mb"] = -1
    if issue == "naive": payload["window_start"] = "2026-01-01T00:00:00"
    status, body = api_server("/api/v1/detect", payload)
    assert status == 422, body


def test_api_malformed_nonfinite_and_large_body(api_server):
    assert api_server("/api/v1/detect", raw=b"{")[0] == 422
    payload = detection_payload(generate_baseline(12))
    payload["window"][0]["cpu_percent"] = float("nan")
    status, body = api_server("/api/v1/detect", raw=json.dumps(payload).encode())
    assert status == 422 and b'"input"' not in body
    status, _, headers = api_server(
        "/api/v1/detect", raw=b" " * (2 * 1024 * 1024 + 1), include_headers=True,
    )
    assert status == 413
    assert len(headers["x-request-id"]) == 32


def test_api_short_attribution_example_and_cost_consistency(api_server):
    from api.schemas import AttributionRequest
    payload = json.loads(json.dumps(AttributionRequest.model_json_schema()["examples"][0]))
    status, body = api_server("/api/v1/attribute", payload)
    result = json.loads(body)
    assert status == 200, result
    assert result["causal"]["reason"] == "insufficient_treatment_control_data"
    assert result["causal"]["causal_confidence"] is None
    assert result["failure_label"] == "COMPUTE_RUNAWAY"
    assert result["attributed_commit"] is None
    assert result["status"] == result["causal"]["status"] == "not_attributed"
    assert result["category"] == "COMPUTE_RUNAWAY"
    payload["metric_deltas"] = sample(cpu=1., network=50., cost=.055)
    status, body = api_server("/api/v1/attribute", payload)
    egress = json.loads(body)
    assert status == 200, egress
    assert egress["failure_label"] == "DATA_EGRESS"
    assert egress["category"] == "DATA_EGRESS_SURGE"
    assert sum(result["class_probabilities"].values()) == pytest.approx(1., abs=1e-6)
    payload["metric_deltas"]["burn_rate_delta"] = .5
    assert api_server("/api/v1/attribute", payload)[0] == 422


def test_api_real_dowhy_and_classifier(api_server):
    import runpy
    history = runpy.run_path(str(Path(__file__).with_name("test_causal.py")))
    data, commits, coverage = history["make_history"]()
    data["burn_rate_before"] /= 100
    data["burn_rate_after"] /= 100
    rows = data.to_dict(orient="records")
    for row in rows:
        row["window_start"] = row["window_start"].isoformat()
        row["window_end"] = row["window_end"].isoformat()
    payload = {
        "metric_window": rows,
        "recent_git_commits": [{"sha": c["sha"], "timestamp": c["timestamp"].isoformat()} for c in commits],
        **{key: value.isoformat() for key, value in coverage.items()},
        "metric_deltas": sample(cost=float(data.burn_rate_after.iloc[-1] - data.burn_rate_before.iloc[-1])),
    }
    status, body = api_server("/api/v1/attribute", payload)
    result = json.loads(body)
    assert status == 200, result
    assert result["causal"]["attributed_commit"] == "a8f1b2c"
    assert result["causal"]["status"] == "supported_candidate"
    assert result["attributed_commit"] == "a8f1b2c"
    assert result["status"] == "supported_candidate"
    assert result["causal"]["refutation_passed"]
    assert result["causal"]["ate"] == pytest.approx(.04, abs=.002)
    assert result["failure_label"] in CLASS_LABELS


def test_api_startup_loads_once_and_busy_slots():
    import asyncio
    from fastapi import HTTPException
    from starlette.requests import Request
    from api.main import create_app
    from api.dependencies import load_resources
    from api.schemas import DetectionRequest

    async def exercise():
        with patch("api.main.load_resources", wraps=load_resources) as loader:
            app = create_app()
            async with app.router.lifespan_context(app):
                loader.assert_called_once()
                handler = next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/api/v1/detect")
                request = Request({"type": "http", "app": app})
                payload = DetectionRequest.model_validate(detection_payload(generate_baseline(12)))
                first = handler(payload, request)
                assert handler(payload, request) == first
                loader.assert_called_once()
                app.state.resources.detection_slot.acquire()
                try:
                    with pytest.raises(HTTPException) as error: handler(payload, request)
                    assert error.value.status_code == 503
                finally:
                    app.state.resources.detection_slot.release()
            assert app.state.resources is None
    asyncio.run(exercise())


def test_api_startup_rejects_missing_and_mismatched_artifacts():
    import joblib
    from api.dependencies import ARTIFACTS, load_resources
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory)
        with pytest.raises(RuntimeError): load_resources(target)
        for path in ARTIFACTS.iterdir():
            if path.is_file(): (target / path.name).write_bytes(path.read_bytes())
        bundle = joblib.load(target / "scaler.pkl")
        bundle["model_sha256"] = "incorrect"
        joblib.dump(bundle, target / "scaler.pkl")
        with pytest.raises(RuntimeError, match=r"model_sha256='incorrect'.*lstm_autoencoder\.pt="):
            load_resources(target)
