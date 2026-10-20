"""Phase 5 regression tests; all generated test artifacts stay in OS temp."""

import hashlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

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
