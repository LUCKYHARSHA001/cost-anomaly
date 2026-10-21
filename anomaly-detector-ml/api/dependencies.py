"""Startup-only artifact loading; never fit/train in the request path.

Only load deployment-controlled local artifacts. joblib/pickle is unsafe for
untrusted files. Hash bindings detect mismatches, not malicious replacement.
"""

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from threading import BoundedSemaphore

import joblib
import numpy as np
from sklearn.preprocessing import RobustScaler
import torch

from src.data.generator import FEATURE_NAMES
from src.models.autoencoder import LSTMAutoencoder
from src.models.classifier import AnomalyClassifier


ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def file_hash(path):
    path = Path(path)
    content = path.read_bytes()
    if path.suffix.lower() == ".json":
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


@dataclass
class InferenceResources:
    model: LSTMAutoencoder
    scaler: RobustScaler
    threshold: float
    classifier: AnomalyClassifier
    artifact_version: str
    detection_slot: BoundedSemaphore = field(default_factory=lambda: BoundedSemaphore(1))
    attribution_slot: BoundedSemaphore = field(default_factory=lambda: BoundedSemaphore(1))


def load_resources(artifact_dir=ARTIFACTS):
    """Fail startup on absent, corrupt, nonfinite, or inconsistent artifacts."""
    root = Path(artifact_dir)
    names = ("lstm_autoencoder.pt", "scaler.pkl", "dynamic_threshold.json", "xgboost_classifier.json")
    for name in names:
        path = root / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Required trained artifact is missing or empty: {name}")
    hashes = {name: file_hash(root / name) for name in names}
    bundle = joblib.load(root / "scaler.pkl")
    if not isinstance(bundle, dict) or bundle.get("schema_version") != 1:
        raise RuntimeError("Scaler must be a versioned training-artifact bundle.")
    if bundle.get("feature_names") != list(FEATURE_NAMES) or bundle.get("window_size") != 12:
        raise RuntimeError("Scaler feature/window contract does not match.")
    bindings = {
        "model_sha256": "lstm_autoencoder.pt",
        "threshold_sha256": "dynamic_threshold.json",
    }
    mismatches = [
        f"{key}={bundle.get(key)!r}, {name}={hashes[name]}"
        for key, name in bindings.items()
        if bundle.get(key) != hashes[name]
    ]
    if mismatches:
        details = "; ".join(mismatches)
        raise RuntimeError(
            f"Scaler/model/threshold bindings do not match ({details}); "
            "rebuild artifacts together."
        )
    scaler = bundle.get("scaler")
    if not isinstance(scaler, RobustScaler) or getattr(scaler, "n_features_in_", None) != 4:
        raise RuntimeError("Expected a fitted four-feature RobustScaler.")
    if not scaler.with_centering or not scaler.with_scaling or scaler.unit_variance or tuple(scaler.quantile_range) != (25., 75.):
        raise RuntimeError("Unsupported scaler settings.")
    for name in ("center_", "scale_"):
        values = np.asarray(getattr(scaler, name, None), dtype=float)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise RuntimeError("Invalid scaler statistics.")
    if (scaler.scale_ <= 0).any():
        raise RuntimeError("Scaler scales must be positive.")
    statistics = json.loads((root / "dynamic_threshold.json").read_text(encoding="utf-8"))
    for name in ("q1", "median", "q3", "iqr", "multiplier", "threshold"):
        value = statistics.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise RuntimeError(f"Invalid threshold statistic: {name}")
    if not statistics["q1"] <= statistics["median"] <= statistics["q3"] or statistics["multiplier"] != 3.:
        raise RuntimeError("Invalid threshold quantiles/multiplier.")
    if not math.isclose(statistics["iqr"], statistics["q3"] - statistics["q1"], rel_tol=1e-9, abs_tol=1e-12) or not math.isclose(statistics["threshold"], statistics["median"] + 3 * statistics["iqr"], rel_tol=1e-9, abs_tol=1e-12):
        raise RuntimeError("Threshold does not match median + 3 * IQR.")
    if type(statistics.get("validation_windows")) is not int or statistics["validation_windows"] < 1:
        raise RuntimeError("Invalid validation count.")
    with torch.random.fork_rng(devices=[]):
        model = LSTMAutoencoder()
    model.load_state_dict(torch.load(root / "lstm_autoencoder.pt", map_location="cpu", weights_only=True))
    model.eval()
    model.requires_grad_(False)
    if not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise RuntimeError("Model has nonfinite parameters.")
    classifier = AnomalyClassifier(root / "xgboost_classifier.json")
    if any(file_hash(root / name) != hashes[name] for name in names):
        raise RuntimeError("Artifacts changed during startup; deploy an immutable artifact set.")
    version = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return InferenceResources(model, scaler, float(statistics["threshold"]), classifier, version)
