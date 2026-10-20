"""Three-class synthetic failure-signature classifier (not a cause detector).

Train explicitly with ``python -B -m src.models.classifier`` from project root.
No training occurs on import or prediction. Inputs are after-minus-before raw
metrics, NOT RobustScaler outputs. Compare equivalent five-minute aggregates.
Burn-rate deltas use the synthetic cost units/hour defined in Phase 1; real
currency/pricing requires a separately trained and evaluated model.

Only known positive-cost anomalies belong here. There is no NORMAL/UNKNOWN
training class: softprob always chooses among three labels. Probabilities are
uncalibrated model scores, not causal confidence or real-world accuracy.
Storage accumulation is only a signature: low activity plus higher baseline
cost. Disk IO is not stored volume; volume/billing evidence is needed to verify
storage as the actual cause. Mixed signatures and unseen workloads need review.
"""

from collections.abc import Mapping
from datetime import datetime, timezone
import json
from numbers import Real
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import train_test_split
import xgboost as xgb


MODEL_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "xgboost_classifier.json"
DELTA_NAMES = ("cpu_delta", "network_out_delta", "disk_io_delta", "burn_rate_delta")
CLASS_LABELS = ("COMPUTE_RUNAWAY", "DATA_EGRESS", "STORAGE_ACCUMULATION")
FEATURE_NAMES = (
    "cpu_normalized", "network_out_normalized", "disk_io_normalized",
    "burn_rate_normalized", "cpu_cost_ratio", "network_cost_ratio", "disk_cost_ratio",
)
# Fixed reference units, not statistics fitted on validation examples.
REFERENCE_SCALES = (100.0, 100.0, 100.0, 0.1)
MIN_COST_DELTA = 1e-6
METADATA_KEY = "failure_signature_metadata"


def _seed(value):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**32:
        raise ValueError("random_state must be an unsigned 32-bit integer.")
    return value


def _validate_deltas(deltas):
    if not isinstance(deltas, pd.DataFrame) or not deltas.columns.is_unique:
        raise ValueError("Deltas must be a DataFrame with unique named columns.")
    if set(deltas.columns) != set(DELTA_NAMES) or not 1 <= len(deltas) <= 100000:
        raise ValueError(f"Supply 1-100000 rows with exactly these columns: {DELTA_NAMES}.")
    for name in DELTA_NAMES:
        if not pd.api.types.is_numeric_dtype(deltas[name]) or pd.api.types.is_bool_dtype(deltas[name]):
            raise ValueError(f"{name} must contain real numbers, not booleans/strings.")
        if pd.api.types.is_complex_dtype(deltas[name]):
            raise ValueError(f"{name} must contain real numbers.")
    values = deltas.loc[:, list(DELTA_NAMES)].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("All deltas must be finite.")
    if (np.abs(values[:, 0]) > 100).any():
        raise ValueError("CPU delta must be within [-100, 100] percentage points.")
    if (values[:, 3] <= MIN_COST_DELTA).any():
        raise ValueError(f"Burn-rate increase must exceed {MIN_COST_DELTA}; do not classify normal/decreasing cost.")
    return values


def engineer_features(deltas):
    """Return consistently ordered normalized deltas and dimensionless ratios.

    Ratio = (metric_delta / metric_reference) / (cost_delta / cost_reference).
    Signed activity deltas are retained; the cost denominator must be positive.
    """
    values = _validate_deltas(deltas)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        normalized = values / np.asarray(REFERENCE_SCALES)
        ratios = normalized[:, :3] / normalized[:, 3:4]
        features = np.column_stack((normalized, ratios))
    if not np.isfinite(features).all() or (np.abs(features) > np.finfo(np.float32).max).any():
        raise ValueError("Deltas produce unrepresentable model features.")
    return pd.DataFrame(features.astype(np.float32), columns=FEATURE_NAMES, index=deltas.index)


def synthesize_training_data(random_state=42):
    """Return exactly 300 raw delta vectors and integer labels (100 per class).

    Synthetic billing contributions follow Phase 1 coefficients: CPU .001,
    network .00108, disk .00012. Storage examples add a separate fixed baseline
    charge, absent from Phase 1. Independent activity noise prevents perfectly
    identical signatures; this is NOT representative labeled production data.
    """
    rng = np.random.default_rng(_seed(random_state))
    rows, labels = [], []
    for label in range(3):
        cost = rng.uniform(.02, .08, 100)
        alpha = np.ones(3)
        alpha[label] = 15.0  # CPU, egress, or unexplained baseline-cost share.
        shares = rng.dirichlet(alpha, size=100)
        cpu = cost * shares[:, 0] / .001 + rng.normal(0, .25, 100)
        network = cost * shares[:, 1] / .00108 + rng.normal(0, .5, 100)
        disk = rng.normal(0, 1.0, 100)
        observed_cost = cost + .00012 * disk
        rows.append(np.column_stack((cpu, network, disk, observed_cost)))
        labels.extend([label] * 100)
    order = rng.permutation(300)
    deltas = pd.DataFrame(np.vstack(rows)[order], columns=DELTA_NAMES)
    return deltas, np.asarray(labels, dtype=np.int64)[order]


def _new_model(random_state):
    return xgb.XGBClassifier(
        objective="multi:softprob", num_class=3, eval_metric="mlogloss",
        n_estimators=100, max_depth=3, learning_rate=.07,
        min_child_weight=2, reg_lambda=2.0, subsample=1.0,
        colsample_bytree=1.0, tree_method="hist", n_jobs=1,
        random_state=random_state,
    )


def train_classifier(output_path=MODEL_PATH, random_state=42):
    """Evaluate a 240/60 stratified split, then fit all 300 and save atomically.

    Holdout metrics describe the separate 240-row evaluation model, NOT an
    independent test of the final 300-row refit. No hyperparameters are tuned on
    the holdout. A temporary JSON is validated/reloaded before atomic replacement;
    it is removed afterward. No folders or permanent sidecar files are created.
    """
    seed = _seed(random_state)
    path = Path(output_path)
    if path.suffix.lower() != ".json" or not path.parent.is_dir():
        raise ValueError("output_path must be a .json file in an existing directory.")
    deltas, labels = synthesize_training_data(seed)
    features = engineer_features(deltas)
    train, test = train_test_split(np.arange(300), test_size=.2, stratify=labels, random_state=seed)
    evaluation_model = _new_model(seed)
    evaluation_model.fit(features.iloc[train], labels[train])
    probabilities = evaluation_model.predict_proba(features.iloc[test])
    predictions = probabilities.argmax(axis=1)
    metrics = {
        "evaluation_train_rows": len(train), "holdout_rows": len(test),
        "accuracy": float(accuracy_score(labels[test], predictions)),
        "macro_f1": float(f1_score(labels[test], predictions, average="macro")),
        "log_loss": float(log_loss(labels[test], probabilities, labels=[0, 1, 2])),
        "confusion_matrix": confusion_matrix(labels[test], predictions, labels=[0, 1, 2]).tolist(),
        "scope": "synthetic_holdout_for_240_row_model_not_final_refit_or_production",
    }
    model = _new_model(seed)
    model.fit(features, labels)
    metadata = {
        "schema_version": 1, "class_labels": list(CLASS_LABELS),
        "delta_names": list(DELTA_NAMES), "feature_names": list(FEATURE_NAMES),
        "reference_scales": list(REFERENCE_SCALES), "min_cost_delta": MIN_COST_DELTA,
        "units": ["CPU percentage points", "MB/five-minute tick", "MB/five-minute tick", "synthetic cost units/hour"],
        "training_kind": "synthetic", "training_rows": 300, "rows_per_class": 100,
        "random_state": seed, "xgboost_version": xgb.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_min": deltas.min().tolist(), "raw_max": deltas.max().tolist(),
        "probabilities_calibrated": False, "holdout_metrics": metrics,
    }
    model.get_booster().set_attr(**{METADATA_KEY: json.dumps(metadata, allow_nan=False)})
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".json", delete=False) as stream:
            temporary = Path(stream.name)
        model.save_model(temporary)
        restored = AnomalyClassifier(temporary)
        np.testing.assert_allclose(
            restored._model.predict_proba(features), model.predict_proba(features), rtol=0, atol=0,
        )
        # Windows _commit requires a writable descriptor.
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return metadata


class AnomalyClassifier:
    """Load once and reuse for inference; never fits or mutates saved artifacts.

    The range flag is a basic training-envelope check, not a reliable OOD test.
    Even in-range input can be unfamiliar, mixed, or normal. Use only after
    anomaly detection and interpret results as signature suggestions.
    """

    def __init__(self, model_path=MODEL_PATH):
        path = Path(model_path)
        if path.suffix.lower() != ".json" or not path.is_file() or path.stat().st_size == 0:
            raise ValueError("A nonempty trained classifier JSON artifact is required.")
        self._model = xgb.XGBClassifier(n_jobs=1)
        try:
            self._model.load_model(path)
            booster = self._model.get_booster()
            self._metadata = json.loads(booster.attr(METADATA_KEY) or "null")
            config = json.loads(booster.save_config())["learner"]
            expected = {
                "schema_version": 1, "class_labels": list(CLASS_LABELS),
                "delta_names": list(DELTA_NAMES), "feature_names": list(FEATURE_NAMES),
                "reference_scales": list(REFERENCE_SCALES), "min_cost_delta": MIN_COST_DELTA,
                "training_kind": "synthetic", "probabilities_calibrated": False,
            }
            if not isinstance(self._metadata, dict) or any(self._metadata.get(k) != v for k, v in expected.items()):
                raise ValueError("Classifier metadata does not match this feature/schema version.")
            if booster.feature_names != list(FEATURE_NAMES) or booster.num_features() != len(FEATURE_NAMES):
                raise ValueError("Classifier feature order does not match.")
            if config["objective"]["name"] != "multi:softprob" or int(config["learner_model_param"]["num_class"]) != 3:
                raise ValueError("Expected a three-class multi:softprob model.")
            self._minimum = np.asarray(self._metadata["raw_min"], dtype=float)
            self._maximum = np.asarray(self._metadata["raw_max"], dtype=float)
            if self._minimum.shape != (4,) or self._maximum.shape != (4,) or not np.isfinite([self._minimum, self._maximum]).all() or (self._minimum > self._maximum).any():
                raise ValueError("Invalid training-envelope metadata.")
        except (xgb.core.XGBoostError, ValueError, TypeError, KeyError) as exc:
            raise ValueError("Invalid or incompatible classifier artifact.") from exc

    def predict(self, metric_deltas):
        """Return failure_label and probabilities keyed by all three class names.

        Supply exactly the four DELTA_NAMES in a mapping. Numeric strings,
        booleans, missing/extra fields, nonfinite values, and cost <= 1e-6 fail.
        The maximum-probability class is always returned; range warnings never
        imply that remaining inputs are proven in-distribution.
        """
        if not isinstance(metric_deltas, Mapping) or set(metric_deltas) != set(DELTA_NAMES):
            raise ValueError(f"metric_deltas must contain exactly {DELTA_NAMES}.")
        if any(isinstance(metric_deltas[k], (bool, np.bool_)) or not isinstance(metric_deltas[k], Real) for k in DELTA_NAMES):
            raise ValueError("Metric deltas must be real numeric scalars, not booleans/strings.")
        raw = pd.DataFrame([{name: metric_deltas[name] for name in DELTA_NAMES}])
        features = engineer_features(raw)
        scores = np.asarray(self._model.predict_proba(features), dtype=float)
        if scores.shape != (1, 3) or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any() or not np.isclose(scores.sum(), 1., atol=1e-6):
            raise RuntimeError("Classifier returned invalid probabilities.")
        values = raw.loc[:, list(DELTA_NAMES)].to_numpy(dtype=float)[0]
        return {
            "failure_label": CLASS_LABELS[int(scores[0].argmax())],
            "class_probabilities": {label: float(scores[0, i]) for i, label in enumerate(CLASS_LABELS)},
            "outside_training_range": bool(((values < self._minimum) | (values > self._maximum)).any()),
            "probabilities_calibrated": False,
            "model_scope": "synthetic_failure_signature_not_verified_root_cause",
        }


def classify_deltas(metric_deltas, *, classifier=None):
    """Convenience function; pass a reusable AnomalyClassifier for repeated calls."""
    if classifier is not None and not isinstance(classifier, AnomalyClassifier):
        raise ValueError("classifier must be an AnomalyClassifier instance.")
    return (classifier if classifier is not None else AnomalyClassifier()).predict(metric_deltas)


if __name__ == "__main__":
    print(json.dumps(train_classifier(), indent=2, allow_nan=False))
