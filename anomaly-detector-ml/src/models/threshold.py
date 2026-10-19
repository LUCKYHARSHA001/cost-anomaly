"""Calibrate nominal reconstruction errors and detect anomalous windows.

Inputs must use the clean-training RobustScaler and feature order from Phase 1.
Run with ``python -B -m src.models.threshold`` from the project root to calibrate
the existing artifact and evaluate a normal window and a synthetic CPU spike.
"""

import json
from pathlib import Path

import numpy as np
import torch

from src.models.autoencoder import LSTMAutoencoder


ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
WEIGHTS_PATH = ARTIFACTS / "lstm_autoencoder.pt"
THRESHOLD_PATH = ARTIFACTS / "dynamic_threshold.json"


def reconstruction_errors(model, windows, batch_size=64):
    """Return one MSE per scaled (12, 4) window, averaged over both axes.

    Inference follows the model's device/dtype, disables gradients, and restores
    its previous training mode. Calibration requires a nonempty batch.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    parameter = next(model.parameters())
    values = torch.as_tensor(windows, dtype=parameter.dtype)
    if values.ndim != 3 or tuple(values.shape[1:]) != (12, 4) or len(values) == 0:
        raise ValueError("windows must have nonempty shape (N, 12, 4).")
    if not torch.isfinite(values).all().item():
        raise ValueError("windows must contain only finite values.")

    was_training = model.training
    model.eval()
    errors = []
    try:
        with torch.inference_mode():
            for batch in values.split(batch_size):
                batch = batch.to(parameter.device)
                reconstructed = model(batch)
                if reconstructed.shape != batch.shape:
                    raise ValueError("Model reconstruction must match the input shape.")
                mse = (batch - reconstructed).square().mean(dim=(1, 2))
                if not torch.isfinite(mse).all().item():
                    raise ValueError("Model produced non-finite reconstruction errors.")
                errors.append(mse.cpu())
    finally:
        model.train(was_training)
    return torch.cat(errors).numpy()


def calibrate_threshold(model, clean_validation_windows, output_path=THRESHOLD_PATH):
    """Save median + 3 * IQR from clean, training-scaled validation windows.

    No model training or scaler fitting occurs here. Recalibrate explicitly
    when the nominal baseline changes; never update using detected anomalies.
    """
    errors = reconstruction_errors(model, clean_validation_windows)
    q1, median, q3 = np.percentile(errors, [25, 50, 75])
    iqr = float(q3 - q1)
    statistics = {
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": iqr,
        "multiplier": 3.0,
        "threshold": float(median + 3.0 * iqr),
        "validation_windows": int(len(errors)),
    }
    Path(output_path).write_text(
        json.dumps(statistics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return statistics


def _load_model():
    model = LSTMAutoencoder()
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))
    return model.eval()


def detect(window_tensor):
    """Return (bool, mse, threshold) for one already-scaled window.

    Accept (12, 4) or (1, 12, 4). Load the saved model and threshold without
    modifying either artifact. A score strictly above the boundary is anomalous;
    equality is nominal. Raw, unscaled cloud metrics must not be passed here.
    """
    values = torch.as_tensor(window_tensor, dtype=torch.float32)
    if values.ndim == 2:
        values = values.unsqueeze(0)
    if tuple(values.shape) != (1, 12, 4):
        raise ValueError("window_tensor must have shape (12, 4) or (1, 12, 4).")
    statistics = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    threshold = float(statistics["threshold"])
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Saved threshold must be finite and nonnegative.")
    mse = float(reconstruction_errors(_load_model(), values)[0])
    return bool(mse > threshold), mse, threshold


def main():
    """Calibrate on the next synthetic day and check normal/spiked windows.

    Phase 2 used the first 2016 rows. Reproduce its deterministic clean scaler
    because it was not persisted. Validation uses only subsequent rows, with no
    windows crossing the split. Daily sine patterns repeat, so this is a
    synthetic demonstration, not independent real-world validation.
    """
    from src.data.generator import generate_baseline, inject_cpu_spike
    from src.data.preprocessor import create_sliding_windows, prepare_training_data

    torch.set_num_threads(2)
    training_steps = 2016
    validation_steps = 288
    baseline = generate_baseline(training_steps + validation_steps)
    _, scaler = prepare_training_data(baseline[:training_steps])
    validation = baseline[training_steps:]
    clean_windows = create_sliding_windows(scaler.transform(validation))
    statistics = calibrate_threshold(_load_model(), clean_windows)

    spike_start = 100
    injected = inject_cpu_spike(validation, spike_start)
    spike_windows = create_sliding_windows(scaler.transform(injected))
    normal_result = detect(torch.from_numpy(clean_windows[spike_start]))
    spike_result = detect(torch.from_numpy(spike_windows[spike_start]))
    print(f"Validation windows: {statistics['validation_windows']}")
    print(f"Threshold statistics saved to: {THRESHOLD_PATH}")
    print(f"Normal (is_anomaly, mse, threshold): {normal_result}")
    print(f"CPU spike (is_anomaly, mse, threshold): {spike_result}")
    if normal_result[0] or not spike_result[0]:
        raise AssertionError("Expected normal=False and CPU spike=True.")


if __name__ == "__main__":
    main()
