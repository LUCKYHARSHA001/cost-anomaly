"""Clean-baseline robust scaling and overlapping time-series windows."""

import numpy as np
from sklearn.preprocessing import RobustScaler


WINDOW_SIZE = 12  # Twelve five-minute ticks represent one hour of samples.


def _validate_metrics(data):
    """Require finite rows in CPU, Network Out, Disk IO, Burn Rate order."""
    values = np.asarray(data, dtype=float)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("data must have shape (total_steps, 4).")
    if not np.isfinite(values).all():
        raise ValueError("data must contain only finite values.")
    return values


def create_sliding_windows(data, window_size=WINDOW_SIZE):
    """Convert (steps, 4) rows into (steps - window_size + 1, window_size, 4).

    Advance by one row per window, retain chronological order, and include
    the final complete window. Reject inputs without a complete window.
    """
    values = _validate_metrics(data)
    if (
        isinstance(window_size, (bool, np.bool_))
        or not isinstance(window_size, (int, np.integer))
        or window_size <= 0
    ):
        raise ValueError("window_size must be a positive integer.")
    if len(values) < window_size:
        raise ValueError("data must contain at least window_size rows.")

    return np.stack(
        [values[start : start + window_size]
         for start in range(len(values) - window_size + 1)],
        axis=0,
    )


def prepare_training_data(clean_baseline):
    """Return X_train with shape (N, 12, 4) and the baseline-fitted scaler.

    Fit before windowing so overlapping rows do not bias scaling statistics.
    RobustScaler subtracts each feature's median and divides by its IQR.
    These statistics are less sensitive to outliers than StandardScaler's
    mean and standard deviation, but are not immune to heavy contamination.
    Supply clean data here; no automatic anomaly filtering is performed.

    Reuse the returned scaler on injected or future data WITHOUT refitting:
        X_test = create_sliding_windows(scaler.transform(injected_data))
    """
    values = _validate_metrics(clean_baseline)
    if len(values) < WINDOW_SIZE:
        raise ValueError("clean_baseline must contain at least 12 rows.")

    scaler = RobustScaler()
    scaled = scaler.fit_transform(values)
    return create_sliding_windows(scaled), scaler
