"""Synthetic cloud metrics sampled every five minutes, without file I/O."""

import numpy as np


FEATURE_NAMES = ("cpu_percent", "network_out_mb", "disk_io_mb", "burn_rate")
TICK_MINUTES = 5
SPIKE_STEPS = 120 // TICK_MINUTES


def _calculate_burn_rate(cpu, network_out, disk_io):
    """Return synthetic cost units/hour, not actual cloud-provider pricing.

    Network and disk values are MB per tick. The illustrative formula charges
    0.02 units/hour at idle, 0.10 at full CPU, 0.09 per GB transferred, and
    0.01 per GB of disk I/O (using 1 GB = 1000 MB).
    """
    ticks_per_hour = 60 / TICK_MINUTES
    return (
        0.02
        + 0.10 * cpu / 100
        + ticks_per_hour * (0.09 * network_out + 0.01 * disk_io) / 1000
    )


def generate_baseline(total_steps=2016):
    """Return clean (total_steps, 4) metrics; default duration is one week.

    Columns follow FEATURE_NAMES. Daily sine waves provide deterministic,
    nonnegative CPU, Network Out, and Disk IO baselines. Burn rate is derived
    from those metrics rather than generated independently.
    """
    if (
        isinstance(total_steps, (bool, np.bool_))
        or not isinstance(total_steps, (int, np.integer))
        or total_steps <= 0
    ):
        raise ValueError("total_steps must be a positive integer.")

    phase = 2 * np.pi * np.arange(total_steps) / (24 * 60 / TICK_MINUTES)
    cpu = 40 + 15 * np.sin(phase)
    network_out = 100 + 30 * np.sin(phase + np.pi / 6)
    disk_io = 60 + 20 * np.sin(phase + np.pi / 3)
    burn_rate = _calculate_burn_rate(cpu, network_out, disk_io)
    return np.column_stack((cpu, network_out, disk_io, burn_rate))


def inject_cpu_spike(baseline, start_step):
    """Copy baseline and set CPU to 95% for two hours starting at start_step.

    The half-open interval [start_step, start_step + 24) must fit in the data.
    Recalculate burn rate for affected rows; leave Network Out and Disk IO
    unchanged. The original clean baseline remains safe for scaler fitting.
    """
    data = np.asarray(baseline, dtype=float)
    if data.ndim != 2 or data.shape[1] != len(FEATURE_NAMES):
        raise ValueError("baseline must have shape (total_steps, 4).")
    if not np.isfinite(data).all():
        raise ValueError("baseline must contain only finite values.")
    if (
        isinstance(start_step, (bool, np.bool_))
        or not isinstance(start_step, (int, np.integer))
        or start_step < 0
        or start_step + SPIKE_STEPS > len(data)
    ):
        raise ValueError("start_step must allow a complete 24-tick spike window.")

    injected = data.copy()
    window = injected[start_step : start_step + SPIKE_STEPS]
    window[:, 0] = 95.0
    window[:, 3] = _calculate_burn_rate(window[:, 0], window[:, 1], window[:, 2])
    return injected
