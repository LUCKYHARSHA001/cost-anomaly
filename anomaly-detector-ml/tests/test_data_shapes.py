"""Phase 1 regression tests for generation, clean scaling, and window order."""

import numpy as np
import pytest

from src.data.generator import FEATURE_NAMES, generate_baseline, inject_cpu_spike
from src.data.preprocessor import create_sliding_windows, prepare_training_data


def test_baseline_and_training_shape():
    baseline = generate_baseline()
    assert baseline.shape == (2016, 4)
    assert FEATURE_NAMES == ("cpu_percent", "network_out_mb", "disk_io_mb", "burn_rate")
    assert np.isfinite(baseline).all() and (baseline >= 0).all()
    np.testing.assert_array_equal(baseline, generate_baseline())
    expected_burn = .02 + .001 * baseline[:, 0] + 12 * (
        .09 * baseline[:, 1] + .01 * baseline[:, 2]
    ) / 1000
    np.testing.assert_allclose(baseline[:, 3], expected_burn)
    windows, scaler = prepare_training_data(baseline)
    assert windows.shape == (2005, 12, 4)
    np.testing.assert_allclose(scaler.center_, np.median(baseline, axis=0))
    np.testing.assert_allclose(
        scaler.scale_, np.percentile(baseline, 75, axis=0) - np.percentile(baseline, 25, axis=0),
    )
    scaled = scaler.transform(baseline)
    np.testing.assert_array_equal(windows[0], scaled[:12])
    np.testing.assert_array_equal(windows[-1], scaled[-12:])
    np.testing.assert_array_equal(windows[0, 1:], windows[1, :-1])


@pytest.mark.parametrize("start", [0, 100, 264])
def test_spike_preserves_baseline_and_clean_scaler(start):
    baseline = generate_baseline(288)
    original = baseline.copy()
    _, scaler = prepare_training_data(baseline)
    center, scale = scaler.center_.copy(), scaler.scale_.copy()
    injected = inject_cpu_spike(baseline, start)
    assert np.count_nonzero(injected[:, 0] == 95.) == 24
    np.testing.assert_array_equal(injected[start:start + 24, 0], np.full(24, 95.))
    np.testing.assert_array_equal(injected[:, 1:3], baseline[:, 1:3])
    np.testing.assert_array_equal(injected[:start], baseline[:start])
    np.testing.assert_array_equal(injected[start + 24:], baseline[start + 24:])
    np.testing.assert_allclose(injected[:, 3] - baseline[:, 3], .001 * (injected[:, 0] - baseline[:, 0]), atol=1e-15)
    assert create_sliding_windows(scaler.transform(injected)).shape == (277, 12, 4)
    np.testing.assert_array_equal(scaler.center_, center)
    np.testing.assert_array_equal(scaler.scale_, scale)
    np.testing.assert_array_equal(baseline, original)


def test_minimum_window_and_constant_features():
    assert prepare_training_data(generate_baseline(12))[0].shape == (1, 12, 4)
    assert np.all(prepare_training_data(np.ones((12, 4)))[0] == 0)


@pytest.mark.parametrize("steps", [0, -1, True, 1.5])
def test_invalid_baseline_size(steps):
    with pytest.raises(ValueError): generate_baseline(steps)


@pytest.mark.parametrize("data", [np.zeros((11, 4)), np.zeros((12, 3)), np.full((12, 4), np.nan)])
def test_invalid_training_data(data):
    with pytest.raises(ValueError): prepare_training_data(data)


@pytest.mark.parametrize("window_size", [0, -1, True, 1.5])
def test_invalid_window_size(window_size):
    with pytest.raises(ValueError): create_sliding_windows(generate_baseline(24), window_size)


@pytest.mark.parametrize("start", [-1, 265, True, 1.5])
def test_invalid_spike_start(start):
    with pytest.raises(ValueError): inject_cpu_spike(generate_baseline(288), start)
