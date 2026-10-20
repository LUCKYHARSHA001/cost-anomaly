"""Regression tests for Phase 4, including real DoWhy estimation/refutation."""

import json
from unittest.mock import MagicMock, patch

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src.causal.attribution import AttributionError, _prepare, attribute_commit
from src.causal.dag_definition import CONFOUNDERS, OUTCOME, TREATMENT, build_causal_graph, causal_graph_string


def make_history(effect=4.0, n=401):
    rng = np.random.default_rng(314)
    starts = pd.date_range("2026-01-01", periods=n, freq="2h", tz="UTC")
    load = rng.uniform(100, 300, n)
    angle = 2 * np.pi * starts.hour.to_numpy() / 24
    probability = .35 + .2 * (load - 100) / 200 + .1 * np.sin(angle)
    treatment = rng.binomial(1, probability)
    treatment[-1] = 1
    delta = effect * treatment + .02 * load + .4 * np.sin(angle) + rng.normal(0, .5, n)
    data = pd.DataFrame({
        "window_start": starts, "window_end": starts + pd.Timedelta(minutes=30),
        "burn_rate_before": np.full(n, 20.), "burn_rate_after": 20 + delta,
        "alb_request_count": load,
    })
    commits = [
        {"sha": "a8f1b2c" if i == n - 1 else f"{i + 1:040x}",
         "timestamp": starts[i] + pd.Timedelta(minutes=10)}
        for i in range(n) if treatment[i]
    ]
    coverage = {"history_start": starts[0], "history_end": data.window_end.iloc[-1]}
    return data, commits, coverage


def test_dag():
    graph = build_causal_graph()
    assert nx.is_directed_acyclic_graph(graph)
    assert set(graph.edges()) == {(TREATMENT, OUTCOME)} | {
        edge for z in CONFOUNDERS for edge in ((z, TREATMENT), (z, OUTCOME))
    }
    assert causal_graph_string().startswith("digraph {")


def test_real_positive_effect_and_refutation_are_repeatable():
    data, commits, coverage = make_history()
    original = data.copy(deep=True)
    rng_before = np.random.get_state()
    result = attribute_commit(data, commits, **coverage, num_simulations=100)
    repeat = attribute_commit(data, commits, **coverage, num_simulations=100)
    assert result == repeat
    assert result["attributed_commit"] == "a8f1b2c"
    assert result["status"] == "supported_candidate"
    assert result["causal_confidence"] is None
    assert result["ate"] == pytest.approx(4, abs=.2)
    assert result["p_value"] < .05
    assert result["confidence_interval"][0] > 0
    assert result["refutation_passed"]
    assert result["n_observations"] == 400
    json.dumps(result, allow_nan=False)
    pd.testing.assert_frame_equal(data, original)
    rng_after = np.random.get_state()
    assert rng_before[0] == rng_after[0]
    np.testing.assert_array_equal(rng_before[1], rng_after[1])
    assert rng_before[2:] == rng_after[2:]


@pytest.mark.parametrize("effect", [0., -4.])
def test_real_null_or_negative_effect_is_not_attributed(effect):
    data, commits, coverage = make_history(effect)
    data.loc[data.index[-1], "burn_rate_after"] = 25.
    result = attribute_commit(data, commits, **coverage, num_simulations=100)
    assert result["attributed_commit"] is None
    assert result["reason"] == "no_significant_positive_effect"


def test_single_window_abstains():
    data, commits, coverage = make_history()
    result = attribute_commit(data.iloc[-1:], commits, **coverage)
    assert result["reason"] == "insufficient_treatment_control_data"


def test_no_recent_commit_and_ambiguity():
    data, commits, coverage = make_history()
    result = attribute_commit(data, commits[:-1], **coverage)
    assert result["reason"] == "no_recent_commit"
    commits.append({"sha": "b8f1b2c", "timestamp": data.window_end.iloc[-1]})
    assert attribute_commit(data, commits, **coverage)["reason"] == "ambiguous_recent_commits"


def test_multiple_historical_commits_abstain():
    data, commits, coverage = make_history()
    commits.append({"sha": "b8f1b2c", "timestamp": commits[0]["timestamp"]})
    assert attribute_commit(data, commits, **coverage)["reason"] == "multiple_commits_in_historical_episode"


def test_boundary_excludes_start_and_includes_end():
    data, _, coverage = make_history()
    commits = [
        {"sha": "a8f1b2c", "timestamp": data.window_start.iloc[-1]},
        {"sha": "b8f1b2c", "timestamp": data.window_end.iloc[-1]},
    ]
    _, counts, candidates = _prepare(data, commits, **coverage)
    assert counts[-1] == 1 and candidates == ["b8f1b2c"]


@pytest.mark.parametrize("invalid", ["nan", "negative", "boolean", "unordered", "overlap", "duration", "naive", "missing"])
def test_invalid_metrics_rejected(invalid):
    data, commits, coverage = make_history()
    if invalid == "nan": data.loc[0, "burn_rate_after"] = np.nan
    if invalid == "negative": data.loc[0, "alb_request_count"] = -1
    if invalid == "boolean": data["alb_request_count"] = True
    if invalid == "unordered": data = data.iloc[::-1]
    if invalid == "overlap":
        data.loc[1, "window_start"] = data.window_start.iloc[0] + pd.Timedelta(minutes=10)
        data.loc[1, "window_end"] = data.window_start.iloc[1] + pd.Timedelta(minutes=30)
    if invalid == "duration": data.loc[0, "window_end"] += pd.Timedelta(minutes=5)
    if invalid == "naive": data["window_start"] = data.window_start.dt.tz_localize(None)
    if invalid == "missing": data = data.drop(columns="alb_request_count")
    with pytest.raises(ValueError): attribute_commit(data, commits, **coverage)


def test_history_coverage_and_duplicate_sha():
    data, commits, coverage = make_history()
    with pytest.raises(ValueError):
        attribute_commit(data, commits, **{**coverage, "history_start": data.window_end.iloc[0]})
    commits.append(commits[0].copy())
    with pytest.raises(ValueError): attribute_commit(data, commits, **coverage)


def test_overlap_screen():
    data, commits, coverage = make_history()
    frame, _, _ = _prepare(data, commits, **coverage)
    data["alb_request_count"] = np.where(frame[TREATMENT], 1000., 10.)
    assert attribute_commit(data, commits, **coverage)["reason"] == "insufficient_confounder_overlap"


@pytest.mark.parametrize("kwargs", [{"num_simulations": 10}, {"num_simulations": True}, {"random_state": -1}])
def test_bad_configuration(kwargs):
    data, commits, coverage = make_history()
    with pytest.raises(ValueError): attribute_commit(data, commits, **coverage, **kwargs)


def mock_backend(p=.001, placebo_p=.5):
    model = MagicMock()
    model.identify_effect.return_value.estimands = {"backdoor": {"estimand": "test"}}
    estimate = model.estimate_effect.return_value
    estimate.value = 4.
    estimate.test_stat_significance.return_value = {"p_value": np.array([p])}
    estimate.get_confidence_intervals.return_value = np.array([[3., 5.]])
    refutation = model.refute_estimate.return_value
    refutation.new_effect = .01
    refutation.refutation_result = {"p_value": placebo_p}
    return model


def test_failed_refutation_never_attributes():
    data, commits, coverage = make_history()
    with patch("src.causal.attribution.CausalModel", return_value=mock_backend(placebo_p=.01)):
        result = attribute_commit(data, commits, **coverage)
    assert result["reason"] == "placebo_refutation_failed"
    assert result["attributed_commit"] is None


def test_p_value_boundary_and_nonfinite_backend():
    data, commits, coverage = make_history()
    model = mock_backend(p=.05)
    with patch("src.causal.attribution.CausalModel", return_value=model):
        assert attribute_commit(data, commits, **coverage)["reason"] == "no_significant_positive_effect"
    model.refute_estimate.assert_not_called()
    with patch("src.causal.attribution.CausalModel", return_value=mock_backend(p=np.nan)):
        with pytest.raises(AttributionError): attribute_commit(data, commits, **coverage)


def test_backend_failure_is_not_reported_as_no_effect():
    data, commits, coverage = make_history()
    with patch("src.causal.attribution.CausalModel", side_effect=ValueError("backend failure")):
        with pytest.raises(AttributionError): attribute_commit(data, commits, **coverage)
