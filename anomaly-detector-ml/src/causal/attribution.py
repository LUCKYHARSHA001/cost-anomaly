"""Conservative DoWhy analysis of recent-commit exposure.

This estimates a population ATE, NOT the causal effect of an individual SHA.
An attributed_commit is only a unique candidate supported under the DAG and
linear-model assumptions; it is not proof. No calibrated probability of a
commit being causal is available, so causal_confidence is always None.

Input contract:
* metric_window is a DataFrame of independent historical 30-minute episodes,
  including the latest episode to investigate. Columns: window_start,
  window_end, burn_rate_before, burn_rate_after, alb_request_count.
* Burn rates are comparable measurements at start/end in the same units.
  ALB request count is measured BEFORE window_start, over a consistent period.
* recent_git_commits contains {sha, timestamp} for the COMPLETE observation
  horizon, not just today's commits. timestamp should reflect when the code
  reached the monitored workload (Git author time alone is not deployment).
* All timestamps must be timezone-aware. Rows must be ordered and disjoint.
  Caller-supplied history_start/history_end explicitly attest log coverage.

Non-overlap does not establish independence. Serial correlation, persistent
deployment effects, unmeasured confounding, nonlinear load effects, and
selection on anomalies invalidate naive OLS/permutation inference. Supply
representative nominal AND treated independent episodes, not just alerts.
"""

from collections.abc import Mapping, Sequence
import logging
import re

import numpy as np
import pandas as pd
from dowhy import CausalModel

from src.casual.dag_definition import CONFOUNDERS, OUTCOME, TREATMENT, build_causal_graph


LOGGER = logging.getLogger(__name__)
REQUIRED_COLUMNS = (
    "window_start", "window_end", "burn_rate_before", "burn_rate_after",
    "alb_request_count",
)
ASSUMPTIONS = (
    "Complete correctly scoped deployment/commit history; pre-treatment load; "
    "independent representative episodes; no carryover/interference; no "
    "unmeasured confounding; correctly specified linear adjustment. A placebo "
    "non-rejection is a diagnostic, not confirmation of causality."
)


class AttributionError(RuntimeError):
    """Estimation failed; distinguish this from a valid non-attribution."""


def _timestamp(value, name):
    if not isinstance(value, (str, pd.Timestamp)):
        # Accept datetime objects, but never interpret integers as nanoseconds.
        from datetime import datetime
        if not isinstance(value, datetime):
            raise ValueError(f"{name} must be a timezone-aware timestamp.")
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {name} timestamp.") from exc
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError(f"{name} must be non-null and timezone-aware.")
    return stamp.tz_convert("UTC")


def _scalar(value, name, probability=False):
    array = np.asarray(value, dtype=float)
    if array.size != 1 or not np.isfinite(array).all():
        raise AttributionError(f"DoWhy returned an invalid {name}.")
    result = float(array.reshape(-1)[0])
    if probability and not 0 <= result <= 1:
        raise AttributionError(f"DoWhy returned an invalid {name} probability.")
    return result


def _prepare(metric_window, commits, history_start, history_end):
    if not isinstance(metric_window, pd.DataFrame):
        raise ValueError("metric_window must be a pandas DataFrame.")
    if not metric_window.columns.is_unique or not set(REQUIRED_COLUMNS) <= set(metric_window.columns):
        raise ValueError(f"Unique required columns are {REQUIRED_COLUMNS}.")
    if not 1 <= len(metric_window) <= 50000:
        raise ValueError("Supply between 1 and 50000 historical episodes.")
    frame = metric_window.loc[:, REQUIRED_COLUMNS].copy().reset_index(drop=True)
    for column in ("window_start", "window_end"):
        frame[column] = pd.DatetimeIndex([_timestamp(v, column) for v in frame[column]])
    start, end = frame.window_start, frame.window_end
    if not start.is_monotonic_increasing or start.duplicated().any():
        raise ValueError("Episodes must be ordered with unique start timestamps.")
    if not ((end - start) == pd.Timedelta(minutes=30)).all():
        raise ValueError("Every episode must span exactly 30 minutes.")
    if len(frame) > 1 and (start.iloc[1:].array < end.iloc[:-1].array).any():
        raise ValueError("Episodes must not overlap.")
    coverage_start = _timestamp(history_start, "history_start")
    coverage_end = _timestamp(history_end, "history_end")
    if coverage_start > start.iloc[0] or coverage_end < end.iloc[-1]:
        raise ValueError("Commit history coverage must include every episode.")
    for column in REQUIRED_COLUMNS[2:]:
        if not pd.api.types.is_numeric_dtype(frame[column]) or pd.api.types.is_bool_dtype(frame[column]):
            raise ValueError(f"{column} must be numeric, not boolean.")
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{column} must be finite and nonnegative.")
        frame[column] = values
    if not isinstance(commits, Sequence) or isinstance(commits, (str, bytes)) or len(commits) > 50000:
        raise ValueError("recent_git_commits must be a sequence of at most 50000 records.")
    events = []
    seen = set()
    for commit in commits:
        if not isinstance(commit, Mapping) or not {"sha", "timestamp"} <= commit.keys():
            raise ValueError("Each commit needs sha and timestamp.")
        sha = commit["sha"]
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{7,40}", sha):
            raise ValueError("sha must be a 7-to-40-character hexadecimal identifier.")
        sha = sha.lower()
        if sha in seen:
            raise ValueError("Duplicate SHA records are ambiguous; supply unique deployment episodes.")
        seen.add(sha)
        stamp = _timestamp(commit["timestamp"], "commit")
        if not coverage_start <= stamp <= coverage_end:
            raise ValueError("Commit timestamp is outside the declared history coverage.")
        events.append((stamp.value, sha))
    events.sort()
    event_times = np.array([event[0] for event in events], dtype=np.int64)
    # (start, end]: an event at the baseline measurement is excluded to avoid
    # treating a potentially post-deployment baseline as pre-treatment.
    starts = np.array([stamp.value for stamp in start], dtype=np.int64)
    ends = np.array([stamp.value for stamp in end], dtype=np.int64)
    left = np.searchsorted(event_times, starts, side="right")
    right = np.searchsorted(event_times, ends, side="right")
    counts = right - left
    candidates = [sha for _, sha in events[left[-1]:right[-1]]]
    frame[TREATMENT] = (counts > 0).astype(int)
    frame[OUTCOME] = frame.burn_rate_after - frame.burn_rate_before
    hour = start.dt.hour + start.dt.minute / 60 + start.dt.second / 3600
    angle = 2 * np.pi * hour / 24
    frame["time_of_day_sin"] = np.sin(angle)
    frame["time_of_day_cos"] = np.cos(angle)
    return frame, counts, candidates


def attribute_commit(
    metric_window, recent_git_commits, *, history_start, history_end,
    num_simulations=200, random_state=42,
):
    """Return a JSON-safe candidate decision and auditable DoWhy diagnostics.

    At least 100 independent episodes, 30 per arm, are required (guardrails,
    not a power guarantee). Latest episode is held out of ATE estimation.
    Requires positive latest delta, positive ATE, p < .05, positive 95% CI,
    and a placebo result not significantly different from zero (p >= .05).
    Multiple commits in an episode are not individually identifiable here.

    causal_confidence is None: neither 1-p nor the placebo p-value is a causal
    probability. status='supported_candidate' is conditional exposure-level
    evidence only. Invalid inputs raise ValueError; backend failures raise
    AttributionError. No artifacts, global RNG seeds, or input data are changed.
    """
    if isinstance(num_simulations, bool) or not isinstance(num_simulations, int) or not 100 <= num_simulations <= 2000:
        raise ValueError("num_simulations must be an integer from 100 to 2000.")
    if isinstance(random_state, bool) or not isinstance(random_state, int) or not 0 <= random_state < 2**32:
        raise ValueError("random_state must be a 32-bit unsigned integer.")
    frame, counts, candidates = _prepare(metric_window, recent_git_commits, history_start, history_end)
    data = frame.iloc[:-1].copy()  # Do not fit the event being investigated.
    result = {
        "attributed_commit": None, "causal_confidence": None,
        "status": "not_attributed", "reason": None,
        "attribution_scope": "recent_commit_exposure_ate_not_individual_commit_effect",
        "candidate_commits": candidates,
        "n_observations": len(data),
        "n_treated": int(data[TREATMENT].sum()),
        "n_control": int((data[TREATMENT] == 0).sum()),
        "ate": None, "p_value": None, "confidence_level": .95,
        "confidence_interval": None, "placebo_effect": None,
        "placebo_p_value": None, "refutation_passed": False,
        "assumptions": ASSUMPTIONS,
    }

    def abstain(reason):
        result["reason"] = reason
        return result

    if not candidates:
        return abstain("no_recent_commit")
    if len(candidates) != 1:
        return abstain("ambiguous_recent_commits")
    if frame[OUTCOME].iloc[-1] <= 0:
        return abstain("no_positive_burn_rate_change")
    if (counts[:-1] > 1).any():
        return abstain("multiple_commits_in_historical_episode")
    if len(data) < 100 or min(result["n_treated"], result["n_control"]) < 30:
        return abstain("insufficient_treatment_control_data")
    # Basic overlap and rank screens; not a proof of causal positivity.
    for column in CONFOUNDERS:
        groups = [data.loc[data[TREATMENT] == arm, column] for arm in (0, 1)]
        low = max(group.min() for group in groups)
        high = min(group.max() for group in groups)
        if high <= low or any(group.between(low, high).mean() < .8 for group in groups):
            return abstain("insufficient_confounder_overlap")
    features = data[[TREATMENT, *CONFOUNDERS]].to_numpy(dtype=float)
    scales = features.std(axis=0)
    if (scales == 0).any():
        return abstain("singular_adjustment_design")
    design = np.column_stack((np.ones(len(data)), (features - features.mean(axis=0)) / scales))
    if np.linalg.matrix_rank(design) != design.shape[1] or np.linalg.cond(design) > 1e8:
        return abstain("singular_adjustment_design")
    try:
        model = CausalModel(
            data=data[[TREATMENT, OUTCOME, *CONFOUNDERS]],
            treatment=TREATMENT, outcome=OUTCOME, graph=build_causal_graph(),
        )
        estimand = model.identify_effect(proceed_when_unidentifiable=False)
        if not estimand.estimands.get("backdoor"):
            return abstain("effect_not_identifiable")
        estimate = model.estimate_effect(
            estimand, method_name="backdoor.linear_regression",
            control_value=0, treatment_value=1, target_units="ate",
            test_significance=True, confidence_intervals=True,
        )
        result["ate"] = _scalar(estimate.value, "ATE")
        result["p_value"] = _scalar(estimate.test_stat_significance()["p_value"], "p-value", True)
        interval = np.asarray(estimate.get_confidence_intervals(confidence_level=.95), dtype=float)
        if interval.size != 2 or not np.isfinite(interval).all():
            raise AttributionError("DoWhy returned an invalid confidence interval.")
        result["confidence_interval"] = interval.reshape(-1).tolist()
        if result["confidence_interval"][0] > result["confidence_interval"][1]:
            raise AttributionError("DoWhy returned a reversed confidence interval.")
        if result["ate"] <= 0 or result["p_value"] >= .05 or result["confidence_interval"][0] <= 0:
            return abstain("no_significant_positive_effect")
        refutation = model.refute_estimate(
            estimand, estimate, method_name="placebo_treatment_refuter",
            placebo_type="permute", num_simulations=num_simulations,
            random_state=np.random.RandomState(random_state), n_jobs=1,
            show_progress_bar=False,
        )
        result["placebo_effect"] = _scalar(refutation.new_effect, "placebo effect")
        result["placebo_p_value"] = _scalar(refutation.refutation_result["p_value"], "placebo p-value", True)
        result["refutation_passed"] = result["placebo_p_value"] >= .05
        if not result["refutation_passed"]:
            return abstain("placebo_refutation_failed")
    except AttributionError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, RuntimeError, np.linalg.LinAlgError) as exc:
        LOGGER.exception("DoWhy attribution failed; no candidate was attributed.")
        raise AttributionError("Causal estimation failed; inspect the chained exception.") from exc
    result.update(attributed_commit=candidates[0], status="supported_candidate", reason="significant_exposure_ate_and_placebo_non_rejection")
    return result
