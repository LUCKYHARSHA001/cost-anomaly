"""Strict API contracts. All metrics use the synthetic Phase 1 units."""

from datetime import timedelta
import math
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, BeforeValidator, ConfigDict, Field, model_validator


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a JSON number, not a boolean or numeric string.")
    return value


def _timestamp(value):
    # JSON timestamps must be ISO strings, never Unix numeric timestamps.
    from datetime import datetime
    if not isinstance(value, (str, datetime)):
        raise ValueError("Expected a timezone-aware ISO timestamp.")
    return value


Number = Annotated[float, BeforeValidator(_number), Field(allow_inf_nan=False)]
Nonnegative = Annotated[Number, Field(ge=0, le=1e9)]
Probability = Annotated[Number, Field(ge=0, le=1)]
Timestamp = Annotated[AwareDatetime, BeforeValidator(_timestamp)]
Category = Literal["COMPUTE_RUNAWAY", "DATA_EGRESS", "STORAGE_ACCUMULATION"]


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class MetricReading(APIModel):
    cpu_percent: Annotated[Number, Field(ge=0, le=100)]
    network_out_mb: Nonnegative
    disk_io_mb: Nonnegative
    burn_rate: Nonnegative


class DetectionRequest(APIModel):
    """Twelve contiguous five-minute readings; raw values, not scaled values."""
    window_start: Timestamp
    window: Annotated[list[MetricReading], Field(min_length=12, max_length=12)]
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "window_start": "2026-01-01T00:00:00Z",
        "window": [{"cpu_percent": 95., "network_out_mb": 100., "disk_io_mb": 60., "burn_rate": .2302} for _ in range(12)],
    }]})


class FeatureBreakdown(APIModel):
    cpu_error: Nonnegative
    network_out_error: Nonnegative
    disk_io_error: Nonnegative
    burn_rate_error: Nonnegative


class DetectionResponse(APIModel):
    is_anomaly: bool
    mse: Annotated[Number, Field(ge=0)]
    reconstruction_mse: Annotated[Number, Field(ge=0)]
    threshold: Annotated[Number, Field(ge=0)]
    feature_breakdown: FeatureBreakdown
    window_start: Timestamp
    last_sample_at: Timestamp
    artifact_version: str
    model_scope: Literal["synthetic_nominal_reconstruction"] = "synthetic_nominal_reconstruction"

    @model_validator(mode="after")
    def reconstruction_errors(self):
        breakdown_average = sum(self.feature_breakdown.model_dump().values()) / 4
        if not math.isclose(self.mse, self.reconstruction_mse, rel_tol=1e-7, abs_tol=1e-12):
            raise ValueError("mse and reconstruction_mse must match.")
        if not math.isclose(self.reconstruction_mse, breakdown_average, rel_tol=1e-6, abs_tol=1e-10):
            raise ValueError("Feature errors must average to reconstruction_mse.")
        return self


class MetricDeltas(APIModel):
    cpu_delta: Annotated[Number, Field(ge=-100, le=100)]
    network_out_delta: Annotated[Number, Field(ge=-1e9, le=1e9)]
    disk_io_delta: Annotated[Number, Field(ge=-1e9, le=1e9)]
    burn_rate_delta: Annotated[Number, Field(gt=1e-6, le=1e9)]


class CausalEpisode(APIModel):
    window_start: Timestamp
    window_end: Timestamp
    burn_rate_before: Nonnegative
    burn_rate_after: Nonnegative
    alb_request_count: Nonnegative = Field(description="Pre-treatment request count over a consistent observation period.")

    @model_validator(mode="after")
    def duration(self):
        if self.window_end - self.window_start != timedelta(minutes=30):
            raise ValueError("Every causal episode must be exactly 30 minutes.")
        return self


class GitCommit(APIModel):
    sha: Annotated[str, Field(strict=True, pattern=r"^[0-9a-fA-F]{7,40}$")]
    timestamp: Timestamp = Field(description="Time deployed to this workload; author time alone is insufficient.")


class AttributionRequest(APIModel):
    """Independent historical episodes including the latest incident, not alert-only data.

    Commit history must cover all episodes. Deltas describe the latest incident
    in raw Phase 1 units. Same workload/units throughout. Classification is a
    signature suggestion, not evidence of individual-commit causation.
    """
    metric_window: Annotated[list[CausalEpisode], Field(min_length=1, max_length=2000)]
    recent_git_commits: Annotated[list[GitCommit], Field(max_length=2000)]
    history_start: Timestamp
    history_end: Timestamp
    metric_deltas: MetricDeltas
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "metric_window": [{"window_start": "2026-01-01T00:00:00Z", "window_end": "2026-01-01T00:30:00Z", "burn_rate_before": .2, "burn_rate_after": .255, "alb_request_count": 200}],
        "recent_git_commits": [{"sha": "a8f1b2c", "timestamp": "2026-01-01T00:10:00Z"}],
        "history_start": "2026-01-01T00:00:00Z", "history_end": "2026-01-01T00:30:00Z",
        "metric_deltas": {"cpu_delta": 50., "network_out_delta": 2., "disk_io_delta": 0., "burn_rate_delta": .055},
    }]})

    @model_validator(mode="after")
    def episode_contract(self):
        episodes = self.metric_window
        if self.history_start > episodes[0].window_start or self.history_end < episodes[-1].window_end:
            raise ValueError("Declared commit history must cover all episodes.")
        if any(b.window_start < a.window_end for a, b in zip(episodes, episodes[1:])):
            raise ValueError("Episodes must be chronological and non-overlapping.")
        identifiers = [commit.sha.lower() for commit in self.recent_git_commits]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Duplicate commit identifiers are not accepted.")
        if any(not self.history_start <= c.timestamp <= self.history_end for c in self.recent_git_commits):
            raise ValueError("Commit timestamps must lie in the declared history coverage.")
        change = episodes[-1].burn_rate_after - episodes[-1].burn_rate_before
        if not math.isclose(change, self.metric_deltas.burn_rate_delta, rel_tol=1e-8, abs_tol=1e-10):
            raise ValueError("Cost delta must match the latest episode's after-minus-before burn rate.")
        return self


class CausalEvidence(APIModel):
    attributed_commit: str | None
    causal_confidence: None
    status: Literal["not_attributed", "supported_candidate"]
    reason: str
    attribution_scope: Literal["recent_commit_exposure_ate_not_individual_commit_effect"]
    candidate_commits: list[str]
    n_observations: int
    n_treated: int
    n_control: int
    ate: Number | None
    p_value: Probability | None
    confidence_level: Probability
    confidence_interval: tuple[Number, Number] | None
    placebo_effect: Number | None
    placebo_p_value: Probability | None
    refutation_passed: bool
    assumptions: str


class AttributionResponse(APIModel):
    causal: CausalEvidence
    attributed_commit: str | None
    status: Literal["not_attributed", "supported_candidate"]
    category: Literal["COMPUTE_RUNAWAY", "DATA_EGRESS_SURGE", "STORAGE_ACCUMULATION"]
    failure_label: Category
    class_probabilities: dict[Category, Probability]
    outside_training_range: bool
    probabilities_calibrated: Literal[False]
    model_scope: Literal["synthetic_failure_signature_not_verified_root_cause"]
    artifact_version: str

    @model_validator(mode="after")
    def probabilities(self):
        expected = {"COMPUTE_RUNAWAY", "DATA_EGRESS", "STORAGE_ACCUMULATION"}
        if set(self.class_probabilities) != expected or not math.isclose(sum(self.class_probabilities.values()), 1., abs_tol=1e-6):
            raise ValueError("Expected three normalized class probabilities.")
        if self.attributed_commit != self.causal.attributed_commit or self.status != self.causal.status:
            raise ValueError("Top-level attribution fields must match causal evidence.")
        expected_category = "DATA_EGRESS_SURGE" if self.failure_label == "DATA_EGRESS" else self.failure_label
        if self.category != expected_category:
            raise ValueError("category must match failure_label, including the legacy egress name.")
        return self
