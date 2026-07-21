"""Central deterministic rules for model-version comparisons."""

from __future__ import annotations

from collections.abc import Mapping
from math import isclose
from typing import Any

from research_lab.exceptions import ValidationError


MINIMUM_SHARED_EVENTS = 5
METRIC_CHANGE_TOLERANCE = 1e-12
METRIC_EQUALITY_TOLERANCE = 1e-15

NO_EVALUATED_WARNING = "No evaluated predictions are available for this group."
UNEQUAL_SAMPLE_WARNING = (
    "All-available evaluations have unequal sample sizes and are not a "
    "controlled comparison."
)
COVERAGE_WARNING = (
    "Evaluated event coverage differs between baseline and candidate versions."
)

EVALUATION_METRICS = {
    "binary": frozenset({"accuracy", "correct", "incorrect"}),
    "classification": frozenset({"accuracy", "correct", "incorrect"}),
    "probability": frozenset(
        {"average_predicted_probability", "brier_score", "observed_positive_rate"}
    ),
    "numeric": frozenset(
        {
            "mean_absolute_error",
            "mean_squared_error",
            "root_mean_squared_error",
        }
    ),
}

# Direction is +1 when higher is better and -1 when lower is better.
PERFORMANCE_METRICS = {
    "binary": {"accuracy": 1},
    "classification": {"accuracy": 1},
    "probability": {"brier_score": -1},
    "numeric": {
        "mean_absolute_error": -1,
        "mean_squared_error": -1,
        "root_mean_squared_error": -1,
    },
}


def validate_minimum_shared_events(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValidationError("minimum_shared_events must be a positive integer.")
    return value


def calculate_metric_changes(
    baseline_metrics: Mapping[str, float | None],
    candidate_metrics: Mapping[str, float | None],
    prediction_type: str,
) -> tuple[dict[str, float | None], dict[str, float | None]]:
    directions = PERFORMANCE_METRICS.get(prediction_type)
    if directions is None:
        raise ValidationError(f"Unsupported prediction_type: {prediction_type!r}.")
    changes: dict[str, float | None] = {}
    absolute_changes: dict[str, float | None] = {}
    for metric_name in directions:
        baseline_value = baseline_metrics.get(metric_name)
        candidate_value = candidate_metrics.get(metric_name)
        if baseline_value is None or candidate_value is None:
            changes[metric_name] = None
            absolute_changes[metric_name] = None
            continue
        change = candidate_value - baseline_value
        changes[metric_name] = change
        absolute_changes[metric_name] = abs(change)
    return changes, absolute_changes


def classify_metric_changes(
    *,
    prediction_type: str,
    shared_event_count: int,
    minimum_shared_events: int,
    metric_changes: Mapping[str, float | None],
) -> str:
    validate_minimum_shared_events(minimum_shared_events)
    directions = PERFORMANCE_METRICS.get(prediction_type)
    if directions is None:
        raise ValidationError(f"Unsupported prediction_type: {prediction_type!r}.")
    directional_changes: list[int] = []
    for metric_name, direction in directions.items():
        change = metric_changes.get(metric_name)
        if change is None:
            continue
        directional = change * direction
        directional_changes.append(
            1
            if directional > METRIC_CHANGE_TOLERANCE
            else -1
            if directional < -METRIC_CHANGE_TOLERANCE
            else 0
        )
    if shared_event_count < minimum_shared_events or not directional_changes:
        return "insufficient shared evidence"
    states = set(directional_changes)
    if states == {0}:
        return "unchanged"
    if states <= {0, 1}:
        return "improved"
    if states <= {-1, 0}:
        return "regressed"
    return "mixed"


def comparison_warnings(
    *,
    baseline_evaluated: int,
    candidate_evaluated: int,
    baseline_only_count: int,
    candidate_only_count: int,
) -> tuple[str, ...]:
    warnings: list[str] = []
    if baseline_evaluated != candidate_evaluated:
        warnings.append(UNEQUAL_SAMPLE_WARNING)
    if baseline_only_count or candidate_only_count:
        warnings.append(COVERAGE_WARNING)
    return tuple(warnings)


def matching_warnings(
    *,
    pending_predictions: int,
    orphan_outcomes: int,
) -> tuple[str, ...]:
    warnings: list[str] = []
    if pending_predictions:
        warnings.append(
            f"{pending_predictions} predictions have no authoritative outcome yet."
        )
    if orphan_outcomes:
        warnings.append(
            f"{orphan_outcomes} authoritative outcomes have no matching prediction."
        )
    return tuple(warnings)


def comparison_limitations(
    *,
    shared_event_count: int,
    minimum_shared_events: int,
    warnings: tuple[str, ...],
) -> tuple[str, ...]:
    limitations = [
        "Metrics are descriptive; no statistical significance calculation was performed.",
        "The comparison identifies association only and does not establish causation.",
    ]
    if warnings:
        limitations.append(
            "All-available results may reflect coverage differences; use shared-event "
            "metrics for the closest controlled comparison."
        )
    if shared_event_count < minimum_shared_events:
        limitations.append(
            f"Only {shared_event_count} shared evaluated events are available; at least "
            f"{minimum_shared_events} are required for a directional conclusion."
        )
    return tuple(limitations)


def comparison_findings(
    *,
    prediction_type: str,
    shared_event_count: int,
    minimum_shared_events: int,
    metric_changes: Mapping[str, float | None],
    baseline_only_count: int,
    candidate_only_count: int,
    baseline_evaluated: int,
    candidate_evaluated: int,
) -> tuple[str, ...]:
    directions = PERFORMANCE_METRICS[prediction_type]
    findings = [
        f"Baseline evaluated {baseline_evaluated} predictions; candidate evaluated "
        f"{candidate_evaluated} predictions."
    ]
    if shared_event_count == 0:
        findings.append("No shared evaluated events are available for direct comparison.")
    else:
        for metric_name, direction in directions.items():
            change = metric_changes.get(metric_name)
            if change is None:
                continue
            directional = change * direction
            metric_label = metric_name.replace("_", " ")
            if abs(directional) <= METRIC_CHANGE_TOLERANCE:
                findings.append(
                    f"Shared-event {metric_label} was unchanged on "
                    f"{shared_event_count} events."
                )
            else:
                result = "improved" if directional > 0 else "worsened"
                findings.append(
                    f"Candidate {metric_label} {result} by {abs(change):.6g} on "
                    f"{shared_event_count} shared events."
                )
    if candidate_only_count:
        findings.append(
            f"Candidate evaluated {candidate_only_count} events not covered by baseline."
        )
    if baseline_only_count:
        findings.append(
            f"Baseline evaluated {baseline_only_count} events not covered by candidate."
        )
    if shared_event_count < minimum_shared_events:
        findings.append(
            "The shared sample is too small for a directional conclusion under the "
            f"configured minimum of {minimum_shared_events} events."
        )
    return tuple(findings)


def metric_mappings_equal(
    actual: Mapping[str, float | None],
    expected: Mapping[str, float | None],
) -> bool:
    if set(actual) != set(expected):
        return False
    for key, expected_value in expected.items():
        actual_value = actual[key]
        if actual_value is None or expected_value is None:
            if actual_value is not expected_value:
                return False
            continue
        if not isclose(
            actual_value,
            expected_value,
            rel_tol=0.0,
            abs_tol=METRIC_EQUALITY_TOLERANCE,
        ):
            return False
    return True
