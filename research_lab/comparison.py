"""Conservative deterministic model-version comparison rules."""

from __future__ import annotations

from research_lab._comparison_rules import (
    MINIMUM_SHARED_EVENTS,
    calculate_metric_changes,
    classify_metric_changes,
    comparison_findings,
    comparison_limitations,
    comparison_warnings,
    validate_minimum_shared_events,
)
from research_lab.analysis_schemas import MatchResult, VersionComparison
from research_lab.evaluation import evaluate_prediction_group
from research_lab.exceptions import ComparisonError
from research_lab.schemas import PredictionRecord


def compare_model_versions(
    match_result: MatchResult,
    *,
    model_name: str,
    baseline_version: str,
    candidate_version: str,
    prediction_type: str,
    minimum_shared_events: int = MINIMUM_SHARED_EVENTS,
) -> VersionComparison:
    """Compare all evaluated coverage and the controlled shared-event subset."""

    if baseline_version == candidate_version:
        raise ComparisonError("Baseline and candidate versions must differ.")
    try:
        minimum_shared_events = validate_minimum_shared_events(
            minimum_shared_events
        )
    except ValueError as exc:
        raise ComparisonError(str(exc)) from exc
    all_records = (
        *match_result.evaluated_predictions,
        *match_result.pending_predictions,
    )
    baseline_records = _select(
        all_records,
        model_name,
        baseline_version,
        prediction_type,
    )
    candidate_records = _select(
        all_records,
        model_name,
        candidate_version,
        prediction_type,
    )
    if not baseline_records:
        raise ComparisonError(
            f"No predictions found for baseline version {baseline_version!r}."
        )
    if not candidate_records:
        raise ComparisonError(
            f"No predictions found for candidate version {candidate_version!r}."
        )

    baseline_evaluation = evaluate_prediction_group(
        baseline_records,
        model_name=model_name,
        model_version=baseline_version,
        prediction_type=prediction_type,
    )
    candidate_evaluation = evaluate_prediction_group(
        candidate_records,
        model_name=model_name,
        model_version=candidate_version,
        prediction_type=prediction_type,
    )

    baseline_by_event = _evaluated_by_event(baseline_records, "baseline")
    candidate_by_event = _evaluated_by_event(candidate_records, "candidate")
    baseline_events = set(baseline_by_event)
    candidate_events = set(candidate_by_event)
    shared_events = baseline_events & candidate_events
    baseline_only = baseline_events - candidate_events
    candidate_only = candidate_events - baseline_events
    shared_event_ids = sorted(shared_events)
    shared_baseline_records = [baseline_by_event[event_id] for event_id in shared_event_ids]
    shared_candidate_records = [candidate_by_event[event_id] for event_id in shared_event_ids]
    shared_baseline_evaluation = evaluate_prediction_group(
        shared_baseline_records,
        model_name=model_name,
        model_version=baseline_version,
        prediction_type=prediction_type,
    )
    shared_candidate_evaluation = evaluate_prediction_group(
        shared_candidate_records,
        model_name=model_name,
        model_version=candidate_version,
        prediction_type=prediction_type,
    )

    try:
        changes, absolute_changes = calculate_metric_changes(
            shared_baseline_evaluation.metrics,
            shared_candidate_evaluation.metrics,
            prediction_type,
        )
    except ValueError as exc:
        raise ComparisonError(str(exc)) from exc
    classification = classify_metric_changes(
        prediction_type=prediction_type,
        shared_event_count=len(shared_events),
        minimum_shared_events=minimum_shared_events,
        metric_changes=changes,
    )
    warnings = comparison_warnings(
        baseline_evaluated=baseline_evaluation.total_evaluated,
        candidate_evaluated=candidate_evaluation.total_evaluated,
        baseline_only_count=len(baseline_only),
        candidate_only_count=len(candidate_only),
    )
    limitations = comparison_limitations(
        shared_event_count=len(shared_events),
        minimum_shared_events=minimum_shared_events,
        warnings=warnings,
    )
    findings = comparison_findings(
        prediction_type=prediction_type,
        shared_event_count=len(shared_events),
        minimum_shared_events=minimum_shared_events,
        metric_changes=changes,
        baseline_only_count=len(baseline_only),
        candidate_only_count=len(candidate_only),
        baseline_evaluated=baseline_evaluation.total_evaluated,
        candidate_evaluated=candidate_evaluation.total_evaluated,
    )

    return VersionComparison(
        model_name=model_name,
        prediction_type=prediction_type,
        baseline_version=baseline_version,
        candidate_version=candidate_version,
        baseline_evaluation=baseline_evaluation,
        candidate_evaluation=candidate_evaluation,
        shared_baseline_evaluation=shared_baseline_evaluation,
        shared_candidate_evaluation=shared_candidate_evaluation,
        shared_event_count=len(shared_events),
        baseline_only_event_count=len(baseline_only),
        candidate_only_event_count=len(candidate_only),
        metric_changes=changes,
        absolute_metric_changes=absolute_changes,
        classification=classification,
        findings=findings,
        warnings=warnings,
        limitations=limitations,
        minimum_shared_events=minimum_shared_events,
    )


def _select(
    records: tuple[PredictionRecord, ...],
    model_name: str,
    model_version: str,
    prediction_type: str,
) -> list[PredictionRecord]:
    return sorted(
        (
            record
            for record in records
            if record.model_name == model_name
            and record.model_version == model_version
            and record.prediction_type == prediction_type
        ),
        key=lambda record: (record.event_id, record.prediction_id),
    )


def _evaluated_by_event(
    records: list[PredictionRecord],
    label: str,
) -> dict[str, PredictionRecord]:
    output: dict[str, PredictionRecord] = {}
    for record in records:
        if record.actual_value is None:
            continue
        if record.event_id in output:
            raise ComparisonError(
                f"The {label} version has multiple evaluated predictions for event_id "
                f"{record.event_id!r}."
            )
        output[record.event_id] = record
    return output
