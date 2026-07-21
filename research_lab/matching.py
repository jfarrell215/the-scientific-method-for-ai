"""Deterministic event-identity matching for predictions and outcomes."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from research_lab._comparison_rules import matching_warnings
from research_lab.analysis_schemas import (
    MatchResult,
    OutcomeDataset,
    PredictionDataset,
)
from research_lab.exceptions import (
    ConflictingOutcomeError,
    ConflictingPredictionError,
    DuplicateOutcomeError,
    DuplicatePredictionError,
    MatchingError,
    ValidationError,
)
from research_lab.schemas import OutcomeRecord, PredictionRecord
from research_lab.validation import validate_outcome_record, validate_prediction_record


def match_predictions_to_outcomes(
    predictions: PredictionDataset | Iterable[PredictionRecord],
    outcomes: OutcomeDataset | Iterable[OutcomeRecord],
) -> MatchResult:
    """Match predictions to one authoritative outcome per ``event_id``.

    The output is sorted by stable identifiers, so equivalent input sets produce
    equal results regardless of row order.
    """

    prediction_records = _validated_predictions(
        predictions.records if isinstance(predictions, PredictionDataset) else predictions
    )
    outcome_records = _validated_outcomes(
        outcomes.records if isinstance(outcomes, OutcomeDataset) else outcomes
    )
    outcome_by_event = {record.event_id: record for record in outcome_records}
    prediction_event_ids = {record.event_id for record in prediction_records}

    evaluated: list[PredictionRecord] = []
    pending: list[PredictionRecord] = []
    matched_event_ids: set[str] = set()
    for prediction in prediction_records:
        outcome = outcome_by_event.get(prediction.event_id)
        if outcome is None:
            pending.append(prediction)
            continue
        if outcome.outcome_timestamp < prediction.prediction_timestamp:
            raise MatchingError(
                f"Outcome {outcome.outcome_id!r} predates prediction "
                f"{prediction.prediction_id!r}."
            )
        try:
            matched = validate_prediction_record(
                replace(
                    prediction,
                    actual_value=outcome.actual_value,
                    outcome_timestamp=outcome.outcome_timestamp,
                )
            )
        except ValidationError as exc:
            raise MatchingError(
                f"Outcome {outcome.outcome_id!r} is incompatible with prediction "
                f"{prediction.prediction_id!r}: {exc}"
            ) from exc
        evaluated.append(matched)
        matched_event_ids.add(outcome.event_id)

    matched_outcomes = [
        record for record in outcome_records if record.event_id in matched_event_ids
    ]
    orphan_outcomes = [
        record for record in outcome_records if record.event_id not in prediction_event_ids
    ]
    warnings = matching_warnings(
        pending_predictions=len(pending),
        orphan_outcomes=len(orphan_outcomes),
    )

    return MatchResult(
        evaluated_predictions=tuple(sorted(evaluated, key=_prediction_sort_key)),
        pending_predictions=tuple(sorted(pending, key=_prediction_sort_key)),
        matched_outcomes=tuple(sorted(matched_outcomes, key=_outcome_sort_key)),
        orphan_outcomes=tuple(sorted(orphan_outcomes, key=_outcome_sort_key)),
        integrity_warnings=warnings,
    )


def _validated_predictions(
    records: Iterable[PredictionRecord],
) -> tuple[PredictionRecord, ...]:
    output: list[PredictionRecord] = []
    by_id: dict[str, PredictionRecord] = {}
    for raw_record in records:
        record = validate_prediction_record(raw_record)
        if record.actual_value is not None or record.outcome_timestamp is not None:
            raise MatchingError(
                f"Prediction {record.prediction_id!r} is already evaluated; matcher input "
                "must contain prediction-only records."
            )
        previous = by_id.get(record.prediction_id)
        if previous is not None:
            if previous == record:
                raise DuplicatePredictionError(
                    f"Duplicate prediction_id in matching input: {record.prediction_id!r}."
                )
            raise ConflictingPredictionError(
                f"Conflicting prediction_id in matching input: {record.prediction_id!r}."
            )
        by_id[record.prediction_id] = record
        output.append(record)
    return tuple(sorted(output, key=_prediction_sort_key))


def _validated_outcomes(records: Iterable[OutcomeRecord]) -> tuple[OutcomeRecord, ...]:
    output: list[OutcomeRecord] = []
    by_id: dict[str, OutcomeRecord] = {}
    by_event: dict[str, OutcomeRecord] = {}
    for raw_record in records:
        record = validate_outcome_record(raw_record)
        previous_id = by_id.get(record.outcome_id)
        if previous_id is not None:
            if previous_id == record:
                raise DuplicateOutcomeError(
                    f"Duplicate outcome_id in matching input: {record.outcome_id!r}."
                )
            raise ConflictingOutcomeError(
                f"Conflicting outcome_id in matching input: {record.outcome_id!r}."
            )
        previous_event = by_event.get(record.event_id)
        if previous_event is not None:
            if _authoritative_content(previous_event) == _authoritative_content(record):
                raise DuplicateOutcomeError(
                    f"Duplicate authoritative outcome for event_id {record.event_id!r}."
                )
            raise ConflictingOutcomeError(
                f"Conflicting authoritative outcomes for event_id {record.event_id!r}."
            )
        by_id[record.outcome_id] = record
        by_event[record.event_id] = record
        output.append(record)
    return tuple(sorted(output, key=_outcome_sort_key))


def _authoritative_content(record: OutcomeRecord) -> tuple[Any, ...]:
    return (
        record.event_id,
        record.actual_value,
        record.outcome_timestamp,
        dict(record.metadata),
    )


def _prediction_sort_key(record: PredictionRecord) -> tuple[str, ...]:
    return (
        record.event_id,
        record.model_name,
        record.model_version,
        record.prediction_type,
        record.prediction_id,
    )


def _outcome_sort_key(record: OutcomeRecord) -> tuple[str, str]:
    return (record.event_id, record.outcome_id)
