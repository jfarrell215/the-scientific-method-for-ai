"""Deterministic evaluation grouped by model name, version, and type."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from research_lab.analysis_schemas import MatchResult, ModelEvaluation
from research_lab.exceptions import ValidationError
from research_lab.metrics import (
    classification_metrics,
    numeric_metrics,
    probability_metrics,
)
from research_lab.schemas import SUPPORTED_PREDICTION_TYPES, PredictionRecord
from research_lab.validation import validate_prediction_record


def evaluate_model_versions(match_result: MatchResult) -> tuple[ModelEvaluation, ...]:
    """Evaluate every distinct model/version/type group in a match result.

    Empty match results return an empty tuple. Incompatible prediction types are
    never combined because the grouping key includes ``prediction_type``.
    """

    groups: dict[tuple[str, str, str], list[PredictionRecord]] = defaultdict(list)
    for record in (
        *match_result.evaluated_predictions,
        *match_result.pending_predictions,
    ):
        groups[(record.model_name, record.model_version, record.prediction_type)].append(
            record
        )
    return tuple(
        evaluate_prediction_group(
            records,
            model_name=model_name,
            model_version=model_version,
            prediction_type=prediction_type,
        )
        for (model_name, model_version, prediction_type), records in sorted(groups.items())
    )


def evaluate_prediction_group(
    records: Iterable[PredictionRecord],
    *,
    model_name: str,
    model_version: str,
    prediction_type: str,
) -> ModelEvaluation:
    """Evaluate one explicitly identified group, including an empty group."""

    if prediction_type not in SUPPORTED_PREDICTION_TYPES:
        raise ValidationError(f"Unsupported prediction_type: {prediction_type}")
    validated: list[PredictionRecord] = []
    for raw_record in records:
        record = validate_prediction_record(raw_record)
        actual_key = (record.model_name, record.model_version, record.prediction_type)
        expected_key = (model_name, model_version, prediction_type)
        if actual_key != expected_key:
            raise ValidationError(
                f"Evaluation group expected {expected_key!r} but received {actual_key!r}."
            )
        validated.append(record)

    validated.sort(key=lambda record: (record.event_id, record.prediction_id))

    total_evaluated = sum(record.actual_value is not None for record in validated)
    total_predictions = len(validated)
    warnings = (
        ("No evaluated predictions are available for this group.",)
        if total_evaluated == 0
        else ()
    )
    return ModelEvaluation(
        model_name=model_name,
        model_version=model_version,
        prediction_type=prediction_type,
        total_predictions=total_predictions,
        total_evaluated=total_evaluated,
        total_pending=total_predictions - total_evaluated,
        metrics=_metrics(validated, prediction_type),
        warnings=warnings,
    )


def _metrics(
    records: list[PredictionRecord],
    prediction_type: str,
) -> dict[str, float | None]:
    if prediction_type in {"binary", "classification"}:
        result = classification_metrics(records)
        return {
            "accuracy": result.accuracy,
            "correct": float(result.correct),
            "incorrect": float(result.incorrect),
        }
    if prediction_type == "probability":
        result = probability_metrics(records)
        return {
            "average_predicted_probability": result.average_predicted_probability,
            "brier_score": result.brier_score,
            "observed_positive_rate": result.observed_positive_rate,
        }
    result = numeric_metrics(records)
    return {
        "mean_absolute_error": result.mean_absolute_error,
        "mean_squared_error": result.mean_squared_error,
        "root_mean_squared_error": result.root_mean_squared_error,
    }
