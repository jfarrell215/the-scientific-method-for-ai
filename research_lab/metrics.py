"""Deterministic metric calculations for generic prediction records."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import sqrt
from typing import Any

from research_lab.exceptions import UnsupportedPredictionTypeError, ValidationError
from research_lab.schemas import PredictionRecord
from research_lab.validation import validate_prediction_record


@dataclass(frozen=True)
class ClassificationMetrics:
    """Accuracy metrics for evaluated binary or classification predictions."""

    total_evaluated: int
    correct: int
    incorrect: int
    accuracy: float | None


@dataclass(frozen=True)
class ProbabilityMetrics:
    """Brier-score metrics for evaluated probability predictions."""

    total_evaluated: int
    brier_score: float | None
    average_predicted_probability: float | None
    observed_positive_rate: float | None


@dataclass(frozen=True)
class NumericMetrics:
    """Error metrics for evaluated numeric predictions."""

    total_evaluated: int
    mean_absolute_error: float | None
    mean_squared_error: float | None
    root_mean_squared_error: float | None


def classification_metrics(
    records: Iterable[PredictionRecord | Mapping[str, Any]],
) -> ClassificationMetrics:
    """Calculate accuracy for binary and classification records.

    Records without an observed outcome are treated as pending and excluded
    from ``total_evaluated``. When no records are evaluated, counts are zero
    and ``accuracy`` is ``None``.
    """

    correct = 0
    incorrect = 0
    for record in _validated_records(records):
        if record.prediction_type not in {"binary", "classification"}:
            raise UnsupportedPredictionTypeError(
                "classification_metrics only supports binary and classification records."
            )
        if record.actual_value is None:
            continue
        if record.predicted_value == record.actual_value:
            correct += 1
        else:
            incorrect += 1

    total = correct + incorrect
    accuracy = correct / total if total else None
    return ClassificationMetrics(
        total_evaluated=total,
        correct=correct,
        incorrect=incorrect,
        accuracy=accuracy,
    )


def probability_metrics(
    records: Iterable[PredictionRecord | Mapping[str, Any]],
) -> ProbabilityMetrics:
    """Calculate Brier score and observed rate for probability records.

    Pending records are excluded. When no records are evaluated,
    ``total_evaluated`` is zero and all derived metrics are ``None``.
    """

    total = 0
    probability_sum = 0.0
    positive_sum = 0.0
    brier_sum = 0.0
    for record in _validated_records(records):
        if record.prediction_type != "probability":
            raise UnsupportedPredictionTypeError(
                "probability_metrics only supports probability records."
            )
        if record.actual_value is None:
            continue
        if record.predicted_probability is None:
            raise ValidationError(
                "Probability record is missing predicted_probability."
            )
        observed = 1.0 if record.actual_value else 0.0
        probability_sum += record.predicted_probability
        positive_sum += observed
        brier_sum += (record.predicted_probability - observed) ** 2
        total += 1

    return ProbabilityMetrics(
        total_evaluated=total,
        brier_score=brier_sum / total if total else None,
        average_predicted_probability=probability_sum / total if total else None,
        observed_positive_rate=positive_sum / total if total else None,
    )


def numeric_metrics(
    records: Iterable[PredictionRecord | Mapping[str, Any]],
) -> NumericMetrics:
    """Calculate deterministic error metrics for numeric records.

    Pending records are excluded. When no records are evaluated,
    ``total_evaluated`` is zero and all derived metrics are ``None``.
    """

    total = 0
    absolute_error_sum = 0.0
    squared_error_sum = 0.0
    for record in _validated_records(records):
        if record.prediction_type != "numeric":
            raise UnsupportedPredictionTypeError(
                "numeric_metrics only supports numeric records."
            )
        if record.actual_value is None:
            continue
        error = float(record.predicted_value) - float(record.actual_value)
        absolute_error_sum += abs(error)
        squared_error_sum += error * error
        total += 1

    mean_absolute_error = absolute_error_sum / total if total else None
    mean_squared_error = squared_error_sum / total if total else None
    return NumericMetrics(
        total_evaluated=total,
        mean_absolute_error=mean_absolute_error,
        mean_squared_error=mean_squared_error,
        root_mean_squared_error=(
            sqrt(mean_squared_error) if mean_squared_error is not None else None
        ),
    )


def _validated_records(
    records: Iterable[PredictionRecord | Mapping[str, Any]],
) -> Iterable[PredictionRecord]:
    for record in records:
        yield validate_prediction_record(record)
