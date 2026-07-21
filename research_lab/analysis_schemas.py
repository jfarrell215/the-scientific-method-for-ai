"""Immutable structured outputs for deterministic Research Lab analysis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from math import isclose, isfinite
from types import MappingProxyType
from typing import Any

from research_lab._comparison_rules import (
    EVALUATION_METRICS,
    MINIMUM_SHARED_EVENTS,
    NO_EVALUATED_WARNING,
    calculate_metric_changes,
    classify_metric_changes,
    comparison_findings,
    comparison_limitations,
    comparison_warnings,
    matching_warnings,
    metric_mappings_equal,
    validate_minimum_shared_events,
)
from research_lab.exceptions import ValidationError
from research_lab.schema_versions import DEFAULT_SCHEMA_VERSION, validate_schema_version
from research_lab.schemas import (
    SUPPORTED_PREDICTION_TYPES,
    OutcomeRecord,
    PredictionRecord,
)
from research_lab.validation import (
    validate_outcome_record,
    validate_prediction_record,
)


MetricMapping = Mapping[str, float | None]


@dataclass(frozen=True)
class DatasetSummary:
    """Deterministic summary of one ingested input dataset."""

    source_filename: str
    record_type: str
    total_records: int
    unique_events: int
    schema_versions: tuple[str, ...]
    content_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_filename", _text(self.source_filename, "source_filename"))
        if self.record_type not in {"predictions", "outcomes"}:
            raise ValidationError("record_type must be 'predictions' or 'outcomes'.")
        _nonnegative_int(self.total_records, "total_records")
        _nonnegative_int(self.unique_events, "unique_events")
        if self.unique_events > self.total_records:
            raise ValidationError("unique_events cannot exceed total_records.")
        versions = tuple(self.schema_versions)
        for version in versions:
            validate_schema_version(version)
        if tuple(sorted(set(versions))) != versions:
            raise ValidationError("schema_versions must be unique and sorted.")
        object.__setattr__(self, "schema_versions", versions)
        if (
            not isinstance(self.content_hash, str)
            or len(self.content_hash) != 64
            or any(character not in "0123456789abcdef" for character in self.content_hash)
        ):
            raise ValidationError("content_hash must be a lowercase SHA-256 digest.")


@dataclass(frozen=True)
class PredictionDataset:
    """An immutable set of validated prediction inputs from one source."""

    source_filename: str
    records: tuple[PredictionRecord, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_filename", _text(self.source_filename, "source_filename"))
        object.__setattr__(
            self,
            "records",
            tuple(validate_prediction_record(record) for record in self.records),
        )

    @property
    def summary(self) -> DatasetSummary:
        return DatasetSummary(
            source_filename=self.source_filename,
            record_type="predictions",
            total_records=len(self.records),
            unique_events=len({record.event_id for record in self.records}),
            schema_versions=tuple(sorted({record.schema_version for record in self.records})),
            content_hash=_prediction_records_hash(self.records),
        )


@dataclass(frozen=True)
class OutcomeDataset:
    """An immutable set of validated authoritative outcomes from one source."""

    source_filename: str
    records: tuple[OutcomeRecord, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_filename", _text(self.source_filename, "source_filename"))
        object.__setattr__(
            self,
            "records",
            tuple(validate_outcome_record(record) for record in self.records),
        )

    @property
    def summary(self) -> DatasetSummary:
        return DatasetSummary(
            source_filename=self.source_filename,
            record_type="outcomes",
            total_records=len(self.records),
            unique_events=len({record.event_id for record in self.records}),
            schema_versions=tuple(sorted({record.schema_version for record in self.records})),
            content_hash=_outcome_records_hash(self.records),
        )


@dataclass(frozen=True)
class MatchResult:
    """Order-independent prediction-to-outcome matching result."""

    evaluated_predictions: tuple[PredictionRecord, ...]
    pending_predictions: tuple[PredictionRecord, ...]
    matched_outcomes: tuple[OutcomeRecord, ...]
    orphan_outcomes: tuple[OutcomeRecord, ...]
    integrity_warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "evaluated_predictions",
            tuple(validate_prediction_record(record) for record in self.evaluated_predictions),
        )
        object.__setattr__(
            self,
            "pending_predictions",
            tuple(validate_prediction_record(record) for record in self.pending_predictions),
        )
        object.__setattr__(
            self,
            "matched_outcomes",
            tuple(validate_outcome_record(record) for record in self.matched_outcomes),
        )
        object.__setattr__(
            self,
            "orphan_outcomes",
            tuple(validate_outcome_record(record) for record in self.orphan_outcomes),
        )
        object.__setattr__(
            self,
            "integrity_warnings",
            _text_tuple(self.integrity_warnings, "integrity_warnings"),
        )

    @property
    def total_predictions(self) -> int:
        return len(self.evaluated_predictions) + len(self.pending_predictions)

    @property
    def total_outcomes(self) -> int:
        return len(self.matched_outcomes) + len(self.orphan_outcomes)

    @property
    def match_count(self) -> int:
        return len(self.evaluated_predictions)

    @property
    def pending_count(self) -> int:
        return len(self.pending_predictions)

    @property
    def orphan_count(self) -> int:
        return len(self.orphan_outcomes)


@dataclass(frozen=True)
class MatchingSummary:
    """Compact matching counts stored in a research report."""

    total_predictions: int
    total_outcomes: int
    evaluated_predictions: int
    pending_predictions: int
    matched_outcomes: int
    orphan_outcomes: int
    integrity_warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "total_predictions",
            "total_outcomes",
            "evaluated_predictions",
            "pending_predictions",
            "matched_outcomes",
            "orphan_outcomes",
        ):
            _nonnegative_int(getattr(self, name), name)
        if self.evaluated_predictions + self.pending_predictions != self.total_predictions:
            raise ValidationError("Prediction matching counts are inconsistent.")
        if self.matched_outcomes + self.orphan_outcomes != self.total_outcomes:
            raise ValidationError("Outcome matching counts are inconsistent.")
        object.__setattr__(
            self,
            "integrity_warnings",
            _text_tuple(self.integrity_warnings, "integrity_warnings"),
        )


@dataclass(frozen=True)
class ModelEvaluation:
    """Metrics for one model name, version, and prediction type."""

    model_name: str
    model_version: str
    prediction_type: str
    total_predictions: int
    total_evaluated: int
    total_pending: int
    metrics: MetricMapping
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_name", _identifier(self.model_name, "model_name"))
        object.__setattr__(
            self,
            "model_version",
            _identifier(self.model_version, "model_version"),
        )
        object.__setattr__(
            self,
            "prediction_type",
            _identifier(self.prediction_type, "prediction_type"),
        )
        if self.prediction_type not in SUPPORTED_PREDICTION_TYPES:
            raise ValidationError(
                f"Unsupported prediction_type: {self.prediction_type!r}."
            )
        _nonnegative_int(self.total_predictions, "total_predictions")
        _nonnegative_int(self.total_evaluated, "total_evaluated")
        _nonnegative_int(self.total_pending, "total_pending")
        if self.total_evaluated + self.total_pending != self.total_predictions:
            raise ValidationError("Evaluation counts are inconsistent.")
        object.__setattr__(self, "metrics", _metric_mapping(self.metrics, "metrics"))
        object.__setattr__(self, "warnings", _text_tuple(self.warnings, "warnings"))
        _validate_evaluation_metrics(self)


@dataclass(frozen=True)
class VersionComparison:
    """Deterministic baseline-versus-candidate comparison."""

    model_name: str
    prediction_type: str
    baseline_version: str
    candidate_version: str
    baseline_evaluation: ModelEvaluation
    candidate_evaluation: ModelEvaluation
    shared_baseline_evaluation: ModelEvaluation
    shared_candidate_evaluation: ModelEvaluation
    shared_event_count: int
    baseline_only_event_count: int
    candidate_only_event_count: int
    metric_changes: MetricMapping
    absolute_metric_changes: MetricMapping
    classification: str
    findings: tuple[str, ...]
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]
    minimum_shared_events: int = MINIMUM_SHARED_EVENTS

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_name", _identifier(self.model_name, "model_name"))
        object.__setattr__(
            self,
            "prediction_type",
            _identifier(self.prediction_type, "prediction_type"),
        )
        object.__setattr__(
            self,
            "baseline_version",
            _identifier(self.baseline_version, "baseline_version"),
        )
        object.__setattr__(
            self,
            "candidate_version",
            _identifier(self.candidate_version, "candidate_version"),
        )
        if self.baseline_version == self.candidate_version:
            raise ValidationError("Baseline and candidate versions must differ.")
        object.__setattr__(
            self,
            "minimum_shared_events",
            validate_minimum_shared_events(self.minimum_shared_events),
        )
        for field_name in (
            "baseline_evaluation",
            "candidate_evaluation",
            "shared_baseline_evaluation",
            "shared_candidate_evaluation",
        ):
            _require_instance(getattr(self, field_name), ModelEvaluation, field_name)
        for name in (
            "shared_event_count",
            "baseline_only_event_count",
            "candidate_only_event_count",
        ):
            _nonnegative_int(getattr(self, name), name)
        object.__setattr__(
            self,
            "metric_changes",
            _metric_mapping(self.metric_changes, "metric_changes"),
        )
        object.__setattr__(
            self,
            "absolute_metric_changes",
            _metric_mapping(self.absolute_metric_changes, "absolute_metric_changes"),
        )
        if self.classification not in {
            "improved",
            "regressed",
            "mixed",
            "unchanged",
            "insufficient shared evidence",
        }:
            raise ValidationError(f"Unsupported comparison classification: {self.classification}")
        object.__setattr__(self, "findings", _text_tuple(self.findings, "findings"))
        object.__setattr__(self, "warnings", _text_tuple(self.warnings, "warnings"))
        object.__setattr__(self, "limitations", _text_tuple(self.limitations, "limitations"))
        _validate_version_comparison(self)


@dataclass(frozen=True)
class ResearchReport:
    """Canonical deterministic report for one model-version experiment."""

    report_id: str
    generated_timestamp: datetime
    integrity_status: str
    prediction_dataset: DatasetSummary
    outcome_dataset: DatasetSummary
    matching_summary: MatchingSummary
    baseline_evaluation: ModelEvaluation
    candidate_evaluation: ModelEvaluation
    shared_event_comparison: VersionComparison
    deterministic_findings: tuple[str, ...]
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]
    linked_experiment_id: str | None = None
    schema_version: str = DEFAULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema_version", validate_schema_version(self.schema_version))
        object.__setattr__(self, "report_id", _report_identifier(self.report_id))
        _aware_timestamp(self.generated_timestamp, "generated_timestamp")
        if self.integrity_status not in {"valid", "valid_with_warnings", "invalid"}:
            raise ValidationError(
                "integrity_status must be valid, valid_with_warnings, or invalid."
            )
        for field_name, expected_type in (
            ("prediction_dataset", DatasetSummary),
            ("outcome_dataset", DatasetSummary),
            ("matching_summary", MatchingSummary),
            ("baseline_evaluation", ModelEvaluation),
            ("candidate_evaluation", ModelEvaluation),
            ("shared_event_comparison", VersionComparison),
        ):
            _require_instance(getattr(self, field_name), expected_type, field_name)
        if self.linked_experiment_id is not None:
            object.__setattr__(
                self,
                "linked_experiment_id",
                _identifier(self.linked_experiment_id, "linked_experiment_id"),
            )
        object.__setattr__(
            self,
            "deterministic_findings",
            _text_tuple(self.deterministic_findings, "deterministic_findings"),
        )
        object.__setattr__(self, "warnings", _text_tuple(self.warnings, "warnings"))
        object.__setattr__(self, "limitations", _text_tuple(self.limitations, "limitations"))
        _validate_research_report(self)


def _identifier(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValidationError(f"{field_name} must be a non-empty string identifier.")
    return value


def _report_identifier(value: Any) -> str:
    report_id = _identifier(value, "report_id")
    if report_id == "report-pending":
        return report_id
    digest = report_id.removeprefix("report-")
    if (
        not report_id.startswith("report-")
        or len(digest) != 24
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValidationError(
            "report_id must be 'report-' followed by 24 lowercase hexadecimal characters."
        )
    return report_id


def _text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field_name} must be non-blank text.")
    return value


def _nonnegative_int(value: Any, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationError(f"{field_name} must be a non-negative integer.")


def _text_tuple(value: Sequence[str], field_name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValidationError(f"{field_name} must be a sequence of text values.")
    output = tuple(value)
    if any(not isinstance(item, str) or not item.strip() for item in output):
        raise ValidationError(f"{field_name} must contain only non-blank text values.")
    return output


def _metric_mapping(value: Mapping[str, Any], field_name: str) -> MetricMapping:
    if not isinstance(value, Mapping):
        raise ValidationError(f"{field_name} must be a mapping.")
    output: dict[str, float | None] = {}
    for key, metric_value in value.items():
        if not isinstance(key, str) or not key.strip():
            raise ValidationError(f"{field_name} keys must be non-blank text.")
        if metric_value is None:
            output[key] = None
            continue
        if isinstance(metric_value, bool) or not isinstance(metric_value, (int, float)):
            raise ValidationError(f"{field_name}.{key} must be a finite number or null.")
        parsed = float(metric_value)
        if not isfinite(parsed):
            raise ValidationError(f"{field_name}.{key} must be a finite number or null.")
        output[key] = parsed
    return MappingProxyType(dict(sorted(output.items())))


def _aware_timestamp(value: Any, field_name: str) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValidationError(f"{field_name} must be a timezone-aware datetime.")


def _require_instance(value: Any, expected_type: type[Any], field_name: str) -> None:
    if not isinstance(value, expected_type):
        raise ValidationError(
            f"{field_name} must be a {expected_type.__name__} instance."
        )


def _validate_evaluation_metrics(evaluation: ModelEvaluation) -> None:
    expected_names = EVALUATION_METRICS[evaluation.prediction_type]
    if set(evaluation.metrics) != expected_names:
        raise ValidationError(
            f"Metrics for {evaluation.prediction_type!r} must be exactly "
            f"{sorted(expected_names)}."
        )
    if evaluation.total_evaluated == 0:
        if NO_EVALUATED_WARNING not in evaluation.warnings:
            raise ValidationError(
                "An evaluation with no evaluated predictions must include its warning."
            )
    elif NO_EVALUATED_WARNING in evaluation.warnings:
        raise ValidationError(
            "An evaluation with evaluated predictions cannot claim no evidence."
        )

    if evaluation.prediction_type in {"binary", "classification"}:
        correct = evaluation.metrics["correct"]
        incorrect = evaluation.metrics["incorrect"]
        accuracy = evaluation.metrics["accuracy"]
        if correct is None or incorrect is None:
            raise ValidationError("Classification counts cannot be null.")
        if (
            correct < 0
            or incorrect < 0
            or not correct.is_integer()
            or not incorrect.is_integer()
            or int(correct + incorrect) != evaluation.total_evaluated
        ):
            raise ValidationError(
                "Classification correct and incorrect counts must reconcile with "
                "total_evaluated."
            )
        expected_accuracy = (
            correct / evaluation.total_evaluated
            if evaluation.total_evaluated
            else None
        )
        if not _optional_metric_equal(accuracy, expected_accuracy):
            raise ValidationError(
                "Classification accuracy must equal correct divided by total_evaluated."
            )
        return

    if evaluation.prediction_type == "probability":
        values = tuple(evaluation.metrics.values())
        if evaluation.total_evaluated == 0:
            if any(value is not None for value in values):
                raise ValidationError(
                    "Probability metrics must be null when no predictions are evaluated."
                )
            return
        if any(value is None for value in values):
            raise ValidationError(
                "Probability metrics cannot be null when predictions are evaluated."
            )
        if any(value < 0.0 or value > 1.0 for value in values if value is not None):
            raise ValidationError("Probability metrics must be between 0 and 1.")
        return

    values = tuple(evaluation.metrics.values())
    if evaluation.total_evaluated == 0:
        if any(value is not None for value in values):
            raise ValidationError(
                "Numeric metrics must be null when no predictions are evaluated."
            )
        return
    if any(value is None or value < 0.0 for value in values):
        raise ValidationError(
            "Numeric metrics must be non-negative when predictions are evaluated."
        )
    mean_squared_error = evaluation.metrics["mean_squared_error"]
    root_mean_squared_error = evaluation.metrics["root_mean_squared_error"]
    mean_absolute_error = evaluation.metrics["mean_absolute_error"]
    if not isclose(
        root_mean_squared_error * root_mean_squared_error,
        mean_squared_error,
        rel_tol=1e-12,
        abs_tol=1e-15,
    ):
        raise ValidationError("Numeric RMSE must be the square root of MSE.")
    if (
        mean_absolute_error * mean_absolute_error > mean_squared_error
        and not isclose(
            mean_absolute_error * mean_absolute_error,
            mean_squared_error,
            rel_tol=1e-12,
            abs_tol=1e-15,
        )
    ):
        raise ValidationError("Numeric MAE squared cannot exceed MSE.")


def _optional_metric_equal(actual: float | None, expected: float | None) -> bool:
    if actual is None or expected is None:
        return actual is expected
    return isclose(actual, expected, rel_tol=0.0, abs_tol=1e-15)


def _validate_version_comparison(comparison: VersionComparison) -> None:
    expected_identities = (
        (
            "baseline_evaluation",
            comparison.baseline_evaluation,
            comparison.baseline_version,
        ),
        (
            "candidate_evaluation",
            comparison.candidate_evaluation,
            comparison.candidate_version,
        ),
        (
            "shared_baseline_evaluation",
            comparison.shared_baseline_evaluation,
            comparison.baseline_version,
        ),
        (
            "shared_candidate_evaluation",
            comparison.shared_candidate_evaluation,
            comparison.candidate_version,
        ),
    )
    for field_name, evaluation, expected_version in expected_identities:
        if evaluation.model_name != comparison.model_name:
            raise ValidationError(
                f"{field_name}.model_name must match the comparison model_name."
            )
        if evaluation.model_version != expected_version:
            raise ValidationError(
                f"{field_name}.model_version must match its declared comparison version."
            )
        if evaluation.prediction_type != comparison.prediction_type:
            raise ValidationError(
                f"{field_name}.prediction_type must match the comparison prediction_type."
            )

    for label, evaluation in (
        ("baseline", comparison.shared_baseline_evaluation),
        ("candidate", comparison.shared_candidate_evaluation),
    ):
        if (
            evaluation.total_predictions != comparison.shared_event_count
            or evaluation.total_evaluated != comparison.shared_event_count
            or evaluation.total_pending != 0
        ):
            raise ValidationError(
                f"The shared {label} evaluation counts must equal shared_event_count."
            )

    if (
        comparison.shared_event_count + comparison.baseline_only_event_count
        != comparison.baseline_evaluation.total_evaluated
    ):
        raise ValidationError(
            "Baseline shared and baseline-only coverage must equal baseline evaluated coverage."
        )
    if (
        comparison.shared_event_count + comparison.candidate_only_event_count
        != comparison.candidate_evaluation.total_evaluated
    ):
        raise ValidationError(
            "Candidate shared and candidate-only coverage must equal candidate evaluated coverage."
        )

    expected_changes, expected_absolute_changes = calculate_metric_changes(
        comparison.shared_baseline_evaluation.metrics,
        comparison.shared_candidate_evaluation.metrics,
        comparison.prediction_type,
    )
    if not metric_mappings_equal(comparison.metric_changes, expected_changes):
        raise ValidationError(
            "metric_changes must equal shared candidate metrics minus shared baseline metrics."
        )
    if not metric_mappings_equal(
        comparison.absolute_metric_changes,
        expected_absolute_changes,
    ):
        raise ValidationError(
            "absolute_metric_changes must equal the absolute shared metric changes."
        )

    expected_classification = classify_metric_changes(
        prediction_type=comparison.prediction_type,
        shared_event_count=comparison.shared_event_count,
        minimum_shared_events=comparison.minimum_shared_events,
        metric_changes=expected_changes,
    )
    if comparison.classification != expected_classification:
        raise ValidationError(
            "comparison classification contradicts the shared metric changes."
        )
    expected_warnings = comparison_warnings(
        baseline_evaluated=comparison.baseline_evaluation.total_evaluated,
        candidate_evaluated=comparison.candidate_evaluation.total_evaluated,
        baseline_only_count=comparison.baseline_only_event_count,
        candidate_only_count=comparison.candidate_only_event_count,
    )
    if comparison.warnings != expected_warnings:
        raise ValidationError(
            "comparison warnings must exactly reflect sample-size and coverage differences."
        )
    expected_limitations = comparison_limitations(
        shared_event_count=comparison.shared_event_count,
        minimum_shared_events=comparison.minimum_shared_events,
        warnings=expected_warnings,
    )
    if comparison.limitations != expected_limitations:
        raise ValidationError(
            "comparison limitations must reflect coverage and evidence constraints."
        )
    expected_findings = comparison_findings(
        prediction_type=comparison.prediction_type,
        shared_event_count=comparison.shared_event_count,
        minimum_shared_events=comparison.minimum_shared_events,
        metric_changes=expected_changes,
        baseline_only_count=comparison.baseline_only_event_count,
        candidate_only_count=comparison.candidate_only_event_count,
        baseline_evaluated=comparison.baseline_evaluation.total_evaluated,
        candidate_evaluated=comparison.candidate_evaluation.total_evaluated,
    )
    if comparison.findings != expected_findings:
        raise ValidationError(
            "comparison findings must be derived from the structured comparison values."
        )


def _validate_research_report(report: ResearchReport) -> None:
    if report.prediction_dataset.record_type != "predictions":
        raise ValidationError("prediction_dataset must summarize predictions.")
    if report.outcome_dataset.record_type != "outcomes":
        raise ValidationError("outcome_dataset must summarize outcomes.")
    if report.baseline_evaluation != report.shared_event_comparison.baseline_evaluation:
        raise ValidationError(
            "Top-level baseline_evaluation must equal the comparison baseline evaluation."
        )
    if report.candidate_evaluation != report.shared_event_comparison.candidate_evaluation:
        raise ValidationError(
            "Top-level candidate_evaluation must equal the comparison candidate evaluation."
        )
    if report.matching_summary.total_predictions != report.prediction_dataset.total_records:
        raise ValidationError(
            "Matching total_predictions must equal the prediction dataset total."
        )
    if report.matching_summary.total_outcomes != report.outcome_dataset.total_records:
        raise ValidationError(
            "Matching total_outcomes must equal the outcome dataset total."
        )
    if (
        report.matching_summary.matched_outcomes
        > report.prediction_dataset.unique_events
    ):
        raise ValidationError(
            "Matched outcome count cannot exceed predicted event coverage."
        )
    selected_evaluated = (
        report.baseline_evaluation.total_evaluated
        + report.candidate_evaluation.total_evaluated
    )
    selected_pending = (
        report.baseline_evaluation.total_pending
        + report.candidate_evaluation.total_pending
    )
    if selected_evaluated > report.matching_summary.evaluated_predictions:
        raise ValidationError(
            "Selected version evaluations exceed the matching evaluated count."
        )
    if selected_pending > report.matching_summary.pending_predictions:
        raise ValidationError(
            "Selected version pending counts exceed the matching pending count."
        )

    expected_matching_warnings = matching_warnings(
        pending_predictions=report.matching_summary.pending_predictions,
        orphan_outcomes=report.matching_summary.orphan_outcomes,
    )
    if report.matching_summary.integrity_warnings != expected_matching_warnings:
        raise ValidationError(
            "Matching integrity warnings must reflect pending and orphan counts."
        )
    expected_warnings = tuple(
        dict.fromkeys(
            (
                *expected_matching_warnings,
                *report.shared_event_comparison.warnings,
            )
        )
    )
    if report.warnings != expected_warnings:
        raise ValidationError(
            "Report warnings must exactly reflect matching and comparison warnings."
        )
    if report.deterministic_findings != report.shared_event_comparison.findings:
        raise ValidationError(
            "Report deterministic_findings must equal the comparison findings."
        )
    if report.limitations != report.shared_event_comparison.limitations:
        raise ValidationError(
            "Report limitations must equal the comparison limitations."
        )

    if report.integrity_status == "valid" and expected_warnings:
        raise ValidationError("integrity_status='valid' requires no warnings.")
    if report.integrity_status == "valid_with_warnings" and not expected_warnings:
        raise ValidationError(
            "integrity_status='valid_with_warnings' requires at least one warning."
        )
    if report.integrity_status == "invalid" and not expected_warnings:
        raise ValidationError("An invalid report must include at least one warning.")


def _prediction_records_hash(records: tuple[PredictionRecord, ...]) -> str:
    from research_lab.serialization import canonical_prediction_record_json

    rows = sorted(canonical_prediction_record_json(record) for record in records)
    return sha256("\n".join(rows).encode("utf-8")).hexdigest()


def _outcome_records_hash(records: tuple[OutcomeRecord, ...]) -> str:
    from research_lab.serialization import canonical_outcome_record_json

    rows = sorted(canonical_outcome_record_json(record) for record in records)
    return sha256("\n".join(rows).encode("utf-8")).hexdigest()
