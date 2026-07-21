"""Canonical serialization and integrity hashing for Research Lab records."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from hashlib import sha256
from math import isfinite
from typing import Any

from research_lab.analysis_schemas import (
    DatasetSummary,
    MatchingSummary,
    ModelEvaluation,
    ResearchReport,
    VersionComparison,
)
from research_lab.exceptions import ValidationError
from research_lab.schemas import ExperimentRecord, OutcomeRecord, PredictionRecord
from research_lab.validation import (
    validate_experiment_record,
    validate_outcome_record,
    validate_prediction_record,
)

PREDICTION_RECORD_FIELD_ORDER = (
    "schema_version",
    "prediction_id",
    "model_name",
    "model_version",
    "prediction_timestamp",
    "event_id",
    "prediction_type",
    "predicted_value",
    "predicted_probability",
    "confidence",
    "actual_value",
    "outcome_timestamp",
    "metadata",
)

EXPERIMENT_RECORD_FIELD_ORDER = (
    "schema_version",
    "experiment_id",
    "model_name",
    "previous_version",
    "new_version",
    "created_at",
    "objective",
    "variables_changed",
    "hypothesis",
    "before_metrics",
    "after_metrics",
    "outcome",
    "conclusion",
    "ai_suggested",
    "human_decision",
    "human_decision_reason",
)

OUTCOME_RECORD_FIELD_ORDER = (
    "schema_version",
    "outcome_id",
    "event_id",
    "actual_value",
    "outcome_timestamp",
    "metadata",
)


def prediction_record_to_dict(
    record: PredictionRecord | Mapping[str, Any],
) -> dict[str, Any]:
    """Serialize a prediction record to canonical JSON-compatible values."""

    prediction = validate_prediction_record(record)
    return {
        field_name: _json_value(getattr(prediction, field_name))
        for field_name in PREDICTION_RECORD_FIELD_ORDER
    }


def experiment_record_to_dict(
    record: ExperimentRecord | Mapping[str, Any],
) -> dict[str, Any]:
    """Serialize an experiment record to canonical JSON-compatible values."""

    experiment = validate_experiment_record(record)
    return {
        field_name: _json_value(getattr(experiment, field_name))
        for field_name in EXPERIMENT_RECORD_FIELD_ORDER
    }


def outcome_record_to_dict(
    record: OutcomeRecord | Mapping[str, Any],
) -> dict[str, Any]:
    """Serialize an outcome record to canonical JSON-compatible values."""

    outcome = validate_outcome_record(record)
    return {
        field_name: _json_value(getattr(outcome, field_name))
        for field_name in OUTCOME_RECORD_FIELD_ORDER
    }


def canonical_prediction_record_json(
    record: PredictionRecord | Mapping[str, Any],
) -> str:
    """Return compact canonical JSON for a prediction record."""

    return _canonical_json(prediction_record_to_dict(record))


def canonical_experiment_record_json(
    record: ExperimentRecord | Mapping[str, Any],
) -> str:
    """Return compact canonical JSON for an experiment record."""

    return _canonical_json(experiment_record_to_dict(record))


def canonical_outcome_record_json(
    record: OutcomeRecord | Mapping[str, Any],
) -> str:
    """Return compact canonical JSON for an outcome record."""

    return _canonical_json(outcome_record_to_dict(record))


def research_report_to_dict(report: ResearchReport) -> dict[str, Any]:
    """Serialize an immutable research report with explicit field ordering."""

    if not isinstance(report, ResearchReport):
        raise ValidationError("report must be a ResearchReport instance.")
    expected_report_id = _derive_research_report_id(report)
    if report.report_id != expected_report_id:
        raise ValidationError(
            "report_id does not match the validated canonical report content."
        )
    return _research_report_to_dict_unchecked(report)


def _research_report_to_dict_unchecked(report: ResearchReport) -> dict[str, Any]:
    return {
        "schema_version": report.schema_version,
        "report_id": report.report_id,
        "generated_timestamp": _json_value(report.generated_timestamp),
        "integrity_status": report.integrity_status,
        "prediction_dataset": _dataset_summary_to_dict(report.prediction_dataset),
        "outcome_dataset": _dataset_summary_to_dict(report.outcome_dataset),
        "matching_summary": _matching_summary_to_dict(report.matching_summary),
        "baseline_evaluation": _model_evaluation_to_dict(report.baseline_evaluation),
        "candidate_evaluation": _model_evaluation_to_dict(report.candidate_evaluation),
        "shared_event_comparison": _version_comparison_to_dict(
            report.shared_event_comparison
        ),
        "deterministic_findings": _json_value(report.deterministic_findings),
        "warnings": _json_value(report.warnings),
        "limitations": _json_value(report.limitations),
        "linked_experiment_id": report.linked_experiment_id,
    }


def canonical_research_report_json(report: ResearchReport) -> str:
    """Return compact canonical JSON for a structured research report."""

    return _canonical_json(research_report_to_dict(report))


def _derive_research_report_id(report: ResearchReport) -> str:
    """Derive an ID only from coherent, non-invalid report content."""

    if not isinstance(report, ResearchReport):
        raise ValidationError("report must be a ResearchReport instance.")
    if report.integrity_status == "invalid":
        raise ValidationError("Invalid research reports cannot receive a report ID.")
    content = _research_report_to_dict_unchecked(report)
    content["report_id"] = "report-pending"
    digest = sha256(_canonical_json(content).encode("utf-8")).hexdigest()
    return f"report-{digest[:24]}"


def experiment_record_hash(record: ExperimentRecord | Mapping[str, Any]) -> str:
    """Return the SHA-256 integrity hash of canonical experiment content."""

    encoded = canonical_experiment_record_json(record).encode("utf-8")
    return sha256(encoded).hexdigest()


def experiment_history_row_to_dict(
    record: ExperimentRecord | Mapping[str, Any],
) -> dict[str, Any]:
    """Return the canonical persistence envelope for an experiment record."""

    experiment = validate_experiment_record(record)
    return {
        "record_hash": experiment_record_hash(experiment),
        "record": experiment_record_to_dict(experiment),
    }


def canonical_experiment_history_row_json(
    record: ExperimentRecord | Mapping[str, Any],
) -> str:
    """Return compact canonical JSON for an experiment-history JSONL row."""

    return _canonical_json(experiment_history_row_to_dict(record))


def _canonical_json(data: Mapping[str, Any]) -> str:
    try:
        return json.dumps(
            data,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    except (OverflowError, ValueError) as exc:
        raise ValidationError(
            "Canonical JSON contains an invalid numeric value."
        ) from exc


def _json_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return _timestamp_json(value)
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValidationError("Canonical JSON cannot contain non-finite numbers.")
        return value
    if isinstance(value, Mapping):
        items: list[tuple[str, Any]] = []
        for key, nested_value in value.items():
            if not isinstance(key, str):
                raise ValidationError("Canonical JSON object keys must be strings.")
            items.append((key, nested_value))
        return {
            key: _json_value(nested_value)
            for key, nested_value in sorted(items, key=lambda item: item[0])
        }
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return [_json_value(nested_value) for nested_value in value]
    raise ValidationError(f"Value is not JSON serializable: {value!r}")


def _timestamp_json(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValidationError("Timestamps must include timezone information.")
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _dataset_summary_to_dict(summary: DatasetSummary) -> dict[str, Any]:
    return {
        "source_filename": summary.source_filename,
        "record_type": summary.record_type,
        "total_records": summary.total_records,
        "unique_events": summary.unique_events,
        "schema_versions": _json_value(summary.schema_versions),
        "content_hash": summary.content_hash,
    }


def _matching_summary_to_dict(summary: MatchingSummary) -> dict[str, Any]:
    return {
        "total_predictions": summary.total_predictions,
        "total_outcomes": summary.total_outcomes,
        "evaluated_predictions": summary.evaluated_predictions,
        "pending_predictions": summary.pending_predictions,
        "matched_outcomes": summary.matched_outcomes,
        "orphan_outcomes": summary.orphan_outcomes,
        "integrity_warnings": _json_value(summary.integrity_warnings),
    }


def _model_evaluation_to_dict(evaluation: ModelEvaluation) -> dict[str, Any]:
    return {
        "model_name": evaluation.model_name,
        "model_version": evaluation.model_version,
        "prediction_type": evaluation.prediction_type,
        "total_predictions": evaluation.total_predictions,
        "total_evaluated": evaluation.total_evaluated,
        "total_pending": evaluation.total_pending,
        "metrics": _json_value(evaluation.metrics),
        "warnings": _json_value(evaluation.warnings),
    }


def _version_comparison_to_dict(comparison: VersionComparison) -> dict[str, Any]:
    return {
        "model_name": comparison.model_name,
        "prediction_type": comparison.prediction_type,
        "baseline_version": comparison.baseline_version,
        "candidate_version": comparison.candidate_version,
        "baseline_evaluation": _model_evaluation_to_dict(
            comparison.baseline_evaluation
        ),
        "candidate_evaluation": _model_evaluation_to_dict(
            comparison.candidate_evaluation
        ),
        "shared_baseline_evaluation": _model_evaluation_to_dict(
            comparison.shared_baseline_evaluation
        ),
        "shared_candidate_evaluation": _model_evaluation_to_dict(
            comparison.shared_candidate_evaluation
        ),
        "shared_event_count": comparison.shared_event_count,
        "baseline_only_event_count": comparison.baseline_only_event_count,
        "candidate_only_event_count": comparison.candidate_only_event_count,
        "metric_changes": _json_value(comparison.metric_changes),
        "absolute_metric_changes": _json_value(comparison.absolute_metric_changes),
        "classification": comparison.classification,
        "findings": _json_value(comparison.findings),
        "warnings": _json_value(comparison.warnings),
        "limitations": _json_value(comparison.limitations),
        "minimum_shared_events": comparison.minimum_shared_events,
    }
