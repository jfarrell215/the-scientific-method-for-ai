"""Strict validation and serialization helpers for Research Lab records."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from datetime import datetime
from math import isfinite
from typing import Any

from research_lab.exceptions import (
    ResearchLabValidationError,
    UnsupportedPredictionTypeError,
    ValidationError,
)
from research_lab.immutability import (
    freeze_json_value,
    freeze_metric_mapping,
    freeze_text_sequence,
)
from research_lab.schemas import (
    SUPPORTED_PREDICTION_TYPES,
    ExperimentRecord,
    OutcomeRecord,
    OutcomeValue,
    PredictionRecord,
    PredictionValue,
)
from research_lab.schema_versions import MISSING_SCHEMA_VERSION, validate_schema_version


PREDICTION_FIELD_NAMES = {field.name for field in fields(PredictionRecord)}
OUTCOME_FIELD_NAMES = {field.name for field in fields(OutcomeRecord)}
EXPERIMENT_FIELD_NAMES = {field.name for field in fields(ExperimentRecord)}

REQUIRED_PREDICTION_FIELDS = {
    "schema_version",
    "prediction_id",
    "model_name",
    "model_version",
    "prediction_timestamp",
    "event_id",
    "prediction_type",
    "predicted_value",
}

REQUIRED_EXPERIMENT_FIELDS = {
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
}

REQUIRED_OUTCOME_FIELDS = {
    "schema_version",
    "outcome_id",
    "event_id",
    "actual_value",
    "outcome_timestamp",
}


def validate_prediction_record(
    record: PredictionRecord | Mapping[str, Any],
) -> PredictionRecord:
    """Return a typed ``PredictionRecord`` or raise on any invalid field."""

    data = _record_data(record, PREDICTION_FIELD_NAMES, "prediction")
    _reject_unknown_fields(data, PREDICTION_FIELD_NAMES, "prediction")
    schema_version = validate_schema_version(
        data.get("schema_version", MISSING_SCHEMA_VERSION)
    )
    _require_fields(data, REQUIRED_PREDICTION_FIELDS, "prediction")

    prediction_id = _require_identifier(data["prediction_id"], "prediction_id")
    model_name = _require_identifier(data["model_name"], "model_name")
    model_version = _require_identifier(data["model_version"], "model_version")
    event_id = _require_identifier(data["event_id"], "event_id")
    prediction_timestamp = parse_timestamp(
        data["prediction_timestamp"],
        "prediction_timestamp",
    )
    prediction_type = _require_identifier(
        data["prediction_type"],
        "prediction_type",
    )
    if prediction_type not in SUPPORTED_PREDICTION_TYPES:
        raise UnsupportedPredictionTypeError(
            f"Unsupported prediction_type: {prediction_type}"
        )

    predicted_probability = _optional_probability(
        data.get("predicted_probability"),
        "predicted_probability",
    )
    confidence = _optional_confidence(data.get("confidence"), "confidence")
    actual_was_provided = data.get("actual_value") is not None
    outcome_was_provided = data.get("outcome_timestamp") is not None
    if actual_was_provided != outcome_was_provided:
        raise ResearchLabValidationError(
            "actual_value and outcome_timestamp must be provided together."
        )
    outcome_timestamp = (
        parse_timestamp(data["outcome_timestamp"], "outcome_timestamp")
        if outcome_was_provided
        else None
    )

    predicted_value = _validate_prediction_value(
        data["predicted_value"],
        prediction_type,
        "predicted_value",
    )
    actual_value = (
        _validate_prediction_value(
            data["actual_value"],
            prediction_type,
            "actual_value",
        )
        if actual_was_provided
        else None
    )
    if prediction_type == "probability" and predicted_probability is None:
        raise ResearchLabValidationError(
            "predicted_probability is required for probability predictions."
        )

    metadata = _metadata_mapping(data.get("metadata"))

    return PredictionRecord(
        prediction_id=prediction_id,
        model_name=model_name,
        model_version=model_version,
        prediction_timestamp=prediction_timestamp,
        event_id=event_id,
        prediction_type=prediction_type,
        predicted_value=predicted_value,
        predicted_probability=predicted_probability,
        confidence=confidence,
        actual_value=actual_value,
        outcome_timestamp=outcome_timestamp,
        metadata=metadata,
        schema_version=schema_version,
    )


def validate_outcome_record(
    record: OutcomeRecord | Mapping[str, Any],
) -> OutcomeRecord:
    """Return a typed ``OutcomeRecord`` or raise on any invalid field."""

    data = _record_data(record, OUTCOME_FIELD_NAMES, "outcome")
    _reject_unknown_fields(data, OUTCOME_FIELD_NAMES, "outcome")
    schema_version = validate_schema_version(
        data.get("schema_version", MISSING_SCHEMA_VERSION)
    )
    _require_fields(data, REQUIRED_OUTCOME_FIELDS, "outcome")
    return OutcomeRecord(
        outcome_id=_require_identifier(data["outcome_id"], "outcome_id"),
        event_id=_require_identifier(data["event_id"], "event_id"),
        actual_value=_validate_outcome_value(data["actual_value"], "actual_value"),
        outcome_timestamp=parse_timestamp(
            data["outcome_timestamp"],
            "outcome_timestamp",
        ),
        metadata=_metadata_mapping(data.get("metadata")),
        schema_version=schema_version,
    )


def validate_experiment_record(
    record: ExperimentRecord | Mapping[str, Any],
) -> ExperimentRecord:
    """Return a typed ``ExperimentRecord`` or raise on any invalid field."""

    data = _record_data(record, EXPERIMENT_FIELD_NAMES, "experiment")
    _reject_unknown_fields(data, EXPERIMENT_FIELD_NAMES, "experiment")
    schema_version = validate_schema_version(
        data.get("schema_version", MISSING_SCHEMA_VERSION)
    )
    _require_fields(data, REQUIRED_EXPERIMENT_FIELDS, "experiment")

    return ExperimentRecord(
        experiment_id=_require_identifier(data["experiment_id"], "experiment_id"),
        model_name=_require_identifier(data["model_name"], "model_name"),
        previous_version=_require_identifier(
            data["previous_version"],
            "previous_version",
        ),
        new_version=_require_identifier(data["new_version"], "new_version"),
        created_at=parse_timestamp(data["created_at"], "created_at"),
        objective=_require_text(data["objective"], "objective"),
        variables_changed=_variables_changed(data["variables_changed"]),
        hypothesis=_require_text(data["hypothesis"], "hypothesis"),
        before_metrics=_metrics_mapping(data["before_metrics"], "before_metrics"),
        after_metrics=_metrics_mapping(data["after_metrics"], "after_metrics"),
        outcome=_require_text(data["outcome"], "outcome"),
        conclusion=_require_text(data["conclusion"], "conclusion"),
        ai_suggested=_require_bool(data["ai_suggested"], "ai_suggested"),
        human_decision=_require_text(data["human_decision"], "human_decision"),
        human_decision_reason=_require_text(
            data["human_decision_reason"],
            "human_decision_reason",
        ),
        schema_version=schema_version,
    )


def prediction_record_to_dict(
    record: PredictionRecord | Mapping[str, Any],
) -> dict[str, Any]:
    """Serialize a validated prediction record through the canonical path."""

    from research_lab.serialization import prediction_record_to_dict as _to_dict

    return _to_dict(record)


def experiment_record_to_dict(
    record: ExperimentRecord | Mapping[str, Any],
) -> dict[str, Any]:
    """Serialize a validated experiment record through the canonical path."""

    from research_lab.serialization import experiment_record_to_dict as _to_dict

    return _to_dict(record)


def outcome_record_to_dict(
    record: OutcomeRecord | Mapping[str, Any],
) -> dict[str, Any]:
    """Serialize a validated outcome record through the canonical path."""

    from research_lab.serialization import outcome_record_to_dict as _to_dict

    return _to_dict(record)


def parse_timestamp(value: Any, field_name: str) -> datetime:
    """Parse and validate a timezone-aware ISO-8601 timestamp."""

    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        if not value or value != value.strip():
            raise ResearchLabValidationError(f"Invalid {field_name}: {value!r}")
        text = value[:-1] + "+00:00" if value.endswith("Z") else value
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise ResearchLabValidationError(
                f"Invalid {field_name}: {value!r}"
            ) from None
    else:
        raise ResearchLabValidationError(
            f"{field_name} must be a timezone-aware datetime or ISO timestamp."
        )

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ResearchLabValidationError(
            f"{field_name} must include timezone information."
        )
    return parsed


def _record_data(
    record: PredictionRecord | OutcomeRecord | ExperimentRecord | Mapping[str, Any],
    field_names: set[str],
    record_name: str,
) -> dict[str, Any]:
    if record_name == "prediction" and isinstance(record, PredictionRecord):
        return {name: getattr(record, name) for name in field_names}
    if record_name == "outcome" and isinstance(record, OutcomeRecord):
        return {name: getattr(record, name) for name in field_names}
    if record_name == "experiment" and isinstance(record, ExperimentRecord):
        return {name: getattr(record, name) for name in field_names}
    if isinstance(record, (PredictionRecord, OutcomeRecord, ExperimentRecord)):
        raise ResearchLabValidationError(
            f"{record_name} validator received the wrong record type."
        )
    if isinstance(record, Mapping):
        return dict(record)
    raise ResearchLabValidationError(f"{record_name} record must be a mapping.")


def _reject_unknown_fields(
    data: Mapping[str, Any],
    allowed_fields: set[str],
    record_name: str,
) -> None:
    unknown = sorted(set(data) - allowed_fields)
    if unknown:
        raise ResearchLabValidationError(
            f"Unknown {record_name} fields: {unknown}. Store arbitrary context in metadata."
        )


def _require_fields(
    data: Mapping[str, Any],
    required_fields: set[str],
    record_name: str,
) -> None:
    missing = sorted(field for field in required_fields if field not in data)
    if missing:
        raise ResearchLabValidationError(
            f"Missing required {record_name} fields: {missing}"
        )


def _require_identifier(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ResearchLabValidationError(f"{field_name} must be a string identifier.")
    if not value or value != value.strip():
        raise ResearchLabValidationError(f"{field_name} must be a non-empty identifier.")
    return value


def _require_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ResearchLabValidationError(f"{field_name} must be text.")
    if not value.strip():
        raise ResearchLabValidationError(f"{field_name} must not be blank.")
    return value


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ResearchLabValidationError(f"{field_name} must be a boolean.")
    return value


def _require_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ResearchLabValidationError(f"{field_name} must be a finite number.")
    try:
        parsed = float(value)
    except OverflowError as exc:
        raise ResearchLabValidationError(
            f"{field_name} must be a finite number."
        ) from exc
    if not isfinite(parsed):
        raise ResearchLabValidationError(f"{field_name} must be a finite number.")
    return parsed


def _optional_probability(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    parsed = _require_number(value, field_name)
    if parsed < 0.0 or parsed > 1.0:
        raise ResearchLabValidationError(f"{field_name} must be between 0 and 1.")
    return parsed


def _optional_confidence(value: Any, field_name: str) -> float | str | None:
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            raise ResearchLabValidationError(f"{field_name} must not be blank.")
        return value
    return _optional_probability(value, field_name)


def _require_label(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ResearchLabValidationError(f"{field_name} must be a text label.")
    if not value.strip():
        raise ResearchLabValidationError(f"{field_name} must not be blank.")
    return value


def _validate_prediction_value(
    value: Any,
    prediction_type: str,
    field_name: str,
) -> PredictionValue:
    if prediction_type == "numeric":
        return _require_number(value, field_name)
    if prediction_type in {"binary", "probability"}:
        return _require_bool(value, field_name)
    if prediction_type == "classification":
        return _require_label(value, field_name)
    raise UnsupportedPredictionTypeError(
        f"Unsupported prediction_type: {prediction_type}"
    )


def _validate_outcome_value(value: Any, field_name: str) -> OutcomeValue:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return _require_number(value, field_name)
    if isinstance(value, str):
        return _require_label(value, field_name)
    raise ResearchLabValidationError(
        f"{field_name} must be a boolean, finite number, or non-blank text label."
    )


def _metadata_mapping(value: Any) -> Mapping[str, Any]:
    if value is None:
        return freeze_json_value({}, "metadata")
    if not isinstance(value, Mapping):
        raise ResearchLabValidationError("metadata must be a mapping when provided.")
    return freeze_json_value(value, "metadata")


def _variables_changed(value: Any) -> tuple[str, ...]:
    try:
        return freeze_text_sequence(value, "variables_changed")
    except ValidationError as exc:
        raise ResearchLabValidationError(str(exc)) from exc


def _metrics_mapping(value: Any, field_name: str) -> Mapping[str, float]:
    try:
        return freeze_metric_mapping(value, field_name)
    except ValidationError as exc:
        raise ResearchLabValidationError(str(exc)) from exc
