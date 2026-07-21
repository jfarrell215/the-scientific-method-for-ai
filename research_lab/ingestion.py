"""Strict standard-library CSV ingestion for domain-neutral Research Lab inputs.

Unknown columns are rejected because silently discarding them would lose input
semantics. Arbitrary source context belongs in the canonical ``metadata`` JSON
object column instead.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from research_lab.analysis_schemas import OutcomeDataset, PredictionDataset
from research_lab.exceptions import (
    ConflictingOutcomeError,
    ConflictingPredictionError,
    DuplicateOutcomeError,
    DuplicatePredictionError,
    IngestionError,
    ResearchLabError,
    UnsupportedPredictionTypeError,
    UnsupportedSchemaVersionError,
)
from research_lab.schemas import OutcomeRecord, PredictionRecord
from research_lab.validation import validate_outcome_record, validate_prediction_record


PREDICTION_REQUIRED_HEADERS = frozenset(
    {
        "schema_version",
        "prediction_id",
        "event_id",
        "model_name",
        "model_version",
        "prediction_timestamp",
        "prediction_type",
        "predicted_value",
    }
)
PREDICTION_OPTIONAL_HEADERS = frozenset(
    {"predicted_probability", "confidence", "metadata"}
)
PREDICTION_HEADERS = PREDICTION_REQUIRED_HEADERS | PREDICTION_OPTIONAL_HEADERS

OUTCOME_REQUIRED_HEADERS = frozenset(
    {
        "schema_version",
        "outcome_id",
        "event_id",
        "actual_value",
        "outcome_timestamp",
    }
)
OUTCOME_OPTIONAL_HEADERS = frozenset({"metadata"})
OUTCOME_HEADERS = OUTCOME_REQUIRED_HEADERS | OUTCOME_OPTIONAL_HEADERS


def ingest_predictions_csv(path: str | Path) -> PredictionDataset:
    """Load and validate every prediction row from a UTF-8 CSV file."""

    source = Path(path)
    header, raw_rows = _read_csv(source)
    _validate_header(source, header, PREDICTION_REQUIRED_HEADERS, PREDICTION_HEADERS)
    records: list[PredictionRecord] = []
    first_by_id: dict[str, tuple[int, PredictionRecord]] = {}
    for row_number, values in raw_rows:
        data = dict(zip(header, values))
        try:
            prediction_type = data["prediction_type"]
            record = validate_prediction_record(
                {
                    "schema_version": data["schema_version"],
                    "prediction_id": data["prediction_id"],
                    "event_id": data["event_id"],
                    "model_name": data["model_name"],
                    "model_version": data["model_version"],
                    "prediction_timestamp": data["prediction_timestamp"],
                    "prediction_type": prediction_type,
                    "predicted_value": _prediction_value(
                        data["predicted_value"],
                        prediction_type,
                    ),
                    "predicted_probability": _optional_float(
                        data.get("predicted_probability", ""),
                        "predicted_probability",
                    ),
                    "confidence": _confidence(data.get("confidence", "")),
                    "metadata": _metadata(data.get("metadata", "")),
                }
            )
        except (UnsupportedSchemaVersionError, UnsupportedPredictionTypeError) as exc:
            raise type(exc)(_row_error(source, row_number, str(exc))) from exc
        except (ResearchLabError, ValueError, json.JSONDecodeError) as exc:
            raise IngestionError(_row_error(source, row_number, str(exc))) from exc

        previous = first_by_id.get(record.prediction_id)
        if previous is not None:
            first_row, first_record = previous
            message = (
                f"{source}: row {row_number}: prediction_id {record.prediction_id!r} "
                f"was first seen on row {first_row}."
            )
            if record == first_record:
                raise DuplicatePredictionError(message)
            raise ConflictingPredictionError(message)
        first_by_id[record.prediction_id] = (row_number, record)
        records.append(record)

    return PredictionDataset(source_filename=source.name, records=tuple(records))


def ingest_outcomes_csv(path: str | Path) -> OutcomeDataset:
    """Load one authoritative outcome per event from a UTF-8 CSV file.

    Repeated identical IDs and repeated equivalent event outcomes are errors,
    not no-ops. Any value, timestamp, or metadata disagreement is a conflict.
    """

    source = Path(path)
    header, raw_rows = _read_csv(source)
    _validate_header(source, header, OUTCOME_REQUIRED_HEADERS, OUTCOME_HEADERS)
    records: list[OutcomeRecord] = []
    first_by_id: dict[str, tuple[int, OutcomeRecord]] = {}
    first_by_event: dict[str, tuple[int, OutcomeRecord]] = {}
    for row_number, values in raw_rows:
        data = dict(zip(header, values))
        try:
            record = validate_outcome_record(
                {
                    "schema_version": data["schema_version"],
                    "outcome_id": data["outcome_id"],
                    "event_id": data["event_id"],
                    "actual_value": _outcome_value(data["actual_value"]),
                    "outcome_timestamp": data["outcome_timestamp"],
                    "metadata": _metadata(data.get("metadata", "")),
                }
            )
        except UnsupportedSchemaVersionError as exc:
            raise UnsupportedSchemaVersionError(
                _row_error(source, row_number, str(exc))
            ) from exc
        except (ResearchLabError, ValueError, json.JSONDecodeError) as exc:
            raise IngestionError(_row_error(source, row_number, str(exc))) from exc

        previous_id = first_by_id.get(record.outcome_id)
        if previous_id is not None:
            first_row, first_record = previous_id
            message = (
                f"{source}: row {row_number}: outcome_id {record.outcome_id!r} "
                f"was first seen on row {first_row}."
            )
            if record == first_record:
                raise DuplicateOutcomeError(message)
            raise ConflictingOutcomeError(message)

        previous_event = first_by_event.get(record.event_id)
        if previous_event is not None:
            first_row, first_record = previous_event
            message = (
                f"{source}: row {row_number}: event_id {record.event_id!r} already "
                f"has an outcome on row {first_row}."
            )
            if _authoritative_outcome_content(record) == _authoritative_outcome_content(
                first_record
            ):
                raise DuplicateOutcomeError(message)
            raise ConflictingOutcomeError(message)

        first_by_id[record.outcome_id] = (row_number, record)
        first_by_event[record.event_id] = (row_number, record)
        records.append(record)

    return OutcomeDataset(source_filename=source.name, records=tuple(records))


def _read_csv(source: Path) -> tuple[list[str], list[tuple[int, list[str]]]]:
    try:
        encoded = source.read_bytes()
    except OSError as exc:
        raise IngestionError(f"{source}: unable to read input: {exc}") from exc
    try:
        decoded = encoded.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        row_number = encoded[: exc.start].count(b"\n") + 1
        raise IngestionError(
            _row_error(
                source,
                row_number,
                f"invalid UTF-8 input at byte {exc.start}",
            )
        ) from exc

    reader = csv.reader(io.StringIO(decoded, newline=""), strict=True)
    try:
        try:
            header = next(reader)
        except StopIteration:
            raise IngestionError(f"{source}: row 1: CSV file is empty.") from None
        rows: list[tuple[int, list[str]]] = []
        for row in reader:
            row_number = reader.line_num
            if len(row) != len(header):
                raise IngestionError(
                    _row_error(
                        source,
                        row_number,
                        f"expected {len(header)} columns but found {len(row)}",
                    )
                )
            rows.append((row_number, row))
        return header, rows
    except csv.Error as exc:
        row_number = reader.line_num or 1
        raise IngestionError(
            _row_error(source, row_number, f"malformed CSV: {exc}")
        ) from exc


def _validate_header(
    source: Path,
    header: list[str],
    required: frozenset[str],
    allowed: frozenset[str],
) -> None:
    if any(not name for name in header):
        raise IngestionError(f"{source}: row 1: header names must not be blank.")
    duplicates = sorted({name for name in header if header.count(name) > 1})
    if duplicates:
        raise IngestionError(f"{source}: row 1: duplicate headers: {duplicates}.")
    missing = sorted(required - set(header))
    if missing:
        raise IngestionError(f"{source}: row 1: missing required headers: {missing}.")
    extras = sorted(set(header) - allowed)
    if extras:
        raise IngestionError(
            f"{source}: row 1: unknown headers: {extras}. Store extra context in metadata."
        )


def _prediction_value(value: str, prediction_type: str) -> bool | float | str:
    if prediction_type in {"binary", "probability"}:
        return _boolean(value, "predicted_value")
    if prediction_type == "numeric":
        return _float(value, "predicted_value")
    if value != value.strip() or not value:
        raise ValueError("predicted_value must be a non-blank canonical label.")
    return value


def _outcome_value(value: str) -> bool | float | str:
    """Parse unambiguous JSON scalars, otherwise retain a classification label.

    Labels resembling JSON booleans or numbers can be supplied as JSON strings,
    for example ``\"true\"`` or ``\"1\"``.
    """
    if value != value.strip() or not value:
        raise ValueError("actual_value must be non-blank and must not have outer whitespace.")
    if value in {"true", "false"}:
        return value == "true"
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return value
    if isinstance(parsed, bool):
        return parsed
    if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
        return float(parsed)
    if isinstance(parsed, str) and parsed:
        return parsed
    raise ValueError("actual_value must be a boolean, finite number, or non-blank label.")


def _boolean(value: str, field_name: str) -> bool:
    if value not in {"true", "false"}:
        raise ValueError(f"{field_name} must be 'true' or 'false'.")
    return value == "true"


def _float(value: str, field_name: str) -> float:
    if not value or value != value.strip():
        raise ValueError(f"{field_name} must be a canonical finite number.")
    try:
        parsed = float(value)
    except ValueError:
        raise ValueError(f"{field_name} must be a canonical finite number.") from None
    return parsed


def _optional_float(value: str, field_name: str) -> float | None:
    return None if value == "" else _float(value, field_name)


def _confidence(value: str) -> float | str | None:
    if value == "":
        return None
    try:
        return _float(value, "confidence")
    except ValueError:
        if value != value.strip():
            raise ValueError("confidence must not have outer whitespace.") from None
        return value


def _metadata(value: str) -> dict[str, Any]:
    if value == "":
        return {}
    parsed = json.loads(value, object_pairs_hook=_unique_json_object)
    if not isinstance(parsed, dict):
        raise ValueError("metadata must be a JSON object.")
    return parsed


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            raise ValueError(f"metadata contains duplicate JSON key {key!r}.")
        output[key] = value
    return output


def _authoritative_outcome_content(record: OutcomeRecord) -> tuple[Any, ...]:
    return (
        record.event_id,
        record.actual_value,
        record.outcome_timestamp,
        dict(record.metadata),
    )


def _row_error(source: Path, row_number: int, message: str) -> str:
    return f"{source}: row {row_number}: {message}"
