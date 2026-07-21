"""Append-only JSONL persistence for Research Lab experiment history."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from research_lab._jsonl_integrity import (
    _append_line as _shared_append_line,
    append_hashed_jsonl,
    read_hashed_jsonl,
)
from research_lab.exceptions import (
    ConflictingDuplicateError,
    DuplicateRecordError,
    IntegrityError,
)
from research_lab.schemas import ExperimentRecord
from research_lab.serialization import (
    canonical_experiment_history_row_json,
    canonical_experiment_record_json,
    experiment_record_hash,
)
from research_lab.validation import validate_experiment_record


ExperimentLogError = IntegrityError
ExperimentLogIntegrityError = IntegrityError
DuplicateExperimentError = DuplicateRecordError
ConflictingExperimentError = ConflictingDuplicateError
_LOCK_TIMEOUT_SECONDS = 5.0
_append_line = _shared_append_line


def read_experiment_history(path: str | Path) -> list[ExperimentRecord]:
    """Read every validated experiment row; malformed rows are never skipped."""

    return read_hashed_jsonl(
        path,
        record_label="experiment",
        id_label="experiment_id",
        decode_record=validate_experiment_record,
        canonical_record=canonical_experiment_record_json,
        hash_record=experiment_record_hash,
        get_id=lambda item: item.experiment_id,
        duplicate_error=DuplicateRecordError,
        conflict_error=ConflictingDuplicateError,
    )


def append_experiment(
    path: str | Path,
    record: ExperimentRecord | Mapping[str, Any],
) -> ExperimentRecord:
    """Append after complete-log verification under a cross-process lock.

    A process or operating-system crash can still leave an incomplete final row;
    subsequent reads reject that row and never skip it.
    """

    candidate = validate_experiment_record(record)
    return append_hashed_jsonl(
        path,
        candidate,
        read_records=read_experiment_history,
        canonical_record=canonical_experiment_record_json,
        canonical_row=canonical_experiment_history_row_json,
        get_id=lambda item: item.experiment_id,
        id_label="experiment_id",
        duplicate_error=DuplicateRecordError,
        conflict_error=ConflictingDuplicateError,
        append_line=_append_line,
        lock_timeout_seconds=_LOCK_TIMEOUT_SECONDS,
    )
