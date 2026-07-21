"""Shared strict, integrity-hashed append-only JSONL mechanics."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TypeVar

from research_lab._file_lock import exclusive_file_lock
from research_lab.exceptions import (
    IntegrityError,
    UnsupportedSchemaVersionError,
    ValidationError,
)


T = TypeVar("T")
_LOCK_TIMEOUT_SECONDS = 5.0


class _DuplicateJsonKeyError(ValueError):
    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(f"Duplicate JSON object key: {key!r}")


def read_hashed_jsonl(
    path: str | Path,
    *,
    record_label: str,
    id_label: str,
    decode_record: Callable[[Mapping[str, Any]], T],
    canonical_record: Callable[[T], str],
    hash_record: Callable[[Mapping[str, Any]], str],
    get_id: Callable[[T], str],
    duplicate_error: type[Exception],
    conflict_error: type[Exception],
) -> list[T]:
    """Read and verify every row; no malformed or corrupted row is skipped."""

    source = Path(path)
    if not source.exists():
        return []
    records: list[T] = []
    seen: dict[str, str] = {}
    with source.open("rb") as handle:
        for line_number, encoded_line in enumerate(handle, start=1):
            prefix = f"{source}:{line_number}"
            if not encoded_line.endswith(b"\n"):
                raise IntegrityError(f"{prefix}: unterminated JSONL row.")
            try:
                line = encoded_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise IntegrityError(
                    f"{prefix}: invalid UTF-8 at row byte {exc.start + 1}."
                ) from exc
            if not line.strip():
                raise IntegrityError(f"{prefix}: empty JSONL row.")
            try:
                raw = json.loads(
                    line,
                    object_pairs_hook=_strict_json_object,
                    parse_constant=_reject_nonfinite,
                )
            except _DuplicateJsonKeyError as exc:
                raise IntegrityError(
                    f"{prefix}: duplicate JSON object key {exc.key!r}."
                ) from exc
            except json.JSONDecodeError as exc:
                raise IntegrityError(f"{prefix}: invalid JSON: {exc.msg}.") from exc
            except ValueError as exc:
                raise IntegrityError(f"{prefix}: invalid JSON value: {exc}.") from exc
            if not isinstance(raw, Mapping):
                raise IntegrityError(f"{prefix}: {record_label} row must be an object.")
            if set(raw) == {"record"}:
                raise IntegrityError(f"{prefix}: record_hash is required.")
            if set(raw) == {"record_hash"}:
                raise IntegrityError(f"{prefix}: record is required.")
            if set(raw) != {"record_hash", "record"}:
                raise IntegrityError(
                    f"{prefix}: {record_label} row must contain only record and record_hash."
                )
            stored_hash = _stored_hash(raw["record_hash"], prefix)
            raw_record = raw["record"]
            if not isinstance(raw_record, Mapping):
                raise IntegrityError(f"{prefix}: record must be an object.")
            try:
                calculated_hash = hash_record(raw_record)
            except UnsupportedSchemaVersionError as exc:
                raise UnsupportedSchemaVersionError(f"{prefix}: {exc}") from exc
            except ValidationError as exc:
                raise IntegrityError(
                    f"{prefix}: invalid {record_label} row: {exc}"
                ) from exc
            if stored_hash != calculated_hash:
                raise IntegrityError(f"{prefix}: record_hash mismatch.")
            try:
                record = decode_record(raw_record)
            except UnsupportedSchemaVersionError as exc:
                raise UnsupportedSchemaVersionError(f"{prefix}: {exc}") from exc
            except ValidationError as exc:
                raise IntegrityError(
                    f"{prefix}: invalid {record_label} row: {exc}"
                ) from exc
            identifier = get_id(record)
            canonical = canonical_record(record)
            previous = seen.get(identifier)
            if previous == canonical:
                raise duplicate_error(
                    f"{prefix}: duplicate {id_label} {identifier}."
                )
            if previous is not None:
                raise conflict_error(
                    f"{prefix}: conflicting duplicate {id_label} {identifier}."
                )
            seen[identifier] = canonical
            records.append(record)
    return records


def append_hashed_jsonl(
    path: str | Path,
    record: T,
    *,
    read_records: Callable[[str | Path], list[T]],
    canonical_record: Callable[[T], str],
    canonical_row: Callable[[T], str],
    get_id: Callable[[T], str],
    id_label: str,
    duplicate_error: type[Exception],
    conflict_error: type[Exception],
    existing_policy: Callable[[list[T], T], None] | None = None,
    append_line: Callable[[Path, str], None] | None = None,
    lock_timeout_seconds: float = _LOCK_TIMEOUT_SECONDS,
) -> T:
    """Validate the complete log under lock and append one synced row."""

    destination = Path(path)
    candidate_json = canonical_record(record)
    candidate_id = get_id(record)
    with exclusive_file_lock(destination, timeout_seconds=lock_timeout_seconds):
        existing_records = read_records(destination)
        for existing in existing_records:
            if get_id(existing) != candidate_id:
                continue
            if canonical_record(existing) == candidate_json:
                raise duplicate_error(f"Duplicate {id_label}: {candidate_id}")
            raise conflict_error(f"Conflicting {id_label}: {candidate_id}")
        if existing_policy is not None:
            existing_policy(existing_records, record)
        writer = append_line or _append_line
        writer(destination, canonical_row(record))
    return record


def _strict_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            raise _DuplicateJsonKeyError(key)
        output[key] = value
    return output


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"Non-finite JSON number {value!r} is not supported.")


def _stored_hash(value: Any, prefix: str) -> str:
    if not isinstance(value, str):
        raise IntegrityError(f"{prefix}: record_hash must be a string.")
    if len(value) != 64:
        raise IntegrityError(f"{prefix}: record_hash must be exactly 64 characters.")
    if any(character not in "0123456789abcdef" for character in value):
        raise IntegrityError(
            f"{prefix}: record_hash must contain lowercase hexadecimal characters."
        )
    return value


def _append_line(path: Path, line: str) -> None:
    if "\n" in line or "\r" in line:
        raise IntegrityError("Canonical integrity-log rows must contain exactly one line.")
    payload = f"{line}\n".encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, flags, 0o666)
    except OSError as exc:
        raise IntegrityError(f"Failed to open integrity log for append: {path}") from exc
    try:
        with os.fdopen(fd, "ab", buffering=0) as handle:
            fd = -1
            written = handle.write(payload)
            if written != len(payload):
                raise IntegrityError(
                    f"Incomplete integrity-log append: wrote {written} of {len(payload)} bytes."
                )
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise IntegrityError(f"Failed to append integrity log: {path}") from exc
    finally:
        if fd != -1:
            os.close(fd)
