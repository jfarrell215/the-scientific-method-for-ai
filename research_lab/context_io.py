"""Strict JSON loading for model and version-change context."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from research_lab.assistant_schemas import ModelContext, VersionChange
from research_lab.assistant_serialization import (
    canonical_model_context_json,
    model_context_from_dict,
    version_change_from_dict,
)
from research_lab.exceptions import (
    ConflictingContextIdError,
    ContextError,
    DuplicateContextIdError,
    UnsupportedSchemaVersionError,
    ValidationError,
)


class _DuplicateJsonKeyError(ValueError):
    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(f"Duplicate JSON object key: {key!r}")


def load_model_contexts(path: str | Path) -> tuple[ModelContext, ...]:
    """Load a deterministically ordered JSON array of ModelContext records."""

    source = Path(path)
    raw = _read_json(source)
    if not isinstance(raw, list) or not raw:
        raise ContextError(f"{source}: model context file must contain a non-empty JSON array.")
    contexts: list[ModelContext] = []
    seen_identities: set[tuple[str, str]] = set()
    seen_context_ids: dict[str, str] = {}
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ContextError(f"{source}: context index {index} must be an object.")
        try:
            context = model_context_from_dict(item)
        except UnsupportedSchemaVersionError as exc:
            raise UnsupportedSchemaVersionError(f"{source}: context index {index}: {exc}") from exc
        except ValidationError as exc:
            raise ContextError(f"{source}: context index {index}: {exc}") from exc
        identity = (context.model_name, context.model_version)
        canonical = canonical_model_context_json(context)
        previous = seen_context_ids.get(context.context_id)
        if previous == canonical:
            raise DuplicateContextIdError(
                f"{source}: duplicate context_id: {context.context_id!r}."
            )
        if previous is not None:
            raise ConflictingContextIdError(
                f"{source}: conflicting context_id: {context.context_id!r}."
            )
        if identity in seen_identities:
            raise ContextError(f"{source}: duplicate model context identity: {identity}.")
        seen_identities.add(identity)
        seen_context_ids[context.context_id] = canonical
        contexts.append(context)
    return tuple(sorted(contexts, key=lambda item: (item.model_name, item.model_version, item.context_id)))


def load_version_change(path: str | Path) -> VersionChange:
    """Load one strict VersionChange JSON object."""

    source = Path(path)
    raw = _read_json(source)
    if not isinstance(raw, Mapping):
        raise ContextError(f"{source}: version change file must contain one JSON object.")
    try:
        return version_change_from_dict(raw)
    except UnsupportedSchemaVersionError as exc:
        raise UnsupportedSchemaVersionError(f"{source}: {exc}") from exc
    except ValidationError as exc:
        raise ContextError(f"{source}: {exc}") from exc


def select_model_contexts(
    contexts: tuple[ModelContext, ...],
    *,
    model_name: str,
    baseline_version: str,
    candidate_version: str,
) -> tuple[ModelContext, ModelContext]:
    """Select the exact two contexts required by one comparison."""

    indexed = {(item.model_name, item.model_version): item for item in contexts}
    try:
        baseline = indexed[(model_name, baseline_version)]
    except KeyError:
        raise ContextError(
            f"Missing ModelContext for {model_name!r} version {baseline_version!r}."
        ) from None
    try:
        candidate = indexed[(model_name, candidate_version)]
    except KeyError:
        raise ContextError(
            f"Missing ModelContext for {model_name!r} version {candidate_version!r}."
        ) from None
    return baseline, candidate


def _read_json(source: Path) -> Any:
    try:
        encoded = source.read_bytes()
    except OSError as exc:
        raise ContextError(f"{source}: unable to read context: {exc}") from exc
    try:
        text = encoded.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ContextError(f"{source}: invalid UTF-8 at byte {exc.start}.") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_strict_json_object,
            parse_constant=_reject_nonfinite,
        )
    except _DuplicateJsonKeyError as exc:
        raise ContextError(f"{source}: duplicate JSON key {exc.key!r}.") from exc
    except json.JSONDecodeError as exc:
        raise ContextError(f"{source}: invalid JSON: {exc.msg}.") from exc
    except ValueError as exc:
        raise ContextError(f"{source}: invalid JSON value: {exc}.") from exc


def _strict_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            raise _DuplicateJsonKeyError(key)
        output[key] = value
    return output


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"Non-finite JSON number {value!r} is not supported.")
