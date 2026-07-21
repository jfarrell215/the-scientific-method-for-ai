"""Central schema-version constants for persistent Research Lab records."""

from __future__ import annotations

from typing import Any

from research_lab.exceptions import UnsupportedSchemaVersionError

DEFAULT_SCHEMA_VERSION = "1.0"
SUPPORTED_SCHEMA_VERSIONS = frozenset({DEFAULT_SCHEMA_VERSION})
MISSING_SCHEMA_VERSION = object()


def validate_schema_version(value: Any) -> str:
    """Return a supported schema version or raise a dedicated schema error."""

    if value is MISSING_SCHEMA_VERSION:
        raise UnsupportedSchemaVersionError("schema_version is required.")
    if not isinstance(value, str):
        raise UnsupportedSchemaVersionError("schema_version must be a string.")
    if not value or value != value.strip():
        raise UnsupportedSchemaVersionError("schema_version must be non-empty.")
    if value not in SUPPORTED_SCHEMA_VERSIONS:
        supported = ", ".join(sorted(SUPPORTED_SCHEMA_VERSIONS))
        raise UnsupportedSchemaVersionError(
            f"Unsupported schema_version: {value!r}. Supported versions: {supported}."
        )
    return value
