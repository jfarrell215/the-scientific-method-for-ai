"""Immutable normalization helpers for persistent Research Lab records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from types import MappingProxyType
from typing import Any

from research_lab.exceptions import ValidationError


def freeze_json_value(value: Any, field_path: str) -> Any:
    """Recursively copy JSON-compatible values into immutable containers."""

    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValidationError(f"{field_path} must contain only finite numbers.")
        return value
    if isinstance(value, Mapping):
        items: list[tuple[str, Any]] = []
        for key, nested_value in value.items():
            if not isinstance(key, str):
                raise ValidationError(f"{field_path} keys must be strings.")
            items.append((key, nested_value))
        return MappingProxyType(
            {
                key: freeze_json_value(nested_value, f"{field_path}.{key}")
                for key, nested_value in sorted(items, key=lambda item: item[0])
            }
        )
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return tuple(
            freeze_json_value(nested_value, f"{field_path}[{index}]")
            for index, nested_value in enumerate(value)
        )
    raise ValidationError(f"{field_path} must contain JSON-compatible values.")


def freeze_metric_mapping(value: Any, field_name: str) -> Mapping[str, float]:
    """Copy metric mappings into sorted immutable mappings."""

    if not isinstance(value, Mapping) or not value:
        raise ValidationError(
            f"{field_name} must be a non-empty mapping of metric names to numbers."
        )

    output: dict[str, float] = {}
    for metric_name, metric_value in value.items():
        if not isinstance(metric_name, str) or not metric_name.strip():
            raise ValidationError(f"{field_name} metric names must be non-blank text.")
        if isinstance(metric_value, bool) or not isinstance(metric_value, (int, float)):
            raise ValidationError(
                f"{field_name}.{metric_name} must be a finite number."
            )
        try:
            parsed = float(metric_value)
        except OverflowError as exc:
            raise ValidationError(
                f"{field_name}.{metric_name} must be a finite number."
            ) from exc
        if not isfinite(parsed):
            raise ValidationError(
                f"{field_name}.{metric_name} must be a finite number."
            )
        output[metric_name] = parsed
    return MappingProxyType(dict(sorted(output.items())))


def freeze_text_sequence(value: Any, field_name: str) -> tuple[str, ...]:
    """Copy a non-empty text sequence into an immutable tuple."""

    if (
        isinstance(value, (str, bytes, bytearray))
        or not isinstance(value, Sequence)
        or not value
    ):
        raise ValidationError(
            f"{field_name} must be a non-empty sequence of text values."
        )

    output: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValidationError(
                f"{field_name} must contain only non-blank text values."
            )
        output.append(item)
    return tuple(output)
