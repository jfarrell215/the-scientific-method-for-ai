"""Conservative prompt-boundary safeguards for developer-supplied text."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from research_lab.assistant_schemas import ModelContext, RecommendationInput, VersionChange
from research_lab.exceptions import ValidationError


_UNSAFE_PATTERNS = (
    (
        "private key block",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----", re.IGNORECASE),
    ),
    (
        "credential assignment",
        re.compile(
            r"\b(?:api[\s_-]*key|access[\s_-]*token|auth[\s_-]*token|password|"
            r"passwd|client[\s_-]*secret)\s*[:=]\s*['\"]?[^\s,;'\"]{4,}",
            re.IGNORECASE,
        ),
    ),
    (
        "bearer token",
        re.compile(
            r"\b(?:authorization\s*:\s*)?bearer\s+[A-Za-z0-9._~+/-]{6,}",
            re.IGNORECASE,
        ),
    ),
    (
        "secret-bearing label",
        re.compile(r"\b(?:client[\s_-]+secret|private[\s_-]+key)\b", re.IGNORECASE),
    ),
    (
        "secret environment-variable assignment",
        re.compile(
            r"\b[A-Z][A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PWD)"
            r"[A-Z0-9_]*\s*=\s*[^\s]+",
        ),
    ),
    (
        "API-key-like value",
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{12,}|AKIA[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{20,})\b"
        ),
    ),
    (
        "credential-bearing URL",
        re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:]+:[^\s/@]+@", re.IGNORECASE),
    ),
    (
        "Windows local path",
        re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s'\"<>]+"),
    ),
    (
        "UNC network path",
        re.compile(r"(?<!\\)\\\\[^\\\s'\"<>]+\\[^\\\s'\"<>]+"),
    ),
    (
        "POSIX local path",
        re.compile(
            r"(?<![\w:/])/(?!/)(?:[^/\s'\"<>]+/)+[^/\s'\"<>]+"
        ),
    ),
    (
        "home-directory path",
        re.compile(r"(?<!\w)~[\\/][^\s'\"<>]+"),
    ),
    (
        "raw source code",
        re.compile(
            r"(?:^|[\s;])(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(|"
            r"(?:^|[\s;])class\s+[A-Za-z_]\w*\s*[:({]|"
            r"(?:^|[\s;])function\s+[A-Za-z_$]\w*\s*\(|"
            r"#include\s*[<\"]",
            re.IGNORECASE,
        ),
    ),
)

_SECRET_FIELD_NAMES = frozenset(
    {
        "api_key",
        "access_token",
        "auth_token",
        "bearer_token",
        "token",
        "password",
        "passwd",
        "secret",
        "client_secret",
        "private_key",
    }
)
_SOURCE_CODE_FIELD_NAMES = frozenset(
    {"raw_source_code", "source_code", "model_source"}
)


def validate_prompt_safe_text(value: str, field_path: str) -> None:
    """Reject common high-risk material before it reaches an AI prompt.

    This deliberately conservative safeguard does not claim comprehensive secret
    detection. It rejects recognizable credential, private-key, local source-path,
    and raw-code patterns rather than silently redacting evidence.
    """

    for label, pattern in _UNSAFE_PATTERNS:
        if pattern.search(value):
            raise ValidationError(
                f"{field_path} contains prohibited prompt material ({label})."
            )


def validate_recommendation_input_safety(package: RecommendationInput) -> None:
    """Validate every developer-controlled string that enters RecommendationInput."""

    for field_path, value in _developer_text_values(package):
        validate_prompt_safe_text(value, field_path)
    from research_lab.assistant_serialization import (
        _recommendation_input_to_dict_unchecked,
    )

    _validate_nested_value(
        _recommendation_input_to_dict_unchecked(package),
        "recommendation_input",
    )


def validate_source_context_safety(
    *,
    baseline_context: ModelContext,
    candidate_context: ModelContext,
    version_change: VersionChange,
    experiment_history: Sequence[Any],
    developer_constraints: Sequence[str],
    prohibited_actions: Sequence[str],
) -> None:
    """Reject unsafe source material before metadata is removed from prompt input."""

    for label, context in (
        ("baseline_model_context", baseline_context),
        ("candidate_model_context", candidate_context),
    ):
        for field_name, mapping in (
            ("feature_descriptions", context.feature_descriptions),
            ("rules", context.rules),
            ("thresholds", context.thresholds),
            ("components", context.components),
        ):
            for name in mapping:
                _validate_dynamic_field_name(
                    name,
                    f"{label}.{field_name}.{name}",
                )
    for label, value in (
        ("baseline_model_context.metadata", baseline_context.metadata),
        ("candidate_model_context.metadata", candidate_context.metadata),
        ("version_change.metadata", version_change.metadata),
        ("experiment_history", experiment_history),
        ("developer_constraints", developer_constraints),
        ("prohibited_actions", prohibited_actions),
    ):
        _validate_nested_value(value, label)


def _developer_text_values(
    package: RecommendationInput,
) -> Iterable[tuple[str, str]]:
    yield "project_label", package.project_label
    for label, context in (
        ("baseline_model_context", package.baseline_model_context),
        ("candidate_model_context", package.candidate_model_context),
    ):
        yield f"{label}.model_description", context.model_description
        yield f"{label}.developer_hypothesis", context.developer_hypothesis
        for name, description in context.feature_descriptions.items():
            yield f"{label}.feature_descriptions.{name}", description
        for name, description in context.rules.items():
            yield f"{label}.rules.{name}", description
        for name, description in context.components.items():
            yield f"{label}.components.{name}", description
        for field_name in (
            "known_constraints",
            "known_data_limitations",
            "prohibited_inputs",
        ):
            for index, value in enumerate(getattr(context, field_name)):
                yield f"{label}.{field_name}[{index}]", value

    change = package.version_change
    for field_name in (
        "objective",
        "hypothesis",
        "implementation_summary",
        "expected_effect",
    ):
        yield f"version_change.{field_name}", getattr(change, field_name)
    for index, value in enumerate(change.risks):
        yield f"version_change.risks[{index}]", value
    for candidate in package.experiment_candidates:
        yield f"experiment_candidate.{candidate.candidate_id}.hypothesis", candidate.hypothesis
        yield f"experiment_candidate.{candidate.candidate_id}.risk", candidate.risk
        for index, value in enumerate(candidate.limitation_refs):
            yield f"experiment_candidate.{candidate.candidate_id}.limitation_refs[{index}]", value

    for experiment in package.relevant_experiments:
        for field_name in (
            "objective",
            "hypothesis",
            "outcome",
            "conclusion",
            "human_decision",
            "human_decision_reason",
        ):
            yield (
                f"experiment.{experiment.experiment_id}.{field_name}",
                getattr(experiment, field_name),
            )
    for field_name in (
        "developer_constraints",
        "known_data_limitations",
        "historical_limitations",
        "prohibited_actions",
    ):
        for index, value in enumerate(getattr(package, field_name)):
            yield f"{field_name}[{index}]", value


def _validate_nested_value(value: Any, field_path: str) -> None:
    for nested_path, text in _nested_text_values(value, field_path):
        validate_prompt_safe_text(text, nested_path)


def _nested_text_values(value: Any, field_path: str) -> Iterable[tuple[str, str]]:
    if isinstance(value, str):
        yield field_path, value
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key)
            key_path = f"{field_path}.{key_text}"
            _validate_dynamic_field_name(key_text, key_path)
            yield from _nested_text_values(item, key_path)
        return
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for index, item in enumerate(value):
            yield from _nested_text_values(item, f"{field_path}[{index}]")


def _normalized_field_name(value: str) -> str:
    return re.sub(r"[\s_-]+", "_", value.strip().lower()).strip("_")


def _validate_dynamic_field_name(value: str, field_path: str) -> None:
    normalized = _normalized_field_name(value)
    if _is_secret_field_name(normalized):
        raise ValidationError(
            f"{field_path} is a prohibited secret-bearing field."
        )
    if normalized in _SOURCE_CODE_FIELD_NAMES:
        raise ValidationError(
            f"{field_path} is a prohibited raw source-code field."
        )
    validate_prompt_safe_text(value, field_path)


def _is_secret_field_name(value: str) -> bool:
    return value in _SECRET_FIELD_NAMES or value.endswith(
        ("_api_key", "_token", "_password", "_passwd", "_secret", "_private_key")
    )
