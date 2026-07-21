"""Strict canonical serialization for the OpenAI contract."""

from __future__ import annotations

import json
from collections.abc import Mapping
from hashlib import sha256
from typing import Any

from research_lab.assistant_schemas import RecommendationInput
from research_lab.assistant_serialization import canonical_recommendation_input_json
from research_lab.exceptions import OpenAIContractError
from research_lab.openai_schemas import (
    LIVE_API_PROVENANCE,
    OpenAIRecommendationAttempt,
    OpenAIRecommendationDraft,
    _SchemaInvalidDiagnostic,
)
from research_lab.serialization import _canonical_json, _json_value
from research_lab.validation import parse_timestamp


_DRAFT_FIELDS = (
    "schema_version",
    "recommendation_input_id",
    "recommendation_input_hash",
    "ranked_candidate_ids",
    "selected_candidate_id",
    "supporting_evidence_ids",
    "limitation_ids",
    "selection_reason_codes",
)

_ATTEMPT_FIELDS = (
    "schema_version",
    "attempt_id",
    "recommendation_input_id",
    "recommendation_input_hash",
    "provenance_mode",
    "model_id",
    "prompt_version",
    "response_schema_version",
    "client_request_id",
    "server_request_id",
    "started_at",
    "completed_at",
    "status",
    "input_token_count",
    "output_token_count",
    "response_hash",
    "recommendation_id",
    "validation_result",
    "rejection_category",
    "safe_error_summary",
)

_LIVE_ATTEMPT_FIELDS = (
    "response_id",
    "returned_model_id",
    "provider_response_status",
)

_LIVE_API_EXCEPTION_FIELDS = (
    "exception_category",
    "http_status",
    "provider_error_type",
    "provider_error_code",
)

_LIVE_INCOMPLETE_FIELDS = ("incomplete_reason",)
_LIVE_SCHEMA_INVALID_FIELDS = ("schema_invalid_stage", "schema_invalid_code")
_LIVE_SCHEMA_INVALID_ARRAY_FIELDS = ("schema_invalid_field",)
_LIVE_SEMANTIC_INVALID_FIELDS = ("semantic_invalid_code",)


class _DuplicateJsonKeyError(ValueError):
    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(f"Duplicate JSON object key: {key!r}")


class _NonfiniteJsonNumberError(ValueError):
    pass


def openai_recommendation_draft_to_dict(
    draft: OpenAIRecommendationDraft,
) -> dict[str, Any]:
    _require_instance(draft, OpenAIRecommendationDraft, "draft")
    return {
        "schema_version": draft.schema_version,
        "recommendation_input_id": draft.recommendation_input_id,
        "recommendation_input_hash": draft.recommendation_input_hash,
        "ranked_candidate_ids": list(draft.ranked_candidate_ids),
        "selected_candidate_id": draft.selected_candidate_id,
        "supporting_evidence_ids": list(draft.supporting_evidence_ids),
        "limitation_ids": list(draft.limitation_ids),
        "selection_reason_codes": list(draft.selection_reason_codes),
    }


def openai_recommendation_draft_from_dict(
    data: Mapping[str, Any],
) -> OpenAIRecommendationDraft:
    values = _record_values(
        data,
        _DRAFT_FIELDS,
        "OpenAIRecommendationDraft",
        schema_invalid_diagnostics=True,
    )
    for field_name in (
        "ranked_candidate_ids",
        "supporting_evidence_ids",
        "limitation_ids",
        "selection_reason_codes",
    ):
        if not isinstance(values[field_name], list):
            raise _SchemaInvalidDiagnostic(
                "draft_validation",
                "wrong_field_type",
                f"OpenAIRecommendationDraft.{field_name} must be a JSON array."
            )
        values[field_name] = tuple(values[field_name])
    return OpenAIRecommendationDraft(**values)


def parse_openai_recommendation_draft_json(
    payload: str | bytes,
) -> OpenAIRecommendationDraft:
    raw = _strict_json_loads(
        payload,
        "OpenAIRecommendationDraft",
        schema_invalid_diagnostics=True,
    )
    if not isinstance(raw, Mapping):
        raise _SchemaInvalidDiagnostic(
            "json_parse",
            "non_object_root",
            "OpenAIRecommendationDraft JSON must be an object.",
        )
    return openai_recommendation_draft_from_dict(raw)


def canonical_openai_recommendation_draft_json(
    draft: OpenAIRecommendationDraft,
) -> str:
    return _canonical_json(openai_recommendation_draft_to_dict(draft))


def openai_recommendation_draft_hash(
    draft: OpenAIRecommendationDraft,
) -> str:
    return sha256(
        canonical_openai_recommendation_draft_json(draft).encode("utf-8")
    ).hexdigest()


def recommendation_input_hash(package: RecommendationInput) -> str:
    _require_instance(package, RecommendationInput, "package")
    return sha256(canonical_recommendation_input_json(package).encode("utf-8")).hexdigest()


def openai_recommendation_attempt_to_dict(
    attempt: OpenAIRecommendationAttempt,
) -> dict[str, Any]:
    _require_instance(attempt, OpenAIRecommendationAttempt, "attempt")
    output = {
        "schema_version": attempt.schema_version,
        "attempt_id": attempt.attempt_id,
        "recommendation_input_id": attempt.recommendation_input_id,
        "recommendation_input_hash": attempt.recommendation_input_hash,
        "provenance_mode": attempt.provenance_mode,
        "model_id": attempt.model_id,
        "prompt_version": attempt.prompt_version,
        "response_schema_version": attempt.response_schema_version,
        "client_request_id": attempt.client_request_id,
        "server_request_id": attempt.server_request_id,
        "started_at": _json_value(attempt.started_at),
        "completed_at": _json_value(attempt.completed_at),
        "status": attempt.status,
        "input_token_count": attempt.input_token_count,
        "output_token_count": attempt.output_token_count,
        "response_hash": attempt.response_hash,
        "recommendation_id": attempt.recommendation_id,
        "validation_result": attempt.validation_result,
        "rejection_category": attempt.rejection_category,
        "safe_error_summary": attempt.safe_error_summary,
    }
    if attempt.provenance_mode == LIVE_API_PROVENANCE:
        output.update(
            {
                "response_id": attempt.response_id,
                "returned_model_id": attempt.returned_model_id,
                "provider_response_status": attempt.provider_response_status,
            }
        )
        if attempt.exception_category is not None:
            output.update(
                {
                    "exception_category": attempt.exception_category,
                    "http_status": attempt.http_status,
                    "provider_error_type": attempt.provider_error_type,
                    "provider_error_code": attempt.provider_error_code,
                }
            )
        if attempt.incomplete_reason is not None:
            output["incomplete_reason"] = attempt.incomplete_reason
        if attempt.schema_invalid_stage is not None:
            output.update(
                {
                    "schema_invalid_stage": attempt.schema_invalid_stage,
                    "schema_invalid_code": attempt.schema_invalid_code,
                }
            )
        if attempt.schema_invalid_field is not None:
            output["schema_invalid_field"] = attempt.schema_invalid_field
        if attempt.semantic_invalid_code is not None:
            output["semantic_invalid_code"] = attempt.semantic_invalid_code
    return output


def openai_recommendation_attempt_from_dict(
    data: Mapping[str, Any],
) -> OpenAIRecommendationAttempt:
    is_live = (
        isinstance(data, Mapping)
        and data.get("provenance_mode") == LIVE_API_PROVENANCE
    )
    diagnostic_fields_present = (
        tuple(field for field in _LIVE_API_EXCEPTION_FIELDS if field in data)
        if isinstance(data, Mapping)
        else ()
    )
    incomplete_fields_present = (
        tuple(field for field in _LIVE_INCOMPLETE_FIELDS if field in data)
        if isinstance(data, Mapping)
        else ()
    )
    schema_invalid_fields_present = (
        tuple(field for field in _LIVE_SCHEMA_INVALID_FIELDS if field in data)
        if isinstance(data, Mapping)
        else ()
    )
    schema_invalid_array_fields_present = (
        tuple(field for field in _LIVE_SCHEMA_INVALID_ARRAY_FIELDS if field in data)
        if isinstance(data, Mapping)
        else ()
    )
    semantic_invalid_fields_present = (
        tuple(field for field in _LIVE_SEMANTIC_INVALID_FIELDS if field in data)
        if isinstance(data, Mapping)
        else ()
    )
    if incomplete_fields_present and not is_live:
        raise OpenAIContractError(
            "incomplete_reason requires live_api provenance."
        )
    if incomplete_fields_present and data.get("status") != "incomplete":
        raise OpenAIContractError(
            "incomplete_reason is permitted only for incomplete attempts."
        )
    if schema_invalid_fields_present and (
        not is_live
        or data.get("status") != "schema_invalid"
        or len(schema_invalid_fields_present) != len(_LIVE_SCHEMA_INVALID_FIELDS)
    ):
        missing = sorted(
            set(_LIVE_SCHEMA_INVALID_FIELDS) - set(schema_invalid_fields_present)
        )
        if missing:
            raise OpenAIContractError(
                "OpenAIRecommendationAttempt is missing required schema-invalid "
                f"diagnostic fields: {missing}."
            )
        if not is_live:
            raise OpenAIContractError(
                "Schema-invalid diagnostic fields require live_api provenance."
            )
        raise OpenAIContractError(
            "Schema-invalid diagnostic fields require schema_invalid status."
        )
    if schema_invalid_array_fields_present:
        if data.get("schema_invalid_field") is None:
            raise OpenAIContractError(
                "schema_invalid_field must be a non-null closed local field when present."
            )
        if not is_live:
            raise OpenAIContractError(
                "schema_invalid_field requires live_api provenance."
            )
        if data.get("status") != "schema_invalid":
            raise OpenAIContractError(
                "schema_invalid_field requires schema_invalid status."
            )
    if semantic_invalid_fields_present:
        if not is_live:
            raise OpenAIContractError(
                "semantic_invalid_code requires live_api provenance."
            )
        if data.get("status") != "semantic_invalid":
            raise OpenAIContractError(
                "semantic_invalid_code requires semantic_invalid status."
            )
        if data.get("semantic_invalid_code") is None:
            raise OpenAIContractError(
                "semantic_invalid_code must be a non-null closed local code when present."
            )
    if diagnostic_fields_present and (
        not is_live or len(diagnostic_fields_present) != len(_LIVE_API_EXCEPTION_FIELDS)
    ):
        missing = sorted(set(_LIVE_API_EXCEPTION_FIELDS) - set(diagnostic_fields_present))
        if missing:
            raise OpenAIContractError(
                "OpenAIRecommendationAttempt is missing required API exception fields: "
                f"{missing}."
            )
        raise OpenAIContractError(
            "API exception fields require live_api provenance."
        )
    if diagnostic_fields_present and data.get("exception_category") is None:
        raise OpenAIContractError(
            "API exception fields require a non-null exception_category."
        )
    fields = _ATTEMPT_FIELDS
    if is_live:
        fields += _LIVE_ATTEMPT_FIELDS
        if diagnostic_fields_present:
            fields += _LIVE_API_EXCEPTION_FIELDS
        if incomplete_fields_present:
            fields += _LIVE_INCOMPLETE_FIELDS
        if schema_invalid_fields_present:
            fields += _LIVE_SCHEMA_INVALID_FIELDS
        if schema_invalid_array_fields_present:
            fields += _LIVE_SCHEMA_INVALID_ARRAY_FIELDS
        if semantic_invalid_fields_present:
            fields += _LIVE_SEMANTIC_INVALID_FIELDS
    values = _record_values(data, fields, "OpenAIRecommendationAttempt")
    for field_name in _LIVE_API_EXCEPTION_FIELDS:
        values.setdefault(field_name, None)
    values.setdefault("incomplete_reason", None)
    values.setdefault("schema_invalid_stage", None)
    values.setdefault("schema_invalid_code", None)
    values.setdefault("schema_invalid_field", None)
    values.setdefault("semantic_invalid_code", None)
    values["started_at"] = parse_timestamp(values["started_at"], "started_at")
    values["completed_at"] = parse_timestamp(values["completed_at"], "completed_at")
    return OpenAIRecommendationAttempt(**values)


def parse_openai_recommendation_attempt_json(
    payload: str | bytes,
) -> OpenAIRecommendationAttempt:
    raw = _strict_json_loads(payload, "OpenAIRecommendationAttempt")
    if not isinstance(raw, Mapping):
        raise OpenAIContractError("OpenAIRecommendationAttempt JSON must be an object.")
    return openai_recommendation_attempt_from_dict(raw)


def canonical_openai_recommendation_attempt_json(
    attempt: OpenAIRecommendationAttempt,
) -> str:
    return _canonical_json(openai_recommendation_attempt_to_dict(attempt))


def openai_recommendation_attempt_hash(
    attempt: OpenAIRecommendationAttempt | Mapping[str, Any],
) -> str:
    typed = (
        attempt
        if isinstance(attempt, OpenAIRecommendationAttempt)
        else openai_recommendation_attempt_from_dict(attempt)
    )
    return sha256(
        canonical_openai_recommendation_attempt_json(typed).encode("utf-8")
    ).hexdigest()


def openai_recommendation_attempt_history_row_to_dict(
    attempt: OpenAIRecommendationAttempt,
) -> dict[str, Any]:
    return {
        "record_hash": openai_recommendation_attempt_hash(attempt),
        "record": openai_recommendation_attempt_to_dict(attempt),
    }


def canonical_openai_recommendation_attempt_history_row_json(
    attempt: OpenAIRecommendationAttempt,
) -> str:
    return _canonical_json(openai_recommendation_attempt_history_row_to_dict(attempt))


def _record_values(
    data: Mapping[str, Any],
    fields: tuple[str, ...],
    record_name: str,
    *,
    schema_invalid_diagnostics: bool = False,
) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise OpenAIContractError(f"{record_name} must be a mapping.")
    values = dict(data)
    expected = set(fields)
    missing = sorted(expected - set(values))
    unknown = sorted(set(values) - expected)
    if missing:
        if schema_invalid_diagnostics:
            raise _SchemaInvalidDiagnostic(
                "draft_validation",
                "missing_field",
                f"{record_name} is missing required fields.",
            )
        raise OpenAIContractError(f"{record_name} is missing required fields: {missing}.")
    if unknown:
        if schema_invalid_diagnostics:
            raise _SchemaInvalidDiagnostic(
                "draft_validation",
                "unknown_field",
                f"{record_name} contains unknown fields.",
            )
        raise OpenAIContractError(f"{record_name} contains unknown fields: {unknown}.")
    return values


def _strict_json_loads(
    payload: str | bytes,
    record_name: str,
    *,
    schema_invalid_diagnostics: bool = False,
) -> Any:
    if isinstance(payload, bytes):
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            if schema_invalid_diagnostics:
                raise _SchemaInvalidDiagnostic(
                    "json_parse",
                    "json_syntax",
                    f"{record_name} contains invalid UTF-8.",
                ) from exc
            raise OpenAIContractError(
                f"{record_name} contains invalid UTF-8 at byte {exc.start}."
            ) from exc
    elif isinstance(payload, str):
        text = payload
    else:
        if schema_invalid_diagnostics:
            raise _SchemaInvalidDiagnostic(
                "json_parse",
                "json_syntax",
                f"{record_name} payload must be text or bytes.",
            )
        raise OpenAIContractError(f"{record_name} payload must be text or bytes.")
    try:
        return json.loads(
            text,
            object_pairs_hook=_strict_json_object,
            parse_constant=_reject_nonfinite,
        )
    except _DuplicateJsonKeyError as exc:
        if schema_invalid_diagnostics:
            raise _SchemaInvalidDiagnostic(
                "json_parse",
                "duplicate_object_key",
                f"{record_name} contains a duplicate JSON key.",
            ) from exc
        raise OpenAIContractError(
            f"{record_name} contains duplicate JSON key {exc.key!r}."
        ) from exc
    except _NonfiniteJsonNumberError as exc:
        if schema_invalid_diagnostics:
            raise _SchemaInvalidDiagnostic(
                "json_parse",
                "nonfinite_number",
                f"{record_name} contains a Non-finite JSON number.",
            ) from exc
        raise OpenAIContractError(
            f"{record_name} contains invalid JSON value: {exc}."
        ) from exc
    except json.JSONDecodeError as exc:
        if schema_invalid_diagnostics:
            raise _SchemaInvalidDiagnostic(
                "json_parse",
                "json_syntax",
                f"{record_name} contains invalid JSON.",
            ) from exc
        raise OpenAIContractError(f"{record_name} contains invalid JSON: {exc.msg}.") from exc
    except ValueError as exc:
        if schema_invalid_diagnostics:
            raise _SchemaInvalidDiagnostic(
                "json_parse",
                "json_syntax",
                f"{record_name} contains invalid JSON.",
            ) from None
        raise OpenAIContractError(f"{record_name} contains invalid JSON value: {exc}.") from exc
    except RecursionError:
        if schema_invalid_diagnostics:
            raise _SchemaInvalidDiagnostic(
                "json_parse",
                "json_syntax",
                f"{record_name} contains invalid JSON.",
            ) from None
        raise


def _strict_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            raise _DuplicateJsonKeyError(key)
        output[key] = value
    return output


def _reject_nonfinite(value: str) -> None:
    raise _NonfiniteJsonNumberError(
        f"Non-finite JSON number {value!r} is not supported."
    )


def _require_instance(value: Any, expected_type: type[Any], field_name: str) -> None:
    if not isinstance(value, expected_type):
        raise OpenAIContractError(
            f"{field_name} must be a {expected_type.__name__} instance."
        )
