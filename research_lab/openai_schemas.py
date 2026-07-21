"""Immutable records for simulated and live OpenAI recommendation attempts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
import re

from research_lab.assistant_schemas import PROMPT_VERSION
from research_lab.exceptions import (
    OpenAIContractError,
    UnsupportedSchemaVersionError,
    ValidationError,
)
from research_lab.schema_versions import DEFAULT_SCHEMA_VERSION, validate_schema_version


OPENAI_DRAFT_SCHEMA_VERSION = DEFAULT_SCHEMA_VERSION
OPENAI_ATTEMPT_SCHEMA_VERSION = DEFAULT_SCHEMA_VERSION
SIMULATED_OFFLINE_PROVENANCE = "simulated_offline"
LIVE_API_PROVENANCE = "live_api"
OPENAI_PROVENANCE_MODES = frozenset(
    {SIMULATED_OFFLINE_PROVENANCE, LIVE_API_PROVENANCE}
)
OPENAI_CONTRACT_MODEL_IDENTIFIER = "openai-simulated-offline-v1"
OPENAI_SAFE_ERROR_SUMMARY_MAX_LENGTH = 512
OPENAI_PROVIDER_ERROR_IDENTIFIER_MAX_LENGTH = 64
OPENAI_HTTP_STATUS_MIN = 400
OPENAI_HTTP_STATUS_MAX = 599
OPENAI_INCOMPLETE_REASONS = frozenset({"max_output_tokens", "content_filter"})
OPENAI_SCHEMA_INVALID_STAGES = frozenset(
    {"response_structure", "json_parse", "draft_validation"}
)
_SCHEMA_INVALID_CODES_BY_STAGE = {
    "response_structure": frozenset(
        {
            "unsafe_response_metadata",
            "output_cardinality",
            "unexpected_output_item",
            "message_role",
            "message_status",
            "content_cardinality",
            "unexpected_content_type",
            "annotations_present",
            "text_missing",
            "text_not_string",
            "text_empty",
            "text_oversized",
        }
    ),
    "json_parse": frozenset(
        {
            "json_syntax",
            "duplicate_object_key",
            "nonfinite_number",
            "non_object_root",
        }
    ),
    "draft_validation": frozenset(
        {
            "missing_field",
            "unknown_field",
            "wrong_field_type",
            "invalid_identifier",
            "invalid_hash",
            "empty_required_array",
            "duplicate_array_value",
            "array_order",
            "unsupported_reason_code",
            "invalid_schema_version",
        }
    ),
}
OPENAI_SCHEMA_INVALID_CODES = frozenset(
    code
    for codes in _SCHEMA_INVALID_CODES_BY_STAGE.values()
    for code in codes
)
OPENAI_SCHEMA_INVALID_ARRAY_FIELDS = frozenset(
    {
        "supporting_evidence_ids",
        "limitation_ids",
        "selection_reason_codes",
    }
)
OPENAI_SEMANTIC_INVALID_CODES = frozenset(
    {
        "input_id_mismatch",
        "input_hash_mismatch",
        "no_eligible_candidate",
        "candidate_ranking_mismatch",
        "selected_candidate_not_first",
        "evidence_scope_mismatch",
        "substantive_evidence_missing",
        "limitation_set_mismatch",
        "reason_code_incompatible",
        "finalized_recommendation_invariant",
        "live_binding_invariant",
    }
)

OPENAI_API_EXCEPTION_CATEGORIES = frozenset(
    {
        "authentication_error",
        "permission_denied",
        "bad_request",
        "not_found",
        "unprocessable_entity",
        "rate_limited",
        "conflict",
        "internal_server_error",
        "api_status_error",
    }
)

_EXCEPTION_CATEGORY_STATUS = {
    "authentication_error": "configuration_error",
    "permission_denied": "configuration_error",
    "bad_request": "configuration_error",
    "not_found": "configuration_error",
    "unprocessable_entity": "configuration_error",
    "rate_limited": "rate_limited",
    "conflict": "transport_error",
    "internal_server_error": "transport_error",
    "api_status_error": "transport_error",
}

_EXCEPTION_CATEGORY_HTTP_STATUS = {
    "authentication_error": 401,
    "permission_denied": 403,
    "bad_request": 400,
    "not_found": 404,
    "unprocessable_entity": 422,
    "rate_limited": 429,
    "conflict": 409,
}

OPENAI_SELECTION_REASON_CODES = frozenset(
    {
        "strongest_direct_evidence",
        "addresses_documented_regression",
        "tests_unresolved_limitation",
        "validates_observed_improvement",
        "resolves_conflicting_metrics",
        "strongest_relevant_prior_experiment",
        "highest_expected_information_gain",
    }
)

OPENAI_ATTEMPT_STATUSES = frozenset(
    {
        "accepted",
        "refused",
        "incomplete",
        "transport_error",
        "rate_limited",
        "schema_invalid",
        "semantic_invalid",
        "configuration_error",
    }
)

OPENAI_ATTEMPT_VALIDATION_RESULTS = frozenset(
    {"validated", "not_validated", "schema_rejected", "semantic_rejected"}
)

OPENAI_REJECTION_CATEGORIES = frozenset(
    {
        "provider_refusal",
        "incomplete_response",
        "transport_failure",
        "rate_limit",
        "schema_validation",
        "semantic_validation",
        "configuration",
    }
)

_STATUS_VALIDATION_RESULT = {
    "accepted": "validated",
    "refused": "not_validated",
    "incomplete": "not_validated",
    "transport_error": "not_validated",
    "rate_limited": "not_validated",
    "schema_invalid": "schema_rejected",
    "semantic_invalid": "semantic_rejected",
    "configuration_error": "not_validated",
}

_STATUS_REJECTION_CATEGORY = {
    "refused": "provider_refusal",
    "incomplete": "incomplete_response",
    "transport_error": "transport_failure",
    "rate_limited": "rate_limit",
    "schema_invalid": "schema_validation",
    "semantic_invalid": "semantic_validation",
    "configuration_error": "configuration",
}


class _SchemaInvalidDiagnostic(OpenAIContractError):
    """Internal failure carrying only a closed locally selected diagnostic."""

    def __init__(
        self,
        stage: str,
        code: str,
        message: str,
        *,
        field: str | None = None,
    ) -> None:
        if (
            stage not in OPENAI_SCHEMA_INVALID_STAGES
            or code not in _SCHEMA_INVALID_CODES_BY_STAGE[stage]
        ):
            raise RuntimeError("Invalid local schema-invalid diagnostic mapping.")
        is_array_order = stage == "draft_validation" and code == "array_order"
        if is_array_order != (field is not None):
            raise RuntimeError("Invalid local schema-invalid field mapping.")
        if field is not None and field not in OPENAI_SCHEMA_INVALID_ARRAY_FIELDS:
            raise RuntimeError("Invalid local schema-invalid field mapping.")
        self.stage = stage
        self.code = code
        self.field = field
        super().__init__(message)


class _SchemaVersionDiagnostic(
    _SchemaInvalidDiagnostic,
    UnsupportedSchemaVersionError,
):
    pass


class _SemanticInvalidDiagnostic(OpenAIContractError):
    """Internal semantic failure carrying one closed local branch code."""

    def __init__(self, code: str, message: str) -> None:
        if code not in OPENAI_SEMANTIC_INVALID_CODES:
            raise RuntimeError("Invalid local semantic-invalid diagnostic mapping.")
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class OpenAIRecommendationDraft:
    """Untrusted identifier-only response produced by a future OpenAI adapter."""

    schema_version: str
    recommendation_input_id: str
    recommendation_input_hash: str
    ranked_candidate_ids: tuple[str, ...]
    selected_candidate_id: str
    supporting_evidence_ids: tuple[str, ...]
    limitation_ids: tuple[str, ...]
    selection_reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        try:
            schema_version = validate_schema_version(self.schema_version)
        except ValidationError as exc:
            raise _draft_validation_error(
                "invalid_schema_version",
                "OpenAI draft schema_version is invalid.",
            ) from exc
        object.__setattr__(self, "schema_version", schema_version)
        if self.schema_version != OPENAI_DRAFT_SCHEMA_VERSION:
            raise _draft_validation_error(
                "invalid_schema_version",
                "OpenAI draft schema_version is unsupported.",
            )
        object.__setattr__(
            self,
            "recommendation_input_id",
            _draft_derived_identifier(
                self.recommendation_input_id,
                "recommendation-input",
            ),
        )
        object.__setattr__(
            self,
            "recommendation_input_hash",
            _draft_sha256(self.recommendation_input_hash, "recommendation_input_hash"),
        )
        ranked = _draft_identifier_sequence(
            self.ranked_candidate_ids,
            "ranked_candidate_ids",
            prefix="candidate",
            allow_empty=False,
            canonicalize_order=False,
        )
        object.__setattr__(self, "ranked_candidate_ids", ranked)
        selected = _draft_prefixed_identifier(
            self.selected_candidate_id,
            "candidate",
            "selected_candidate_id",
        )
        object.__setattr__(self, "selected_candidate_id", selected)
        object.__setattr__(
            self,
            "supporting_evidence_ids",
            _draft_identifier_sequence(
                self.supporting_evidence_ids,
                "supporting_evidence_ids",
                allow_empty=False,
                canonicalize_order=True,
            ),
        )
        object.__setattr__(
            self,
            "limitation_ids",
            _draft_identifier_sequence(
                self.limitation_ids,
                "limitation_ids",
                allow_empty=True,
                canonicalize_order=True,
            ),
        )
        reasons = _draft_identifier_sequence(
            self.selection_reason_codes,
            "selection_reason_codes",
            allow_empty=False,
            canonicalize_order=True,
        )
        unsupported = sorted(set(reasons) - OPENAI_SELECTION_REASON_CODES)
        if unsupported:
            raise _draft_validation_error(
                "unsupported_reason_code",
                "Unsupported OpenAI selection reason codes.",
            )
        object.__setattr__(self, "selection_reason_codes", reasons)


@dataclass(frozen=True)
class OpenAIRecommendationAttempt:
    """Safe audit metadata for one simulated or live provider interaction.

    Provider and SDK identifiers are unverified metadata. This record documents
    application-observed execution and never authenticates provider origin.
    """

    attempt_id: str
    recommendation_input_id: str
    recommendation_input_hash: str
    provenance_mode: str
    model_id: str
    prompt_version: str
    response_schema_version: str
    client_request_id: str
    server_request_id: str | None
    started_at: datetime
    completed_at: datetime
    status: str
    input_token_count: int | None
    output_token_count: int | None
    response_hash: str | None
    recommendation_id: str | None
    validation_result: str
    rejection_category: str | None
    safe_error_summary: str | None
    schema_version: str = DEFAULT_SCHEMA_VERSION
    response_id: str | None = None
    returned_model_id: str | None = None
    provider_response_status: str | None = None
    exception_category: str | None = None
    http_status: int | None = None
    provider_error_type: str | None = None
    provider_error_code: str | None = None
    incomplete_reason: str | None = None
    schema_invalid_stage: str | None = None
    schema_invalid_code: str | None = None
    schema_invalid_field: str | None = None
    semantic_invalid_code: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "schema_version",
            validate_schema_version(self.schema_version),
        )
        if self.schema_version != OPENAI_ATTEMPT_SCHEMA_VERSION:
            raise OpenAIContractError(
                f"Unsupported OpenAI attempt schema version: {self.schema_version!r}."
            )
        object.__setattr__(
            self,
            "attempt_id",
            _segmented_identifier(self.attempt_id, "attempt", "attempt_id"),
        )
        object.__setattr__(
            self,
            "recommendation_input_id",
            _derived_identifier(self.recommendation_input_id, "recommendation-input"),
        )
        object.__setattr__(
            self,
            "recommendation_input_hash",
            _sha256(self.recommendation_input_hash, "recommendation_input_hash"),
        )
        if self.provenance_mode not in OPENAI_PROVENANCE_MODES:
            raise OpenAIContractError(
                f"Unsupported OpenAI attempt provenance: {self.provenance_mode!r}."
            )
        object.__setattr__(self, "model_id", _external_identifier(self.model_id, "model_id"))
        if self.prompt_version != PROMPT_VERSION:
            raise OpenAIContractError(
                f"Unsupported attempt prompt_version: {self.prompt_version!r}."
            )
        if self.response_schema_version != OPENAI_DRAFT_SCHEMA_VERSION:
            raise OpenAIContractError(
                "response_schema_version must match the OpenAI draft schema version."
            )
        object.__setattr__(
            self,
            "client_request_id",
            _segmented_identifier(
                self.client_request_id,
                "client-request",
                "client_request_id",
            ),
        )
        if self.server_request_id is not None:
            object.__setattr__(
                self,
                "server_request_id",
                _external_identifier(self.server_request_id, "server_request_id"),
            )
        for field_name in ("response_id", "returned_model_id"):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(
                    self,
                    field_name,
                    _external_identifier(value, field_name),
                )
        if self.provider_response_status is not None:
            object.__setattr__(
                self,
                "provider_response_status",
                _external_identifier(
                    self.provider_response_status,
                    "provider_response_status",
                ),
            )
        if self.provenance_mode == SIMULATED_OFFLINE_PROVENANCE and any(
            value is not None
            for value in (
                self.server_request_id,
                self.response_id,
                self.returned_model_id,
                self.provider_response_status,
                self.incomplete_reason,
                self.schema_invalid_stage,
                self.schema_invalid_code,
                self.schema_invalid_field,
                self.semantic_invalid_code,
            )
        ):
            raise OpenAIContractError(
                "A simulated_offline attempt cannot claim live provider metadata."
            )
        _aware_timestamp(self.started_at, "started_at")
        _aware_timestamp(self.completed_at, "completed_at")
        if self.completed_at < self.started_at:
            raise OpenAIContractError("completed_at cannot precede started_at.")
        if self.status not in OPENAI_ATTEMPT_STATUSES:
            raise OpenAIContractError(f"Unsupported OpenAI attempt status: {self.status!r}.")
        if self.incomplete_reason is not None:
            if self.provenance_mode != LIVE_API_PROVENANCE:
                raise OpenAIContractError(
                    "incomplete_reason requires live_api provenance."
                )
            if self.status != "incomplete":
                raise OpenAIContractError(
                    "incomplete_reason is permitted only for incomplete attempts."
                )
            if (
                not isinstance(self.incomplete_reason, str)
                or self.incomplete_reason not in OPENAI_INCOMPLETE_REASONS
            ):
                raise OpenAIContractError(
                    "incomplete_reason must use a supported incomplete reason."
                )
        schema_diagnostics = (
            self.schema_invalid_stage,
            self.schema_invalid_code,
        )
        if (self.schema_invalid_stage is None) != (self.schema_invalid_code is None):
            raise OpenAIContractError(
                "schema_invalid_stage and schema_invalid_code must appear together."
            )
        if any(value is not None for value in schema_diagnostics):
            if self.provenance_mode != LIVE_API_PROVENANCE:
                raise OpenAIContractError(
                    "Schema-invalid diagnostics require live_api provenance."
                )
            if self.status != "schema_invalid":
                raise OpenAIContractError(
                    "Schema-invalid diagnostics require schema_invalid status."
                )
            if (
                not isinstance(self.schema_invalid_stage, str)
                or self.schema_invalid_stage not in OPENAI_SCHEMA_INVALID_STAGES
            ):
                raise OpenAIContractError(
                    "schema_invalid_stage must use a supported local stage."
                )
            if (
                not isinstance(self.schema_invalid_code, str)
                or self.schema_invalid_code
                not in _SCHEMA_INVALID_CODES_BY_STAGE[self.schema_invalid_stage]
            ):
                raise OpenAIContractError(
                    "schema_invalid_code is incompatible with schema_invalid_stage."
                )
        if self.schema_invalid_field is not None:
            if (
                not isinstance(self.schema_invalid_field, str)
                or self.schema_invalid_field not in OPENAI_SCHEMA_INVALID_ARRAY_FIELDS
            ):
                raise OpenAIContractError(
                    "schema_invalid_field must use a supported local array field."
                )
            if self.provenance_mode != LIVE_API_PROVENANCE:
                raise OpenAIContractError(
                    "schema_invalid_field requires live_api provenance."
                )
            if self.status != "schema_invalid":
                raise OpenAIContractError(
                    "schema_invalid_field is permitted only for schema_invalid attempts."
                )
            if (
                self.schema_invalid_stage != "draft_validation"
                or self.schema_invalid_code != "array_order"
            ):
                raise OpenAIContractError(
                    "schema_invalid_field requires the draft_validation array_order diagnostic."
                )
        if self.semantic_invalid_code is not None:
            if self.provenance_mode != LIVE_API_PROVENANCE:
                raise OpenAIContractError(
                    "semantic_invalid_code requires live_api provenance."
                )
            if self.status != "semantic_invalid":
                raise OpenAIContractError(
                    "semantic_invalid_code is permitted only for semantic_invalid attempts."
                )
            if (
                not isinstance(self.semantic_invalid_code, str)
                or self.semantic_invalid_code not in OPENAI_SEMANTIC_INVALID_CODES
            ):
                raise OpenAIContractError(
                    "semantic_invalid_code must use a supported local semantic branch."
                )
        diagnostics = (
            self.http_status,
            self.provider_error_type,
            self.provider_error_code,
        )
        if self.exception_category is None:
            if any(value is not None for value in diagnostics):
                raise OpenAIContractError(
                    "API exception diagnostics require exception_category."
                )
        else:
            if self.provenance_mode != LIVE_API_PROVENANCE:
                raise OpenAIContractError(
                    "API exception diagnostics require live_api provenance."
                )
            if self.exception_category not in OPENAI_API_EXCEPTION_CATEGORIES:
                raise OpenAIContractError(
                    "exception_category must use a supported API exception category."
                )
            expected_status = _EXCEPTION_CATEGORY_STATUS[self.exception_category]
            if self.status != expected_status:
                raise OpenAIContractError(
                    f"exception_category {self.exception_category!r} requires status "
                    f"{expected_status!r}."
                )
            if self.http_status is not None:
                if (
                    isinstance(self.http_status, bool)
                    or not isinstance(self.http_status, int)
                    or not OPENAI_HTTP_STATUS_MIN
                    <= self.http_status
                    <= OPENAI_HTTP_STATUS_MAX
                ):
                    raise OpenAIContractError(
                        "http_status must be an integer from 400 through 599 or null."
                    )
                expected_http_status = _EXCEPTION_CATEGORY_HTTP_STATUS.get(
                    self.exception_category
                )
                if (
                    expected_http_status is not None
                    and self.http_status != expected_http_status
                ):
                    raise OpenAIContractError(
                        f"exception_category {self.exception_category!r} requires HTTP "
                        f"status {expected_http_status}."
                    )
                if (
                    self.exception_category == "internal_server_error"
                    and self.http_status < 500
                ):
                    raise OpenAIContractError(
                        "internal_server_error requires an HTTP 5xx status or null."
                    )
            object.__setattr__(
                self,
                "provider_error_type",
                _provider_error_identifier(
                    self.provider_error_type,
                    "provider_error_type",
                ),
            )
            object.__setattr__(
                self,
                "provider_error_code",
                _provider_error_identifier(
                    self.provider_error_code,
                    "provider_error_code",
                ),
            )
        for field_name in ("input_token_count", "output_token_count"):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise OpenAIContractError(
                    f"{field_name} must be a non-negative integer or null."
                )
        if self.response_hash is not None:
            object.__setattr__(
                self,
                "response_hash",
                _sha256(self.response_hash, "response_hash"),
            )
        if self.recommendation_id is not None:
            object.__setattr__(
                self,
                "recommendation_id",
                _derived_identifier(self.recommendation_id, "recommendation"),
            )
        if self.validation_result not in OPENAI_ATTEMPT_VALIDATION_RESULTS:
            raise OpenAIContractError(
                f"Unsupported attempt validation_result: {self.validation_result!r}."
            )
        expected_result = _STATUS_VALIDATION_RESULT[self.status]
        if self.validation_result != expected_result:
            raise OpenAIContractError(
                f"Status {self.status!r} requires validation_result {expected_result!r}."
            )
        if self.rejection_category is not None:
            if self.rejection_category not in OPENAI_REJECTION_CATEGORIES:
                raise OpenAIContractError(
                    f"Unsupported rejection_category: {self.rejection_category!r}."
                )
            expected_category = _STATUS_REJECTION_CATEGORY.get(self.status)
            if self.rejection_category != expected_category:
                raise OpenAIContractError(
                    f"Status {self.status!r} is incompatible with rejection_category "
                    f"{self.rejection_category!r}."
                )
        elif self.status != "accepted":
            raise OpenAIContractError(
                f"Status {self.status!r} requires its dedicated rejection_category."
            )
        if self.safe_error_summary is not None:
            _safe_error_summary(self.safe_error_summary)
        if self.status == "accepted":
            if self.recommendation_id is None or self.response_hash is None:
                raise OpenAIContractError(
                    "An accepted attempt requires recommendation_id and response_hash."
                )
            if self.rejection_category is not None or self.safe_error_summary is not None:
                raise OpenAIContractError(
                    "An accepted attempt cannot contain rejection or error fields."
                )
            if (
                self.provenance_mode == LIVE_API_PROVENANCE
                and self.provider_response_status != "completed"
            ):
                raise OpenAIContractError(
                    "An accepted live_api attempt requires a completed provider response."
                )
        else:
            if self.recommendation_id is not None:
                raise OpenAIContractError(
                    "A failed OpenAI attempt cannot reference a trusted recommendation."
                )
            if self.status == "semantic_invalid" and self.response_hash is None:
                raise OpenAIContractError(
                    "A semantic_invalid attempt requires its structured draft hash."
                )
            if self.status != "semantic_invalid" and self.response_hash is not None:
                raise OpenAIContractError(
                    "Only a parsed semantic_invalid draft may carry response_hash."
                )


def _draft_validation_error(
    code: str,
    message: str,
    *,
    field: str | None = None,
) -> _SchemaInvalidDiagnostic:
    if code == "invalid_schema_version":
        return _SchemaVersionDiagnostic("draft_validation", code, message, field=field)
    return _SchemaInvalidDiagnostic(
        "draft_validation",
        code,
        message,
        field=field,
    )


def _draft_identifier_sequence(
    value: Sequence[str],
    field_name: str,
    *,
    prefix: str | None = None,
    allow_empty: bool,
    canonicalize_order: bool,
) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise _draft_validation_error(
            "wrong_field_type",
            f"{field_name} must be an array of identifiers.",
        )
    output = tuple(value)
    if not output and not allow_empty:
        raise _draft_validation_error(
            "empty_required_array",
            f"{field_name} must not be empty.",
        )
    if any(not isinstance(item, str) or not item or item != item.strip() for item in output):
        raise _draft_validation_error(
            "invalid_identifier",
            f"{field_name} contains a blank or invalid identifier.",
        )
    if prefix is not None:
        for item in output:
            _draft_prefixed_identifier(item, prefix, field_name)
    if len(set(output)) != len(output):
        raise _draft_validation_error(
            "duplicate_array_value",
            f"{field_name} contains duplicate identifiers.",
        )
    if canonicalize_order:
        output = tuple(sorted(output))
    return output


def _draft_prefixed_identifier(value: str, prefix: str, field_name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        rf"{re.escape(prefix)}-[a-z0-9][a-z0-9._-]*",
        value,
    ):
        raise _draft_validation_error(
            "invalid_identifier",
            f"{field_name} must use the required lowercase identifier prefix.",
        )
    return value


def _draft_derived_identifier(value: str, prefix: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        rf"{re.escape(prefix)}-[0-9a-f]{{24}}",
        value,
    ):
        raise _draft_validation_error(
            "invalid_identifier",
            f"{prefix}_id must use the required derived identifier format.",
        )
    return value


def _draft_sha256(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise _draft_validation_error(
            "invalid_hash",
            f"{field_name} must be a lowercase SHA-256 hexadecimal digest.",
        )
    return value


def _identifier_sequence(
    value: Sequence[str],
    field_name: str,
    *,
    prefix: str | None = None,
    allow_empty: bool,
    require_sorted: bool,
) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise OpenAIContractError(f"{field_name} must be an array of identifiers.")
    output = tuple(value)
    if not output and not allow_empty:
        raise OpenAIContractError(f"{field_name} must not be empty.")
    if any(not isinstance(item, str) or not item or item != item.strip() for item in output):
        raise OpenAIContractError(f"{field_name} contains a blank or invalid identifier.")
    if prefix is not None:
        for item in output:
            _prefixed_identifier(item, prefix, field_name)
    if len(set(output)) != len(output):
        raise OpenAIContractError(f"{field_name} contains duplicate identifiers.")
    if require_sorted and output != tuple(sorted(output)):
        raise OpenAIContractError(f"{field_name} must be deterministically ordered.")
    return output


def _prefixed_identifier(value: str, prefix: str, field_name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        rf"{re.escape(prefix)}-[a-z0-9][a-z0-9._-]*",
        value,
    ):
        raise OpenAIContractError(
            f"{field_name} must use the {prefix!r} lowercase identifier prefix."
        )
    return value


def _segmented_identifier(value: str, prefix: str, field_name: str) -> str:
    if not isinstance(value, str) or not 12 <= len(value) <= 128 or not re.fullmatch(
        rf"{re.escape(prefix)}-[a-z0-9]+(?:-[a-z0-9]+)*",
        value,
    ):
        raise OpenAIContractError(
            f"{field_name} must use strict lowercase alphanumeric segments after "
            f"the {prefix!r} prefix."
        )
    _validate_safe_metadata(value, field_name)
    return value


def _derived_identifier(value: str, prefix: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        rf"{re.escape(prefix)}-[0-9a-f]{{24}}",
        value,
    ):
        raise OpenAIContractError(
            f"{prefix}_id must contain exactly 24 lowercase hexadecimal characters."
        )
    return value


def _external_identifier(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}",
        value,
    ):
        raise OpenAIContractError(
            f"{field_name} must be a bounded external identifier using safe characters."
        )
    _validate_safe_metadata(value, field_name)
    return value


def _provider_error_identifier(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(
        rf"[A-Za-z0-9][A-Za-z0-9._-]{{0,{OPENAI_PROVIDER_ERROR_IDENTIFIER_MAX_LENGTH - 1}}}",
        value,
    ):
        raise OpenAIContractError(
            f"{field_name} must be a bounded identifier using safe characters or null."
        )
    _validate_safe_metadata(value, field_name)
    return value


def _sha256(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise OpenAIContractError(
            f"{field_name} must be a lowercase SHA-256 hexadecimal digest."
        )
    return value


def _aware_timestamp(value: datetime, field_name: str) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise OpenAIContractError(f"{field_name} must be a timezone-aware datetime.")


def _validate_safe_metadata(value: str, field_name: str) -> None:
    _reject_control_characters(value, field_name)
    from research_lab.context_safety import validate_prompt_safe_text

    try:
        validate_prompt_safe_text(value, field_name)
    except ValidationError as exc:
        raise OpenAIContractError(str(exc)) from exc


def _safe_error_summary(value: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise OpenAIContractError(
            "safe_error_summary must be canonical non-blank text or null."
        )
    if len(value) > OPENAI_SAFE_ERROR_SUMMARY_MAX_LENGTH:
        raise OpenAIContractError(
            "safe_error_summary exceeds the 512-character diagnostic limit."
        )
    _validate_safe_metadata(value, "safe_error_summary")
    lowered = value.lower()
    if value.startswith(("{", "[")) or lowered.startswith(("http/", "<html")):
        raise OpenAIContractError(
            "safe_error_summary cannot contain a raw provider or HTTP payload."
        )
    if any(
        marker in lowered
        for marker in (
            "begin_untrusted_recommendation_input_json",
            "system_prompt",
            "user_prompt",
            "prompt:",
            "authorization:",
            "authorization header",
            "provider response",
            "raw response",
            "response body",
            "request body",
            "http body",
        )
    ):
        raise OpenAIContractError(
            "safe_error_summary cannot contain prompt or authorization payloads."
        )


def _reject_control_characters(value: str, field_name: str) -> None:
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise OpenAIContractError(f"{field_name} cannot contain control characters.")
