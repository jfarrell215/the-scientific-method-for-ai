"""Single-request live OpenAI Responses API boundary."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import secrets
from typing import Any

from research_lab.assistant_schemas import (
    PROMPT_VERSION,
    Recommendation,
    RecommendationInput,
)
from research_lab.assistant_serialization import recommendation_input_to_dict
from research_lab.exceptions import OpenAIContractError
from research_lab.openai_attempt_log import append_openai_recommendation_attempt
from research_lab.openai_contract import (
    _bind_live_execution,
    finalize_openai_recommendation,
)
from research_lab.openai_schemas import (
    LIVE_API_PROVENANCE,
    OPENAI_INCOMPLETE_REASONS,
    OPENAI_DRAFT_SCHEMA_VERSION,
    OpenAIRecommendationAttempt,
    OpenAIRecommendationDraft,
    _SchemaInvalidDiagnostic,
    _SemanticInvalidDiagnostic,
    _external_identifier,
    _provider_error_identifier,
)
from research_lab.openai_serialization import (
    openai_recommendation_draft_hash,
    parse_openai_recommendation_draft_json,
    recommendation_input_hash,
)
from research_lab.prompting import build_prompt_payload
from research_lab.serialization import _json_value


DEFAULT_OPENAI_MODEL = "gpt-5.6-terra"
OPENAI_API_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_TIMEOUT_SECONDS = 60.0
MIN_OPENAI_TIMEOUT_SECONDS = 1.0
MAX_OPENAI_TIMEOUT_SECONDS = 300.0
OPENAI_MAX_OUTPUT_TOKENS = 4000
OPENAI_MAX_STRUCTURED_OUTPUT_CHARACTERS = 65_536

_SAFE_SUMMARIES = {
    "configuration_error": "OpenAI live configuration is unavailable.",
    "authentication_error": (
        "OpenAI live authentication or configuration was rejected."
    ),
    "transport_error": "OpenAI live transport failed.",
    "rate_limited": "OpenAI live request was rate limited.",
    "refused": "OpenAI declined to provide the structured recommendation draft.",
    "incomplete": "OpenAI response did not complete successfully.",
    "schema_invalid": (
        "OpenAI response did not match the required structured draft schema."
    ),
    "semantic_invalid": (
        "OpenAI draft failed the grounded semantic recommendation contract."
    ),
}

_ATTEMPT_OUTCOMES = {
    "accepted": ("validated", None),
    "refused": ("not_validated", "provider_refusal"),
    "incomplete": ("not_validated", "incomplete_response"),
    "transport_error": ("not_validated", "transport_failure"),
    "rate_limited": ("not_validated", "rate_limit"),
    "schema_invalid": ("schema_rejected", "schema_validation"),
    "semantic_invalid": ("semantic_rejected", "semantic_validation"),
    "configuration_error": ("not_validated", "configuration"),
}

_STRUCTURED_OUTPUT = "structured"
_REFUSAL_OUTPUT = "refused"
_INVALID_OUTPUT = "schema_invalid"


@dataclass(frozen=True)
class LiveOpenAIRecommendationResult:
    """Bounded result from one live adapter execution."""

    status: str
    attempt: OpenAIRecommendationAttempt
    recommendation: Recommendation | None
    draft: OpenAIRecommendationDraft | None

    def __post_init__(self) -> None:
        if self.status != self.attempt.status:
            raise OpenAIContractError("Live result status must match its attempt status.")
        if self.status == "accepted":
            if self.recommendation is None or self.draft is None:
                raise OpenAIContractError(
                    "An accepted live result requires its recommendation and draft."
                )
        elif self.recommendation is not None:
            raise OpenAIContractError(
                "A rejected live result cannot contain a trusted recommendation."
            )


@dataclass(frozen=True)
class _LiveConfiguration:
    api_key: str
    model_id: str
    timeout_seconds: float


def request_live_openai_recommendation(
    recommendation_input: RecommendationInput,
    *,
    attempt_log_path: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    _client_factory: Callable[..., Any] | None = None,
    _clock: Callable[[], datetime] | None = None,
    _identifier_factory: Callable[[str], str] | None = None,
    _sdk_loader: Callable[[], Any] | None = None,
) -> LiveOpenAIRecommendationResult:
    """Make one strict live request and finalize only through the semantic contract."""

    recommendation_input_to_dict(recommendation_input)
    prompt_payload = build_prompt_payload(recommendation_input)
    values = os.environ if environ is None else environ
    clock = _clock or _utcnow
    identifier_factory = _identifier_factory or _new_identifier
    started_at = clock()
    attempt_id = identifier_factory("attempt")
    client_request_id = identifier_factory("client-request")

    configuration, configuration_model = _read_configuration(values)
    if configuration is None:
        return _finish(
            recommendation_input,
            attempt_log_path=attempt_log_path,
            attempt_id=attempt_id,
            client_request_id=client_request_id,
            model_id=configuration_model,
            started_at=started_at,
            completed_at=clock(),
            status="configuration_error",
            safe_error_summary=_SAFE_SUMMARIES["configuration_error"],
        )

    sdk_loader = _sdk_loader or _load_openai_sdk
    try:
        sdk = sdk_loader()
    except (ImportError, ModuleNotFoundError):
        return _finish(
            recommendation_input,
            attempt_log_path=attempt_log_path,
            attempt_id=attempt_id,
            client_request_id=client_request_id,
            model_id=configuration.model_id,
            started_at=started_at,
            completed_at=clock(),
            status="configuration_error",
            safe_error_summary=_SAFE_SUMMARIES["configuration_error"],
        )

    client_factory = _client_factory or sdk.OpenAI
    if _client_factory is None and os.environ.get("OPENAI_CUSTOM_HEADERS"):
        return _finish(
            recommendation_input,
            attempt_log_path=attempt_log_path,
            attempt_id=attempt_id,
            client_request_id=client_request_id,
            model_id=configuration.model_id,
            started_at=started_at,
            completed_at=clock(),
            status="configuration_error",
            safe_error_summary=_SAFE_SUMMARIES["configuration_error"],
        )
    try:
        client = client_factory(
            api_key=configuration.api_key,
            admin_api_key="",
            organization="",
            project="",
            webhook_secret="",
            base_url=OPENAI_API_BASE_URL,
            default_headers={},
            timeout=configuration.timeout_seconds,
            max_retries=0,
        )
    except sdk.OpenAIError:
        return _finish(
            recommendation_input,
            attempt_log_path=attempt_log_path,
            attempt_id=attempt_id,
            client_request_id=client_request_id,
            model_id=configuration.model_id,
            started_at=started_at,
            completed_at=clock(),
            status="configuration_error",
            safe_error_summary=_SAFE_SUMMARIES["configuration_error"],
        )

    response: Any | None = None
    sdk_error: Any | None = None
    try:
        response = client.responses.create(
            model=configuration.model_id,
            instructions=prompt_payload.system_prompt,
            input=prompt_payload.user_prompt,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "openai_recommendation_draft",
                    "strict": True,
                    "schema": _json_value(prompt_payload.response_schema),
                }
            },
            reasoning={"effort": "none"},
            tools=[],
            parallel_tool_calls=False,
            background=False,
            store=False,
            stream=False,
            max_output_tokens=OPENAI_MAX_OUTPUT_TOKENS,
            extra_headers={"X-Client-Request-Id": client_request_id},
        )
    except sdk.APIError as exc:
        sdk_error = exc
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()

    if sdk_error is not None:
        return _finish_sdk_error(
            sdk_error,
            sdk,
            recommendation_input,
            attempt_log_path=attempt_log_path,
            attempt_id=attempt_id,
            client_request_id=client_request_id,
            model_id=configuration.model_id,
            started_at=started_at,
            completed_at=clock(),
        )
    return _process_response(
        response,
        recommendation_input,
        attempt_log_path=attempt_log_path,
        attempt_id=attempt_id,
        client_request_id=client_request_id,
        configured_model_id=configuration.model_id,
        started_at=started_at,
        completed_at=clock(),
    )


def _process_response(
    response: Any,
    package: RecommendationInput,
    *,
    attempt_log_path: str | Path | None,
    attempt_id: str,
    client_request_id: str,
    configured_model_id: str,
    started_at: datetime,
    completed_at: datetime,
) -> LiveOpenAIRecommendationResult:
    try:
        response_id = _optional_external_identifier(
            getattr(response, "id", None),
            "response_id",
        )
        server_request_id = _optional_external_identifier(
            getattr(response, "_request_id", None),
            "server_request_id",
        )
        returned_model_id = _optional_external_identifier(
            getattr(response, "model", None),
            "returned_model_id",
        )
        provider_status = _optional_external_identifier(
            getattr(response, "status", None),
            "provider_response_status",
        )
    except OpenAIContractError:
        return _finish(
            package,
            attempt_log_path=attempt_log_path,
            attempt_id=attempt_id,
            client_request_id=client_request_id,
            model_id=configured_model_id,
            started_at=started_at,
            completed_at=completed_at,
            status="schema_invalid",
            provider_response_status=None,
            safe_error_summary=_SAFE_SUMMARIES["schema_invalid"],
            schema_invalid_stage="response_structure",
            schema_invalid_code="unsafe_response_metadata",
        )

    input_tokens, output_tokens = _token_usage(response)
    common = {
        "attempt_log_path": attempt_log_path,
        "attempt_id": attempt_id,
        "client_request_id": client_request_id,
        "model_id": configured_model_id,
        "started_at": started_at,
        "completed_at": completed_at,
        "server_request_id": server_request_id,
        "response_id": response_id,
        "returned_model_id": returned_model_id,
        "provider_response_status": provider_status,
        "input_token_count": input_tokens,
        "output_token_count": output_tokens,
    }
    if provider_status != "completed":
        return _finish(
            package,
            status="incomplete",
            incomplete_reason=(
                _safe_incomplete_reason(response)
                if provider_status == "incomplete"
                else None
            ),
            safe_error_summary=_SAFE_SUMMARIES["incomplete"],
            **common,
        )
    output_status, output_text, output_code = _validate_response_output(response)
    if output_status != _STRUCTURED_OUTPUT:
        return _finish(
            package,
            status=output_status,
            safe_error_summary=_SAFE_SUMMARIES[output_status],
            schema_invalid_stage=(
                "response_structure" if output_status == _INVALID_OUTPUT else None
            ),
            schema_invalid_code=(
                output_code if output_status == _INVALID_OUTPUT else None
            ),
            **common,
        )
    try:
        draft = parse_openai_recommendation_draft_json(output_text)
    except _SchemaInvalidDiagnostic as exc:
        return _finish(
            package,
            status="schema_invalid",
            safe_error_summary=_SAFE_SUMMARIES["schema_invalid"],
            schema_invalid_stage=exc.stage,
            schema_invalid_code=exc.code,
            schema_invalid_field=exc.field,
            **common,
        )
    try:
        recommendation = _bind_live_execution(
            package,
            finalize_openai_recommendation(package, draft),
            model_identifier=returned_model_id or configured_model_id,
        )
    except _SemanticInvalidDiagnostic as exc:
        return _finish(
            package,
            status="semantic_invalid",
            draft=draft,
            response_hash=openai_recommendation_draft_hash(draft),
            safe_error_summary=_SAFE_SUMMARIES["semantic_invalid"],
            semantic_invalid_code=exc.code,
            **common,
        )
    return _finish(
        package,
        status="accepted",
        draft=draft,
        recommendation=recommendation,
        response_hash=openai_recommendation_draft_hash(draft),
        recommendation_id=recommendation.recommendation_id,
        safe_error_summary=None,
        **common,
    )


def _finish_sdk_error(
    error: Any,
    sdk: Any,
    package: RecommendationInput,
    **kwargs: Any,
) -> LiveOpenAIRecommendationResult:
    if isinstance(error, sdk.RateLimitError):
        status = "rate_limited"
        summary = _SAFE_SUMMARIES[status]
    elif isinstance(error, (sdk.APITimeoutError, sdk.APIConnectionError)):
        status = "transport_error"
        summary = _SAFE_SUMMARIES[status]
    elif isinstance(
        error,
        (
            sdk.AuthenticationError,
            sdk.PermissionDeniedError,
            sdk.BadRequestError,
            sdk.NotFoundError,
            sdk.UnprocessableEntityError,
        ),
    ):
        status = "configuration_error"
        summary = _SAFE_SUMMARIES["authentication_error"]
    else:
        status = "transport_error"
        summary = _SAFE_SUMMARIES[status]
    diagnostics = _safe_api_status_diagnostics(error, sdk)
    return _finish(
        package,
        status=status,
        server_request_id=_safe_exception_request_id(error),
        safe_error_summary=summary,
        **diagnostics,
        **kwargs,
    )


def _finish(
    package: RecommendationInput,
    *,
    attempt_log_path: str | Path | None,
    attempt_id: str,
    client_request_id: str,
    model_id: str,
    started_at: datetime,
    completed_at: datetime,
    status: str,
    safe_error_summary: str | None,
    server_request_id: str | None = None,
    response_id: str | None = None,
    returned_model_id: str | None = None,
    provider_response_status: str | None = None,
    exception_category: str | None = None,
    http_status: int | None = None,
    provider_error_type: str | None = None,
    provider_error_code: str | None = None,
    incomplete_reason: str | None = None,
    schema_invalid_stage: str | None = None,
    schema_invalid_code: str | None = None,
    schema_invalid_field: str | None = None,
    semantic_invalid_code: str | None = None,
    input_token_count: int | None = None,
    output_token_count: int | None = None,
    response_hash: str | None = None,
    recommendation_id: str | None = None,
    recommendation: Recommendation | None = None,
    draft: OpenAIRecommendationDraft | None = None,
) -> LiveOpenAIRecommendationResult:
    validation_result, rejection_category = _ATTEMPT_OUTCOMES[status]
    attempt = OpenAIRecommendationAttempt(
        attempt_id=attempt_id,
        recommendation_input_id=package.package_id,
        recommendation_input_hash=recommendation_input_hash(package),
        provenance_mode=LIVE_API_PROVENANCE,
        model_id=model_id,
        prompt_version=PROMPT_VERSION,
        response_schema_version=OPENAI_DRAFT_SCHEMA_VERSION,
        client_request_id=client_request_id,
        server_request_id=server_request_id,
        started_at=started_at,
        completed_at=completed_at,
        status=status,
        input_token_count=input_token_count,
        output_token_count=output_token_count,
        response_hash=response_hash,
        recommendation_id=recommendation_id,
        validation_result=validation_result,
        rejection_category=rejection_category,
        safe_error_summary=safe_error_summary,
        response_id=response_id,
        returned_model_id=returned_model_id,
        provider_response_status=provider_response_status,
        exception_category=exception_category,
        http_status=http_status,
        provider_error_type=provider_error_type,
        provider_error_code=provider_error_code,
        incomplete_reason=incomplete_reason,
        schema_invalid_stage=schema_invalid_stage,
        schema_invalid_code=schema_invalid_code,
        schema_invalid_field=schema_invalid_field,
        semantic_invalid_code=semantic_invalid_code,
    )
    if attempt_log_path is not None:
        append_openai_recommendation_attempt(
            attempt_log_path,
            attempt,
            package=package,
            recommendation=recommendation,
            draft=draft,
        )
    return LiveOpenAIRecommendationResult(
        status=status,
        attempt=attempt,
        recommendation=recommendation,
        draft=draft,
    )


def _read_configuration(
    environ: Mapping[str, str],
) -> tuple[_LiveConfiguration | None, str]:
    raw_model = environ.get("RESEARCH_LAB_OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
    try:
        model_id = _external_identifier(raw_model, "RESEARCH_LAB_OPENAI_MODEL")
    except OpenAIContractError:
        return None, "invalid-model-configuration"
    api_key = environ.get("OPENAI_API_KEY")
    if (
        not isinstance(api_key, str)
        or not api_key.strip()
        or api_key != api_key.strip()
        or any(ord(character) < 32 or ord(character) == 127 for character in api_key)
    ):
        return None, model_id
    raw_timeout = environ.get(
        "RESEARCH_LAB_OPENAI_TIMEOUT_SECONDS",
        str(DEFAULT_OPENAI_TIMEOUT_SECONDS),
    )
    try:
        timeout_seconds = float(raw_timeout)
    except (TypeError, ValueError):
        return None, model_id
    if (
        not math.isfinite(timeout_seconds)
        or not MIN_OPENAI_TIMEOUT_SECONDS
        <= timeout_seconds
        <= MAX_OPENAI_TIMEOUT_SECONDS
    ):
        return None, model_id
    return _LiveConfiguration(api_key, model_id, timeout_seconds), model_id


def _validate_response_output(response: Any) -> tuple[str, str, str | None]:
    """Accept only one completed assistant message containing one JSON text part."""

    output = getattr(response, "output", None)
    if not isinstance(output, (list, tuple)) or len(output) != 1:
        return _INVALID_OUTPUT, "", "output_cardinality"
    message = output[0]
    if getattr(message, "type", None) != "message":
        return _INVALID_OUTPUT, "", "unexpected_output_item"
    if getattr(message, "role", None) != "assistant":
        return _INVALID_OUTPUT, "", "message_role"
    if getattr(message, "status", None) != "completed":
        return _INVALID_OUTPUT, "", "message_status"
    content = getattr(message, "content", None)
    if not isinstance(content, (list, tuple)) or len(content) != 1:
        return _INVALID_OUTPUT, "", "content_cardinality"
    part = content[0]
    part_type = getattr(part, "type", None)
    if part_type == "refusal":
        return _REFUSAL_OUTPUT, "", None
    if part_type != "output_text":
        return _INVALID_OUTPUT, "", "unexpected_content_type"
    annotations = getattr(part, "annotations", None)
    text = getattr(part, "text", None)
    if not isinstance(annotations, (list, tuple)) or annotations:
        return _INVALID_OUTPUT, "", "annotations_present"
    if text is None:
        return _INVALID_OUTPUT, "", "text_missing"
    if not isinstance(text, str):
        return _INVALID_OUTPUT, "", "text_not_string"
    if not text:
        return _INVALID_OUTPUT, "", "text_empty"
    if len(text) > OPENAI_MAX_STRUCTURED_OUTPUT_CHARACTERS:
        return _INVALID_OUTPUT, "", "text_oversized"
    return _STRUCTURED_OUTPUT, text, None


def _token_usage(response: Any) -> tuple[int | None, int | None]:
    usage = getattr(response, "usage", None)
    return (
        _nonnegative_integer_or_none(getattr(usage, "input_tokens", None)),
        _nonnegative_integer_or_none(getattr(usage, "output_tokens", None)),
    )


def _safe_incomplete_reason(response: Any) -> str | None:
    details = getattr(response, "incomplete_details", None)
    reason = getattr(details, "reason", None)
    if isinstance(reason, str) and reason in OPENAI_INCOMPLETE_REASONS:
        return reason
    return None


def _nonnegative_integer_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _optional_external_identifier(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    return _external_identifier(value, field_name)


def _safe_exception_request_id(error: Any) -> str | None:
    try:
        return _optional_external_identifier(
            getattr(error, "request_id", None),
            "server_request_id",
        )
    except OpenAIContractError:
        return None


def _safe_api_status_diagnostics(error: Any, sdk: Any) -> dict[str, Any]:
    category = _sdk_exception_category(error, sdk)
    if category is None:
        return {}
    status = getattr(error, "status_code", None)
    if (
        isinstance(status, bool)
        or not isinstance(status, int)
        or not 400 <= status <= 599
    ):
        status = None
    return {
        "exception_category": category,
        "http_status": status,
        "provider_error_type": _safe_provider_error_value(
            getattr(error, "type", None),
            "provider_error_type",
        ),
        "provider_error_code": _safe_provider_error_value(
            getattr(error, "code", None),
            "provider_error_code",
        ),
    }


def _sdk_exception_category(error: Any, sdk: Any) -> str | None:
    categories = (
        ("AuthenticationError", "authentication_error"),
        ("PermissionDeniedError", "permission_denied"),
        ("BadRequestError", "bad_request"),
        ("NotFoundError", "not_found"),
        ("UnprocessableEntityError", "unprocessable_entity"),
        ("RateLimitError", "rate_limited"),
        ("ConflictError", "conflict"),
        ("InternalServerError", "internal_server_error"),
        ("APIStatusError", "api_status_error"),
    )
    for class_name, category in categories:
        exception_type = getattr(sdk, class_name, None)
        if isinstance(exception_type, type) and isinstance(error, exception_type):
            return category
    return None


def _safe_provider_error_value(value: Any, field_name: str) -> str | None:
    try:
        return _provider_error_identifier(value, field_name)
    except OpenAIContractError:
        return None


def _new_identifier(prefix: str) -> str:
    return f"{prefix}-{secrets.token_hex(12)}"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _load_openai_sdk() -> Any:
    import openai

    return openai
