"""Validated artifact assembly for live OpenAI demo executions."""

from __future__ import annotations

from hashlib import sha256

from research_lab.assistant_serialization import (
    canonical_openai_recommendation_json,
)
from research_lab.assistant_schemas import RecommendationInput
from research_lab.exceptions import OpenAIContractError
from research_lab.live_openai import LiveOpenAIRecommendationResult
from research_lab.openai_attempt_log import validate_openai_recommendation_attempt
from research_lab.openai_serialization import (
    canonical_openai_recommendation_attempt_json,
    openai_recommendation_attempt_hash,
    recommendation_input_hash,
)
from research_lab.schema_versions import DEFAULT_SCHEMA_VERSION
from research_lab.serialization import _canonical_json


def build_validated_openai_bundle_artifacts(
    package: RecommendationInput,
    result: LiveOpenAIRecommendationResult,
    *,
    recommendation_mode: str,
) -> dict[str, str]:
    """Build canonical live artifacts only after exact package revalidation."""

    if recommendation_mode not in {"openai", "both"}:
        raise OpenAIContractError(
            "OpenAI bundle artifacts require openai or both recommendation mode."
        )
    attempt = result.attempt
    validate_openai_recommendation_attempt(
        attempt,
        package,
        recommendation=result.recommendation,
        draft=result.draft,
    )
    attempt_json = canonical_openai_recommendation_attempt_json(attempt)
    recommendation_json = None
    recommendation_hash = None
    if result.status == "accepted":
        if result.recommendation is None or result.draft is None:
            raise OpenAIContractError(
                "Accepted OpenAI bundle requires the exact draft and recommendation."
            )
        recommendation_json = canonical_openai_recommendation_json(
            package,
            result.draft,
            result.recommendation,
            attempt,
        )
        recommendation_hash = sha256(
            recommendation_json.encode("utf-8")
        ).hexdigest()
    manifest = {
        "schema_version": DEFAULT_SCHEMA_VERSION,
        "recommendation_mode": recommendation_mode,
        "openai": {
            "provenance_mode": attempt.provenance_mode,
            "status": attempt.status,
            "accepted": attempt.status == "accepted",
            "recommendation_input_id": package.package_id,
            "recommendation_input_hash": recommendation_input_hash(package),
            "attempt_id": attempt.attempt_id,
            "attempt_schema_version": attempt.schema_version,
            "attempt_hash": openai_recommendation_attempt_hash(attempt),
            "recommendation_id": attempt.recommendation_id,
            "recommendation_schema_version": (
                result.recommendation.schema_version
                if result.recommendation is not None
                else None
            ),
            "recommendation_hash": recommendation_hash,
            "configured_model_id": attempt.model_id,
            "returned_model_id": attempt.returned_model_id,
            "response_id": attempt.response_id,
            "server_request_id": attempt.server_request_id,
            "provider_response_status": attempt.provider_response_status,
        },
    }
    if attempt.exception_category is not None:
        manifest["openai"].update(
            {
                "exception_category": attempt.exception_category,
                "http_status": attempt.http_status,
                "provider_error_type": attempt.provider_error_type,
                "provider_error_code": attempt.provider_error_code,
            }
        )
    if attempt.incomplete_reason is not None:
        manifest["openai"]["incomplete_reason"] = attempt.incomplete_reason
    if attempt.schema_invalid_stage is not None:
        manifest["openai"].update(
            {
                "schema_invalid_stage": attempt.schema_invalid_stage,
                "schema_invalid_code": attempt.schema_invalid_code,
            }
        )
    if attempt.schema_invalid_field is not None:
        manifest["openai"]["schema_invalid_field"] = attempt.schema_invalid_field
    if attempt.semantic_invalid_code is not None:
        manifest["openai"]["semantic_invalid_code"] = attempt.semantic_invalid_code
    artifacts = {
        "openai_attempt.json": attempt_json + "\n",
        "manifest.json": _canonical_json(manifest) + "\n",
    }
    if recommendation_json is not None:
        artifacts["openai_recommendation.json"] = recommendation_json + "\n"
    return artifacts
