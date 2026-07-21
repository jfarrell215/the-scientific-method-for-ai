"""Append-only persistence for OpenAI recommendation attempts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from research_lab._jsonl_integrity import append_hashed_jsonl, read_hashed_jsonl
from research_lab.assistant_schemas import Recommendation, RecommendationInput
from research_lab.assistant_serialization import openai_recommendation_to_dict
from research_lab.exceptions import (
    ConflictingOpenAIAttemptError,
    DuplicateOpenAIAttemptError,
    OpenAIContractError,
)
from research_lab.openai_schemas import (
    LIVE_API_PROVENANCE,
    OpenAIRecommendationAttempt,
    OpenAIRecommendationDraft,
)
from research_lab.openai_serialization import (
    canonical_openai_recommendation_attempt_history_row_json,
    canonical_openai_recommendation_attempt_json,
    openai_recommendation_attempt_from_dict,
    openai_recommendation_attempt_hash,
    openai_recommendation_draft_hash,
    recommendation_input_hash,
)
def read_openai_recommendation_attempts(
    path: str | Path,
) -> list[OpenAIRecommendationAttempt]:
    """Read every integrity-checked attempt without skipping malformed rows."""

    return read_hashed_jsonl(
        path,
        record_label="OpenAI recommendation attempt",
        id_label="attempt_id",
        decode_record=openai_recommendation_attempt_from_dict,
        canonical_record=canonical_openai_recommendation_attempt_json,
        hash_record=openai_recommendation_attempt_hash,
        get_id=lambda item: item.attempt_id,
        duplicate_error=DuplicateOpenAIAttemptError,
        conflict_error=ConflictingOpenAIAttemptError,
    )


def validate_openai_recommendation_attempt(
    attempt: OpenAIRecommendationAttempt,
    package: RecommendationInput,
    *,
    recommendation: Recommendation | None = None,
    draft: OpenAIRecommendationDraft | None = None,
) -> None:
    """Validate attempt lineage without trusting external model or request IDs."""

    if not isinstance(attempt, OpenAIRecommendationAttempt):
        raise OpenAIContractError(
            "attempt must be an OpenAIRecommendationAttempt instance."
        )
    if not isinstance(package, RecommendationInput):
        raise OpenAIContractError("package must be a RecommendationInput instance.")
    if attempt.recommendation_input_id != package.package_id:
        raise OpenAIContractError(
            "Attempt recommendation_input_id does not match the exact package."
        )
    if attempt.recommendation_input_hash != recommendation_input_hash(package):
        raise OpenAIContractError(
            "Attempt recommendation_input_hash does not match canonical input."
        )
    if attempt.status != "accepted":
        if recommendation is not None:
            raise OpenAIContractError(
                "A failed attempt cannot be linked to a trusted recommendation."
            )
        if (attempt.response_hash is None) != (draft is None):
            raise OpenAIContractError(
                "A failed attempt response_hash must accompany exactly one parsed draft."
            )
        if draft is not None:
            if not isinstance(draft, OpenAIRecommendationDraft):
                raise OpenAIContractError(
                    "A failed attempt draft must be an OpenAIRecommendationDraft."
                )
            if attempt.response_hash != openai_recommendation_draft_hash(draft):
                raise OpenAIContractError(
                    "Failed-attempt response_hash does not match its parsed draft."
                )
            from research_lab.openai_contract import validate_openai_recommendation_draft

            try:
                validate_openai_recommendation_draft(package, draft)
            except OpenAIContractError:
                pass
            else:
                raise OpenAIContractError(
                    "A semantic_invalid attempt must reference a draft that fails "
                    "semantic validation."
                )
        return
    if not isinstance(recommendation, Recommendation):
        raise OpenAIContractError(
            "An accepted attempt requires its trusted Recommendation instance."
        )
    if not isinstance(draft, OpenAIRecommendationDraft):
        raise OpenAIContractError(
            "An accepted attempt requires its validated OpenAI draft."
        )
    openai_recommendation_to_dict(
        package,
        draft,
        recommendation,
        attempt if attempt.provenance_mode == LIVE_API_PROVENANCE else None,
    )
    if recommendation.provider != "openai":
        raise OpenAIContractError(
            "An accepted OpenAI attempt must reference an OpenAI recommendation."
        )
    if attempt.recommendation_id != recommendation.recommendation_id:
        raise OpenAIContractError(
            "Attempt recommendation_id does not match the trusted recommendation."
        )
    expected_response_hash = openai_recommendation_draft_hash(draft)
    if attempt.response_hash != expected_response_hash:
        raise OpenAIContractError(
            "Attempt response_hash does not match the validated canonical draft."
        )


def append_openai_recommendation_attempt(
    path: str | Path,
    attempt: OpenAIRecommendationAttempt,
    *,
    package: RecommendationInput,
    recommendation: Recommendation | None = None,
    draft: OpenAIRecommendationDraft | None = None,
) -> OpenAIRecommendationAttempt:
    """Append one validated attempt after full-log verification under lock."""

    validate_openai_recommendation_attempt(
        attempt,
        package,
        recommendation=recommendation,
        draft=draft,
    )
    return append_hashed_jsonl(
        path,
        attempt,
        read_records=read_openai_recommendation_attempts,
        canonical_record=canonical_openai_recommendation_attempt_json,
        canonical_row=canonical_openai_recommendation_attempt_history_row_json,
        get_id=lambda item: item.attempt_id,
        id_label="attempt_id",
        duplicate_error=DuplicateOpenAIAttemptError,
        conflict_error=ConflictingOpenAIAttemptError,
    )


@dataclass(frozen=True)
class OpenAIRecommendationAttemptLog:
    """Path-bound facade over the shared strict JSONL persistence mechanics."""

    path: Path

    def __init__(self, path: str | Path) -> None:
        object.__setattr__(self, "path", Path(path))

    def read(self) -> list[OpenAIRecommendationAttempt]:
        return read_openai_recommendation_attempts(self.path)

    def append(
        self,
        attempt: OpenAIRecommendationAttempt,
        *,
        package: RecommendationInput,
        recommendation: Recommendation | None = None,
        draft: OpenAIRecommendationDraft | None = None,
    ) -> OpenAIRecommendationAttempt:
        return append_openai_recommendation_attempt(
            self.path,
            attempt,
            package=package,
            recommendation=recommendation,
            draft=draft,
        )
