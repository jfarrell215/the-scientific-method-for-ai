"""Append-only persistence and semantic validation for human decisions."""

from __future__ import annotations

from pathlib import Path

from research_lab._comparison_rules import PERFORMANCE_METRICS
from research_lab._jsonl_integrity import append_hashed_jsonl, read_hashed_jsonl
from research_lab.assistant_schemas import HumanDecision, Recommendation, RecommendationInput
from research_lab.assistant_serialization import (
    canonical_human_decision_history_row_json,
    canonical_human_decision_json,
    human_decision_from_dict,
    human_decision_hash,
)
from research_lab.context_delta import context_variable_ids
from research_lab.exceptions import (
    ConflictingDecisionError,
    DuplicateDecisionError,
    RecommendationError,
    ValidationError,
)
from research_lab.recommendation import validate_recommendation_against_input


_FINAL_DECISIONS = frozenset({"accepted", "rejected", "modified"})


def read_human_decisions(path: str | Path) -> list[HumanDecision]:
    """Read every integrity-checked decision row without skipping corruption."""

    return read_hashed_jsonl(
        path,
        record_label="decision",
        id_label="decision_id",
        decode_record=human_decision_from_dict,
        canonical_record=canonical_human_decision_json,
        hash_record=human_decision_hash,
        get_id=lambda item: item.decision_id,
        duplicate_error=DuplicateDecisionError,
        conflict_error=ConflictingDecisionError,
    )


def validate_human_decision(
    decision: HumanDecision,
    recommendation: Recommendation,
    package: RecommendationInput,
) -> None:
    """Validate decision chronology and lineage against the exact recommendation."""

    if not isinstance(decision, HumanDecision):
        raise ValidationError("decision must be a HumanDecision instance.")
    if not isinstance(recommendation, Recommendation):
        raise ValidationError("recommendation must be a Recommendation instance.")
    if not isinstance(package, RecommendationInput):
        raise ValidationError("package must be a RecommendationInput instance.")
    validate_recommendation_against_input(recommendation, package)
    if decision.recommendation_id != recommendation.recommendation_id:
        raise RecommendationError(
            "HumanDecision recommendation_id does not identify the supplied recommendation."
        )
    if decision.decided_at < recommendation.generated_at:
        raise RecommendationError(
            "HumanDecision decided_at cannot precede recommendation generation."
        )
    if decision.decision != "modified":
        return
    replacement = decision.modified_experiment
    if replacement is None:
        raise RecommendationError("Modified decision requires a replacement experiment.")
    if replacement.linked_report_id != recommendation.linked_report_id:
        raise RecommendationError("Replacement experiment report lineage does not match.")
    if replacement.model_context_id != package.candidate_model_context.context_id:
        raise RecommendationError("Replacement experiment model context does not match.")
    if replacement.model_name != package.model_name:
        raise RecommendationError("Replacement experiment model_name does not match.")
    if replacement.baseline_version != package.version_change.candidate_version:
        raise RecommendationError(
            "Replacement experiment must start from the evaluated candidate version."
        )
    available_variables = context_variable_ids(package.candidate_model_context)
    if replacement.variable_to_change not in available_variables:
        raise RecommendationError("Replacement experiment variable does not exist.")
    missing_held = sorted(
        set(replacement.variables_to_hold_constant) - available_variables
    )
    if missing_held:
        raise RecommendationError(
            f"Replacement experiment held variables do not exist: {missing_held}."
        )
    directions = PERFORMANCE_METRICS[
        package.research_report.shared_event_comparison.prediction_type
    ]
    for criterion in replacement.success_criteria:
        if criterion.prediction_target != package.prediction_target:
            raise RecommendationError(
                "Replacement success criterion does not match the prediction target."
            )
        direction = directions.get(criterion.metric_name)
        expected = "increase" if direction == 1 else "decrease" if direction == -1 else None
        if expected is None or criterion.improvement_direction != expected:
            raise RecommendationError(
                "Replacement success criterion uses an unsupported metric or direction."
            )


def append_human_decision(
    path: str | Path,
    decision: HumanDecision,
    *,
    recommendation: Recommendation,
    package: RecommendationInput,
) -> HumanDecision:
    """Append one semantically linked decision after complete-log validation."""

    validate_human_decision(decision, recommendation, package)

    def enforce_one_final(
        existing: list[HumanDecision],
        candidate: HumanDecision,
    ) -> None:
        related = [
            item for item in existing
            if item.recommendation_id == candidate.recommendation_id
        ]
        previous_final = next(
            (item for item in related if item.decision in _FINAL_DECISIONS),
            None,
        )
        if previous_final is not None:
            raise ConflictingDecisionError(
                "A final HumanDecision already exists for recommendation_id "
                f"{candidate.recommendation_id}: {previous_final.decision_id}."
            )

    return append_hashed_jsonl(
        path,
        decision,
        read_records=read_human_decisions,
        canonical_record=canonical_human_decision_json,
        canonical_row=canonical_human_decision_history_row_json,
        get_id=lambda item: item.decision_id,
        id_label="decision_id",
        duplicate_error=DuplicateDecisionError,
        conflict_error=ConflictingDecisionError,
        existing_policy=enforce_one_final,
    )
