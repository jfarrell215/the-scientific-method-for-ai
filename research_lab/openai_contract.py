"""Semantic validation boundary for untrusted OpenAI recommendation drafts."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

from research_lab.assistant_schemas import (
    EvidenceReference,
    ExperimentCandidate,
    PROMPT_VERSION,
    Recommendation,
    RecommendationInput,
    SuccessCriterion,
)
from research_lab.assistant_serialization import (
    _derive_recommendation_id_unchecked,
    recommendation_input_to_dict,
)
from research_lab.exceptions import OpenAIContractError, RecommendationError
from research_lab.openai_schemas import (
    LIVE_API_PROVENANCE,
    OPENAI_CONTRACT_MODEL_IDENTIFIER,
    SIMULATED_OFFLINE_PROVENANCE,
    OpenAIRecommendationAttempt,
    OpenAIRecommendationDraft,
    _SemanticInvalidDiagnostic,
    _external_identifier,
)
from research_lab.openai_serialization import (
    openai_recommendation_draft_hash,
    recommendation_input_hash,
)
from research_lab.recommendation import (
    _candidate_evidence,
    _controlled_hypothesis,
    _limitations,
    _risks,
    _scoped_text_reference,
    eligible_recommendation_candidates,
)


_SUBSTANTIVE_RELATIONSHIPS = frozenset(
    {
        "defines_candidate_variable",
        "documents_candidate_limitation",
        "tests_candidate_variable",
    }
)

_REASON_LABELS = {
    "strongest_direct_evidence": "direct candidate-variable evidence",
    "addresses_documented_regression": "the documented regression",
    "tests_unresolved_limitation": "an unresolved structured limitation",
    "validates_observed_improvement": "the observed deterministic improvement",
    "resolves_conflicting_metrics": "the mixed deterministic metric result",
    "strongest_relevant_prior_experiment": "a linked prior experiment",
    "highest_expected_information_gain": "the highest predeclared candidate priority",
}


def finalize_openai_recommendation(
    package: RecommendationInput,
    draft: OpenAIRecommendationDraft,
) -> Recommendation:
    """Validate an identifier-only draft and construct one trusted recommendation."""

    candidate = validate_openai_recommendation_draft(package, draft)
    pending = _build_openai_recommendation(package, draft, candidate)
    from research_lab.recommendation import validate_recommendation_against_input

    try:
        validate_recommendation_against_input(pending, package, allow_pending_id=True)
        finalized = replace(
            pending,
            recommendation_id=_derive_recommendation_id_unchecked(pending),
        )
        object.__setattr__(finalized, "_validated_package_id", package.package_id)
        object.__setattr__(finalized, "_validated_provider", finalized.provider)
        validate_openai_recommendation_artifact(package, draft, finalized)
    except RecommendationError:
        raise _SemanticInvalidDiagnostic(
            "finalized_recommendation_invariant",
            "Finalized OpenAI recommendation failed trusted revalidation.",
        ) from None
    return finalized


def validate_openai_recommendation_artifact(
    package: RecommendationInput,
    draft: OpenAIRecommendationDraft,
    recommendation: Recommendation,
) -> None:
    """Revalidate the exact input, draft, and derived recommendation together."""

    candidate = validate_openai_recommendation_draft(package, draft)
    if not isinstance(recommendation, Recommendation):
        raise OpenAIContractError("recommendation must be a Recommendation instance.")
    expected_pending = _build_openai_recommendation(package, draft, candidate)
    expected = replace(
        expected_pending,
        recommendation_id=_derive_recommendation_id_unchecked(expected_pending),
    )
    if recommendation != expected:
        raise OpenAIContractError(
            "OpenAI recommendation does not match the exact validated input and draft."
        )
    from research_lab.recommendation import validate_recommendation_against_input

    try:
        validate_recommendation_against_input(recommendation, package)
    except RecommendationError as exc:
        raise OpenAIContractError(str(exc)) from exc


def validate_live_openai_recommendation_artifact(
    package: RecommendationInput,
    draft: OpenAIRecommendationDraft,
    recommendation: Recommendation,
    attempt: OpenAIRecommendationAttempt,
) -> None:
    """Revalidate one exact live input, draft, recommendation, and attempt."""

    if not isinstance(attempt, OpenAIRecommendationAttempt):
        raise OpenAIContractError(
            "attempt must be an OpenAIRecommendationAttempt instance."
        )
    if attempt.provenance_mode != LIVE_API_PROVENANCE:
        raise OpenAIContractError(
            "Live OpenAI serialization requires a live_api attempt."
        )
    if attempt.status != "accepted":
        raise OpenAIContractError(
            "Live OpenAI serialization requires an accepted attempt."
        )
    if attempt.recommendation_input_id != package.package_id:
        raise OpenAIContractError(
            "Live attempt recommendation_input_id does not match the exact package."
        )
    if attempt.recommendation_input_hash != recommendation_input_hash(package):
        raise OpenAIContractError(
            "Live attempt recommendation_input_hash does not match canonical input."
        )
    if attempt.response_hash != openai_recommendation_draft_hash(draft):
        raise OpenAIContractError(
            "Live attempt response_hash does not match the exact structured draft."
        )
    if attempt.recommendation_id != recommendation.recommendation_id:
        raise OpenAIContractError(
            "Live attempt recommendation_id does not match the trusted recommendation."
        )
    model_identifier = attempt.returned_model_id or attempt.model_id
    expected = _bind_live_execution(
        package,
        finalize_openai_recommendation(package, draft),
        model_identifier=model_identifier,
    )
    if recommendation != expected:
        raise OpenAIContractError(
            "Live OpenAI recommendation does not match its exact validated package."
        )


def live_openai_recommendation_summary(
    package: RecommendationInput,
    draft: OpenAIRecommendationDraft,
    recommendation: Recommendation,
    attempt: OpenAIRecommendationAttempt,
) -> str:
    """Return an explicitly live display string after exact package validation."""

    validate_live_openai_recommendation_artifact(
        package,
        draft,
        recommendation,
        attempt,
    )
    return (
        "LIVE OpenAI recommendation: "
        f"{recommendation.recommendation_id} selected {recommendation.candidate_id}; "
        "human review is required."
    )


def simulated_openai_recommendation_summary(
    package: RecommendationInput,
    draft: OpenAIRecommendationDraft,
    recommendation: Recommendation,
) -> str:
    """Return a self-identifying offline display string after exact revalidation."""

    validate_openai_recommendation_artifact(package, draft, recommendation)
    return (
        "SIMULATED OpenAI recommendation: "
        f"{recommendation.recommendation_id} selected {recommendation.candidate_id}; "
        "human review is required."
    )


def _bind_live_execution(
    package: RecommendationInput,
    recommendation: Recommendation,
    *,
    model_identifier: str,
) -> Recommendation:
    """Bind live metadata only after the public semantic finalizer succeeds."""

    try:
        return _bind_live_execution_validated(
            package,
            recommendation,
            model_identifier=model_identifier,
        )
    except RecommendationError:
        raise _SemanticInvalidDiagnostic(
            "live_binding_invariant",
            "Finalized OpenAI recommendation failed live package binding.",
        ) from None


def _bind_live_execution_validated(
    package: RecommendationInput,
    recommendation: Recommendation,
    *,
    model_identifier: str,
) -> Recommendation:
    model_identifier = _external_identifier(model_identifier, "model_identifier")
    if not isinstance(recommendation, Recommendation):
        raise OpenAIContractError(
            "Live execution binding requires a trusted Recommendation instance."
        )
    if (
        recommendation.provenance_mode != SIMULATED_OFFLINE_PROVENANCE
        or recommendation.model_identifier != OPENAI_CONTRACT_MODEL_IDENTIFIER
    ):
        raise OpenAIContractError(
            "Live execution binding requires the public OpenAI finalizer result."
        )
    from research_lab.recommendation import validate_recommendation_against_input

    try:
        validate_recommendation_against_input(recommendation, package)
    except RecommendationError as exc:
        raise OpenAIContractError(str(exc)) from exc
    pending = replace(
        recommendation,
        recommendation_id="recommendation-pending",
        selection_rationale=recommendation.selection_rationale.replace(
            "The simulated OpenAI draft",
            "The live OpenAI draft",
            1,
        ),
        model_identifier=model_identifier,
        provenance_mode=LIVE_API_PROVENANCE,
    )
    validate_recommendation_against_input(pending, package, allow_pending_id=True)
    finalized = replace(
        pending,
        recommendation_id=_derive_recommendation_id_unchecked(pending),
    )
    object.__setattr__(finalized, "_validated_package_id", package.package_id)
    object.__setattr__(finalized, "_validated_provider", finalized.provider)
    validate_recommendation_against_input(finalized, package)
    return finalized


def validate_openai_recommendation_draft(
    package: RecommendationInput,
    draft: OpenAIRecommendationDraft,
) -> ExperimentCandidate:
    """Validate ranking, evidence, limitations, and reasons against one exact input."""

    if not isinstance(package, RecommendationInput):
        raise OpenAIContractError("package must be a RecommendationInput instance.")
    if not isinstance(draft, OpenAIRecommendationDraft):
        raise OpenAIContractError("draft must be an OpenAIRecommendationDraft instance.")
    recommendation_input_to_dict(package)
    expected_hash = recommendation_input_hash(package)
    if draft.recommendation_input_id != package.package_id:
        raise _SemanticInvalidDiagnostic(
            "input_id_mismatch",
            "OpenAI draft recommendation_input_id does not match the exact package."
        )
    if draft.recommendation_input_hash != expected_hash:
        raise _SemanticInvalidDiagnostic(
            "input_hash_mismatch",
            "OpenAI draft recommendation_input_hash does not match canonical input."
        )

    eligible = eligible_recommendation_candidates(package)
    if not eligible:
        raise _SemanticInvalidDiagnostic(
            "no_eligible_candidate",
            "No eligible candidate exists; deterministic insufficient_context remains authoritative."
        )
    expected_ids = {item.candidate_id for item in eligible}
    actual_ids = set(draft.ranked_candidate_ids)
    if actual_ids != expected_ids or len(draft.ranked_candidate_ids) != len(eligible):
        raise _SemanticInvalidDiagnostic(
            "candidate_ranking_mismatch",
            "ranked_candidate_ids must contain every eligible candidate exactly once; "
            f"missing={sorted(expected_ids - actual_ids)}, "
            f"unknown_or_ineligible={sorted(actual_ids - expected_ids)}."
        )
    if draft.selected_candidate_id != draft.ranked_candidate_ids[0]:
        raise _SemanticInvalidDiagnostic(
            "selected_candidate_not_first",
            "selected_candidate_id must equal the first ranked candidate."
        )
    candidate = next(
        item for item in eligible if item.candidate_id == draft.selected_candidate_id
    )

    catalog = openai_candidate_evidence_catalog(candidate)
    supplied_ids = set(draft.supporting_evidence_ids)
    unknown_evidence = sorted(supplied_ids - set(catalog))
    if unknown_evidence:
        raise _SemanticInvalidDiagnostic(
            "evidence_scope_mismatch",
            "OpenAI draft cites unknown or unrelated candidate evidence IDs: "
            f"{unknown_evidence}."
        )
    selected_references = tuple(catalog[item] for item in draft.supporting_evidence_ids)
    if not any(
        item.relationship in _SUBSTANTIVE_RELATIONSHIPS
        and item.related_variable_id == candidate.variable_id
        for item in selected_references
    ):
        raise _SemanticInvalidDiagnostic(
            "substantive_evidence_missing",
            "OpenAI draft requires variable-specific substantive candidate evidence; "
            "generic report evidence is insufficient."
        )

    expected_limitations = set(openai_material_limitation_ids(package))
    actual_limitations = set(draft.limitation_ids)
    if actual_limitations != expected_limitations:
        raise _SemanticInvalidDiagnostic(
            "limitation_set_mismatch",
            "OpenAI draft must include every material scoped limitation ID; "
            f"missing={sorted(expected_limitations - actual_limitations)}, "
            f"unknown_or_unrelated={sorted(actual_limitations - expected_limitations)}."
        )
    _validate_reason_codes(
        package,
        draft,
        candidate,
        eligible,
        selected_references,
    )
    return candidate


def openai_candidate_evidence_catalog(
    candidate: ExperimentCandidate,
) -> dict[str, EvidenceReference]:
    """Return opaque stable IDs for one candidate's structured evidence only."""

    if not isinstance(candidate, ExperimentCandidate):
        raise OpenAIContractError("candidate must be an ExperimentCandidate instance.")
    return {
        _opaque_identifier(
            "evidence",
            "|".join(
                (
                    reference.source_type,
                    reference.source_id,
                    reference.relationship,
                    reference.related_variable_id or "",
                )
            ),
        ): reference
        for reference in candidate.evidence_refs
    }


def openai_material_limitation_catalog(
    package: RecommendationInput,
) -> dict[str, str]:
    """Return opaque IDs mapped to accurately scoped, trusted display values."""

    if not isinstance(package, RecommendationInput):
        raise OpenAIContractError("package must be a RecommendationInput instance.")
    catalog: dict[str, str] = {}
    for scope_key, display_scope, values in (
        (
            "baseline",
            "Baseline-only",
            package.baseline_only_data_limitations,
        ),
        (
            "candidate",
            "Candidate-only",
            package.candidate_only_data_limitations,
        ),
        ("shared", "Shared", package.shared_data_limitations),
        ("historical", "Historical", package.historical_limitations),
    ):
        for value in values:
            identifier = _opaque_identifier(
                "limitation",
                f"{scope_key}|{value}",
            )
            catalog[identifier] = _scoped_text_reference(
                display_scope,
                "limitation",
                value,
                package,
            )
    for index, value in enumerate(package.research_report.limitations):
        identifier = _opaque_identifier(
            "limitation",
            f"report|{index}|{value}",
        )
        catalog[identifier] = value
    return dict(sorted(catalog.items()))


def openai_material_limitation_ids(
    package: RecommendationInput,
) -> tuple[str, ...]:
    return tuple(openai_material_limitation_catalog(package))


def openai_draft_contract_to_dict(package: RecommendationInput) -> dict[str, object]:
    """Build the exact identifier catalog supplied to a future provider."""

    eligible = eligible_recommendation_candidates(package)
    evidence_catalogs = {
        item.candidate_id: openai_candidate_evidence_catalog(item)
        for item in eligible
    }
    limitation_catalog = openai_material_limitation_catalog(package)
    return {
        "recommendation_input_id": package.package_id,
        "recommendation_input_hash": recommendation_input_hash(package),
        "eligible_candidate_ids": [item.candidate_id for item in eligible],
        "candidate_evidence_ids": {
            candidate_id: sorted(catalog)
            for candidate_id, catalog in evidence_catalogs.items()
        },
        "candidate_evidence": {
            candidate_id: {
                evidence_id: {
                    "source_type": reference.source_type,
                    "source_id": reference.source_id,
                    "relationship": reference.relationship,
                    "related_variable_id": reference.related_variable_id,
                }
                for evidence_id, reference in sorted(catalog.items())
            }
            for candidate_id, catalog in evidence_catalogs.items()
        },
        "material_limitation_ids": list(limitation_catalog),
        "material_limitations": limitation_catalog,
    }


def _validate_reason_codes(
    package: RecommendationInput,
    draft: OpenAIRecommendationDraft,
    candidate: ExperimentCandidate,
    eligible: tuple[ExperimentCandidate, ...],
    references: tuple[EvidenceReference, ...],
) -> None:
    classification = package.research_report.shared_event_comparison.classification
    relationships = {item.relationship for item in references}
    source_types = {item.source_type for item in references}
    checks = {
        "strongest_direct_evidence": bool(
            relationships & {"defines_candidate_variable", "tests_candidate_variable"}
        ),
        "addresses_documented_regression": (
            classification == "regressed"
            and "addresses_current_change" in relationships
        ),
        "tests_unresolved_limitation": (
            bool(candidate.limitation_refs)
            and "documents_candidate_limitation" in relationships
        ),
        "validates_observed_improvement": classification == "improved",
        "resolves_conflicting_metrics": classification == "mixed",
        "strongest_relevant_prior_experiment": "experiment" in source_types,
        "highest_expected_information_gain": (
            candidate.priority == max(item.priority for item in eligible)
        ),
    }
    incompatible = sorted(
        reason for reason in draft.selection_reason_codes if not checks[reason]
    )
    if incompatible:
        raise _SemanticInvalidDiagnostic(
            "reason_code_incompatible",
            "OpenAI selection reason codes lack required structured support or "
            f"classification compatibility: {incompatible}."
        )


def _build_openai_recommendation(
    package: RecommendationInput,
    draft: OpenAIRecommendationDraft,
    candidate: ExperimentCandidate,
) -> Recommendation:
    classification = package.research_report.shared_event_comparison.classification
    readable = candidate.variable_id.replace(":", " ").replace("_", " ")
    reason_text = ", ".join(
        _REASON_LABELS[item] for item in draft.selection_reason_codes
    )
    criterion = SuccessCriterion(
        criterion_id=f"{candidate.candidate_id}-target",
        metric_name=candidate.target_metric,
        operator="gte" if candidate.success_direction == "increase" else "lte",
        target_value=candidate.target_value,
        evaluation_scope="shared_events",
        prediction_target=candidate.prediction_target,
        improvement_direction=candidate.success_direction,
    )
    direction = "increase" if candidate.success_direction == "increase" else "decrease"
    return Recommendation(
        recommendation_id="recommendation-pending",
        generated_at=package.generated_at,
        linked_report_id=package.research_report.report_id,
        linked_experiment_ids=tuple(
            item.experiment_id for item in package.relevant_experiments
        ),
        candidate_id=candidate.candidate_id,
        recommendation_status="proposed",
        proposed_experiment_title=f"Human-review candidate test for {readable}",
        hypothesis=_controlled_hypothesis(candidate),
        variable_to_change=candidate.variable_id,
        variables_to_hold_constant=candidate.variables_to_hold_constant,
        evidence=_candidate_evidence(package, candidate),
        expected_information_gain=(
            f"A controlled test can measure whether changing only {candidate.variable_id} "
            f"is associated with a {direction} in {candidate.target_metric} under the "
            "documented evaluation scope."
        ),
        selection_rationale=(
            f"The simulated OpenAI draft ranked {candidate.candidate_id} first for the "
            f"{classification} comparison. Deterministic validation accepted these "
            f"structured reasons: {reason_text}. Human review is required before any "
            "experiment."
        ),
        success_criteria=(criterion,),
        risks=_risks(package, candidate),
        limitations=_limitations(package, "openai"),
        confidence_level=(
            "medium" if classification in {"improved", "regressed"} else "low"
        ),
        requires_human_review=True,
        provider="openai",
        model_identifier=OPENAI_CONTRACT_MODEL_IDENTIFIER,
        provenance_mode=SIMULATED_OFFLINE_PROVENANCE,
        prompt_version=PROMPT_VERSION,
        claims_causation=False,
        claims_statistical_significance=False,
        claims_certainty=False,
    )


def _opaque_identifier(prefix: str, value: str) -> str:
    digest = sha256(value.encode("utf-8")).hexdigest()[:24]
    return f"{prefix}-{digest}"
