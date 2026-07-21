"""Canonical serialization for grounded research-assistant records."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from research_lab.assistant_schemas import (
    ContextTextChange,
    EvidenceCitation,
    EvidenceReference,
    ExperimentLinkage,
    ExperimentCandidate,
    HumanDecision,
    ModelContext,
    PromptPayload,
    Recommendation,
    RecommendationInput,
    ReplacementExperiment,
    SuccessCriterion,
    VersionChange,
)
from research_lab.exceptions import OpenAIContractError, ValidationError
from research_lab.serialization import (
    _canonical_json,
    _json_value,
    experiment_record_to_dict,
    research_report_to_dict,
)
from research_lab.validation import parse_timestamp

if TYPE_CHECKING:
    from research_lab.openai_schemas import (
        OpenAIRecommendationAttempt,
        OpenAIRecommendationDraft,
    )


def model_context_to_dict(context: ModelContext) -> dict[str, Any]:
    _require_instance(context, ModelContext, "context")
    return {
        "schema_version": context.schema_version,
        "context_id": context.context_id,
        "model_name": context.model_name,
        "model_version": context.model_version,
        "prediction_target": context.prediction_target,
        "model_description": context.model_description,
        "input_features": _json_value(context.input_features),
        "feature_descriptions": _json_value(context.feature_descriptions),
        "version_changes": _json_value(context.version_changes),
        "known_constraints": _json_value(context.known_constraints),
        "known_data_limitations": _json_value(context.known_data_limitations),
        "prohibited_inputs": _json_value(context.prohibited_inputs),
        "developer_hypothesis": context.developer_hypothesis,
        "created_at": _json_value(context.created_at),
        "rules": _json_value(context.rules),
        "thresholds": _json_value(context.thresholds),
        "components": _json_value(context.components),
        "metadata": _json_value(context.metadata),
    }


def model_context_from_dict(data: Mapping[str, Any]) -> ModelContext:
    values = _record_values(
        data,
        required={
            "schema_version",
            "context_id",
            "model_name",
            "model_version",
            "prediction_target",
            "model_description",
            "input_features",
            "feature_descriptions",
            "version_changes",
            "known_constraints",
            "known_data_limitations",
            "prohibited_inputs",
            "developer_hypothesis",
            "created_at",
            "rules",
            "thresholds",
            "components",
        },
        optional={"metadata"},
        record_name="ModelContext",
    )
    return ModelContext(
        schema_version=values["schema_version"],
        context_id=values["context_id"],
        model_name=values["model_name"],
        model_version=values["model_version"],
        prediction_target=values["prediction_target"],
        model_description=values["model_description"],
        input_features=values["input_features"],
        feature_descriptions=values["feature_descriptions"],
        version_changes=values["version_changes"],
        known_constraints=values["known_constraints"],
        known_data_limitations=values["known_data_limitations"],
        prohibited_inputs=values["prohibited_inputs"],
        developer_hypothesis=values["developer_hypothesis"],
        created_at=parse_timestamp(values["created_at"], "created_at"),
        rules=values["rules"],
        thresholds=values["thresholds"],
        components=values["components"],
        metadata=values.get("metadata", {}),
    )


def version_change_to_dict(change: VersionChange) -> dict[str, Any]:
    _require_instance(change, VersionChange, "change")
    return {
        "schema_version": change.schema_version,
        "change_id": change.change_id,
        "model_name": change.model_name,
        "baseline_version": change.baseline_version,
        "candidate_version": change.candidate_version,
        "objective": change.objective,
        "hypothesis": change.hypothesis,
        "variables_changed": _json_value(change.variables_changed),
        "variables_held_constant": _json_value(change.variables_held_constant),
        "implementation_summary": change.implementation_summary,
        "expected_effect": change.expected_effect,
        "risks": _json_value(change.risks),
        "success_criteria": [
            success_criterion_to_dict(item) for item in change.success_criteria
        ],
        "created_at": _json_value(change.created_at),
        "editorial_only_changes": _json_value(change.editorial_only_changes),
        "context_text_changes": [
            context_text_change_to_dict(item)
            for item in change.context_text_changes
        ],
        "experiment_candidates": [
            experiment_candidate_to_dict(item)
            for item in change.experiment_candidates
        ],
        "metadata": _json_value(change.metadata),
    }


def version_change_from_dict(data: Mapping[str, Any]) -> VersionChange:
    values = _record_values(
        data,
        required={
            "schema_version",
            "change_id",
            "model_name",
            "baseline_version",
            "candidate_version",
            "objective",
            "hypothesis",
            "variables_changed",
            "variables_held_constant",
            "implementation_summary",
            "expected_effect",
            "risks",
            "success_criteria",
            "created_at",
            "editorial_only_changes",
            "experiment_candidates",
        },
        optional={"context_text_changes", "metadata"},
        record_name="VersionChange",
    )
    raw_criteria = values["success_criteria"]
    if not isinstance(raw_criteria, list):
        raise ValidationError("VersionChange.success_criteria must be a JSON array.")
    raw_candidates = values["experiment_candidates"]
    if not isinstance(raw_candidates, list):
        raise ValidationError("VersionChange.experiment_candidates must be a JSON array.")
    raw_context_changes = values.get("context_text_changes", [])
    if not isinstance(raw_context_changes, list):
        raise ValidationError("VersionChange.context_text_changes must be a JSON array.")
    return VersionChange(
        schema_version=values["schema_version"],
        change_id=values["change_id"],
        model_name=values["model_name"],
        baseline_version=values["baseline_version"],
        candidate_version=values["candidate_version"],
        objective=values["objective"],
        hypothesis=values["hypothesis"],
        variables_changed=values["variables_changed"],
        variables_held_constant=values["variables_held_constant"],
        implementation_summary=values["implementation_summary"],
        expected_effect=values["expected_effect"],
        risks=values["risks"],
        success_criteria=tuple(success_criterion_from_dict(item) for item in raw_criteria),
        created_at=parse_timestamp(values["created_at"], "created_at"),
        editorial_only_changes=values["editorial_only_changes"],
        context_text_changes=tuple(
            context_text_change_from_dict(item)
            for item in raw_context_changes
        ),
        experiment_candidates=tuple(
            experiment_candidate_from_dict(item) for item in raw_candidates
        ),
        metadata=values.get("metadata", {}),
    )


def success_criterion_to_dict(criterion: SuccessCriterion) -> dict[str, Any]:
    _require_instance(criterion, SuccessCriterion, "criterion")
    return {
        "criterion_id": criterion.criterion_id,
        "metric_name": criterion.metric_name,
        "operator": criterion.operator,
        "target_value": criterion.target_value,
        "evaluation_scope": criterion.evaluation_scope,
        "prediction_target": criterion.prediction_target,
        "improvement_direction": criterion.improvement_direction,
    }


def success_criterion_from_dict(data: Mapping[str, Any]) -> SuccessCriterion:
    values = _record_values(
        data,
        required={
            "criterion_id",
            "metric_name",
            "operator",
            "target_value",
            "evaluation_scope",
            "prediction_target",
            "improvement_direction",
        },
        optional=set(),
        record_name="SuccessCriterion",
    )
    return SuccessCriterion(**values)


def evidence_reference_to_dict(reference: EvidenceReference) -> dict[str, Any]:
    _require_instance(reference, EvidenceReference, "reference")
    return {
        "source_type": reference.source_type,
        "source_id": reference.source_id,
        "relationship": reference.relationship,
        "related_variable_id": reference.related_variable_id,
    }


def evidence_reference_from_dict(data: Mapping[str, Any]) -> EvidenceReference:
    values = _record_values(
        data,
        required={"source_type", "source_id"},
        optional={"relationship", "related_variable_id"},
        record_name="EvidenceReference",
    )
    return EvidenceReference(**values)


def context_text_change_to_dict(change: ContextTextChange) -> dict[str, str]:
    _require_instance(change, ContextTextChange, "context_text_change")
    output = {
        "field_name": change.field_name,
        "change_type": change.change_type,
        "value": change.value,
        "classification": change.classification,
    }
    if change.related_variable_id is not None:
        output["related_variable_id"] = change.related_variable_id
    return output


def context_text_change_from_dict(data: Mapping[str, Any]) -> ContextTextChange:
    values = _record_values(
        data,
        required={"field_name", "change_type", "value", "classification"},
        optional={"related_variable_id"},
        record_name="ContextTextChange",
    )
    return ContextTextChange(**values)


def experiment_candidate_to_dict(candidate: ExperimentCandidate) -> dict[str, Any]:
    _require_instance(candidate, ExperimentCandidate, "candidate")
    return {
        "candidate_id": candidate.candidate_id,
        "variable_id": candidate.variable_id,
        "variable_kind": candidate.variable_kind,
        "hypothesis": candidate.hypothesis,
        "evidence_refs": [
            evidence_reference_to_dict(item) for item in candidate.evidence_refs
        ],
        "limitation_refs": _json_value(candidate.limitation_refs),
        "variables_to_hold_constant": _json_value(
            candidate.variables_to_hold_constant
        ),
        "prediction_target": candidate.prediction_target,
        "target_metric": candidate.target_metric,
        "success_direction": candidate.success_direction,
        "target_value": candidate.target_value,
        "minimum_change": candidate.minimum_change,
        "risk": candidate.risk,
        "priority": candidate.priority,
        "permitted": candidate.permitted,
    }


def experiment_candidate_from_dict(data: Mapping[str, Any]) -> ExperimentCandidate:
    values = _record_values(
        data,
        required={
            "candidate_id",
            "variable_id",
            "variable_kind",
            "hypothesis",
            "evidence_refs",
            "limitation_refs",
            "variables_to_hold_constant",
            "prediction_target",
            "target_metric",
            "success_direction",
            "target_value",
            "minimum_change",
            "risk",
            "priority",
            "permitted",
        },
        optional=set(),
        record_name="ExperimentCandidate",
    )
    raw_refs = values["evidence_refs"]
    if not isinstance(raw_refs, list):
        raise ValidationError("ExperimentCandidate.evidence_refs must be a JSON array.")
    values["evidence_refs"] = tuple(
        evidence_reference_from_dict(item) for item in raw_refs
    )
    return ExperimentCandidate(**values)


def experiment_linkage_to_dict(linkage: ExperimentLinkage) -> dict[str, Any]:
    _require_instance(linkage, ExperimentLinkage, "linkage")
    return {
        "schema_version": linkage.schema_version,
        "linkage_id": linkage.linkage_id,
        "model_name": linkage.model_name,
        "baseline_context_id": linkage.baseline_context_id,
        "candidate_context_id": linkage.candidate_context_id,
        "change_id": linkage.change_id,
        "report_id": linkage.report_id,
        "experiment_id": linkage.experiment_id,
        "baseline_version": linkage.baseline_version,
        "candidate_version": linkage.candidate_version,
    }


def recommendation_input_to_dict(package: RecommendationInput) -> dict[str, Any]:
    _require_instance(package, RecommendationInput, "package")
    expected_id = derive_recommendation_input_id(package)
    if package.package_id != expected_id:
        raise ValidationError("package_id does not match canonical RecommendationInput content.")
    return _recommendation_input_to_dict_unchecked(package)


def _recommendation_input_to_dict_unchecked(package: RecommendationInput) -> dict[str, Any]:
    return {
        "schema_version": package.schema_version,
        "package_id": package.package_id,
        "project_label": package.project_label,
        "model_name": package.model_name,
        "prediction_target": package.prediction_target,
        "generated_at": _json_value(package.generated_at),
        "deterministic_facts": {
            "research_report": research_report_to_dict(package.research_report),
            "context_delta": context_delta_to_dict(package),
        },
        "developer_supplied_context": {
            "baseline_model_context": model_context_to_dict(package.baseline_model_context),
            "candidate_model_context": model_context_to_dict(package.candidate_model_context),
            "version_change": version_change_to_dict(package.version_change),
            "developer_constraints": _json_value(package.developer_constraints),
            "permitted_experiment_scope": _json_value(package.permitted_experiment_scope),
            "prohibited_actions": _json_value(package.prohibited_actions),
            "experiment_candidates": [
                experiment_candidate_to_dict(item)
                for item in package.experiment_candidates
            ],
        },
        "historical_experimental_evidence": {
            "relevant_experiments": [
                experiment_record_to_dict(item) for item in package.relevant_experiments
            ],
        },
        "limitations": {
            "known_data_limitations": _json_value(package.known_data_limitations),
            "baseline_only_data_limitations": _json_value(
                package.baseline_only_data_limitations
            ),
            "candidate_only_data_limitations": _json_value(
                package.candidate_only_data_limitations
            ),
            "shared_data_limitations": _json_value(
                package.shared_data_limitations
            ),
            "deterministic_limitations": _json_value(package.research_report.limitations),
            "historical_limitations": _json_value(package.historical_limitations),
        },
        "lineage": {
            "report_id": package.research_report.report_id,
            "baseline_context_id": package.baseline_model_context.context_id,
            "candidate_context_id": package.candidate_model_context.context_id,
            "change_id": package.version_change.change_id,
            "experiment_ids": [
                item.experiment_id for item in package.relevant_experiments
            ],
            "candidate_ids": [
                item.candidate_id for item in package.experiment_candidates
            ],
        },
    }


def derive_recommendation_input_id(package: RecommendationInput) -> str:
    _require_instance(package, RecommendationInput, "package")
    content = _recommendation_input_to_dict_unchecked(package)
    content["package_id"] = "recommendation-input-pending"
    digest = sha256(_canonical_json(content).encode("utf-8")).hexdigest()
    return f"recommendation-input-{digest[:24]}"


def recommendation_to_dict(
    recommendation: Recommendation,
    package: RecommendationInput | None = None,
) -> dict[str, Any]:
    _require_instance(recommendation, Recommendation, "recommendation")
    if recommendation.provider == "openai":
        raise ValidationError(
            "OpenAI recommendation serialization requires the exact RecommendationInput, "
            "draft, and provenance-specific attempt package."
        )
    if package is not None:
        from research_lab.recommendation import validate_recommendation_against_input

        validate_recommendation_against_input(recommendation, package)
    elif (
        recommendation._validated_package_id is None
        or recommendation._validated_provider != recommendation.provider
    ):
        raise ValidationError(
            "Recommendation is not a semantically validated artifact; "
            "the exact RecommendationInput is required."
        )
    expected_id = _derive_recommendation_id_unchecked(recommendation)
    if recommendation.recommendation_id != expected_id:
        raise ValidationError("recommendation_id does not match canonical recommendation content.")
    return _recommendation_to_dict_unchecked(recommendation)


def _recommendation_to_dict_unchecked(recommendation: Recommendation) -> dict[str, Any]:
    output = {
        "schema_version": recommendation.schema_version,
        "recommendation_id": recommendation.recommendation_id,
        "generated_at": _json_value(recommendation.generated_at),
        "linked_report_id": recommendation.linked_report_id,
        "linked_experiment_ids": _json_value(recommendation.linked_experiment_ids),
        "candidate_id": recommendation.candidate_id,
        "recommendation_status": recommendation.recommendation_status,
        "proposed_experiment_title": recommendation.proposed_experiment_title,
        "hypothesis": recommendation.hypothesis,
        "variable_to_change": recommendation.variable_to_change,
        "variables_to_hold_constant": _json_value(
            recommendation.variables_to_hold_constant
        ),
        "evidence": [evidence_citation_to_dict(item) for item in recommendation.evidence],
        "expected_information_gain": recommendation.expected_information_gain,
        "selection_rationale": recommendation.selection_rationale,
        "success_criteria": [
            success_criterion_to_dict(item) for item in recommendation.success_criteria
        ],
        "risks": _json_value(recommendation.risks),
        "limitations": _json_value(recommendation.limitations),
        "confidence_level": recommendation.confidence_level,
        "requires_human_review": recommendation.requires_human_review,
        "provider": recommendation.provider,
        "model_identifier": recommendation.model_identifier,
        "prompt_version": recommendation.prompt_version,
        "claims_causation": recommendation.claims_causation,
        "claims_statistical_significance": recommendation.claims_statistical_significance,
        "claims_certainty": recommendation.claims_certainty,
    }
    if recommendation.provider == "openai":
        output["provenance_mode"] = recommendation.provenance_mode
    return output


def _derive_recommendation_id_unchecked(recommendation: Recommendation) -> str:
    _require_instance(recommendation, Recommendation, "recommendation")
    content = _recommendation_to_dict_unchecked(recommendation)
    content["recommendation_id"] = "recommendation-pending"
    digest = sha256(_canonical_json(content).encode("utf-8")).hexdigest()
    return f"recommendation-{digest[:24]}"


def evidence_citation_to_dict(citation: EvidenceCitation) -> dict[str, str]:
    _require_instance(citation, EvidenceCitation, "citation")
    return {
        "source_type": citation.source_type,
        "source_id": citation.source_id,
        "claim": citation.claim,
    }


def prompt_payload_to_dict(payload: PromptPayload) -> dict[str, Any]:
    _require_instance(payload, PromptPayload, "payload")
    return {
        "prompt_version": payload.prompt_version,
        "system_prompt": payload.system_prompt,
        "user_prompt": payload.user_prompt,
        "response_schema": _json_value(payload.response_schema),
    }


def human_decision_to_dict(decision: HumanDecision) -> dict[str, Any]:
    _require_instance(decision, HumanDecision, "decision")
    return {
        "schema_version": decision.schema_version,
        "decision_id": decision.decision_id,
        "recommendation_id": decision.recommendation_id,
        "decided_at": _json_value(decision.decided_at),
        "decision": decision.decision,
        "modified_experiment": (
            replacement_experiment_to_dict(decision.modified_experiment)
            if decision.modified_experiment is not None
            else None
        ),
        "reason": decision.reason,
        "decided_by": decision.decided_by,
        "metadata": _json_value(decision.metadata),
    }


def human_decision_from_dict(data: Mapping[str, Any]) -> HumanDecision:
    values = _record_values(
        data,
        required={
            "schema_version",
            "decision_id",
            "recommendation_id",
            "decided_at",
            "decision",
            "modified_experiment",
            "reason",
            "decided_by",
            "metadata",
        },
        optional=set(),
        record_name="HumanDecision",
    )
    modified = values["modified_experiment"]
    if modified is not None and not isinstance(modified, Mapping):
        raise ValidationError("HumanDecision.modified_experiment must be an object or null.")
    return HumanDecision(
        schema_version=values["schema_version"],
        decision_id=values["decision_id"],
        recommendation_id=values["recommendation_id"],
        decided_at=parse_timestamp(values["decided_at"], "decided_at"),
        decision=values["decision"],
        modified_experiment=(
            replacement_experiment_from_dict(modified) if modified is not None else None
        ),
        reason=values["reason"],
        decided_by=values["decided_by"],
        metadata=values["metadata"],
    )


def replacement_experiment_to_dict(
    replacement: ReplacementExperiment,
) -> dict[str, Any]:
    _require_instance(replacement, ReplacementExperiment, "replacement")
    return {
        "replacement_id": replacement.replacement_id,
        "linked_report_id": replacement.linked_report_id,
        "model_context_id": replacement.model_context_id,
        "model_name": replacement.model_name,
        "baseline_version": replacement.baseline_version,
        "candidate_version": replacement.candidate_version,
        "objective": replacement.objective,
        "hypothesis": replacement.hypothesis,
        "variable_to_change": replacement.variable_to_change,
        "variables_to_hold_constant": _json_value(
            replacement.variables_to_hold_constant
        ),
        "success_criteria": [
            success_criterion_to_dict(item)
            for item in replacement.success_criteria
        ],
        "risks": _json_value(replacement.risks),
    }


def replacement_experiment_from_dict(
    data: Mapping[str, Any],
) -> ReplacementExperiment:
    values = _record_values(
        data,
        required={
            "replacement_id",
            "linked_report_id",
            "model_context_id",
            "model_name",
            "baseline_version",
            "candidate_version",
            "objective",
            "hypothesis",
            "variable_to_change",
            "variables_to_hold_constant",
            "success_criteria",
            "risks",
        },
        optional=set(),
        record_name="ReplacementExperiment",
    )
    raw_criteria = values["success_criteria"]
    if not isinstance(raw_criteria, list):
        raise ValidationError(
            "ReplacementExperiment.success_criteria must be a JSON array."
        )
    values["success_criteria"] = tuple(
        success_criterion_from_dict(item) for item in raw_criteria
    )
    return ReplacementExperiment(**values)


def context_delta_to_dict(package: RecommendationInput) -> dict[str, Any]:
    from dataclasses import asdict

    from research_lab.context_delta import compute_context_delta

    delta = compute_context_delta(
        package.baseline_model_context,
        package.candidate_model_context,
    )
    return _json_value(asdict(delta))


def canonical_model_context_json(context: ModelContext) -> str:
    return _canonical_json(model_context_to_dict(context))


def canonical_version_change_json(change: VersionChange) -> str:
    return _canonical_json(version_change_to_dict(change))


def canonical_experiment_linkage_json(linkage: ExperimentLinkage) -> str:
    return _canonical_json(experiment_linkage_to_dict(linkage))


def canonical_recommendation_input_json(package: RecommendationInput) -> str:
    return _canonical_json(recommendation_input_to_dict(package))


def canonical_recommendation_json(
    recommendation: Recommendation,
    package: RecommendationInput | None = None,
) -> str:
    return _canonical_json(recommendation_to_dict(recommendation, package))


def openai_recommendation_to_dict(
    package: RecommendationInput,
    draft: OpenAIRecommendationDraft,
    recommendation: Recommendation,
    attempt: OpenAIRecommendationAttempt | None = None,
) -> dict[str, Any]:
    """Serialize only after provenance-specific exact-package revalidation."""

    from research_lab.openai_contract import (
        validate_live_openai_recommendation_artifact,
        validate_openai_recommendation_artifact,
    )
    from research_lab.openai_schemas import LIVE_API_PROVENANCE

    if recommendation.provenance_mode == LIVE_API_PROVENANCE:
        if attempt is None:
            raise OpenAIContractError(
                "Live OpenAI serialization requires the exact accepted live attempt."
            )
        validate_live_openai_recommendation_artifact(
            package,
            draft,
            recommendation,
            attempt,
        )
    else:
        if attempt is not None:
            raise OpenAIContractError(
                "Simulated OpenAI serialization does not accept a live attempt."
            )
        validate_openai_recommendation_artifact(package, draft, recommendation)
    return _recommendation_to_dict_unchecked(recommendation)


def canonical_openai_recommendation_json(
    package: RecommendationInput,
    draft: OpenAIRecommendationDraft,
    recommendation: Recommendation,
    attempt: OpenAIRecommendationAttempt | None = None,
) -> str:
    return _canonical_json(
        openai_recommendation_to_dict(
            package,
            draft,
            recommendation,
            attempt,
        )
    )


def canonical_prompt_payload_json(payload: PromptPayload) -> str:
    return _canonical_json(prompt_payload_to_dict(payload))


def canonical_human_decision_json(decision: HumanDecision) -> str:
    return _canonical_json(human_decision_to_dict(decision))


def human_decision_hash(decision: HumanDecision | Mapping[str, Any]) -> str:
    typed = decision if isinstance(decision, HumanDecision) else human_decision_from_dict(decision)
    return sha256(canonical_human_decision_json(typed).encode("utf-8")).hexdigest()


def human_decision_history_row_to_dict(decision: HumanDecision) -> dict[str, Any]:
    return {
        "record_hash": human_decision_hash(decision),
        "record": human_decision_to_dict(decision),
    }


def canonical_human_decision_history_row_json(decision: HumanDecision) -> str:
    return _canonical_json(human_decision_history_row_to_dict(decision))


def finalize_recommendation_input(package: RecommendationInput) -> RecommendationInput:
    if package.package_id != "recommendation-input-pending":
        raise ValidationError("Only a pending RecommendationInput can be finalized.")
    return replace(package, package_id=derive_recommendation_input_id(package))


def finalize_recommendation(
    recommendation: Recommendation,
    package: RecommendationInput,
) -> Recommendation:
    if recommendation.recommendation_id != "recommendation-pending":
        raise ValidationError("Only a pending recommendation can be finalized.")
    if recommendation.provider != "deterministic_fallback":
        raise ValidationError(
            "OpenAI recommendations must be finalized through the offline OpenAI "
            "contract validator."
        )
    from research_lab.recommendation import validate_recommendation_against_input

    validate_recommendation_against_input(recommendation, package, allow_pending_id=True)
    finalized = replace(
        recommendation,
        recommendation_id=_derive_recommendation_id_unchecked(recommendation),
    )
    object.__setattr__(finalized, "_validated_package_id", package.package_id)
    object.__setattr__(finalized, "_validated_provider", recommendation.provider)
    validate_recommendation_against_input(finalized, package)
    return finalized


def _record_values(
    data: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str],
    record_name: str,
) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise ValidationError(f"{record_name} must be a mapping.")
    values = dict(data)
    missing = sorted(required - set(values))
    if missing:
        raise ValidationError(f"{record_name} is missing required fields: {missing}.")
    unknown = sorted(set(values) - required - optional)
    if unknown:
        raise ValidationError(f"{record_name} contains unknown fields: {unknown}.")
    return values


def _require_instance(value: Any, expected_type: type[Any], field_name: str) -> None:
    if not isinstance(value, expected_type):
        raise ValidationError(f"{field_name} must be a {expected_type.__name__} instance.")
