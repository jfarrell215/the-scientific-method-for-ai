"""Grounded recommendation-package and deterministic fallback construction."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from hashlib import sha256

from research_lab._comparison_rules import PERFORMANCE_METRICS
from research_lab.analysis_schemas import ResearchReport
from research_lab.assistant_schemas import (
    EvidenceCitation,
    EvidenceReference,
    ExperimentCandidate,
    ModelContext,
    PROMPT_VERSION,
    Recommendation,
    RecommendationInput,
    SuccessCriterion,
    VersionChange,
)
from research_lab.assistant_serialization import (
    _derive_recommendation_id_unchecked,
    finalize_recommendation,
    finalize_recommendation_input,
    recommendation_input_to_dict,
)
from research_lab.context_delta import context_variable_ids
from research_lab.context_safety import (
    validate_recommendation_input_safety,
    validate_source_context_safety,
)
from research_lab.exceptions import RecommendationError
from research_lab.experiment_linkage import (
    interpret_experiment_outcome,
    validate_version_change_contexts,
)
from research_lab.schemas import ExperimentRecord
from research_lab.serialization import research_report_to_dict


DEFAULT_PROHIBITED_ACTIONS = (
    "Do not alter model files or source code.",
    "Do not deploy, retrain, or execute experiments automatically.",
    "Do not use prohibited inputs or expose credentials.",
    "Require explicit human approval before any experiment is performed.",
)

NO_HISTORY_LIMITATION = "No relevant prior experiment history was supplied."


def build_recommendation_input(
    *,
    project_label: str,
    baseline_context: ModelContext,
    candidate_context: ModelContext,
    version_change: VersionChange,
    research_report: ResearchReport,
    experiment_history: Iterable[ExperimentRecord],
    developer_constraints: Sequence[str],
    permitted_experiment_scope: Sequence[str],
    prohibited_actions: Sequence[str] = DEFAULT_PROHIBITED_ACTIONS,
    history_limit: int = 10,
) -> RecommendationInput:
    """Build a validated, metadata-free package from authoritative evidence."""

    if isinstance(history_limit, bool) or not isinstance(history_limit, int) or history_limit < 1:
        raise RecommendationError("history_limit must be a positive integer.")
    history = tuple(experiment_history)
    constraints = tuple(developer_constraints)
    prohibited = tuple(prohibited_actions)
    validate_source_context_safety(
        baseline_context=baseline_context,
        candidate_context=candidate_context,
        version_change=version_change,
        experiment_history=history,
        developer_constraints=constraints,
        prohibited_actions=prohibited,
    )
    validate_version_change_contexts(
        baseline_context,
        candidate_context,
        version_change,
    )
    research_report_to_dict(research_report)
    comparison = research_report.shared_event_comparison
    if comparison.model_name != version_change.model_name:
        raise RecommendationError("ResearchReport model does not match VersionChange.")
    if comparison.baseline_version != version_change.baseline_version:
        raise RecommendationError("ResearchReport baseline version does not match VersionChange.")
    if comparison.candidate_version != version_change.candidate_version:
        raise RecommendationError("ResearchReport candidate version does not match VersionChange.")

    sanitized_baseline = replace(baseline_context, metadata={})
    sanitized_candidate = replace(candidate_context, metadata={})
    sanitized_change = replace(version_change, metadata={})
    relevant = select_relevant_experiments(
        history,
        model_name=version_change.model_name,
        baseline_version=version_change.baseline_version,
        candidate_version=version_change.candidate_version,
        current_experiment_id=research_report.linked_experiment_id,
        cutoff=research_report.generated_timestamp,
        limit=history_limit,
    )
    limitations = tuple(
        sorted(
            set(sanitized_baseline.known_data_limitations)
            | set(sanitized_candidate.known_data_limitations)
        )
    )
    baseline_limitations = set(sanitized_baseline.known_data_limitations)
    candidate_limitations = set(sanitized_candidate.known_data_limitations)
    historical_limitations = () if relevant else (NO_HISTORY_LIMITATION,)
    package = RecommendationInput(
        package_id="recommendation-input-pending",
        project_label=project_label,
        model_name=version_change.model_name,
        prediction_target=sanitized_candidate.prediction_target,
        baseline_model_context=sanitized_baseline,
        candidate_model_context=sanitized_candidate,
        version_change=sanitized_change,
        research_report=research_report,
        generated_at=research_report.generated_timestamp,
        relevant_experiments=relevant,
        experiment_candidates=sanitized_change.experiment_candidates,
        developer_constraints=constraints,
        known_data_limitations=limitations,
        baseline_only_data_limitations=tuple(
            sorted(baseline_limitations - candidate_limitations)
        ),
        candidate_only_data_limitations=tuple(
            sorted(candidate_limitations - baseline_limitations)
        ),
        shared_data_limitations=tuple(
            sorted(baseline_limitations & candidate_limitations)
        ),
        historical_limitations=historical_limitations,
        permitted_experiment_scope=tuple(permitted_experiment_scope),
        prohibited_actions=prohibited,
    )
    validate_recommendation_input_candidates(package)
    validate_recommendation_input_safety(package)
    return finalize_recommendation_input(package)


def select_relevant_experiments(
    experiments: Iterable[ExperimentRecord],
    *,
    model_name: str,
    baseline_version: str,
    candidate_version: str,
    current_experiment_id: str | None,
    cutoff,
    limit: int,
) -> tuple[ExperimentRecord, ...]:
    """Select prior same-model, version-adjacent history deterministically."""

    versions = {baseline_version, candidate_version}
    selected: list[ExperimentRecord] = []
    seen: set[str] = set()
    for experiment in experiments:
        if not isinstance(experiment, ExperimentRecord):
            raise RecommendationError("experiment_history must contain ExperimentRecord values.")
        if experiment.experiment_id in seen:
            raise RecommendationError("experiment_history contains a duplicate experiment_id.")
        seen.add(experiment.experiment_id)
        if experiment.created_at > cutoff:
            raise RecommendationError(
                f"Future-dated experiment history is not allowed: {experiment.experiment_id}."
            )
        if experiment.model_name != model_name:
            continue
        if current_experiment_id is not None and experiment.experiment_id == current_experiment_id:
            continue
        if not versions.intersection({experiment.previous_version, experiment.new_version}):
            continue
        interpret_experiment_outcome(experiment)
        selected.append(experiment)
    selected.sort(key=lambda item: (item.created_at, item.experiment_id))
    return tuple(selected[-limit:])


def validate_recommendation_input_candidates(package: RecommendationInput) -> None:
    """Fail closed unless every candidate is explicit, permitted, and grounded."""

    available_variables = context_variable_ids(package.candidate_model_context)
    permitted_scope = set(package.permitted_experiment_scope)
    known_limitations = set(package.known_data_limitations)
    directions = PERFORMANCE_METRICS[package.research_report.shared_event_comparison.prediction_type]
    for candidate in package.experiment_candidates:
        if candidate.variable_id not in available_variables:
            raise RecommendationError(
                f"ExperimentCandidate variable does not exist in candidate context: "
                f"{candidate.variable_id}."
            )
        if candidate.variable_id in package.version_change.variables_changed:
            raise RecommendationError(
                "ExperimentCandidate cannot repeat the immediately completed primary "
                f"change: {candidate.variable_id}."
            )
        expected_held = available_variables - {candidate.variable_id}
        actual_held = set(candidate.variables_to_hold_constant)
        if actual_held != expected_held:
            raise RecommendationError(
                "ExperimentCandidate variables_to_hold_constant must contain every "
                "other model-affecting variable; "
                f"missing={sorted(expected_held - actual_held)}, "
                f"extra={sorted(actual_held - expected_held)}."
            )
        if candidate.permitted and candidate.variable_id not in permitted_scope:
            raise RecommendationError(
                f"Permitted candidate is outside permitted_experiment_scope: "
                f"{candidate.variable_id}."
            )
        unsupported_limitations = sorted(
            set(candidate.limitation_refs) - known_limitations
        )
        if unsupported_limitations:
            raise RecommendationError(
                f"ExperimentCandidate contains unsupported limitation refs: "
                f"{unsupported_limitations}."
            )
        candidate_specific = {
            "defines_candidate_variable",
            "documents_candidate_limitation",
            "tests_candidate_variable",
        }
        if not any(
            reference.relationship in candidate_specific
            and reference.related_variable_id == candidate.variable_id
            for reference in candidate.evidence_refs
        ):
            raise RecommendationError(
                "ExperimentCandidate requires structured evidence explaining why its "
                "specific variable is proposed."
            )
        if candidate.prediction_target != package.prediction_target:
            raise RecommendationError(
                "ExperimentCandidate prediction_target does not match the model target."
            )
        expected_direction = directions.get(candidate.target_metric)
        if expected_direction is None:
            raise RecommendationError(
                f"ExperimentCandidate target metric is unsupported: "
                f"{candidate.target_metric}."
            )
        expected_label = "increase" if expected_direction > 0 else "decrease"
        if candidate.success_direction != expected_label:
            raise RecommendationError(
                "ExperimentCandidate success_direction contradicts metric semantics."
            )
        for reference in candidate.evidence_refs:
            _validate_candidate_evidence_relationship(package, candidate, reference)
            _citation_for_reference(package, reference, candidate)


def _validate_candidate_evidence_relationship(
    package: RecommendationInput,
    candidate: ExperimentCandidate,
    reference: EvidenceReference,
) -> None:
    related = reference.related_variable_id
    if related is None:
        raise RecommendationError(
            "Candidate evidence must identify its related model variable."
        )
    if reference.source_type == "experiment":
        experiment = next(
            (
                item
                for item in package.relevant_experiments
                if item.experiment_id == reference.source_id
            ),
            None,
        )
        if experiment is None:
            raise RecommendationError("Candidate references an unknown experiment ID.")
        outcome = interpret_experiment_outcome(experiment)
        if outcome == "pending":
            raise RecommendationError(
                "Pending prior experiments cannot ground a new candidate."
            )
        tested_variables = set(experiment.variables_changed)
        if reference.relationship == "tests_candidate_variable":
            if related != candidate.variable_id or related not in tested_variables:
                raise RecommendationError(
                    "Prior experiment evidence does not test the proposed candidate variable."
                )
        elif reference.relationship == "supports_held_constant":
            if (
                related not in tested_variables
                or related not in candidate.variables_to_hold_constant
            ):
                raise RecommendationError(
                    "Prior experiment evidence does not support a declared held constant."
                )
        else:
            raise RecommendationError(
                "Experiment evidence must test the candidate variable or support a held constant."
            )
        return
    if reference.source_type == "model_context":
        contexts = {
            package.baseline_model_context.context_id: package.baseline_model_context,
            package.candidate_model_context.context_id: package.candidate_model_context,
        }
        context = contexts.get(reference.source_id)
        if context is None:
            raise RecommendationError("Candidate references an unknown ModelContext ID.")
        if reference.relationship not in {
            "defines_candidate_variable",
            "documents_candidate_limitation",
        } or related != candidate.variable_id:
            raise RecommendationError(
                "ModelContext evidence must directly describe the proposed candidate variable."
            )
        if related not in context_variable_ids(context):
            raise RecommendationError(
                "ModelContext evidence does not contain the proposed candidate variable."
            )
        if reference.relationship == "documents_candidate_limitation":
            if not candidate.limitation_refs or not set(candidate.limitation_refs) <= set(
                context.known_data_limitations
            ):
                raise RecommendationError(
                    "ModelContext evidence does not contain the candidate limitation refs."
                )
        return
    if reference.source_type == "version_change":
        if (
            reference.relationship != "addresses_current_change"
            or related not in package.version_change.variables_changed
        ):
            raise RecommendationError(
                "VersionChange evidence must identify the completed primary change."
            )
        return
    if reference.source_type in {"report", "report_finding"}:
        if reference.relationship != "reports_metric_result":
            raise RecommendationError(
                "Report evidence must be classified as a deterministic metric result."
            )
        if related != candidate.variable_id:
            raise RecommendationError(
                "Report evidence must explicitly relate to the proposed candidate variable."
            )
        return
    raise RecommendationError(
        f"Unsupported candidate evidence type: {reference.source_type}."
    )


def generate_fallback_recommendation(package: RecommendationInput) -> Recommendation:
    """Choose the highest-priority adequately grounded candidate without AI claims."""

    pending = _build_pending_fallback_recommendation(package)
    return finalize_recommendation(pending, package)


def _build_pending_fallback_recommendation(
    package: RecommendationInput,
) -> Recommendation:
    """Build exact structured fallback content before trusted finalization."""

    recommendation_input_to_dict(package)
    validate_recommendation_input_candidates(package)
    comparison = package.research_report.shared_event_comparison
    eligible = tuple(item for item in package.experiment_candidates if item.permitted)
    candidate = _select_candidate(eligible, package)
    if candidate is None:
        recommendation = Recommendation(
            recommendation_id="recommendation-pending",
            generated_at=package.research_report.generated_timestamp,
            linked_report_id=package.research_report.report_id,
            linked_experiment_ids=tuple(
                item.experiment_id for item in package.relevant_experiments
            ),
            candidate_id=None,
            recommendation_status="insufficient_context",
            proposed_experiment_title="Insufficient grounded context for a controlled experiment",
            hypothesis=(
                "No permitted evidence-linked candidate satisfies the deterministic "
                "selection rules for this comparison."
            ),
            variable_to_change=None,
            variables_to_hold_constant=(),
            evidence=_base_evidence(package),
            expected_information_gain=(
                "Additional structured candidate evidence is required before a controlled "
                "experiment can be proposed."
            ),
            selection_rationale=(
                "No adequately grounded permitted candidate was eligible for the "
                f"{comparison.classification} comparison."
            ),
            success_criteria=(),
            risks=("Inventing an undocumented variable would break evidence lineage.",),
            limitations=_limitations(package, "deterministic_fallback"),
            confidence_level="insufficient",
            requires_human_review=True,
            provider="deterministic_fallback",
            model_identifier="grounded-rules-v2",
            prompt_version=PROMPT_VERSION,
            claims_causation=False,
            claims_statistical_significance=False,
            claims_certainty=False,
        )
    else:
        title, hypothesis, information_gain, confidence = _recommendation_text(
            comparison.classification,
            candidate,
            package,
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
        recommendation = Recommendation(
            recommendation_id="recommendation-pending",
            generated_at=package.research_report.generated_timestamp,
            linked_report_id=package.research_report.report_id,
            linked_experiment_ids=tuple(
                item.experiment_id for item in package.relevant_experiments
            ),
            candidate_id=candidate.candidate_id,
            recommendation_status="proposed",
            proposed_experiment_title=title,
            hypothesis=hypothesis,
            variable_to_change=candidate.variable_id,
            variables_to_hold_constant=candidate.variables_to_hold_constant,
            evidence=_candidate_evidence(package, candidate),
            expected_information_gain=information_gain,
            selection_rationale=_selection_rationale(
                candidate,
                eligible,
                comparison.classification,
            ),
            success_criteria=(criterion,),
            risks=_risks(package, candidate),
            limitations=_limitations(package, "deterministic_fallback"),
            confidence_level=confidence,
            requires_human_review=True,
            provider="deterministic_fallback",
            model_identifier="grounded-rules-v2",
            prompt_version=PROMPT_VERSION,
            claims_causation=False,
            claims_statistical_significance=False,
            claims_certainty=False,
        )
    return recommendation


def validate_recommendation_against_input(
    recommendation: Recommendation,
    package: RecommendationInput,
    *,
    allow_pending_id: bool = False,
) -> None:
    """Verify semantic grounding, chronology, evidence, and candidate lineage."""

    recommendation_input_to_dict(package)
    validate_recommendation_input_candidates(package)
    if allow_pending_id:
        if recommendation.recommendation_id != "recommendation-pending":
            raise RecommendationError("Pending validation requires recommendation-pending.")
    elif recommendation.recommendation_id == "recommendation-pending":
        raise RecommendationError("A trusted recommendation must have a finalized ID.")
    if recommendation.generated_at < package.research_report.generated_timestamp:
        raise RecommendationError("Recommendation generated_at cannot precede its report.")
    if recommendation.generated_at < package.generated_at:
        raise RecommendationError(
            "Recommendation generated_at cannot precede RecommendationInput generation."
        )
    if recommendation.linked_report_id != package.research_report.report_id:
        raise RecommendationError("Recommendation linked_report_id does not match the package.")
    expected_experiments = tuple(
        sorted(item.experiment_id for item in package.relevant_experiments)
    )
    if recommendation.linked_experiment_ids != expected_experiments:
        raise RecommendationError("Recommendation experiment lineage does not match the package.")

    required_limitations = set(_limitations(package, recommendation.provider))
    omitted = sorted(required_limitations - set(recommendation.limitations))
    if omitted:
        raise RecommendationError(
            f"Recommendation omits material limitations: {omitted}."
        )
    _validate_evidence(package, recommendation.evidence)

    if recommendation.recommendation_status == "insufficient_context":
        if recommendation.provider != "deterministic_fallback":
            raise RecommendationError(
                "OpenAI drafts cannot finalize an insufficient-context recommendation."
            )
        if recommendation.candidate_id is not None:
            raise RecommendationError("Insufficient-context output cannot cite a candidate.")
        if (
            _select_candidate(
                tuple(item for item in package.experiment_candidates if item.permitted),
                package,
            )
            is not None
        ):
            raise RecommendationError(
                "Recommendation cannot return insufficient_context while an "
                "eligible grounded candidate exists."
            )
        _validate_exact_fallback_content(recommendation, package)
        _validate_finalized_recommendation_id(
            recommendation,
            package,
            allow_pending_id=allow_pending_id,
        )
        return

    indexed = {item.candidate_id: item for item in package.experiment_candidates}
    candidate = indexed.get(recommendation.candidate_id)
    eligible = eligible_recommendation_candidates(package)
    if candidate is None or candidate not in eligible:
        raise RecommendationError("Recommendation must cite an approved grounded candidate.")
    if recommendation.provider == "deterministic_fallback":
        expected_candidate = _select_candidate(eligible, package)
        if candidate != expected_candidate:
            raise RecommendationError(
                "Deterministic fallback did not choose the highest-priority eligible candidate."
            )
        expected_rationale = _selection_rationale(
            candidate,
            eligible,
            package.research_report.shared_event_comparison.classification,
        )
        if recommendation.selection_rationale != expected_rationale:
            raise RecommendationError(
                "Deterministic fallback selection_rationale does not explain its ranking."
            )
    if recommendation.variable_to_change != candidate.variable_id:
        raise RecommendationError("Recommendation variable does not match its candidate.")
    if recommendation.variables_to_hold_constant != candidate.variables_to_hold_constant:
        raise RecommendationError("Recommendation held variables do not match its candidate.")
    expected_criterion = SuccessCriterion(
        criterion_id=f"{candidate.candidate_id}-target",
        metric_name=candidate.target_metric,
        operator="gte" if candidate.success_direction == "increase" else "lte",
        target_value=candidate.target_value,
        evaluation_scope="shared_events",
        prediction_target=candidate.prediction_target,
        improvement_direction=candidate.success_direction,
    )
    if recommendation.success_criteria != (expected_criterion,):
        raise RecommendationError(
            "Recommendation success criteria do not match candidate metric semantics."
        )
    required_refs = {
        (item.source_type, item.source_id) for item in candidate.evidence_refs
    }
    actual_refs = {
        (item.source_type, item.source_id) for item in recommendation.evidence
    }
    if not required_refs <= actual_refs:
        raise RecommendationError("Recommendation omits candidate evidence references.")
    if (
        "experiment_candidate",
        candidate.candidate_id,
    ) not in actual_refs:
        raise RecommendationError("Recommendation must directly cite its candidate ID.")
    if recommendation.provider == "deterministic_fallback":
        _validate_exact_fallback_content(recommendation, package)
    _validate_finalized_recommendation_id(
        recommendation,
        package,
        allow_pending_id=allow_pending_id,
    )


def _validate_finalized_recommendation_id(
    recommendation: Recommendation,
    package: RecommendationInput,
    *,
    allow_pending_id: bool,
) -> None:
    if allow_pending_id:
        return
    if (
        recommendation._validated_package_id != package.package_id
        or recommendation._validated_provider != recommendation.provider
    ):
        raise RecommendationError(
            "Recommendation lacks trusted semantic-validation lineage for this package."
        )
    if recommendation.recommendation_id != _derive_recommendation_id_unchecked(
        recommendation
    ):
        raise RecommendationError(
            "recommendation_id does not match canonical recommendation content."
        )


def _validate_exact_fallback_content(
    recommendation: Recommendation,
    package: RecommendationInput,
) -> None:
    expected = _build_pending_fallback_recommendation(package)
    actual = replace(
        recommendation,
        recommendation_id="recommendation-pending",
    )
    if actual != expected:
        raise RecommendationError(
            "Deterministic recommendation content must be generated exactly from "
            "validated structured evidence."
        )


def _select_candidate(
    eligible: tuple[ExperimentCandidate, ...],
    package: RecommendationInput,
) -> ExperimentCandidate | None:
    classification = package.research_report.shared_event_comparison.classification
    selection_pool = _selection_pool(eligible, package, classification)
    return selection_pool[0] if selection_pool else None


def eligible_recommendation_candidates(
    package: RecommendationInput,
) -> tuple[ExperimentCandidate, ...]:
    """Return the exact candidates a provider may rank for this package."""

    recommendation_input_to_dict(package)
    validate_recommendation_input_candidates(package)
    permitted = tuple(
        item for item in package.experiment_candidates if item.permitted
    )
    return _selection_pool(
        permitted,
        package,
        package.research_report.shared_event_comparison.classification,
    )


def _selection_pool(
    eligible: tuple[ExperimentCandidate, ...],
    package: RecommendationInput,
    classification: str,
) -> tuple[ExperimentCandidate, ...]:
    if classification in {"regressed", "mixed"}:
        return tuple(
            item
            for item in eligible
            if any(
                reference.relationship == "addresses_current_change"
                for reference in item.evidence_refs
            )
        )
    return eligible


def _base_evidence(package: RecommendationInput) -> tuple[EvidenceCitation, ...]:
    references = [EvidenceReference("report", package.research_report.report_id)]
    if package.research_report.deterministic_findings:
        references.append(
            EvidenceReference(
                "report_finding",
                f"{package.research_report.report_id}#finding-0",
            )
        )
    return tuple(
        sorted(
            (_citation_for_reference(package, item) for item in references),
            key=lambda item: (item.source_type, item.source_id, item.claim),
        )
    )


def _candidate_evidence(
    package: RecommendationInput,
    candidate: ExperimentCandidate,
) -> tuple[EvidenceCitation, ...]:
    citations = list(_base_evidence(package))
    citations.append(
        EvidenceCitation(
            source_type="experiment_candidate",
            source_id=candidate.candidate_id,
            claim=(
                f"Grounded candidate {candidate.candidate_id} controls "
                f"{candidate.variable_id} at priority {candidate.priority}."
            ),
        )
    )
    citations.extend(
        _citation_for_reference(package, reference, candidate)
        for reference in candidate.evidence_refs
    )
    unique = {
        (item.source_type, item.source_id, item.claim): item for item in citations
    }
    return tuple(sorted(unique.values(), key=lambda item: (item.source_type, item.source_id, item.claim)))


def _citation_for_reference(
    package: RecommendationInput,
    reference: EvidenceReference,
    candidate: ExperimentCandidate | None = None,
) -> EvidenceCitation:
    report = package.research_report
    if reference.source_type == "report":
        if reference.source_id != report.report_id:
            raise RecommendationError("Candidate references an unknown report ID.")
        comparison = report.shared_event_comparison
        claim = (
            f"Deterministic comparison classification: {comparison.classification}; "
            f"shared evaluated events: {comparison.shared_event_count}."
        )
    elif reference.source_type == "report_finding":
        prefix = f"{report.report_id}#finding-"
        if not reference.source_id.startswith(prefix):
            raise RecommendationError("Candidate references an unknown report finding.")
        raw_index = reference.source_id.removeprefix(prefix)
        if not raw_index.isdigit() or int(raw_index) >= len(report.deterministic_findings):
            raise RecommendationError("Candidate references an unknown report finding.")
        claim = report.deterministic_findings[int(raw_index)]
    elif reference.source_type == "version_change":
        if reference.source_id != package.version_change.change_id:
            raise RecommendationError("Candidate references an unknown VersionChange ID.")
        claim = f"Documented changed variable: {package.version_change.variables_changed[0]}."
        if candidate is not None:
            claim += (
                f" Relationship {reference.relationship} links it to candidate "
                f"{candidate.candidate_id}."
            )
    elif reference.source_type == "model_context":
        contexts = {
            package.baseline_model_context.context_id: package.baseline_model_context,
            package.candidate_model_context.context_id: package.candidate_model_context,
        }
        context = contexts.get(reference.source_id)
        if context is None:
            raise RecommendationError("Candidate references an unknown ModelContext ID.")
        if candidate is None:
            claim = (
                f"Context {context.context_id} contains "
                f"{len(context.known_data_limitations)} structured limitation reference(s)."
            )
        else:
            claim = (
                f"Context {context.context_id} {reference.relationship} "
                f"{reference.related_variable_id} for candidate "
                f"{candidate.candidate_id}."
            )
    elif reference.source_type == "experiment":
        experiments = {
            item.experiment_id: item for item in package.relevant_experiments
        }
        experiment = experiments.get(reference.source_id)
        if experiment is None:
            raise RecommendationError("Candidate references an unknown experiment ID.")
        claim = (
            f"Prior structured outcome {experiment.outcome} tested "
            f"{list(experiment.variables_changed)}; relationship "
            f"{reference.relationship} via {reference.related_variable_id}."
        )
    else:
        raise RecommendationError(
            f"Unsupported candidate evidence type: {reference.source_type}."
        )
    return EvidenceCitation(
        source_type=reference.source_type,
        source_id=reference.source_id,
        claim=claim,
    )


def _validate_evidence(
    package: RecommendationInput,
    citations: tuple[EvidenceCitation, ...],
) -> None:
    allowed: dict[tuple[str, str], set[str]] = {}
    references: list[tuple[EvidenceReference, ExperimentCandidate | None]] = [
        (
            EvidenceReference("report", package.research_report.report_id),
            None,
        ),
        *(
            (
                EvidenceReference(
                    "report_finding",
                    f"{package.research_report.report_id}#finding-{index}",
                ),
                None,
            )
            for index in range(len(package.research_report.deterministic_findings))
        ),
    ]
    for candidate in package.experiment_candidates:
        references.extend(
            (reference, candidate)
            for reference in candidate.evidence_refs
        )
    for reference, candidate in references:
        citation = _citation_for_reference(package, reference, candidate)
        allowed.setdefault((citation.source_type, citation.source_id), set()).add(
            citation.claim
        )
    for candidate in package.experiment_candidates:
        allowed[("experiment_candidate", candidate.candidate_id)] = {
            f"Grounded candidate {candidate.candidate_id} controls "
            f"{candidate.variable_id} at priority {candidate.priority}."
        }
    for citation in citations:
        expected_claims = allowed.get((citation.source_type, citation.source_id))
        if expected_claims is None:
            raise RecommendationError(
                "Recommendation evidence contains an unknown or mistyped source ID."
            )
        if citation.claim not in expected_claims:
            raise RecommendationError(
                "Recommendation evidence claim does not match its structured source."
            )


def _limitations(
    package: RecommendationInput,
    provider: str,
) -> tuple[str, ...]:
    scoped_context_limitations = {
        *(
            _scoped_text_reference("Baseline-only", "limitation", item, package)
            for item in package.baseline_only_data_limitations
        ),
        *(
            _scoped_text_reference("Candidate-only", "limitation", item, package)
            for item in package.candidate_only_data_limitations
        ),
        *(
            _scoped_text_reference("Shared", "limitation", item, package)
            for item in package.shared_data_limitations
        ),
    }
    provider_limitation = {
        "deterministic_fallback": (
            "The fallback is deterministic rules output, not AI-generated output."
        ),
        "openai": (
            "The OpenAI draft supplied identifiers only; deterministic Research Lab "
            "validation remains authoritative."
        ),
    }.get(provider)
    if provider_limitation is None:
        raise RecommendationError(f"Unsupported recommendation provider: {provider!r}.")
    return tuple(
        sorted(
            scoped_context_limitations
            | {
                _scoped_text_reference("Historical", "limitation", item, package)
                for item in package.historical_limitations
            }
            | set(package.research_report.limitations)
            | {provider_limitation}
        )
    )


def _risks(
    package: RecommendationInput,
    candidate: ExperimentCandidate,
) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                "A single aggregate comparison may hide subgroup behavior.",
                _scoped_text_reference("Candidate", "risk", candidate.risk, package),
                *(
                    _scoped_text_reference("VersionChange", "risk", item, package)
                    for item in package.version_change.risks
                ),
            }
        )
    )


def _scoped_text_reference(
    scope: str,
    kind: str,
    value: str,
    package: RecommendationInput,
) -> str:
    digest = sha256(value.encode("utf-8")).hexdigest()[:16]
    return (
        f"{scope} {kind} reference {kind}-{digest} in "
        f"RecommendationInput {package.package_id}."
    )


def _controlled_hypothesis(candidate: ExperimentCandidate) -> str:
    direction = "increase" if candidate.success_direction == "increase" else "decrease"
    return (
        f"Changing only {candidate.variable_id} may be associated with a {direction} "
        f"in {candidate.target_metric} while every declared held variable remains fixed."
    )


def _selection_rationale(
    candidate: ExperimentCandidate,
    eligible: tuple[ExperimentCandidate, ...],
    classification: str,
) -> str:
    if classification in {"regressed", "mixed"}:
        pool = tuple(
            item
            for item in eligible
            if any(
                reference.relationship == "addresses_current_change"
                for reference in item.evidence_refs
            )
        )
        excluded = len(eligible) - len(pool)
    else:
        pool = eligible
        excluded = 0
    lower = tuple(item for item in pool if item.candidate_id != candidate.candidate_id)
    if lower:
        runner_up = lower[0]
        comparison = (
            f" It outranked {runner_up.candidate_id} at priority {runner_up.priority}."
        )
    else:
        comparison = " It was the only adequately grounded permitted candidate."
    if excluded:
        comparison += (
            f" {excluded} other permitted candidate(s) were ineligible because the "
            f"{classification} result requires direct grounding to the changed variable."
        )
    return (
        f"Selected {candidate.candidate_id} at explicit priority {candidate.priority} "
        f"for the {classification} comparison.{comparison}"
    )


def _recommendation_text(
    classification: str,
    candidate: ExperimentCandidate,
    package: RecommendationInput,
) -> tuple[str, str, str, str]:
    readable = candidate.variable_id.replace(":", " ").replace("_", " ")
    hypothesis = _controlled_hypothesis(candidate)
    if classification == "insufficient shared evidence":
        return (
            f"Gather controlled evidence for {readable}",
            hypothesis,
            "The controlled test can determine whether enough matched outcomes exist "
            "to evaluate the documented target metric.",
            "low",
        )
    if classification == "regressed":
        return (
            f"Run a controlled ablation of {readable}",
            hypothesis,
            "The ablation can test whether the documented changed variable is associated "
            "with the verified regression while held variables remain fixed.",
            "low",
        )
    if classification == "mixed":
        directions = PERFORMANCE_METRICS[
            package.research_report.shared_event_comparison.prediction_type
        ]
        changes = package.research_report.shared_event_comparison.metric_changes
        improving = sorted(
            name for name, direction in directions.items()
            if changes.get(name) is not None and changes[name] * direction > 0
        )
        worsening = sorted(
            name for name, direction in directions.items()
            if changes.get(name) is not None and changes[name] * direction < 0
        )
        return (
            f"Isolate the mixed-metric effect of {readable}",
            hypothesis,
            "The controlled test can clarify the conflict between improving metrics "
            f"{improving} and worsening metrics {worsening}.",
            "low",
        )
    if classification == "unchanged":
        return (
            f"Test whether {readable} adds information after an unchanged result",
            hypothesis,
            "The test can determine whether the grounded candidate changes the supported "
            "metric after the current controlled comparison was unchanged.",
            "low",
        )
    return (
        f"Test grounded next candidate {readable} after verified improvement",
        hypothesis,
        "The test can measure whether the explicitly grounded candidate adds information "
        "beyond the verified improved baseline.",
        "medium",
    )
