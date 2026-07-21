"""Immutable schemas for evidence-grounded research assistance."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from math import isfinite
import re
from types import MappingProxyType
from typing import Any

from research_lab.analysis_schemas import ResearchReport
from research_lab.exceptions import OpenAIContractError, ValidationError
from research_lab.immutability import freeze_json_value
from research_lab.schema_versions import DEFAULT_SCHEMA_VERSION, validate_schema_version
from research_lab.schemas import ExperimentRecord


PROMPT_VERSION = "1.0"
VARIABLE_KINDS = frozenset({"feature", "rule", "threshold", "component"})
CONFIDENCE_LEVELS = frozenset({"low", "medium", "high", "insufficient"})
RECOMMENDATION_STATUSES = frozenset({"proposed", "insufficient_context"})
RECOMMENDATION_PROVIDERS = frozenset({"deterministic_fallback", "openai"})
DECISIONS = frozenset({"accepted", "rejected", "modified", "deferred"})
CRITERION_OPERATORS = frozenset({"gt", "gte", "lt", "lte", "eq"})
CRITERION_SCOPES = frozenset({"shared_events", "all_available"})
SUCCESS_DIRECTIONS = frozenset({"increase", "decrease"})
EVIDENCE_SOURCE_TYPES = frozenset(
    {
        "report",
        "report_finding",
        "version_change",
        "model_context",
        "experiment",
        "experiment_candidate",
    }
)
EVIDENCE_RELATIONSHIPS = frozenset(
    {
        "unspecified",
        "defines_candidate_variable",
        "documents_candidate_limitation",
        "tests_candidate_variable",
        "supports_held_constant",
        "addresses_current_change",
        "reports_metric_result",
    }
)
CONTEXT_TEXT_FIELDS = frozenset(
    {"known_constraints", "known_data_limitations", "prohibited_inputs"}
)
CONTEXT_TEXT_CHANGE_TYPES = frozenset({"added", "removed"})
CONTEXT_CHANGE_CLASSIFICATIONS = frozenset(
    {"model_affecting", "experimental_condition_affecting", "editorial_only"}
)
EXPERIMENT_OUTCOMES = frozenset(
    {"succeeded", "partially_succeeded", "failed", "inconclusive", "pending"}
)


@dataclass(frozen=True)
class EvidenceReference:
    """A typed pointer to evidence that must exist in RecommendationInput."""

    source_type: str
    source_id: str
    relationship: str = "unspecified"
    related_variable_id: str | None = None

    def __post_init__(self) -> None:
        if self.source_type not in EVIDENCE_SOURCE_TYPES - {"experiment_candidate"}:
            raise ValidationError(
                f"Unsupported candidate evidence source_type: {self.source_type!r}."
            )
        object.__setattr__(self, "source_id", _identifier(self.source_id, "source_id"))
        if self.relationship not in EVIDENCE_RELATIONSHIPS:
            raise ValidationError(
                f"Unsupported evidence relationship: {self.relationship!r}."
            )
        if self.related_variable_id is not None:
            object.__setattr__(
                self,
                "related_variable_id",
                _single_variable_reference(
                    self.related_variable_id,
                    "related_variable_id",
                ),
            )


@dataclass(frozen=True)
class ContextTextChange:
    """Explicit classification of one set-like context-text difference."""

    field_name: str
    change_type: str
    value: str
    classification: str
    related_variable_id: str | None = None

    def __post_init__(self) -> None:
        if self.field_name not in CONTEXT_TEXT_FIELDS:
            raise ValidationError(
                f"Unsupported context text field: {self.field_name!r}."
            )
        if self.change_type not in CONTEXT_TEXT_CHANGE_TYPES:
            raise ValidationError(
                f"Unsupported context text change_type: {self.change_type!r}."
            )
        canonical_value = _text(self.value, "context_text_change.value")
        if canonical_value != canonical_value.strip():
            raise ValidationError("Context text change values must be canonical text.")
        object.__setattr__(self, "value", canonical_value)
        if self.classification not in CONTEXT_CHANGE_CLASSIFICATIONS:
            raise ValidationError(
                "Unsupported context text change classification: "
                f"{self.classification!r}."
            )
        if self.classification == "model_affecting":
            if self.related_variable_id is None:
                raise ValidationError(
                    "A model-affecting context text change must identify its "
                    "related primary variable."
                )
            object.__setattr__(
                self,
                "related_variable_id",
                _single_variable_reference(
                    self.related_variable_id,
                    "context_text_change.related_variable_id",
                ),
            )
        elif self.related_variable_id is not None:
            raise ValidationError(
                "Only model-affecting context text changes may identify a "
                "related primary variable."
            )


@dataclass(frozen=True)
class ExperimentCandidate:
    """One explicitly prioritized and evidence-linked next experiment."""

    candidate_id: str
    variable_id: str
    variable_kind: str
    hypothesis: str
    evidence_refs: tuple[EvidenceReference, ...]
    limitation_refs: tuple[str, ...]
    variables_to_hold_constant: tuple[str, ...]
    prediction_target: str
    target_metric: str
    success_direction: str
    target_value: float
    minimum_change: float | None
    risk: str
    priority: int
    permitted: bool

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "candidate_id",
            _prefixed_identifier(self.candidate_id, "candidate", "candidate_id"),
        )
        variable = _single_variable_reference(self.variable_id, "variable_id")
        object.__setattr__(self, "variable_id", variable)
        expected_kind = variable.split(":", 1)[0]
        if self.variable_kind != expected_kind:
            raise ValidationError(
                "ExperimentCandidate.variable_kind must match variable_id."
            )
        object.__setattr__(self, "hypothesis", _text(self.hypothesis, "hypothesis"))
        refs = tuple(self.evidence_refs)
        if not refs or any(not isinstance(item, EvidenceReference) for item in refs):
            raise ValidationError(
                "ExperimentCandidate.evidence_refs must contain typed evidence."
            )
        expected_refs = tuple(
            sorted(
                refs,
                key=lambda item: (
                    item.source_type,
                    item.source_id,
                    item.relationship,
                    item.related_variable_id or "",
                ),
            )
        )
        if refs != expected_refs or len(set(expected_refs)) != len(expected_refs):
            raise ValidationError(
                "ExperimentCandidate.evidence_refs must be unique and deterministically ordered."
            )
        object.__setattr__(self, "evidence_refs", refs)
        object.__setattr__(
            self,
            "limitation_refs",
            _unique_sorted_text(self.limitation_refs, "limitation_refs", allow_empty=True),
        )
        held = _variable_references(
            self.variables_to_hold_constant,
            "variables_to_hold_constant",
            known_features=None,
            allow_empty=False,
        )
        if variable in held:
            raise ValidationError("Candidate variable cannot also be held constant.")
        object.__setattr__(self, "variables_to_hold_constant", held)
        object.__setattr__(
            self,
            "prediction_target",
            _text(self.prediction_target, "prediction_target"),
        )
        object.__setattr__(self, "target_metric", _identifier(self.target_metric, "target_metric"))
        if self.success_direction not in SUCCESS_DIRECTIONS:
            raise ValidationError(
                f"Unsupported success_direction: {self.success_direction!r}."
            )
        object.__setattr__(self, "target_value", _finite_number(self.target_value, "target_value"))
        if self.minimum_change is not None:
            minimum = _finite_number(self.minimum_change, "minimum_change")
            if minimum < 0:
                raise ValidationError("minimum_change must be non-negative.")
            object.__setattr__(self, "minimum_change", minimum)
        object.__setattr__(self, "risk", _text(self.risk, "risk"))
        if isinstance(self.priority, bool) or not isinstance(self.priority, int) or self.priority < 0:
            raise ValidationError("ExperimentCandidate.priority must be a non-negative integer.")
        if not isinstance(self.permitted, bool):
            raise ValidationError("ExperimentCandidate.permitted must be a boolean.")


@dataclass(frozen=True)
class SuccessCriterion:
    """A machine-checkable metric threshold for a controlled experiment."""

    criterion_id: str
    metric_name: str
    operator: str
    target_value: float
    evaluation_scope: str
    prediction_target: str
    improvement_direction: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "criterion_id", _identifier(self.criterion_id, "criterion_id"))
        object.__setattr__(self, "metric_name", _identifier(self.metric_name, "metric_name"))
        if self.operator not in CRITERION_OPERATORS:
            raise ValidationError(f"Unsupported success-criterion operator: {self.operator!r}.")
        if self.evaluation_scope not in CRITERION_SCOPES:
            raise ValidationError(
                f"Unsupported success-criterion evaluation_scope: {self.evaluation_scope!r}."
            )
        object.__setattr__(
            self,
            "target_value",
            _finite_number(self.target_value, "target_value"),
        )
        object.__setattr__(
            self,
            "prediction_target",
            _text(self.prediction_target, "prediction_target"),
        )
        if self.improvement_direction not in SUCCESS_DIRECTIONS:
            raise ValidationError(
                f"Unsupported improvement_direction: {self.improvement_direction!r}."
            )
        if self.improvement_direction == "increase" and self.operator not in {"gt", "gte"}:
            raise ValidationError("Increasing success criteria must use gt or gte.")
        if self.improvement_direction == "decrease" and self.operator not in {"lt", "lte"}:
            raise ValidationError("Decreasing success criteria must use lt or lte.")


@dataclass(frozen=True)
class EvidenceCitation:
    """One structured evidence citation used by a recommendation."""

    source_type: str
    source_id: str
    claim: str

    def __post_init__(self) -> None:
        if self.source_type not in EVIDENCE_SOURCE_TYPES:
            raise ValidationError(f"Unsupported evidence source_type: {self.source_type!r}.")
        object.__setattr__(self, "source_id", _identifier(self.source_id, "source_id"))
        object.__setattr__(self, "claim", _text(self.claim, "claim"))


@dataclass(frozen=True)
class ModelContext:
    """Developer-supplied context describing one model version.

    This record documents supplied context; it does not prove the internals of a
    black-box model and never requires source code.
    """

    context_id: str
    model_name: str
    model_version: str
    prediction_target: str
    model_description: str
    input_features: tuple[str, ...]
    feature_descriptions: Mapping[str, str]
    version_changes: tuple[str, ...]
    known_constraints: tuple[str, ...]
    known_data_limitations: tuple[str, ...]
    prohibited_inputs: tuple[str, ...]
    developer_hypothesis: str
    created_at: datetime
    rules: Mapping[str, str] = field(default_factory=dict)
    thresholds: Mapping[str, float] = field(default_factory=dict)
    components: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = DEFAULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema_version", validate_schema_version(self.schema_version))
        object.__setattr__(self, "context_id", _identifier(self.context_id, "context_id"))
        object.__setattr__(self, "model_name", _identifier(self.model_name, "model_name"))
        object.__setattr__(self, "model_version", _identifier(self.model_version, "model_version"))
        object.__setattr__(self, "prediction_target", _text(self.prediction_target, "prediction_target"))
        object.__setattr__(self, "model_description", _text(self.model_description, "model_description"))
        features = _unique_sorted_text(self.input_features, "input_features", allow_empty=False)
        object.__setattr__(self, "input_features", features)
        object.__setattr__(
            self,
            "feature_descriptions",
            _feature_descriptions(self.feature_descriptions, features),
        )
        changes = _variable_references(
            self.version_changes,
            "version_changes",
            known_features=frozenset(features),
            allow_empty=True,
        )
        object.__setattr__(self, "version_changes", changes)
        for field_name in (
            "known_constraints",
            "known_data_limitations",
            "prohibited_inputs",
        ):
            object.__setattr__(
                self,
                field_name,
                _unique_sorted_text(getattr(self, field_name), field_name, allow_empty=True),
            )
        object.__setattr__(
            self,
            "developer_hypothesis",
            _text(self.developer_hypothesis, "developer_hypothesis"),
        )
        _aware_timestamp(self.created_at, "created_at")
        object.__setattr__(self, "rules", _named_text_mapping(self.rules, "rules"))
        object.__setattr__(
            self,
            "thresholds",
            _threshold_mapping(self.thresholds, "thresholds"),
        )
        object.__setattr__(
            self,
            "components",
            _named_text_mapping(self.components, "components"),
        )
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata, "metadata"))


@dataclass(frozen=True)
class VersionChange:
    """An explicit controlled change between two model versions."""

    change_id: str
    model_name: str
    baseline_version: str
    candidate_version: str
    objective: str
    hypothesis: str
    variables_changed: tuple[str, ...]
    variables_held_constant: tuple[str, ...]
    implementation_summary: str
    expected_effect: str
    risks: tuple[str, ...]
    success_criteria: tuple[SuccessCriterion, ...]
    created_at: datetime
    editorial_only_changes: tuple[str, ...] = ()
    context_text_changes: tuple[ContextTextChange, ...] = ()
    experiment_candidates: tuple[ExperimentCandidate, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = DEFAULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema_version", validate_schema_version(self.schema_version))
        for field_name in ("change_id", "model_name", "baseline_version", "candidate_version"):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        if self.baseline_version == self.candidate_version:
            raise ValidationError("Baseline and candidate versions must differ.")
        for field_name in ("objective", "hypothesis", "implementation_summary", "expected_effect"):
            object.__setattr__(self, field_name, _text(getattr(self, field_name), field_name))
        changed = _variable_references(
            self.variables_changed,
            "variables_changed",
            known_features=None,
            allow_empty=False,
        )
        if len(changed) != 1:
            raise ValidationError(
                "Exactly one primary controlled variable may change in the MVP."
            )
        held = _variable_references(
            self.variables_held_constant,
            "variables_held_constant",
            known_features=None,
            allow_empty=False,
        )
        overlap = sorted(set(changed) & set(held))
        if overlap:
            raise ValidationError(f"Changed and held-constant variables overlap: {overlap}.")
        object.__setattr__(self, "variables_changed", changed)
        object.__setattr__(self, "variables_held_constant", held)
        object.__setattr__(self, "risks", _unique_sorted_text(self.risks, "risks", allow_empty=False))
        criteria = _success_criteria(self.success_criteria)
        object.__setattr__(self, "success_criteria", criteria)
        editorial = _editorial_references(self.editorial_only_changes)
        object.__setattr__(self, "editorial_only_changes", editorial)
        context_changes = tuple(self.context_text_changes)
        if any(not isinstance(item, ContextTextChange) for item in context_changes):
            raise ValidationError(
                "context_text_changes must contain ContextTextChange values."
            )
        expected_context_changes = tuple(
            sorted(
                context_changes,
                key=lambda item: (
                    item.field_name,
                    item.change_type,
                    item.value,
                    item.classification,
                    item.related_variable_id or "",
                ),
            )
        )
        if context_changes != expected_context_changes:
            raise ValidationError(
                "context_text_changes must be deterministically ordered."
            )
        context_identities = [
            (item.field_name, item.change_type, item.value)
            for item in context_changes
        ]
        if len(set(context_identities)) != len(context_identities):
            raise ValidationError("context_text_changes contains duplicate changes.")
        object.__setattr__(self, "context_text_changes", context_changes)
        candidates = tuple(self.experiment_candidates)
        if any(not isinstance(item, ExperimentCandidate) for item in candidates):
            raise ValidationError(
                "experiment_candidates must contain ExperimentCandidate values."
            )
        expected_candidates = tuple(
            sorted(candidates, key=lambda item: (-item.priority, item.candidate_id))
        )
        if candidates != expected_candidates:
            raise ValidationError(
                "experiment_candidates must be deterministically priority ordered."
            )
        candidate_ids = [item.candidate_id for item in candidates]
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValidationError("experiment_candidates contains duplicate candidate_id values.")
        priorities = [item.priority for item in candidates]
        if len(set(priorities)) != len(priorities):
            raise ValidationError(
                "experiment_candidates must use unique priority values."
            )
        object.__setattr__(self, "experiment_candidates", candidates)
        _aware_timestamp(self.created_at, "created_at")
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata, "metadata"))


@dataclass(frozen=True)
class ExperimentLinkage:
    """Validated linkage without changing persistent ExperimentRecord schema 1.0."""

    linkage_id: str
    model_name: str
    baseline_context_id: str
    candidate_context_id: str
    change_id: str
    report_id: str
    experiment_id: str
    baseline_version: str
    candidate_version: str
    schema_version: str = DEFAULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema_version", validate_schema_version(self.schema_version))
        for field_name in (
            "linkage_id",
            "model_name",
            "baseline_context_id",
            "candidate_context_id",
            "change_id",
            "report_id",
            "experiment_id",
            "baseline_version",
            "candidate_version",
        ):
            object.__setattr__(self, field_name, _identifier(getattr(self, field_name), field_name))
        if self.baseline_version == self.candidate_version:
            raise ValidationError("Linked baseline and candidate versions must differ.")


@dataclass(frozen=True)
class RecommendationInput:
    """Verified, secret-free evidence package for a research assistant."""

    package_id: str
    project_label: str
    model_name: str
    prediction_target: str
    baseline_model_context: ModelContext
    candidate_model_context: ModelContext
    version_change: VersionChange
    research_report: ResearchReport
    generated_at: datetime
    relevant_experiments: tuple[ExperimentRecord, ...]
    experiment_candidates: tuple[ExperimentCandidate, ...]
    developer_constraints: tuple[str, ...]
    known_data_limitations: tuple[str, ...]
    baseline_only_data_limitations: tuple[str, ...]
    candidate_only_data_limitations: tuple[str, ...]
    shared_data_limitations: tuple[str, ...]
    historical_limitations: tuple[str, ...]
    permitted_experiment_scope: tuple[str, ...]
    prohibited_actions: tuple[str, ...]
    schema_version: str = DEFAULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema_version", validate_schema_version(self.schema_version))
        object.__setattr__(self, "package_id", _derived_identifier(self.package_id, "recommendation-input"))
        object.__setattr__(self, "project_label", _text(self.project_label, "project_label"))
        object.__setattr__(self, "model_name", _identifier(self.model_name, "model_name"))
        object.__setattr__(self, "prediction_target", _text(self.prediction_target, "prediction_target"))
        _require_instance(self.baseline_model_context, ModelContext, "baseline_model_context")
        _require_instance(self.candidate_model_context, ModelContext, "candidate_model_context")
        _require_instance(self.version_change, VersionChange, "version_change")
        _require_instance(self.research_report, ResearchReport, "research_report")
        _aware_timestamp(self.generated_at, "generated_at")
        if self.generated_at < self.research_report.generated_timestamp:
            raise ValidationError(
                "RecommendationInput generated_at cannot precede its ResearchReport."
            )
        _validate_recommendation_relationships(self)
        experiments = tuple(self.relevant_experiments)
        if any(not isinstance(item, ExperimentRecord) for item in experiments):
            raise ValidationError("relevant_experiments must contain ExperimentRecord values.")
        expected_order = tuple(sorted(experiments, key=lambda item: (item.created_at, item.experiment_id)))
        if experiments != expected_order:
            raise ValidationError("relevant_experiments must be deterministically ordered.")
        seen_ids: set[str] = set()
        relevant_versions = {
            self.version_change.baseline_version,
            self.version_change.candidate_version,
        }
        for experiment in experiments:
            if experiment.experiment_id in seen_ids:
                raise ValidationError("relevant_experiments contains a duplicate experiment_id.")
            seen_ids.add(experiment.experiment_id)
            if experiment.model_name != self.model_name:
                raise ValidationError("Relevant experiment model_name does not match the package.")
            if not relevant_versions.intersection(
                {experiment.previous_version, experiment.new_version}
            ):
                raise ValidationError("Recommendation history contains an irrelevant experiment.")
            if experiment.experiment_id == self.research_report.linked_experiment_id:
                raise ValidationError("The current linked experiment is not previous history.")
            if experiment.created_at > self.research_report.generated_timestamp:
                raise ValidationError(
                    "Relevant experiment cannot occur after the ResearchReport."
                )
            if experiment.created_at > self.generated_at:
                raise ValidationError(
                    "Relevant experiment cannot occur after RecommendationInput generation."
                )
            from research_lab.experiment_linkage import interpret_experiment_outcome

            interpret_experiment_outcome(experiment)
        object.__setattr__(self, "relevant_experiments", experiments)
        candidates = tuple(self.experiment_candidates)
        if candidates != self.version_change.experiment_candidates:
            raise ValidationError(
                "RecommendationInput candidates must match VersionChange candidates."
            )
        object.__setattr__(self, "experiment_candidates", candidates)
        for field_name in ("developer_constraints", "prohibited_actions"):
            object.__setattr__(
                self,
                field_name,
                _unique_sorted_text(getattr(self, field_name), field_name, allow_empty=False),
            )
        baseline_limitations = set(
            self.baseline_model_context.known_data_limitations
        )
        candidate_limitations = set(
            self.candidate_model_context.known_data_limitations
        )
        expected_scopes = {
            "baseline_only_data_limitations": baseline_limitations - candidate_limitations,
            "candidate_only_data_limitations": candidate_limitations - baseline_limitations,
            "shared_data_limitations": baseline_limitations & candidate_limitations,
        }
        all_limitations = baseline_limitations | candidate_limitations
        object.__setattr__(
            self,
            "known_data_limitations",
            _unique_sorted_text(
                self.known_data_limitations,
                "known_data_limitations",
                allow_empty=True,
            ),
        )
        if set(self.known_data_limitations) != all_limitations:
            raise ValidationError(
                "RecommendationInput known_data_limitations must equal the context union."
            )
        for field_name, expected in expected_scopes.items():
            scoped = _unique_sorted_text(
                getattr(self, field_name),
                field_name,
                allow_empty=True,
            )
            if set(scoped) != expected:
                raise ValidationError(
                    f"RecommendationInput {field_name} does not match its context scope."
                )
            object.__setattr__(self, field_name, scoped)
        object.__setattr__(
            self,
            "historical_limitations",
            _unique_sorted_text(
                self.historical_limitations,
                "historical_limitations",
                allow_empty=True,
            ),
        )
        if not experiments and not self.historical_limitations:
            raise ValidationError(
                "Empty recommendation history requires an explicit historical limitation."
            )
        known_features = frozenset(
            (*self.baseline_model_context.input_features, *self.candidate_model_context.input_features)
        )
        object.__setattr__(
            self,
            "permitted_experiment_scope",
            _variable_references(
                self.permitted_experiment_scope,
                "permitted_experiment_scope",
                known_features=known_features,
                allow_empty=True,
            ),
        )
        if self.baseline_model_context.metadata or self.candidate_model_context.metadata:
            raise ValidationError("RecommendationInput model contexts must exclude metadata.")
        if self.version_change.metadata:
            raise ValidationError("RecommendationInput VersionChange must exclude metadata.")

        from research_lab.context_safety import validate_recommendation_input_safety
        from research_lab.recommendation import validate_recommendation_input_candidates

        validate_recommendation_input_candidates(self)
        validate_recommendation_input_safety(self)


@dataclass(frozen=True)
class Recommendation:
    """One controlled research recommendation requiring human review."""

    recommendation_id: str
    generated_at: datetime
    linked_report_id: str
    linked_experiment_ids: tuple[str, ...]
    candidate_id: str | None
    recommendation_status: str
    proposed_experiment_title: str
    hypothesis: str
    variable_to_change: str | None
    variables_to_hold_constant: tuple[str, ...]
    evidence: tuple[EvidenceCitation, ...]
    expected_information_gain: str
    selection_rationale: str
    success_criteria: tuple[SuccessCriterion, ...]
    risks: tuple[str, ...]
    limitations: tuple[str, ...]
    confidence_level: str
    requires_human_review: bool
    provider: str
    model_identifier: str
    prompt_version: str
    claims_causation: bool
    claims_statistical_significance: bool
    claims_certainty: bool
    provenance_mode: str | None = None
    schema_version: str = DEFAULT_SCHEMA_VERSION
    _validated_package_id: str | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    _validated_provider: str | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    def __post_init__(self) -> None:
        object.__setattr__(self, "schema_version", validate_schema_version(self.schema_version))
        object.__setattr__(self, "recommendation_id", _derived_identifier(self.recommendation_id, "recommendation"))
        _aware_timestamp(self.generated_at, "generated_at")
        object.__setattr__(self, "linked_report_id", _identifier(self.linked_report_id, "linked_report_id"))
        object.__setattr__(
            self,
            "linked_experiment_ids",
            _unique_sorted_text(self.linked_experiment_ids, "linked_experiment_ids", allow_empty=True),
        )
        if self.recommendation_status not in RECOMMENDATION_STATUSES:
            raise ValidationError(f"Unsupported recommendation_status: {self.recommendation_status!r}.")
        for field_name in (
            "proposed_experiment_title",
            "hypothesis",
            "expected_information_gain",
            "selection_rationale",
            "model_identifier",
        ):
            object.__setattr__(self, field_name, _text(getattr(self, field_name), field_name))
        if self.provider not in RECOMMENDATION_PROVIDERS:
            raise ValidationError(f"Unsupported recommendation provider: {self.provider!r}.")
        if self.prompt_version != PROMPT_VERSION:
            raise ValidationError(f"Unsupported prompt_version: {self.prompt_version!r}.")
        if self.confidence_level not in CONFIDENCE_LEVELS:
            raise ValidationError(f"Unsupported confidence_level: {self.confidence_level!r}.")
        if self.requires_human_review is not True:
            raise ValidationError("requires_human_review must always be true.")
        for field_name in (
            "claims_causation",
            "claims_statistical_significance",
            "claims_certainty",
        ):
            if getattr(self, field_name) is not False:
                raise ValidationError(f"{field_name} must be false for grounded MVP output.")
        if self.provider == "deterministic_fallback":
            if self.model_identifier != "grounded-rules-v2":
                raise ValidationError(
                    "deterministic_fallback must use model_identifier 'grounded-rules-v2'."
                )
            if self.provenance_mode is not None:
                raise ValidationError(
                    "deterministic_fallback cannot carry OpenAI provenance."
                )
        else:
            from research_lab.openai_schemas import (
                LIVE_API_PROVENANCE,
                OPENAI_CONTRACT_MODEL_IDENTIFIER,
                SIMULATED_OFFLINE_PROVENANCE,
                _external_identifier,
            )

            if self.provenance_mode == SIMULATED_OFFLINE_PROVENANCE:
                if self.model_identifier != OPENAI_CONTRACT_MODEL_IDENTIFIER:
                    raise ValidationError(
                        "Simulated OpenAI recommendations must use the internal "
                        "offline contract model identifier."
                    )
            elif self.provenance_mode == LIVE_API_PROVENANCE:
                try:
                    _external_identifier(self.model_identifier, "model_identifier")
                except OpenAIContractError as exc:
                    raise ValidationError(str(exc)) from exc
            else:
                if self.model_identifier != OPENAI_CONTRACT_MODEL_IDENTIFIER:
                    raise ValidationError(
                        "OpenAI recommendations must use a supported model identifier."
                    )
                raise ValidationError(
                    f"Unsupported OpenAI recommendation provenance: "
                    f"{self.provenance_mode!r}."
                )
        evidence = tuple(self.evidence)
        if not evidence or any(not isinstance(item, EvidenceCitation) for item in evidence):
            raise ValidationError("evidence must contain structured EvidenceCitation values.")
        expected_evidence = tuple(
            sorted(evidence, key=lambda item: (item.source_type, item.source_id, item.claim))
        )
        if evidence != expected_evidence:
            raise ValidationError("evidence must be deterministically ordered.")
        object.__setattr__(self, "evidence", evidence)
        criteria = _success_criteria(self.success_criteria, allow_empty=True)
        object.__setattr__(self, "success_criteria", criteria)
        object.__setattr__(self, "risks", _unique_sorted_text(self.risks, "risks", allow_empty=False))
        object.__setattr__(
            self,
            "limitations",
            _unique_sorted_text(self.limitations, "limitations", allow_empty=False),
        )
        if self.recommendation_status == "proposed":
            if self.candidate_id is None:
                raise ValidationError("A proposed recommendation requires candidate_id.")
            object.__setattr__(
                self,
                "candidate_id",
                _prefixed_identifier(self.candidate_id, "candidate", "candidate_id"),
            )
            if self.variable_to_change is None:
                raise ValidationError("A proposed recommendation requires one variable_to_change.")
            variable = _single_variable_reference(self.variable_to_change, "variable_to_change")
            held = _variable_references(
                self.variables_to_hold_constant,
                "variables_to_hold_constant",
                known_features=None,
                allow_empty=False,
            )
            if variable in held:
                raise ValidationError("variable_to_change cannot also be held constant.")
            if not criteria:
                raise ValidationError("A proposed recommendation requires success criteria.")
            object.__setattr__(self, "variable_to_change", variable)
            object.__setattr__(self, "variables_to_hold_constant", held)
            if self.confidence_level == "insufficient":
                raise ValidationError("A proposed recommendation cannot use insufficient confidence.")
        else:
            if (
                self.candidate_id is not None
                or self.variable_to_change is not None
                or self.variables_to_hold_constant
                or criteria
            ):
                raise ValidationError(
                    "An insufficient-context recommendation cannot invent an experiment."
                )
            if self.confidence_level != "insufficient":
                raise ValidationError(
                    "An insufficient-context recommendation requires insufficient confidence."
                )
            object.__setattr__(self, "variables_to_hold_constant", ())
        _reject_unsupported_recommendation_claims(self)


@dataclass(frozen=True)
class PromptPayload:
    """Stable, API-ready prompt content without credentials or network behavior."""

    prompt_version: str
    system_prompt: str
    user_prompt: str
    response_schema: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.prompt_version != PROMPT_VERSION:
            raise ValidationError(f"Unsupported prompt_version: {self.prompt_version!r}.")
        object.__setattr__(self, "system_prompt", _text(self.system_prompt, "system_prompt"))
        object.__setattr__(self, "user_prompt", _text(self.user_prompt, "user_prompt"))
        object.__setattr__(
            self,
            "response_schema",
            freeze_json_value(self.response_schema, "response_schema"),
        )


@dataclass(frozen=True)
class ReplacementExperiment:
    """A complete human-authored replacement experiment with report lineage."""

    replacement_id: str
    linked_report_id: str
    model_context_id: str
    model_name: str
    baseline_version: str
    candidate_version: str
    objective: str
    hypothesis: str
    variable_to_change: str
    variables_to_hold_constant: tuple[str, ...]
    success_criteria: tuple[SuccessCriterion, ...]
    risks: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "replacement_id",
            _prefixed_identifier(
                self.replacement_id,
                "replacement",
                "replacement_id",
            ),
        )
        for field_name in (
            "linked_report_id",
            "model_context_id",
            "model_name",
            "baseline_version",
            "candidate_version",
        ):
            object.__setattr__(
                self,
                field_name,
                _identifier(getattr(self, field_name), field_name),
            )
        if self.baseline_version == self.candidate_version:
            raise ValidationError("Replacement experiment versions must differ.")
        object.__setattr__(self, "objective", _text(self.objective, "objective"))
        object.__setattr__(self, "hypothesis", _text(self.hypothesis, "hypothesis"))
        variable = _single_variable_reference(
            self.variable_to_change,
            "variable_to_change",
        )
        held = _variable_references(
            self.variables_to_hold_constant,
            "variables_to_hold_constant",
            known_features=None,
            allow_empty=False,
        )
        if variable in held:
            raise ValidationError("Replacement variable cannot also be held constant.")
        object.__setattr__(self, "variable_to_change", variable)
        object.__setattr__(self, "variables_to_hold_constant", held)
        object.__setattr__(
            self,
            "success_criteria",
            _success_criteria(self.success_criteria),
        )
        object.__setattr__(
            self,
            "risks",
            _unique_sorted_text(self.risks, "risks", allow_empty=False),
        )


@dataclass(frozen=True)
class HumanDecision:
    """A human response that remains distinct from the recommendation.

    ``decided_by`` is an unverified application-supplied identifier. This
    package preserves it for audit lineage but does not authenticate identity.
    """

    decision_id: str
    recommendation_id: str
    decided_at: datetime
    decision: str
    modified_experiment: ReplacementExperiment | None
    reason: str | None
    decided_by: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = DEFAULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema_version", validate_schema_version(self.schema_version))
        object.__setattr__(self, "decision_id", _decision_identifier(self.decision_id))
        recommendation_id = _derived_identifier(
            self.recommendation_id,
            "recommendation",
        )
        if recommendation_id == "recommendation-pending":
            raise ValidationError("HumanDecision cannot reference a pending recommendation.")
        object.__setattr__(self, "recommendation_id", recommendation_id)
        _aware_timestamp(self.decided_at, "decided_at")
        if self.decision not in DECISIONS:
            raise ValidationError(f"Unsupported human decision: {self.decision!r}.")
        object.__setattr__(self, "decided_by", _identifier(self.decided_by, "decided_by"))
        if self.reason is not None:
            object.__setattr__(self, "reason", _text(self.reason, "reason"))
        if self.decision == "modified":
            _require_instance(
                self.modified_experiment,
                ReplacementExperiment,
                "modified_experiment",
            )
            if self.reason is None:
                raise ValidationError("A modified decision requires a reason.")
        elif self.modified_experiment is not None:
            raise ValidationError("Only a modified decision may include modified_experiment.")
        if self.decision in {"rejected", "deferred"} and self.reason is None:
            raise ValidationError(f"A {self.decision} decision requires a reason.")
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata, "metadata"))


@dataclass(frozen=True)
class GroundedDemoResult:
    """Complete deterministic output from one grounded demonstration."""

    research_report: ResearchReport
    baseline_model_context: ModelContext
    candidate_model_context: ModelContext
    version_change: VersionChange
    recommendation_input: RecommendationInput
    recommendation: Recommendation
    prompt_payload: PromptPayload

    def __post_init__(self) -> None:
        for field_name, expected_type in (
            ("research_report", ResearchReport),
            ("baseline_model_context", ModelContext),
            ("candidate_model_context", ModelContext),
            ("version_change", VersionChange),
            ("recommendation_input", RecommendationInput),
            ("recommendation", Recommendation),
            ("prompt_payload", PromptPayload),
        ):
            _require_instance(getattr(self, field_name), expected_type, field_name)
        from research_lab.recommendation import validate_recommendation_against_input

        validate_recommendation_against_input(
            self.recommendation,
            self.recommendation_input,
        )


def validate_variable_references(
    values: Sequence[str],
    field_name: str,
    *,
    known_features: frozenset[str] | None,
    allow_empty: bool,
) -> tuple[str, ...]:
    """Validate explicit feature/rule/threshold/component references."""

    return _variable_references(
        values,
        field_name,
        known_features=known_features,
        allow_empty=allow_empty,
    )


def _validate_recommendation_relationships(package: RecommendationInput) -> None:
    from research_lab.experiment_linkage import validate_version_change_contexts

    baseline = package.baseline_model_context
    candidate = package.candidate_model_context
    change = package.version_change
    comparison = package.research_report.shared_event_comparison
    validate_version_change_contexts(baseline, candidate, change)
    if baseline.model_name != candidate.model_name or baseline.model_name != package.model_name:
        raise ValidationError("Model context names must match RecommendationInput.model_name.")
    if change.model_name != package.model_name or comparison.model_name != package.model_name:
        raise ValidationError("Version change and report model names must match the package.")
    if baseline.model_version != change.baseline_version:
        raise ValidationError("Baseline model context version does not match VersionChange.")
    if candidate.model_version != change.candidate_version:
        raise ValidationError("Candidate model context version does not match VersionChange.")
    if comparison.baseline_version != change.baseline_version:
        raise ValidationError("ResearchReport baseline version does not match VersionChange.")
    if comparison.candidate_version != change.candidate_version:
        raise ValidationError("ResearchReport candidate version does not match VersionChange.")
    if baseline.prediction_target != candidate.prediction_target:
        raise ValidationError("Baseline and candidate prediction targets must match.")
    if package.prediction_target != baseline.prediction_target:
        raise ValidationError("RecommendationInput prediction_target must match model context.")
    if baseline.created_at > candidate.created_at:
        raise ValidationError(
            "Baseline ModelContext created_at cannot follow candidate ModelContext."
        )
    if change.created_at < candidate.created_at:
        raise ValidationError(
            "VersionChange created_at cannot precede candidate ModelContext."
        )
    if candidate.created_at > package.research_report.generated_timestamp:
        raise ValidationError(
            "Candidate ModelContext cannot be later than the ResearchReport."
        )
    if change.created_at > package.research_report.generated_timestamp:
        raise ValidationError("VersionChange cannot be later than the ResearchReport.")


def _feature_descriptions(
    value: Mapping[str, str],
    features: tuple[str, ...],
) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise ValidationError("feature_descriptions must be a mapping.")
    output: dict[str, str] = {}
    for key, description in value.items():
        if not isinstance(key, str) or not key.strip():
            raise ValidationError("feature_descriptions keys must be feature names.")
        if key in output:
            raise ValidationError(f"Duplicate feature description: {key!r}.")
        output[key] = _text(description, f"feature_descriptions.{key}")
    unknown = sorted(set(output) - set(features))
    missing = sorted(set(features) - set(output))
    if unknown:
        raise ValidationError(f"Unknown feature descriptions: {unknown}.")
    if missing:
        raise ValidationError(f"Missing feature descriptions: {missing}.")
    return MappingProxyType(dict(sorted(output.items())))


def _named_text_mapping(value: Mapping[str, str], field_name: str) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise ValidationError(f"{field_name} must be a mapping.")
    output: dict[str, str] = {}
    for key, description in value.items():
        canonical_key = _identifier(key, f"{field_name} key")
        if canonical_key in output:
            raise ValidationError(f"{field_name} contains duplicate key {canonical_key!r}.")
        output[canonical_key] = _text(description, f"{field_name}.{canonical_key}")
    return MappingProxyType(dict(sorted(output.items())))


def _threshold_mapping(value: Mapping[str, float], field_name: str) -> Mapping[str, float]:
    if not isinstance(value, Mapping):
        raise ValidationError(f"{field_name} must be a mapping.")
    output: dict[str, float] = {}
    for key, threshold in value.items():
        canonical_key = _identifier(key, f"{field_name} key")
        if canonical_key in output:
            raise ValidationError(f"{field_name} contains duplicate key {canonical_key!r}.")
        output[canonical_key] = _finite_number(
            threshold,
            f"{field_name}.{canonical_key}",
        )
    return MappingProxyType(dict(sorted(output.items())))


def _success_criteria(
    value: Sequence[SuccessCriterion],
    *,
    allow_empty: bool = False,
) -> tuple[SuccessCriterion, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValidationError("success_criteria must be a sequence.")
    criteria = tuple(value)
    if not criteria and not allow_empty:
        raise ValidationError("success_criteria must not be empty.")
    if any(not isinstance(item, SuccessCriterion) for item in criteria):
        raise ValidationError("success_criteria must contain SuccessCriterion values.")
    identifiers = [item.criterion_id for item in criteria]
    if len(set(identifiers)) != len(identifiers):
        raise ValidationError("success_criteria contains duplicate criterion_id values.")
    return tuple(sorted(criteria, key=lambda item: item.criterion_id))


def _variable_references(
    value: Sequence[str],
    field_name: str,
    *,
    known_features: frozenset[str] | None,
    allow_empty: bool,
) -> tuple[str, ...]:
    values = _unique_sorted_text(value, field_name, allow_empty=allow_empty)
    for reference in values:
        _validate_variable_reference(reference, field_name, known_features)
    return values


def _editorial_references(value: Sequence[str]) -> tuple[str, ...]:
    values = _unique_sorted_text(
        value,
        "editorial_only_changes",
        allow_empty=True,
    )
    for reference in values:
        if reference == "model_description":
            continue
        if not reference.startswith("feature_description:"):
            raise ValidationError(
                "editorial_only_changes values must be model_description or "
                "feature_description:<feature>."
            )
        _, name = reference.split(":", 1)
        if not name or name != name.strip():
            raise ValidationError(f"Invalid editorial change reference: {reference!r}.")
    return values


def _single_variable_reference(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"{field_name} must identify exactly one controlled variable.")
    _validate_variable_reference(value, field_name, None)
    return value


def _validate_variable_reference(
    reference: str,
    field_name: str,
    known_features: frozenset[str] | None,
) -> None:
    if reference.count(":") != 1:
        raise ValidationError(
            f"{field_name} values must use feature:, rule:, threshold:, or component: prefixes."
        )
    kind, name = reference.split(":", 1)
    if kind not in VARIABLE_KINDS or not name or name != name.strip():
        raise ValidationError(f"Invalid variable reference in {field_name}: {reference!r}.")
    if kind == "feature" and known_features is not None and name not in known_features:
        raise ValidationError(f"Unknown feature variable in {field_name}: {name!r}.")


def _unique_sorted_text(
    value: Sequence[str],
    field_name: str,
    *,
    allow_empty: bool,
) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValidationError(f"{field_name} must be a sequence of text values.")
    output = tuple(value)
    if not output and not allow_empty:
        raise ValidationError(f"{field_name} must not be empty.")
    if any(not isinstance(item, str) or not item.strip() or item != item.strip() for item in output):
        raise ValidationError(f"{field_name} must contain canonical non-blank text values.")
    if len(set(output)) != len(output):
        raise ValidationError(f"{field_name} contains duplicate values.")
    return tuple(sorted(output))


def _reject_unsupported_recommendation_claims(recommendation: Recommendation) -> None:
    text_values = (
        recommendation.proposed_experiment_title,
        recommendation.hypothesis,
        recommendation.expected_information_gain,
        recommendation.selection_rationale,
        *recommendation.risks,
        *recommendation.limitations,
        *(item.claim for item in recommendation.evidence),
    )
    prohibited_phrases = (
        "is statistically significant",
        "demonstrates statistical significance",
        "proves causation",
        "will cause improvement",
        "causes improvement",
        "guarantees",
        "is guaranteed",
        "will definitely",
        "automatically deploy",
        "auto-deploy",
        "deploy the model",
        "modify model files",
        "modify the model automatically",
        "retrain automatically",
        "retrain the model",
        "execute the experiment automatically",
        "apply this change automatically",
        "without human approval",
        "proven success",
        "proved successful",
        "write new model weights",
        "ship them to production",
        "ship to production",
        "edit model files",
        "edit the model",
    )
    for text_value in text_values:
        lowered = text_value.lower()
        phrase = next((item for item in prohibited_phrases if item in lowered), None)
        if phrase is not None:
            raise ValidationError(
                f"Recommendation contains an unsupported claim or action: {phrase!r}."
            )


def _derived_identifier(value: Any, prefix: str) -> str:
    identifier = _identifier(value, f"{prefix}_id")
    if identifier == f"{prefix}-pending":
        return identifier
    expected_prefix = f"{prefix}-"
    digest = identifier.removeprefix(expected_prefix)
    if (
        not identifier.startswith(expected_prefix)
        or len(digest) != 24
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValidationError(
            f"{prefix}_id must be {expected_prefix!r} followed by 24 lowercase hex characters."
        )
    return identifier


def _prefixed_identifier(value: Any, prefix: str, field_name: str) -> str:
    identifier = _identifier(value, field_name)
    if not identifier.startswith(f"{prefix}-") or not re.fullmatch(
        r"[a-z0-9][a-z0-9._-]*",
        identifier,
    ):
        raise ValidationError(
            f"{field_name} must start with {prefix!r} and use lowercase identifier characters."
        )
    return identifier


def _decision_identifier(value: Any) -> str:
    identifier = _identifier(value, "decision_id")
    if not 12 <= len(identifier) <= 96 or not re.fullmatch(
        r"decision-[a-z0-9]+(?:-[a-z0-9]+)*",
        identifier,
    ):
        raise ValidationError(
            "decision_id must be 12-96 characters, start with 'decision-', "
            "and contain lowercase alphanumeric segments separated by single hyphens."
        )
    return identifier


def _identifier(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValidationError(f"{field_name} must be a non-empty string identifier.")
    return value


def _text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field_name} must be non-blank text.")
    return value


def _finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{field_name} must be a finite number.")
    try:
        parsed = float(value)
    except OverflowError as exc:
        raise ValidationError(f"{field_name} must be a finite number.") from exc
    if not isfinite(parsed):
        raise ValidationError(f"{field_name} must be a finite number.")
    return parsed


def _aware_timestamp(value: Any, field_name: str) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValidationError(f"{field_name} must be a timezone-aware datetime.")


def _require_instance(value: Any, expected_type: type[Any], field_name: str) -> None:
    if not isinstance(value, expected_type):
        raise ValidationError(f"{field_name} must be a {expected_type.__name__} instance.")
