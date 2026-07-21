"""Cross-record validation for model contexts, reports, and experiments."""

from __future__ import annotations

from hashlib import sha256
from math import isclose

from research_lab.analysis_schemas import ResearchReport
from research_lab.assistant_schemas import (
    EXPERIMENT_OUTCOMES,
    ExperimentLinkage,
    ModelContext,
    SuccessCriterion,
    VersionChange,
    validate_variable_references,
)
from research_lab.context_delta import (
    ContextDelta,
    compute_context_delta,
    context_variable_ids,
)
from research_lab.exceptions import LinkageError, ValidationError
from research_lab.schemas import ExperimentRecord


def validate_version_change_contexts(
    baseline_context: ModelContext,
    candidate_context: ModelContext,
    version_change: VersionChange,
) -> ContextDelta:
    """Verify that a VersionChange is grounded in exact model contexts."""

    if baseline_context.model_name != candidate_context.model_name:
        raise LinkageError("Baseline and candidate ModelContext names differ.")
    if version_change.model_name != baseline_context.model_name:
        raise LinkageError("VersionChange model_name does not match ModelContext.")
    if baseline_context.model_version != version_change.baseline_version:
        raise LinkageError("Baseline ModelContext version does not match VersionChange.")
    if candidate_context.model_version != version_change.candidate_version:
        raise LinkageError("Candidate ModelContext version does not match VersionChange.")
    if baseline_context.prediction_target != candidate_context.prediction_target:
        raise LinkageError("Baseline and candidate prediction targets differ.")
    baseline_variables = context_variable_ids(baseline_context)
    candidate_variables = context_variable_ids(candidate_context)
    known_features = frozenset(
        (*baseline_context.input_features, *candidate_context.input_features)
    )
    try:
        validate_variable_references(
            version_change.variables_changed,
            "variables_changed",
            known_features=known_features,
            allow_empty=False,
        )
        validate_variable_references(
            version_change.variables_held_constant,
            "variables_held_constant",
            known_features=known_features,
            allow_empty=False,
        )
    except ValidationError as exc:
        raise LinkageError(str(exc)) from exc

    delta = compute_context_delta(baseline_context, candidate_context)
    actual_editorial = set(delta.actual_editorial_changes())
    declared_editorial = set(version_change.editorial_only_changes)
    unsupported_editorial = sorted(declared_editorial - actual_editorial)
    if unsupported_editorial:
        raise LinkageError(
            f"Editorial-only changes do not match an actual context delta: {unsupported_editorial}."
        )
    if delta.model_description_changed and "model_description" not in declared_editorial:
        raise LinkageError(
            "A changed model_description must be declared editorial-only."
        )

    actual_context_text = _context_text_differences(delta)
    declared_context_text = {
        (item.field_name, item.change_type, item.value): item
        for item in version_change.context_text_changes
    }
    missing_context_text = sorted(set(actual_context_text) - set(declared_context_text))
    extra_context_text = sorted(set(declared_context_text) - set(actual_context_text))
    if missing_context_text or extra_context_text:
        raise LinkageError(
            "VersionChange.context_text_changes must exactly classify constraint, "
            "data-limitation, and prohibited-input differences; "
            f"missing={missing_context_text}, extra={extra_context_text}."
        )

    actual_changes = tuple(
        sorted(
            delta.model_affecting_variables(
                editorial_only_changes=version_change.editorial_only_changes,
            )
        )
    )
    if len(actual_changes) != 1:
        raise LinkageError(
            "Exactly one actual primary model change is required; "
            f"computed changes={list(actual_changes)}."
        )
    if actual_changes != version_change.variables_changed:
        raise LinkageError(
            "VersionChange.variables_changed does not equal the computed context delta; "
            f"declared={list(version_change.variables_changed)}, "
            f"computed={list(actual_changes)}."
        )
    if candidate_context.version_changes != actual_changes:
        raise LinkageError(
            "Candidate ModelContext.version_changes must equal the computed context delta."
        )
    unrelated_model_text = sorted(
        identity
        for identity, declaration in declared_context_text.items()
        if declaration.classification == "model_affecting"
        and declaration.related_variable_id != actual_changes[0]
    )
    if unrelated_model_text:
        raise LinkageError(
            "Model-affecting context text changes must identify the exact primary "
            f"variable: {unrelated_model_text}."
        )

    held = set(version_change.variables_held_constant)
    changed_held = sorted(held & set(actual_changes))
    if changed_held:
        raise LinkageError(
            f"Held-constant variables changed in the computed context delta: {changed_held}."
        )
    missing_held = sorted(
        variable
        for variable in held
        if variable not in baseline_variables or variable not in candidate_variables
    )
    if missing_held:
        raise LinkageError(
            "Held-constant variables must exist in both model contexts: "
            f"{missing_held}."
        )
    return delta


def _context_text_differences(delta: ContextDelta) -> dict[tuple[str, str, str], None]:
    differences: dict[tuple[str, str, str], None] = {}
    for field_name, change_type, values in (
        ("known_constraints", "added", delta.constraints_added),
        ("known_constraints", "removed", delta.constraints_removed),
        ("known_data_limitations", "added", delta.data_limitations_added),
        ("known_data_limitations", "removed", delta.data_limitations_removed),
        ("prohibited_inputs", "added", delta.prohibited_inputs_added),
        ("prohibited_inputs", "removed", delta.prohibited_inputs_removed),
    ):
        for value in values:
            differences[(field_name, change_type, value)] = None
    return differences


def find_linked_experiment(
    report: ResearchReport,
    experiments: tuple[ExperimentRecord, ...] | list[ExperimentRecord],
) -> ExperimentRecord:
    """Return the uniquely referenced experiment or fail closed."""

    if report.linked_experiment_id is None:
        raise LinkageError("ResearchReport does not reference an experiment_id.")
    matches = [
        item for item in experiments if item.experiment_id == report.linked_experiment_id
    ]
    if not matches:
        raise LinkageError(
            f"Missing referenced experiment: {report.linked_experiment_id!r}."
        )
    if len(matches) != 1:
        raise LinkageError(
            f"Referenced experiment is not unique: {report.linked_experiment_id!r}."
        )
    return matches[0]


def link_experiment_evidence(
    baseline_context: ModelContext,
    candidate_context: ModelContext,
    version_change: VersionChange,
    report: ResearchReport,
    experiment: ExperimentRecord,
) -> ExperimentLinkage:
    """Validate and return the exact lineage across all evidence records."""

    validate_version_change_contexts(
        baseline_context,
        candidate_context,
        version_change,
    )
    comparison = report.shared_event_comparison
    if comparison.model_name != version_change.model_name:
        raise LinkageError("ResearchReport model_name does not match VersionChange.")
    if comparison.baseline_version != version_change.baseline_version:
        raise LinkageError("ResearchReport baseline version does not match VersionChange.")
    if comparison.candidate_version != version_change.candidate_version:
        raise LinkageError("ResearchReport candidate version does not match VersionChange.")
    if report.linked_experiment_id != experiment.experiment_id:
        raise LinkageError("ResearchReport linked_experiment_id does not match ExperimentRecord.")
    if experiment.model_name != version_change.model_name:
        raise LinkageError("ExperimentRecord model_name does not match VersionChange.")
    if experiment.previous_version != version_change.baseline_version:
        raise LinkageError("ExperimentRecord previous_version does not match the baseline.")
    if experiment.new_version != version_change.candidate_version:
        raise LinkageError("ExperimentRecord new_version does not match the candidate.")
    if experiment.created_at > report.generated_timestamp:
        raise LinkageError(
            "ExperimentRecord created_at cannot be later than its linked ResearchReport."
        )
    if tuple(sorted(experiment.variables_changed)) != version_change.variables_changed:
        raise LinkageError(
            "ExperimentRecord variables_changed does not match VersionChange."
        )
    _require_report_metrics(
        report.baseline_evaluation.metrics,
        experiment.before_metrics,
        "before_metrics",
    )
    _require_report_metrics(
        report.candidate_evaluation.metrics,
        experiment.after_metrics,
        "after_metrics",
    )
    normalized_outcome = interpret_experiment_outcome(experiment)
    if not _outcome_agrees_with_comparison(
        normalized_outcome,
        comparison.classification,
    ) and not _documents_satisfied_alternate_criterion(
        experiment,
        version_change.success_criteria,
    ):
        raise LinkageError(
            "Structured experiment outcome contradicts the deterministic comparison "
            "without a documented, satisfied different success criterion."
        )

    lineage_text = "|".join(
        (
            baseline_context.context_id,
            candidate_context.context_id,
            version_change.change_id,
            report.report_id,
            experiment.experiment_id,
        )
    )
    linkage_id = f"linkage-{sha256(lineage_text.encode('utf-8')).hexdigest()[:24]}"
    return ExperimentLinkage(
        linkage_id=linkage_id,
        model_name=version_change.model_name,
        baseline_context_id=baseline_context.context_id,
        candidate_context_id=candidate_context.context_id,
        change_id=version_change.change_id,
        report_id=report.report_id,
        experiment_id=experiment.experiment_id,
        baseline_version=version_change.baseline_version,
        candidate_version=version_change.candidate_version,
    )


def _require_report_metrics(
    report_metrics,
    experiment_metrics,
    field_name: str,
) -> None:
    expected = {key: value for key, value in report_metrics.items() if value is not None}
    missing = sorted(set(expected) - set(experiment_metrics))
    if missing:
        raise LinkageError(f"ExperimentRecord {field_name} is missing report metrics: {missing}.")
    for metric_name, expected_value in expected.items():
        actual_value = experiment_metrics[metric_name]
        if not isclose(actual_value, expected_value, rel_tol=0.0, abs_tol=1e-15):
            raise LinkageError(
                f"ExperimentRecord {field_name}.{metric_name} does not match ResearchReport."
            )


def interpret_experiment_outcome(experiment: ExperimentRecord) -> str:
    """Return an explicit normalized outcome without interpreting legacy prose."""

    if not isinstance(experiment, ExperimentRecord):
        raise LinkageError("experiment must be an ExperimentRecord.")
    if experiment.outcome not in EXPERIMENT_OUTCOMES:
        raise LinkageError(
            "ExperimentRecord.outcome must use an explicit normalized outcome value; "
            f"received {experiment.outcome!r}."
        )
    return experiment.outcome


def _outcome_agrees_with_comparison(outcome: str, classification: str) -> bool:
    allowed = {
        "improved": {"succeeded", "partially_succeeded", "inconclusive"},
        "regressed": {"failed", "inconclusive"},
        "mixed": {"partially_succeeded", "inconclusive"},
        "unchanged": {"failed", "inconclusive"},
        "insufficient shared evidence": {"inconclusive", "pending"},
    }
    return outcome in allowed[classification]


def _documents_satisfied_alternate_criterion(
    experiment: ExperimentRecord,
    criteria: tuple[SuccessCriterion, ...],
) -> bool:
    marker = "different_success_criterion:"
    lowered = experiment.conclusion.lower()
    position = lowered.find(marker)
    if position < 0:
        return False
    remainder = lowered[position + len(marker) :].strip()
    if not remainder:
        return False
    referenced = remainder.split()[0].strip(".,;:")
    criterion = next(
        (item for item in criteria if item.criterion_id.lower() == referenced),
        None,
    )
    if criterion is None or criterion.metric_name not in experiment.after_metrics:
        return False
    return _criterion_satisfied(
        experiment.after_metrics[criterion.metric_name],
        criterion,
    )


def _criterion_satisfied(value: float, criterion: SuccessCriterion) -> bool:
    target = criterion.target_value
    if criterion.operator == "gt":
        return value > target
    if criterion.operator == "gte":
        return value >= target
    if criterion.operator == "lt":
        return value < target
    if criterion.operator == "lte":
        return value <= target
    return isclose(value, target, rel_tol=0.0, abs_tol=1e-15)
