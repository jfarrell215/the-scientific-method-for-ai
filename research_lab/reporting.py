"""Structured report assembly for deterministic Research Lab workflows."""

from __future__ import annotations

from dataclasses import replace

from research_lab.analysis_schemas import (
    MatchResult,
    MatchingSummary,
    OutcomeDataset,
    PredictionDataset,
    ResearchReport,
    VersionComparison,
)
from research_lab.comparison import compare_model_versions
from research_lab.exceptions import ValidationError
from research_lab.matching import match_predictions_to_outcomes
from research_lab.serialization import _derive_research_report_id


def run_research_analysis(
    prediction_dataset: PredictionDataset,
    outcome_dataset: OutcomeDataset,
    *,
    model_name: str,
    baseline_version: str,
    candidate_version: str,
    prediction_type: str,
    linked_experiment_id: str | None = None,
) -> ResearchReport:
    """Match, evaluate, compare, and report one deterministic experiment."""

    match_result = match_predictions_to_outcomes(prediction_dataset, outcome_dataset)
    comparison = compare_model_versions(
        match_result,
        model_name=model_name,
        baseline_version=baseline_version,
        candidate_version=candidate_version,
        prediction_type=prediction_type,
    )
    return build_research_report(
        prediction_dataset,
        outcome_dataset,
        match_result,
        comparison,
        linked_experiment_id=linked_experiment_id,
    )


def build_research_report(
    prediction_dataset: PredictionDataset,
    outcome_dataset: OutcomeDataset,
    match_result: MatchResult,
    comparison: VersionComparison,
    *,
    linked_experiment_id: str | None = None,
) -> ResearchReport:
    """Build a stable report whose timestamp is the latest source-data timestamp."""

    source_timestamps = [
        *(record.prediction_timestamp for record in prediction_dataset.records),
        *(record.outcome_timestamp for record in outcome_dataset.records),
    ]
    if not source_timestamps:
        raise ValidationError(
            "A research report requires at least one timestamped input record."
        )
    warnings = tuple(
        dict.fromkeys((*match_result.integrity_warnings, *comparison.warnings))
    )
    matching_summary = MatchingSummary(
        total_predictions=match_result.total_predictions,
        total_outcomes=match_result.total_outcomes,
        evaluated_predictions=match_result.match_count,
        pending_predictions=match_result.pending_count,
        matched_outcomes=len(match_result.matched_outcomes),
        orphan_outcomes=match_result.orphan_count,
        integrity_warnings=match_result.integrity_warnings,
    )
    provisional = ResearchReport(
        report_id="report-pending",
        generated_timestamp=max(source_timestamps),
        integrity_status="valid_with_warnings" if warnings else "valid",
        prediction_dataset=prediction_dataset.summary,
        outcome_dataset=outcome_dataset.summary,
        matching_summary=matching_summary,
        baseline_evaluation=comparison.baseline_evaluation,
        candidate_evaluation=comparison.candidate_evaluation,
        shared_event_comparison=comparison,
        deterministic_findings=comparison.findings,
        warnings=warnings,
        limitations=comparison.limitations,
        linked_experiment_id=linked_experiment_id,
    )
    return replace(provisional, report_id=_derive_research_report_id(provisional))
