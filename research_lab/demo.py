"""Reproducible command-line demonstration for The Scientific Method for AI."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Sequence, TextIO

from research_lab.analysis_schemas import PredictionDataset, ResearchReport
from research_lab.assistant_schemas import (
    GroundedDemoResult,
    HumanDecision,
    RecommendationInput,
    VersionChange,
)
from research_lab.assistant_serialization import (
    canonical_human_decision_json,
    canonical_recommendation_input_json,
    canonical_recommendation_json,
)
from research_lab.context_io import (
    load_model_contexts,
    load_version_change,
    select_model_contexts,
)
from research_lab.decision_log import validate_human_decision
from research_lab.exceptions import (
    IngestionError,
    OpenAIContractError,
    OutputError,
    ResearchLabError,
)
from research_lab.experiment_linkage import validate_version_change_contexts
from research_lab.experiment_log import read_experiment_history
from research_lab.ingestion import ingest_outcomes_csv, ingest_predictions_csv
from research_lab.live_openai import LiveOpenAIRecommendationResult
from research_lab.openai_artifacts import build_validated_openai_bundle_artifacts
from research_lab.openai_attempt_log import read_openai_recommendation_attempts
from research_lab.prompting import build_prompt_payload
from research_lab.recommendation import (
    build_recommendation_input,
    generate_fallback_recommendation,
)
from research_lab.reporting import run_research_analysis
from research_lab.serialization import canonical_research_report_json


SAMPLE_DATASETS = ("delivery", "soccer")
RECOMMENDATION_MODES = ("deterministic", "openai", "both")
PRIMARY_METRICS = {
    "binary": "accuracy",
    "classification": "accuracy",
    "probability": "brier_score",
    "numeric": "mean_absolute_error",
}


def run_demo(
    dataset: str,
    *,
    sample_root: str | Path | None = None,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    stream: TextIO | None = None,
    recommendation_mode: str = "deterministic",
    live_requester: (
        Callable[[RecommendationInput], LiveOpenAIRecommendationResult] | None
    ) = None,
) -> ResearchReport:
    """Run one grounded sample and return its deterministic ResearchReport."""

    result = run_grounded_demo(
        dataset,
        sample_root=sample_root,
        output_path=output_path,
        overwrite=overwrite,
        stream=stream,
        recommendation_mode=recommendation_mode,
        live_requester=live_requester,
    )
    return result.research_report


def run_grounded_demo(
    dataset: str,
    *,
    sample_root: str | Path | None = None,
    output_path: str | Path | None = None,
    recommendation_input_output_path: str | Path | None = None,
    recommendation_output_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    human_decision: HumanDecision | None = None,
    overwrite: bool = False,
    stream: TextIO | None = None,
    recommendation_mode: str = "deterministic",
    live_requester: (
        Callable[[RecommendationInput], LiveOpenAIRecommendationResult] | None
    ) = None,
    openai_attempt_log_path: str | Path | None = None,
) -> GroundedDemoResult:
    """Run the grounded workflow in deterministic, OpenAI, or comparison mode."""

    if dataset not in SAMPLE_DATASETS:
        raise IngestionError(
            f"Unknown sample dataset {dataset!r}; choose from {SAMPLE_DATASETS}."
        )
    if recommendation_mode not in RECOMMENDATION_MODES:
        raise IngestionError(
            f"Unknown recommendation mode {recommendation_mode!r}; "
            f"choose from {RECOMMENDATION_MODES}."
        )
    root = (
        Path(sample_root)
        if sample_root is not None
        else Path(__file__).resolve().parents[1] / "sample_data"
    )
    dataset_directory = root / dataset
    predictions = ingest_predictions_csv(dataset_directory / "predictions.csv")
    outcomes = ingest_outcomes_csv(dataset_directory / "outcomes.csv")
    model_name, baseline_version, candidate_version, prediction_type = (
        _infer_configuration(predictions)
    )
    report = run_research_analysis(
        predictions,
        outcomes,
        model_name=model_name,
        baseline_version=baseline_version,
        candidate_version=candidate_version,
        prediction_type=prediction_type,
    )
    contexts = load_model_contexts(dataset_directory / "model_context.json")
    baseline_context, candidate_context = select_model_contexts(
        contexts,
        model_name=model_name,
        baseline_version=baseline_version,
        candidate_version=candidate_version,
    )
    version_change = load_version_change(dataset_directory / "version_change.json")
    validate_version_change_contexts(
        baseline_context,
        candidate_context,
        version_change,
    )
    history = read_experiment_history(dataset_directory / "experiments.jsonl")
    developer_constraints = _context_setting(
        version_change,
        "developer_constraints",
    )
    permitted_scope = _context_setting(
        version_change,
        "permitted_experiment_scope",
    )
    package = build_recommendation_input(
        project_label=f"The Scientific Method for AI: {dataset}",
        baseline_context=baseline_context,
        candidate_context=candidate_context,
        version_change=version_change,
        research_report=report,
        experiment_history=history,
        developer_constraints=developer_constraints,
        permitted_experiment_scope=permitted_scope,
    )
    prompt_payload = build_prompt_payload(package)
    deterministic_recommendation = generate_fallback_recommendation(package)
    destinations = {
        "ResearchReport": Path(output_path) if output_path is not None else None,
        "RecommendationInput": (
            Path(recommendation_input_output_path)
            if recommendation_input_output_path is not None
            else None
        ),
        "Recommendation": (
            Path(recommendation_output_path)
            if recommendation_output_path is not None
            else None
        ),
    }
    bundle_destination = Path(output_dir) if output_dir is not None else None
    _preflight_execution_plan(
        recommendation_mode=recommendation_mode,
        destinations=destinations,
        bundle_destination=bundle_destination,
        human_decision=human_decision,
        overwrite=overwrite,
        openai_attempt_log_path=(
            Path(openai_attempt_log_path)
            if openai_attempt_log_path is not None
            else None
        ),
    )
    base_artifacts = {
        "ResearchReport": canonical_research_report_json(report) + "\n",
        "RecommendationInput": canonical_recommendation_input_json(package) + "\n",
        "Recommendation": (
            canonical_recommendation_json(deterministic_recommendation) + "\n"
        ),
    }
    if human_decision is not None:
        validate_human_decision(
            human_decision,
            deterministic_recommendation,
            package,
        )
        base_artifacts["HumanDecision"] = (
            canonical_human_decision_json(human_decision) + "\n"
        )
    live_result: LiveOpenAIRecommendationResult | None = None
    if recommendation_mode in {"openai", "both"}:
        live_result = _request_live_recommendation(
            package,
            live_requester=live_requester,
            attempt_log_path=openai_attempt_log_path,
        )
        if recommendation_mode == "openai" and live_result.status != "accepted":
            raise OpenAIContractError(
                f"OpenAI recommendation failed safely with status "
                f"{live_result.status!r}."
            )
    recommendation = (
        live_result.recommendation
        if recommendation_mode == "openai" and live_result is not None
        else deterministic_recommendation
    )
    if recommendation is None:
        raise OpenAIContractError(
            "An accepted OpenAI result did not contain a trusted recommendation."
        )
    result = GroundedDemoResult(
        research_report=report,
        baseline_model_context=baseline_context,
        candidate_model_context=candidate_context,
        version_change=version_change,
        recommendation_input=package,
        recommendation=recommendation,
        prompt_payload=prompt_payload,
    )
    if recommendation.provider == "openai":
        from research_lab.assistant_serialization import (
            canonical_openai_recommendation_json,
        )

        if live_result is None or live_result.draft is None:
            raise OpenAIContractError(
                "Live recommendation output requires its exact draft and attempt."
            )
        recommendation_json = canonical_openai_recommendation_json(
            package,
            live_result.draft,
            recommendation,
            live_result.attempt,
        )
    else:
        recommendation_json = base_artifacts["Recommendation"].removesuffix("\n")
    artifacts = dict(base_artifacts)
    artifacts["Recommendation"] = recommendation_json + "\n"
    if bundle_destination is not None:
        bundle_artifacts = {
            "research_report.json": artifacts["ResearchReport"],
            "recommendation_input.json": artifacts["RecommendationInput"],
            "recommendation.json": artifacts["Recommendation"],
            **(
                {"human_decision.json": artifacts["HumanDecision"]}
                if human_decision is not None
                else {}
            ),
        }
        if live_result is not None:
            bundle_artifacts.update(
                build_validated_openai_bundle_artifacts(
                    package,
                    live_result,
                    recommendation_mode=recommendation_mode,
                )
            )
        _publish_artifact_bundle(
            bundle_destination,
            bundle_artifacts,
            overwrite=overwrite,
        )
    else:
        _write_artifacts(destinations, artifacts, overwrite=overwrite)
    _print_summary(
        result,
        dataset,
        destinations,
        bundle_destination,
        stream or sys.stdout,
        recommendation_mode=recommendation_mode,
        live_result=live_result,
    )
    return result


def main(
    argv: Sequence[str] | None = None,
    *,
    sample_root: str | Path | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    live_requester: (
        Callable[[RecommendationInput], LiveOpenAIRecommendationResult] | None
    ) = None,
) -> int:
    """Return a process exit code for the command-line runner."""

    parser = argparse.ArgumentParser(
        description=(
            "Run a deterministic synthetic-data demonstration of The Scientific "
            "Method for AI."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "optional recoverable artifact-bundle directory containing the report, "
            "recommendation input, and recommendation"
        ),
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=SAMPLE_DATASETS,
        help="bundled synthetic dataset to analyze",
    )
    parser.add_argument(
        "--recommendation-mode",
        choices=RECOMMENDATION_MODES,
        default="deterministic",
        help="recommendation provider mode",
    )
    parser.add_argument(
        "--recommendation-input-output",
        type=Path,
        help=(
            "optional path for canonical RecommendationInput JSON; the parent "
            "directory must exist and existing paths are rejected by default"
        ),
    )
    parser.add_argument(
        "--recommendation-output",
        type=Path,
        help=(
            "optional path for canonical Recommendation JSON; the parent directory "
            "must exist and existing paths are rejected by default"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "optional path for canonical ResearchReport JSON; the parent directory "
            "must already exist and an existing path is rejected by default"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing artifact outputs with rollback where practical",
    )
    args = parser.parse_args(argv)
    if args.overwrite and not any(
        (
            args.output,
            args.recommendation_input_output,
            args.recommendation_output,
            args.output_dir,
        )
    ):
        parser.error("--overwrite requires at least one artifact output path")
    try:
        run_grounded_demo(
            args.dataset,
            sample_root=sample_root,
            output_path=args.output,
            recommendation_input_output_path=args.recommendation_input_output,
            recommendation_output_path=args.recommendation_output,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
            stream=stdout,
            recommendation_mode=args.recommendation_mode,
            live_requester=live_requester,
        )
    except (ResearchLabError, OSError) as exc:
        print(f"Research Lab error: {exc}", file=stderr or sys.stderr)
        return 1
    return 0


def _request_live_recommendation(
    package: RecommendationInput,
    *,
    live_requester: (
        Callable[[RecommendationInput], LiveOpenAIRecommendationResult] | None
    ),
    attempt_log_path: str | Path | None,
) -> LiveOpenAIRecommendationResult:
    if live_requester is not None:
        return live_requester(package)
    from research_lab.live_openai import request_live_openai_recommendation

    return request_live_openai_recommendation(
        package,
        attempt_log_path=attempt_log_path,
    )


def _preflight_execution_plan(
    *,
    recommendation_mode: str,
    destinations: dict[str, Path | None],
    bundle_destination: Path | None,
    human_decision: HumanDecision | None,
    overwrite: bool,
    openai_attempt_log_path: Path | None,
) -> None:
    """Validate every deterministic local publication condition without mutation."""

    requested = [path for path in destinations.values() if path is not None]
    if bundle_destination is not None and requested:
        raise OutputError(
            "output_dir cannot be combined with individual artifact paths."
        )
    if human_decision is not None:
        if bundle_destination is None:
            raise OutputError("human_decision artifact requires output_dir.")
        if recommendation_mode == "openai":
            raise OutputError(
                "human_decision cannot target a live recommendation before it exists."
            )
    if bundle_destination is not None:
        _validate_bundle_output_path(bundle_destination, overwrite=overwrite)
    else:
        _validate_individual_artifact_plan(destinations, overwrite=overwrite)

    if openai_attempt_log_path is None:
        return
    if recommendation_mode == "deterministic":
        raise OutputError(
            "openai_attempt_log_path requires openai or both recommendation mode."
        )
    attempt_absolute = openai_attempt_log_path.absolute()
    if any(attempt_absolute == path.absolute() for path in requested):
        raise OutputError("OpenAI attempt log path conflicts with an artifact output.")
    if bundle_destination is not None:
        bundle_absolute = bundle_destination.absolute()
        if (
            attempt_absolute == bundle_absolute
            or bundle_absolute in attempt_absolute.parents
        ):
            raise OutputError(
                "OpenAI attempt log path cannot be inside the artifact bundle."
            )
    _validate_attempt_log_path(openai_attempt_log_path)


def _write_artifacts(
    destinations: dict[str, Path | None],
    artifacts: dict[str, str],
    *,
    overwrite: bool,
) -> None:
    requested = _validate_individual_artifact_plan(
        destinations,
        overwrite=overwrite,
    )
    for name, destination in requested:
        _write_report(destination, artifacts[name], overwrite=overwrite)


def _validate_individual_artifact_plan(
    destinations: dict[str, Path | None],
    *,
    overwrite: bool,
) -> list[tuple[str, Path]]:
    requested = [
        (name, path) for name, path in destinations.items() if path is not None
    ]
    if len(requested) > 1:
        raise OutputError(
            "Multiple artifacts must be published together with output_dir."
        )
    normalized = [str(path.absolute()).casefold() for _, path in requested]
    if len(set(normalized)) != len(normalized):
        raise OutputError("Artifact output paths must be distinct.")
    for _, destination in requested:
        _validate_output_path(destination, overwrite=overwrite)
    return requested


def _publish_artifact_bundle(
    destination: Path,
    artifacts: dict[str, str],
    *,
    overwrite: bool,
) -> None:
    """Publish a complete local bundle while preserving recoverable prior output."""

    _validate_bundle_output_path(destination, overwrite=overwrite)
    parent = destination.parent
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=parent)
    )
    backup: Path | None = None
    try:
        for filename, content in sorted(artifacts.items()):
            _write_bundle_file(temporary / filename, content)
    except (OSError, OutputError) as exc:
        cleanup_error = _cleanup_bundle_path(temporary)
        detail = (
            f"; incomplete temporary bundle remains at {temporary}"
            if cleanup_error is not None
            else ""
        )
        raise OutputError(
            f"Failed to build artifact bundle: {destination}{detail}"
        ) from exc

    if destination.exists():
        try:
            backup = Path(
                tempfile.mkdtemp(prefix=f".{destination.name}.backup-", dir=parent)
            )
            backup.rmdir()
            os.replace(destination, backup)
        except OSError:
            _cleanup_bundle_path(temporary)
            raise OutputError(
                f"Failed to preserve existing artifact bundle: {destination}"
            ) from None

    try:
        os.replace(temporary, destination)
    except OSError as publish_error:
        cleanup_error = _cleanup_bundle_path(temporary)
        restored_previous = False
        if backup is not None and backup.exists():
            try:
                os.replace(backup, destination)
                backup = None
                restored_previous = True
            except OSError as rollback_error:
                detail = (
                    f"; incomplete temporary bundle also remains at {temporary}"
                    if cleanup_error is not None
                    else ""
                )
                raise OutputError(
                    "Failed to publish and restore artifact bundle; the previous "
                    f"valid bundle is preserved at {backup}{detail}."
                ) from rollback_error
        detail = (
            f"; incomplete temporary bundle remains at {temporary}"
            if cleanup_error is not None
            else ""
        )
        if not restored_previous:
            raise OutputError(
                f"Failed to publish artifact bundle: {destination}{detail}"
            ) from publish_error
        raise OutputError(
            f"Failed to publish artifact bundle; previous bundle restored: "
            f"{destination}{detail}"
        ) from publish_error

    if backup is not None:
        try:
            _remove_path(backup)
        except OSError as cleanup_error:
            raise OutputError(
                "Artifact bundle was published, but the obsolete previous bundle "
                f"could not be removed and remains at {backup}."
            ) from cleanup_error


def _cleanup_bundle_path(path: Path) -> OSError | None:
    if not path.exists():
        return None
    try:
        _remove_path(path)
    except OSError as exc:
        return exc
    return None


def _write_bundle_file(destination: Path, content: str) -> None:
    payload = content.encode("utf-8")
    try:
        with destination.open("xb", buffering=0) as handle:
            written = handle.write(payload)
            if written != len(payload):
                raise OutputError(
                    f"Incomplete bundle artifact write: {destination}."
                )
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise OutputError(f"Failed to write bundle artifact: {destination}") from exc


def _remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def _validate_bundle_output_path(destination: Path, *, overwrite: bool) -> None:
    if destination.exists() and not destination.is_dir():
        raise OutputError(
            f"Output bundle target must be a directory: {destination}"
        )
    if destination.exists() and not overwrite:
        raise OutputError(
            f"Output bundle already exists: {destination}; use --overwrite to replace it."
        )
    _validate_writable_parent(destination.parent, label="Output bundle")


def _validate_attempt_log_path(destination: Path) -> None:
    if destination.exists() and not destination.is_file():
        raise OutputError(
            f"OpenAI attempt log target must be a file: {destination}"
        )
    _validate_writable_parent(destination.parent, label="OpenAI attempt log")
    if destination.exists():
        if not os.access(destination, os.W_OK):
            raise OutputError(
                f"OpenAI attempt log is not writable: {destination}"
            )
        read_openai_recommendation_attempts(destination)


def _validate_writable_parent(parent: Path, *, label: str) -> None:
    if not parent.exists():
        raise OutputError(f"{label} parent directory does not exist: {parent}")
    if not parent.is_dir():
        raise OutputError(f"{label} parent is not a directory: {parent}")
    if not os.access(parent, os.W_OK):
        raise OutputError(f"{label} parent directory is not writable: {parent}")


def _validate_output_path(destination: Path, *, overwrite: bool) -> None:
    if destination.is_dir():
        raise OutputError(f"Output path is a directory: {destination}")
    if destination.exists() and not destination.is_file():
        raise OutputError(f"Output path target must be a file: {destination}")
    if destination.exists() and not overwrite:
        raise OutputError(
            f"Output path already exists: {destination}; use --overwrite to replace it."
        )
    _validate_writable_parent(destination.parent, label="Output")
    if destination.exists() and overwrite and not os.access(destination, os.W_OK):
        raise OutputError(f"Output path is not writable: {destination}")


def _write_report(destination: Path, content: str, *, overwrite: bool) -> None:
    """Publish a complete report atomically without implicit replacement."""

    _validate_output_path(destination, overwrite=overwrite)
    parent = destination.parent

    descriptor: int | None = None
    temporary_path: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=parent,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            descriptor = None
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())

        if overwrite:
            os.replace(temporary_path, destination)
            temporary_path = None
        else:
            try:
                os.link(temporary_path, destination)
            except FileExistsError as exc:
                raise OutputError(
                    f"Output path already exists: {destination}; use --overwrite "
                    "to replace it."
                ) from exc
            temporary_path.unlink()
            temporary_path = None
    except OutputError:
        raise
    except OSError as exc:
        raise OutputError(f"Could not write output path {destination}: {exc}") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def _infer_configuration(
    dataset: PredictionDataset,
) -> tuple[str, str, str, str]:
    model_names = sorted({record.model_name for record in dataset.records})
    prediction_types = sorted({record.prediction_type for record in dataset.records})
    versions = sorted({record.model_version for record in dataset.records})
    if len(model_names) != 1 or len(prediction_types) != 1 or len(versions) != 2:
        raise IngestionError(
            "A demo dataset must contain one model, one prediction type, and exactly "
            "two model versions."
        )
    return model_names[0], versions[0], versions[1], prediction_types[0]


def _print_summary(
    result: GroundedDemoResult,
    dataset: str,
    destinations: dict[str, Path | None],
    bundle_destination: Path | None,
    stream: TextIO,
    *,
    recommendation_mode: str,
    live_result: LiveOpenAIRecommendationResult | None,
) -> None:
    report = result.research_report
    comparison = report.shared_event_comparison
    metric_name = PRIMARY_METRICS[comparison.prediction_type]
    baseline_metric = comparison.shared_baseline_evaluation.metrics[metric_name]
    candidate_metric = comparison.shared_candidate_evaluation.metrics[metric_name]
    metric_change = comparison.metric_changes[metric_name]
    print("The Scientific Method for AI", file=stream)
    print(f"Dataset: {dataset} (synthetic)", file=stream)
    print(
        f"Model comparison: {comparison.model_name} "
        f"{comparison.baseline_version} -> {comparison.candidate_version}",
        file=stream,
    )
    print(
        "Evaluated predictions: "
        f"baseline={comparison.baseline_evaluation.total_evaluated}, "
        f"candidate={comparison.candidate_evaluation.total_evaluated}",
        file=stream,
    )
    print(f"Shared evaluated events: {comparison.shared_event_count}", file=stream)
    print(f"Classification: {comparison.classification}", file=stream)
    print(
        f"Shared {metric_name}: baseline={_format_metric(baseline_metric)}, "
        f"candidate={_format_metric(candidate_metric)}, "
        f"change={_format_metric(metric_change, signed=True)}",
        file=stream,
    )
    print(
        "Coverage difference: "
        f"baseline-only={comparison.baseline_only_event_count}, "
        f"candidate-only={comparison.candidate_only_event_count}",
        file=stream,
    )
    print(
        f"Pending predictions: {report.matching_summary.pending_predictions}; "
        f"orphan outcomes: {report.matching_summary.orphan_outcomes}",
        file=stream,
    )
    print(f"Report ID: {report.report_id}", file=stream)
    print(
        "Model context: "
        f"baseline={result.baseline_model_context.context_id} "
        f"features={len(result.baseline_model_context.input_features)}; "
        f"candidate={result.candidate_model_context.context_id} "
        f"features={len(result.candidate_model_context.input_features)}",
        file=stream,
    )
    print(
        "Exact version change: "
        + ", ".join(result.version_change.variables_changed),
        file=stream,
    )
    recommendation = result.recommendation
    print(
        f"Recommendation ({recommendation.provider}): "
        f"{recommendation.proposed_experiment_title}",
        file=stream,
    )
    print(f"Primary variable: {recommendation.variable_to_change or 'none'}", file=stream)
    print("Supporting evidence:", file=stream)
    for citation in recommendation.evidence:
        print(
            f"- [{citation.source_type}:{citation.source_id}] {citation.claim}",
            file=stream,
        )
    print("Success criteria:", file=stream)
    if recommendation.success_criteria:
        for criterion in recommendation.success_criteria:
            print(
                f"- {criterion.criterion_id}: {criterion.metric_name} "
                f"{criterion.operator} {criterion.target_value:g} "
                f"({criterion.evaluation_scope})",
                file=stream,
            )
    else:
        print("- none; insufficient grounded context", file=stream)
    print("Risks:", file=stream)
    for risk in recommendation.risks:
        print(f"- {risk}", file=stream)
    print(
        f"Human review required: {recommendation.requires_human_review}",
        file=stream,
    )
    if live_result is not None:
        if live_result.status == "accepted":
            if live_result.recommendation is None:
                raise OpenAIContractError(
                    "Accepted live result is missing its trusted recommendation."
                )
            if recommendation_mode == "both":
                relationship = (
                    "agreement"
                    if live_result.recommendation.candidate_id
                    == result.recommendation.candidate_id
                    else "disagreement"
                )
                print(
                    f"OpenAI comparison: {relationship}; "
                    f"live candidate={live_result.recommendation.candidate_id}",
                    file=stream,
                )
            else:
                print("OpenAI result: accepted (live_api)", file=stream)
        else:
            print(
                f"OpenAI unavailable or rejected: {live_result.status}; "
                "deterministic recommendation retained.",
                file=stream,
            )
    for name, destination in destinations.items():
        if destination is not None:
            label = "report" if name == "ResearchReport" else name
            print(f"Canonical {label}: {destination}", file=stream)
    if bundle_destination is not None:
        print(f"Canonical artifact bundle: {bundle_destination}", file=stream)


def _context_setting(change: VersionChange, field_name: str) -> tuple[str, ...]:
    value = change.metadata.get(field_name)
    if (
        not isinstance(value, tuple)
        or not value
        or any(not isinstance(item, str) or not item.strip() for item in value)
    ):
        raise IngestionError(
            f"VersionChange metadata.{field_name} must be a non-empty text array."
        )
    return value


def _format_metric(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "undefined"
    return format(value, "+.6f" if signed else ".6f")


if __name__ == "__main__":
    raise SystemExit(main())
