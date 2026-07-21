"""Self-contained static dashboard for trusted Research Lab artifacts."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from research_lab._comparison_rules import PERFORMANCE_METRICS
from research_lab.assistant_schemas import (
    EvidenceCitation,
    GroundedDemoResult,
    Recommendation,
    RecommendationInput,
)
from research_lab.assistant_serialization import (
    _derive_recommendation_id_unchecked,
    _recommendation_to_dict_unchecked,
    _record_values,
    canonical_recommendation_input_json,
    canonical_recommendation_json,
    recommendation_to_dict,
    success_criterion_from_dict,
)
from research_lab.demo import PRIMARY_METRICS, SAMPLE_DATASETS, run_grounded_demo
from research_lab.exceptions import OpenAIContractError, OutputError, ResearchLabError
from research_lab.live_openai import LiveOpenAIRecommendationResult
from research_lab.openai_artifacts import build_validated_openai_bundle_artifacts
from research_lab.openai_attempt_log import validate_openai_recommendation_attempt
from research_lab.openai_contract import openai_material_limitation_catalog
from research_lab.openai_schemas import (
    LIVE_API_PROVENANCE,
    SIMULATED_OFFLINE_PROVENANCE,
    OpenAIRecommendationAttempt,
)
from research_lab.openai_serialization import (
    _strict_json_loads,
    canonical_openai_recommendation_attempt_json,
    openai_recommendation_attempt_hash,
    parse_openai_recommendation_attempt_json,
    recommendation_input_hash,
)
from research_lab.recommendation import validate_recommendation_against_input
from research_lab.schema_versions import DEFAULT_SCHEMA_VERSION
from research_lab.serialization import _canonical_json, canonical_research_report_json
from research_lab.validation import parse_timestamp


TITLE = "The Scientific Method for AI"
SUBTITLE = "The world changes. Most prediction models don\u2019t."
DOMAIN_LABELS = {
    "delivery": "Delivery Forecasting",
    "soccer": "Soccer Forecasting",
}
SUPPORTED_OPENAI_STATES = (
    "accepted",
    "semantic_invalid",
    "schema_invalid",
    "incomplete",
    "rejected",
    "configuration_error",
    "transport_error",
    "rate_limited",
    "simulated_offline",
    "not_supplied",
)
_ATTEMPT_STATUS_LABELS = {
    "refused": "rejected",
}
_DIAGNOSTIC_FIELDS = (
    "schema_invalid_stage",
    "schema_invalid_code",
    "schema_invalid_field",
    "semantic_invalid_code",
    "incomplete_reason",
    "exception_category",
    "http_status",
    "provider_error_type",
    "provider_error_code",
    "rejection_category",
    "safe_error_summary",
)
_BASE_ARTIFACT_FILENAMES = (
    "research_report.json",
    "recommendation_input.json",
    "recommendation.json",
)
_OPENAI_ARTIFACT_FILENAMES = (
    "openai_attempt.json",
    "manifest.json",
    "openai_recommendation.json",
)
_VERIFIED_BUNDLE_FILENAMES = frozenset(
    (*_BASE_ARTIFACT_FILENAMES, *_OPENAI_ARTIFACT_FILENAMES)
)
_MAX_BUNDLE_ARTIFACT_BYTES = 1_000_000


@dataclass(frozen=True)
class _VerifiedOpenAIBundle:
    domain: str
    attempt: OpenAIRecommendationAttempt
    recommendation: Recommendation
    artifacts: tuple[tuple[str, str], ...]


def build_dashboard_html(
    *,
    sample_root: str | Path | None = None,
    openai_results: Mapping[str, LiveOpenAIRecommendationResult] | None = None,
    artifact_links: Mapping[str, Sequence[Mapping[str, str]]] | None = None,
) -> str:
    """Build deterministic HTML from validated in-memory Research Lab outputs."""

    results = _validated_openai_results(openai_results)
    links = _validated_artifact_links(artifact_links)
    domains = []
    for dataset in SAMPLE_DATASETS:
        demo_result = run_grounded_demo(
            dataset,
            sample_root=sample_root,
            stream=io.StringIO(),
        )
        domains.append(
            _domain_payload(
                dataset,
                demo_result,
                openai_result=results.get(dataset),
                artifact_links=links.get(dataset, ()),
            )
        )
    payload = {
        "title": TITLE,
        "subtitle": SUBTITLE,
        "supported_openai_states": list(SUPPORTED_OPENAI_STATES),
        "domains": domains,
    }
    return _document(_safe_json_for_html(payload))


def generate_dashboard(
    output: str | Path,
    *,
    sample_root: str | Path | None = None,
    openai_results: Mapping[str, LiveOpenAIRecommendationResult] | None = None,
    openai_bundle: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Generate the HTML and its linked canonical source artifacts."""

    destination = Path(output)
    results = _validated_openai_results(openai_results)
    if openai_bundle is not None and results:
        raise OpenAIContractError(
            "openai_bundle cannot be combined with in-memory OpenAI results."
        )
    domain_results: dict[str, GroundedDemoResult] = {}
    for dataset in SAMPLE_DATASETS:
        domain_results[dataset] = run_grounded_demo(
            dataset,
            sample_root=sample_root,
            stream=io.StringIO(),
        )
    verified_bundle = (
        _load_verified_openai_bundle(openai_bundle, domain_results)
        if openai_bundle is not None
        else None
    )
    domain_artifacts: dict[str, dict[str, str]] = {}
    artifact_links: dict[str, tuple[dict[str, str], ...]] = {}
    for dataset in SAMPLE_DATASETS:
        result = domain_results[dataset]
        artifacts = {
            "research_report.json": canonical_research_report_json(
                result.research_report
            )
            + "\n",
            "recommendation_input.json": canonical_recommendation_input_json(
                result.recommendation_input
            )
            + "\n",
            "recommendation.json": canonical_recommendation_json(
                result.recommendation,
                result.recommendation_input,
            )
            + "\n",
        }
        openai_result = results.get(dataset)
        if openai_result is not None:
            artifacts.update(
                build_validated_openai_bundle_artifacts(
                    result.recommendation_input,
                    openai_result,
                    recommendation_mode="both",
                )
            )
        if verified_bundle is not None and verified_bundle.domain == dataset:
            artifacts.update(dict(verified_bundle.artifacts))
        domain_artifacts[dataset] = artifacts
        artifact_links[dataset] = tuple(
            {
                "label": filename,
                "href": (Path(dataset) / filename).as_posix(),
            }
            for filename in artifacts
        )

    html = _document(
        _safe_json_for_html(
            {
                "title": TITLE,
                "subtitle": SUBTITLE,
                "supported_openai_states": list(SUPPORTED_OPENAI_STATES),
                "domains": [
                    _domain_payload(
                        dataset,
                        domain_results[dataset],
                        openai_result=results.get(dataset),
                        verified_bundle=(
                            verified_bundle
                            if verified_bundle is not None
                            and verified_bundle.domain == dataset
                            else None
                        ),
                        manifest_verified=(
                            verified_bundle is not None
                            and verified_bundle.domain == dataset
                        ),
                        artifact_links=artifact_links[dataset],
                    )
                    for dataset in SAMPLE_DATASETS
                ],
            }
        )
    )
    targets: dict[Path, str] = {}
    for dataset, artifacts in domain_artifacts.items():
        for filename, content in artifacts.items():
            targets[destination.parent / dataset / filename] = content
    targets[destination] = html
    _preflight_targets(targets, overwrite=overwrite)
    for target, content in targets.items():
        _atomic_write_text(target, content)
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the offline Research Lab dashboard."
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="destination for the self-contained dashboard HTML",
    )
    parser.add_argument(
        "--sample-root",
        type=Path,
        help="optional root containing trusted delivery and soccer sample data",
    )
    parser.add_argument(
        "--openai-bundle",
        type=Path,
        help="optional verified public OpenAI artifact bundle",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing dashboard and linked artifacts",
    )
    args = parser.parse_args(argv)
    try:
        destination = generate_dashboard(
            args.output,
            sample_root=args.sample_root,
            openai_bundle=args.openai_bundle,
            overwrite=args.overwrite,
        )
    except (ResearchLabError, OSError) as exc:
        parser.exit(1, f"Research Lab dashboard error: {exc}\n")
    print(f"Research Lab dashboard: {destination}")
    return 0


def _domain_payload(
    dataset: str,
    result: GroundedDemoResult,
    *,
    openai_result: LiveOpenAIRecommendationResult | None,
    artifact_links: Sequence[Mapping[str, str]],
    verified_bundle: _VerifiedOpenAIBundle | None = None,
    manifest_verified: bool = False,
) -> dict[str, Any]:
    report = result.research_report
    package = result.recommendation_input
    recommendation = result.recommendation
    comparison = report.shared_event_comparison
    primary_metric = PRIMARY_METRICS[comparison.prediction_type]
    secondary_candidates = tuple(
        metric
        for metric in PERFORMANCE_METRICS[comparison.prediction_type]
        if metric != primary_metric
    )
    secondary_metric = secondary_candidates[0] if secondary_candidates else None
    recommendation_data = recommendation_to_dict(recommendation, package)
    selected_candidate = next(
        (
            candidate
            for candidate in package.experiment_candidates
            if candidate.candidate_id == recommendation.candidate_id
        ),
        None,
    )
    changed_variable = package.version_change.variables_changed[0]
    baseline_value = _context_value(package.baseline_model_context, changed_variable)
    candidate_value = _context_value(package.candidate_model_context, changed_variable)
    canonical_report = canonical_research_report_json(report)
    canonical_package = canonical_recommendation_input_json(package)
    canonical_recommendation = canonical_recommendation_json(
        recommendation,
        package,
    )
    openai_state = _openai_payload(
        package,
        recommendation.candidate_id,
        openai_result,
        verified_bundle=verified_bundle,
    )
    limitation_catalog = openai_material_limitation_catalog(package)
    no_automatic_execution = (
        recommendation.requires_human_review
        and any(
            "automatically" in action.lower()
            and any(word in action.lower() for word in ("deploy", "retrain", "execute"))
            for action in package.prohibited_actions
        )
    )
    return {
        "key": dataset,
        "label": DOMAIN_LABELS[dataset],
        "comparison": {
            "model_name": comparison.model_name,
            "baseline_version": comparison.baseline_version,
            "candidate_version": comparison.candidate_version,
            "baseline_evaluated": report.baseline_evaluation.total_evaluated,
            "candidate_evaluated": report.candidate_evaluation.total_evaluated,
            "shared_evaluated": comparison.shared_event_count,
            "primary_metric": primary_metric,
            "primary_baseline": comparison.shared_baseline_evaluation.metrics.get(
                primary_metric
            ),
            "primary_candidate": comparison.shared_candidate_evaluation.metrics.get(
                primary_metric
            ),
            "primary_change": comparison.metric_changes.get(primary_metric),
            "primary_absolute_change": comparison.absolute_metric_changes.get(
                primary_metric
            ),
            "secondary_metric": secondary_metric,
            "secondary_baseline": (
                comparison.shared_baseline_evaluation.metrics.get(secondary_metric)
                if secondary_metric is not None
                else None
            ),
            "secondary_candidate": (
                comparison.shared_candidate_evaluation.metrics.get(secondary_metric)
                if secondary_metric is not None
                else None
            ),
            "classification": comparison.classification,
        },
        "model_change": {
            "variable": changed_variable,
            "baseline_value": baseline_value,
            "candidate_value": candidate_value,
            "description": package.version_change.implementation_summary,
            "change_id": package.version_change.change_id,
            "candidate_id": (
                selected_candidate.candidate_id
                if selected_candidate is not None
                else None
            ),
        },
        "deterministic": {
            "candidate_id": recommendation.candidate_id,
            "status": recommendation.recommendation_status,
            "comparison_classification": comparison.classification,
            "title": recommendation.proposed_experiment_title,
            "hypothesis": recommendation.hypothesis,
            "evidence_basis": recommendation.selection_rationale,
            "recommendation_id": recommendation.recommendation_id,
            "provider": recommendation.provider,
            "limitation_count": len(limitation_catalog),
        },
        "openai": openai_state,
        "integrity": [
            {
                "label": "Canonical serialization",
                "status": "pass",
                "detail": (
                    "Report, recommendation input, and recommendation serialized "
                    "through canonical Research Lab serializers."
                ),
            },
            {
                "label": "Integrity hash verification",
                "status": "not_available",
                "detail": "No standalone hash envelope was supplied for these demo artifacts.",
            },
            {
                "label": "Recommendation-input lineage",
                "status": "pass",
                "detail": (
                    f"{recommendation.recommendation_id} revalidated against "
                    f"{package.package_id}."
                ),
            },
            {
                "label": "Deterministic fallback",
                "status": (
                    "pass"
                    if recommendation.provider == "deterministic_fallback"
                    else "fail"
                ),
                "detail": "A trusted deterministic recommendation is available.",
            },
            {
                "label": "Attempt / manifest agreement",
                "status": (
                    "pass"
                    if manifest_verified
                    else (
                        "not_verified"
                        if openai_result is not None
                        else "not_available"
                    )
                ),
                "detail": (
                    "Validated OpenAI bundle artifacts agree."
                    if manifest_verified
                    else (
                        "Not verified; no validated manifest evidence was supplied."
                        if openai_result is not None
                        else "No OpenAI attempt or manifest was supplied."
                    )
                ),
            },
            {
                "label": "No automatic execution",
                "status": "pass" if no_automatic_execution else "fail",
                "detail": "The trusted package prohibits automatic execution.",
            },
            {
                "label": "Human review required",
                "status": "pass" if recommendation.requires_human_review else "fail",
                "detail": "The recommendation requires explicit human review.",
            },
        ],
        "evidence": [
            {
                "id": item["source_id"],
                "type": item["source_type"],
                "text": item["claim"],
            }
            for item in recommendation_data["evidence"]
        ],
        "limitations": [
            {"id": identifier, "text": text}
            for identifier, text in limitation_catalog.items()
        ],
        "human_control": {
            "required": recommendation.requires_human_review,
            "statement": (
                "The system recommends one controlled experiment but never edits, "
                "retrains, deploys, or executes a model automatically."
            ),
        },
        "artifacts": [dict(item) for item in artifact_links],
        "canonical_lengths": {
            "research_report": len(canonical_report.encode("utf-8")),
            "recommendation_input": len(canonical_package.encode("utf-8")),
            "recommendation": len(canonical_recommendation.encode("utf-8")),
        },
    }


def _openai_payload(
    package: RecommendationInput,
    deterministic_candidate_id: str | None,
    result: LiveOpenAIRecommendationResult | None,
    *,
    verified_bundle: _VerifiedOpenAIBundle | None = None,
) -> dict[str, Any]:
    if result is not None and verified_bundle is not None:
        raise OpenAIContractError(
            "Dashboard OpenAI state cannot combine a bundle and in-memory result."
        )
    if verified_bundle is not None:
        recommendation = verified_bundle.recommendation
        limitation_ids = tuple(openai_material_limitation_catalog(package))
        return {
            "status": "accepted",
            "accepted": True,
            "fallback_preserved": True,
            "diagnostics": [],
            "configured_model": verified_bundle.attempt.model_id,
            "candidate_id": recommendation.candidate_id,
            "agreement": recommendation.candidate_id == deterministic_candidate_id,
            "evidence_ids": [item.source_id for item in recommendation.evidence],
            "evidence_label": "GPT-selected supporting evidence",
            "limitation_ids": list(limitation_ids),
            "limitation_label": "Package-wide required limitations",
            "reason_codes": [],
            "reason_codes_message": (
                "Not persisted in the verified artifact bundle"
            ),
            "recommendation_id": recommendation.recommendation_id,
        }
    if result is None:
        return {
            "status": "not_supplied",
            "accepted": False,
            "fallback_preserved": True,
            "diagnostics": [],
            "configured_model": None,
            "candidate_id": None,
            "agreement": None,
            "evidence_ids": [],
            "evidence_label": "GPT-selected supporting evidence",
            "limitation_ids": [],
            "limitation_label": "Package-wide required limitations",
            "reason_codes": [],
            "reason_codes_message": None,
            "recommendation_id": None,
        }
    if not isinstance(result, LiveOpenAIRecommendationResult):
        raise OpenAIContractError(
            "Dashboard OpenAI results must use LiveOpenAIRecommendationResult."
        )
    validate_openai_recommendation_attempt(
        result.attempt,
        package,
        recommendation=result.recommendation,
        draft=result.draft,
    )
    canonical_openai_recommendation_attempt_json(result.attempt)
    display_status = _ATTEMPT_STATUS_LABELS.get(result.status, result.status)
    if result.attempt.provenance_mode == SIMULATED_OFFLINE_PROVENANCE:
        display_status = "simulated_offline"
    if display_status not in SUPPORTED_OPENAI_STATES:
        raise OpenAIContractError(
            f"Unsupported dashboard OpenAI status: {display_status!r}."
        )
    diagnostics = []
    for field_name in _DIAGNOSTIC_FIELDS:
        value = getattr(result.attempt, field_name)
        if value is not None:
            diagnostics.append({"field": field_name, "value": value})
    accepted = result.status == "accepted"
    if accepted:
        if result.draft is None or result.recommendation is None:
            raise OpenAIContractError(
                "An accepted dashboard result requires its exact draft and recommendation."
            )
        return {
            "status": display_status,
            "accepted": True,
            "fallback_preserved": True,
            "diagnostics": diagnostics,
            "configured_model": result.attempt.model_id,
            "candidate_id": result.recommendation.candidate_id,
            "agreement": result.recommendation.candidate_id
            == deterministic_candidate_id,
            "evidence_ids": list(result.draft.supporting_evidence_ids),
            "evidence_label": "GPT-selected supporting evidence IDs",
            "limitation_ids": list(result.draft.limitation_ids),
            "limitation_label": "GPT-selected limitation IDs",
            "reason_codes": list(result.draft.selection_reason_codes),
            "reason_codes_message": None,
            "recommendation_id": result.recommendation.recommendation_id,
        }
    return {
        "status": display_status,
        "accepted": False,
        "fallback_preserved": True,
        "diagnostics": diagnostics,
        "configured_model": result.attempt.model_id,
        "candidate_id": None,
        "agreement": None,
        "evidence_ids": [],
        "evidence_label": "GPT-selected supporting evidence",
        "limitation_ids": [],
        "limitation_label": "Package-wide required limitations",
        "reason_codes": [],
        "reason_codes_message": None,
        "recommendation_id": None,
    }


def _load_verified_openai_bundle(
    path: str | Path,
    domain_results: Mapping[str, GroundedDemoResult],
) -> _VerifiedOpenAIBundle:
    bundle = Path(path)
    if not bundle.is_dir() or bundle.is_symlink():
        raise OutputError("OpenAI dashboard bundle must be a regular directory.")
    entries = tuple(bundle.iterdir())
    names = frozenset(item.name for item in entries)
    if names != _VERIFIED_BUNDLE_FILENAMES or any(
        not item.is_file() or item.is_symlink() for item in entries
    ):
        raise OutputError(
            "OpenAI dashboard bundle does not contain the exact expected public files."
        )

    artifacts: dict[str, str] = {}
    for filename in sorted(_VERIFIED_BUNDLE_FILENAMES):
        source = bundle / filename
        try:
            content = source.read_bytes()
        except OSError as exc:
            raise OutputError("Failed to read OpenAI dashboard bundle artifact.") from exc
        if len(content) > _MAX_BUNDLE_ARTIFACT_BYTES:
            raise OutputError("OpenAI dashboard bundle artifact is oversized.")
        try:
            artifacts[filename] = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise OutputError(
                "OpenAI dashboard bundle artifact is not valid UTF-8."
            ) from exc

    matching_domains = []
    for domain, result in domain_results.items():
        expected_base = {
            "research_report.json": canonical_research_report_json(
                result.research_report
            )
            + "\n",
            "recommendation_input.json": canonical_recommendation_input_json(
                result.recommendation_input
            )
            + "\n",
            "recommendation.json": canonical_recommendation_json(
                result.recommendation,
                result.recommendation_input,
            )
            + "\n",
        }
        if all(artifacts[name] == content for name, content in expected_base.items()):
            matching_domains.append(domain)
    if len(matching_domains) != 1:
        raise OutputError(
            "OpenAI dashboard bundle does not match exactly one trusted sample package."
        )

    domain = matching_domains[0]
    package = domain_results[domain].recommendation_input
    attempt = parse_openai_recommendation_attempt_json(
        artifacts["openai_attempt.json"]
    )
    if (
        canonical_openai_recommendation_attempt_json(attempt) + "\n"
        != artifacts["openai_attempt.json"]
    ):
        raise OutputError("OpenAI attempt artifact is not canonically serialized.")
    if (
        attempt.status != "accepted"
        or attempt.provenance_mode != LIVE_API_PROVENANCE
        or attempt.recommendation_input_id != package.package_id
        or attempt.recommendation_input_hash != recommendation_input_hash(package)
    ):
        raise OpenAIContractError(
            "OpenAI attempt does not bind to the accepted trusted sample package."
        )

    recommendation_data = _strict_json_loads(
        artifacts["openai_recommendation.json"],
        "OpenAI recommendation artifact",
    )
    recommendation = _recommendation_from_bundle_dict(recommendation_data)
    canonical_recommendation = _canonical_json(
        _recommendation_to_dict_unchecked(recommendation)
    )
    if canonical_recommendation + "\n" != artifacts["openai_recommendation.json"]:
        raise OutputError("OpenAI recommendation artifact is not canonical.")
    pending = replace(recommendation, recommendation_id="recommendation-pending")
    validate_recommendation_against_input(
        pending,
        package,
        allow_pending_id=True,
    )
    if recommendation.recommendation_id != _derive_recommendation_id_unchecked(
        recommendation
    ):
        raise OpenAIContractError(
            "Persisted OpenAI recommendation ID does not match canonical content."
        )
    if (
        recommendation.provider != "openai"
        or recommendation.provenance_mode != LIVE_API_PROVENANCE
        or recommendation.model_identifier != attempt.returned_model_id
        or recommendation.prompt_version != attempt.prompt_version
        or recommendation.recommendation_id != attempt.recommendation_id
    ):
        raise OpenAIContractError(
            "Persisted OpenAI recommendation does not bind to its accepted attempt."
        )

    manifest = _strict_json_loads(
        artifacts["manifest.json"],
        "OpenAI bundle manifest",
    )
    if _canonical_json(manifest) + "\n" != artifacts["manifest.json"]:
        raise OutputError("OpenAI bundle manifest is not canonical.")
    expected_manifest = _expected_bundle_manifest(
        package,
        attempt,
        recommendation,
        canonical_recommendation,
    )
    if manifest != expected_manifest:
        raise OpenAIContractError(
            "OpenAI bundle manifest does not agree with its verified artifacts."
        )
    return _VerifiedOpenAIBundle(
        domain=domain,
        attempt=attempt,
        recommendation=recommendation,
        artifacts=tuple((name, artifacts[name]) for name in sorted(artifacts)),
    )


def _recommendation_from_bundle_dict(data: Any) -> Recommendation:
    required = {
        "schema_version",
        "recommendation_id",
        "generated_at",
        "linked_report_id",
        "linked_experiment_ids",
        "candidate_id",
        "recommendation_status",
        "proposed_experiment_title",
        "hypothesis",
        "variable_to_change",
        "variables_to_hold_constant",
        "evidence",
        "expected_information_gain",
        "selection_rationale",
        "success_criteria",
        "risks",
        "limitations",
        "confidence_level",
        "requires_human_review",
        "provider",
        "model_identifier",
        "prompt_version",
        "claims_causation",
        "claims_statistical_significance",
        "claims_certainty",
        "provenance_mode",
    }
    values = _record_values(
        data,
        required=required,
        optional=set(),
        record_name="OpenAI recommendation artifact",
    )
    evidence = tuple(
        EvidenceCitation(
            **_record_values(
                item,
                required={"source_type", "source_id", "claim"},
                optional=set(),
                record_name="OpenAI recommendation evidence",
            )
        )
        for item in _bundle_list(values["evidence"], "evidence")
    )
    criteria = tuple(
        success_criterion_from_dict(item)
        for item in _bundle_list(values["success_criteria"], "success_criteria")
    )
    return Recommendation(
        schema_version=values["schema_version"],
        recommendation_id=values["recommendation_id"],
        generated_at=parse_timestamp(values["generated_at"], "generated_at"),
        linked_report_id=values["linked_report_id"],
        linked_experiment_ids=tuple(
            _bundle_list(values["linked_experiment_ids"], "linked_experiment_ids")
        ),
        candidate_id=values["candidate_id"],
        recommendation_status=values["recommendation_status"],
        proposed_experiment_title=values["proposed_experiment_title"],
        hypothesis=values["hypothesis"],
        variable_to_change=values["variable_to_change"],
        variables_to_hold_constant=tuple(
            _bundle_list(
                values["variables_to_hold_constant"],
                "variables_to_hold_constant",
            )
        ),
        evidence=evidence,
        expected_information_gain=values["expected_information_gain"],
        selection_rationale=values["selection_rationale"],
        success_criteria=criteria,
        risks=tuple(_bundle_list(values["risks"], "risks")),
        limitations=tuple(_bundle_list(values["limitations"], "limitations")),
        confidence_level=values["confidence_level"],
        requires_human_review=values["requires_human_review"],
        provider=values["provider"],
        model_identifier=values["model_identifier"],
        prompt_version=values["prompt_version"],
        claims_causation=values["claims_causation"],
        claims_statistical_significance=values["claims_statistical_significance"],
        claims_certainty=values["claims_certainty"],
        provenance_mode=values["provenance_mode"],
    )


def _bundle_list(value: Any, field_name: str) -> list[Any]:
    if not isinstance(value, list):
        raise OpenAIContractError(
            f"OpenAI recommendation {field_name} must be an array."
        )
    return value


def _expected_bundle_manifest(
    package: RecommendationInput,
    attempt: OpenAIRecommendationAttempt,
    recommendation: Recommendation,
    canonical_recommendation: str,
) -> dict[str, Any]:
    return {
        "schema_version": DEFAULT_SCHEMA_VERSION,
        "recommendation_mode": "both",
        "openai": {
            "provenance_mode": attempt.provenance_mode,
            "status": attempt.status,
            "accepted": True,
            "recommendation_input_id": package.package_id,
            "recommendation_input_hash": recommendation_input_hash(package),
            "attempt_id": attempt.attempt_id,
            "attempt_schema_version": attempt.schema_version,
            "attempt_hash": openai_recommendation_attempt_hash(attempt),
            "recommendation_id": recommendation.recommendation_id,
            "recommendation_schema_version": recommendation.schema_version,
            "recommendation_hash": sha256(
                canonical_recommendation.encode("utf-8")
            ).hexdigest(),
            "configured_model_id": attempt.model_id,
            "returned_model_id": attempt.returned_model_id,
            "response_id": attempt.response_id,
            "server_request_id": attempt.server_request_id,
            "provider_response_status": attempt.provider_response_status,
        },
    }


def _context_value(context: Any, variable_id: str) -> Any:
    kind, name = variable_id.split(":", 1)
    if kind == "feature":
        if name not in context.input_features:
            return "Not present"
        return context.feature_descriptions.get(name, "Not available")
    attribute = {
        "rule": "rules",
        "threshold": "thresholds",
        "component": "components",
    }.get(kind)
    if attribute is None:
        return "Not available"
    return getattr(context, attribute).get(name, "Not available")


def _validated_openai_results(
    values: Mapping[str, LiveOpenAIRecommendationResult] | None,
) -> dict[str, LiveOpenAIRecommendationResult]:
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise OpenAIContractError("openai_results must be a domain mapping.")
    unknown = sorted(set(values) - set(SAMPLE_DATASETS))
    if unknown:
        raise OpenAIContractError(
            f"Unsupported dashboard OpenAI result domains: {unknown}."
        )
    output = dict(values)
    if any(not isinstance(item, LiveOpenAIRecommendationResult) for item in output.values()):
        raise OpenAIContractError(
            "Dashboard OpenAI results must use LiveOpenAIRecommendationResult."
        )
    return output


def _validated_artifact_links(
    values: Mapping[str, Sequence[Mapping[str, str]]] | None,
) -> dict[str, tuple[dict[str, str], ...]]:
    if values is None:
        return {}
    if not isinstance(values, Mapping) or set(values) - set(SAMPLE_DATASETS):
        raise OutputError("artifact_links must contain supported dashboard domains.")
    output: dict[str, tuple[dict[str, str], ...]] = {}
    for domain, raw_links in values.items():
        links = []
        for raw in raw_links:
            if not isinstance(raw, Mapping) or set(raw) != {"label", "href"}:
                raise OutputError("Dashboard artifact links require label and href.")
            label = raw["label"]
            href = raw["href"]
            expected_prefix = f"{domain}/"
            if (
                not isinstance(label, str)
                or label not in {
                    *_BASE_ARTIFACT_FILENAMES,
                    "openai_attempt.json",
                    "openai_recommendation.json",
                    "manifest.json",
                }
                or not isinstance(href, str)
                or href != expected_prefix + label
            ):
                raise OutputError("Dashboard artifact links must use known relative files.")
            links.append({"label": label, "href": href})
        output[domain] = tuple(links)
    return output


def _safe_json_for_html(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return (
        encoded.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _preflight_targets(targets: Mapping[Path, str], *, overwrite: bool) -> None:
    for target in targets:
        if target.exists():
            if target.is_dir() or target.is_symlink():
                raise OutputError(f"Dashboard output target must be a regular file: {target}")
            if not overwrite:
                raise OutputError(
                    f"Dashboard output already exists: {target}; use --overwrite."
                )
        parent = target.parent
        if parent.exists() and (not parent.is_dir() or parent.is_symlink()):
            raise OutputError(f"Dashboard output parent must be a directory: {parent}")


def _atomic_write_text(destination: Path, content: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            delete=False,
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
        ) as handle:
            temporary_name = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except OSError as exc:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink(missing_ok=True)
            except OSError:
                pass
        raise OutputError(f"Failed to write dashboard artifact: {destination}") from exc


def _document(data_json: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{TITLE}</title>
  <style>
    :root {{
      color-scheme: dark;
      --navy-950: #07111f;
      --navy-900: #0b1728;
      --navy-850: #102036;
      --navy-800: #142943;
      --ink: #f4f7fb;
      --muted: #9cadc2;
      --line: #29415d;
      --teal: #32d0b4;
      --teal-soft: #143f42;
      --amber: #f4bd55;
      --amber-soft: #46361d;
      --red: #f47b82;
      --red-soft: #46252d;
      --blue: #77aef7;
      --blue-soft: #1c3557;
      --radius: 6px;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      min-width: 320px;
      background: var(--navy-950);
      color: var(--ink);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont,
        "Segoe UI", sans-serif;
      font-size: 15px;
      line-height: 1.5;
      letter-spacing: 0;
    }}
    button, a {{ font: inherit; }}
    button:focus-visible, a:focus-visible {{ outline: 2px solid var(--teal); outline-offset: 3px; }}
    .app-shell {{ min-height: 100vh; display: grid; grid-template-columns: 270px minmax(0, 1fr); }}
    .sidebar {{
      position: sticky;
      top: 0;
      height: 100vh;
      padding: 28px 22px;
      border-right: 1px solid var(--line);
      background: var(--navy-900);
      display: flex;
      flex-direction: column;
      gap: 30px;
    }}
    .brand-mark {{ display: grid; grid-template-columns: 34px 1fr; gap: 12px; align-items: center; }}
    .brand-icon {{
      width: 34px;
      height: 34px;
      border: 1px solid var(--teal);
      display: grid;
      place-items: center;
      color: var(--teal);
      font-weight: 800;
      border-radius: var(--radius);
    }}
    .brand-name {{ font-size: 14px; font-weight: 750; line-height: 1.2; }}
    .brand-kicker {{ color: var(--muted); font-size: 11px; text-transform: uppercase; margin-top: 3px; }}
    .nav-label {{ color: var(--muted); font-size: 11px; text-transform: uppercase; margin-bottom: 9px; }}
    .domain-switch {{ display: grid; gap: 7px; }}
    .domain-button {{
      width: 100%;
      min-height: 44px;
      border: 1px solid transparent;
      border-radius: var(--radius);
      background: transparent;
      color: var(--muted);
      text-align: left;
      padding: 10px 12px;
      cursor: pointer;
    }}
    .domain-button:hover {{ color: var(--ink); background: var(--navy-850); }}
    .domain-button[aria-selected="true"] {{
      color: var(--ink);
      background: var(--navy-800);
      border-color: #365676;
      box-shadow: inset 3px 0 0 var(--teal);
    }}
    .sidebar-footer {{ margin-top: auto; color: var(--muted); font-size: 12px; }}
    .main {{ min-width: 0; }}
    .hero {{
      padding: 44px clamp(26px, 4vw, 64px) 34px;
      border-bottom: 1px solid var(--line);
      background: var(--navy-900);
    }}
    .eyebrow {{ color: var(--teal); font-size: 12px; text-transform: uppercase; font-weight: 750; }}
    h1 {{ margin: 8px 0 4px; font-size: clamp(32px, 4vw, 56px); line-height: 1.05; letter-spacing: 0; }}
    .subtitle {{ margin: 0; color: #d3dfec; font-size: clamp(18px, 2vw, 25px); }}
    .hero-note {{ max-width: 780px; margin: 18px 0 0; color: var(--muted); }}
    .content {{ padding: 30px clamp(26px, 4vw, 64px) 64px; }}
    .section {{ padding: 28px 0; border-bottom: 1px solid var(--line); }}
    .section:last-child {{ border-bottom: 0; }}
    .section-header {{ display: flex; justify-content: space-between; gap: 20px; align-items: end; margin-bottom: 18px; }}
    .section-title {{ margin: 0; font-size: 20px; }}
    .section-note {{ color: var(--muted); font-size: 13px; margin: 0; }}
    .badge {{
      display: inline-flex;
      align-items: center;
      min-height: 26px;
      border-radius: 999px;
      padding: 4px 9px;
      font-size: 11px;
      font-weight: 800;
      text-transform: uppercase;
      white-space: nowrap;
    }}
    .badge-pass, .badge-improved, .badge-accepted {{ color: #91f5e0; background: var(--teal-soft); }}
    .badge-fail, .badge-regressed, .badge-rejected {{ color: #ffabb0; background: var(--red-soft); }}
    .badge-warn, .badge-incomplete, .badge-semantic_invalid, .badge-schema_invalid {{ color: #ffda8d; background: var(--amber-soft); }}
    .badge-not_available, .badge-not_verified, .badge-not_supplied, .badge-simulated_offline,
    .badge-configuration_error, .badge-transport_error, .badge-rate_limited,
    .badge-unchanged, .badge-mixed, .badge-insufficient_evidence {{ color: #b7d5ff; background: var(--blue-soft); }}
    .metric-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
    .metric {{ min-height: 138px; padding: 18px; border: 1px solid var(--line); border-radius: var(--radius); background: var(--navy-900); }}
    .metric-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; }}
    .metric-value {{ margin-top: 10px; font-size: 27px; font-weight: 780; overflow-wrap: anywhere; }}
    .metric-detail {{ color: var(--muted); font-size: 12px; margin-top: 8px; }}
    .comparison-bar {{ margin-top: 16px; height: 8px; background: #192d46; border-radius: 4px; overflow: hidden; }}
    .comparison-fill {{ height: 100%; width: var(--metric-width, 0%); background: var(--teal); }}
    .two-column {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px; }}
    .panel {{ border: 1px solid var(--line); border-radius: var(--radius); background: var(--navy-900); padding: 20px; min-width: 0; }}
    .panel h3 {{ margin: 0 0 16px; font-size: 16px; }}
    .detail-grid {{ display: grid; grid-template-columns: minmax(130px, 0.35fr) minmax(0, 1fr); gap: 10px 18px; }}
    .detail-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; }}
    .detail-value {{ color: var(--ink); overflow-wrap: anywhere; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; }}
    .stack {{ display: grid; gap: 10px; }}
    .list-item {{ padding: 14px 0; border-top: 1px solid var(--line); }}
    .list-item:first-child {{ border-top: 0; padding-top: 0; }}
    .list-id {{ color: var(--blue); overflow-wrap: anywhere; margin-bottom: 5px; }}
    .list-copy {{ color: #d5e0eb; }}
    .checks {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }}
    .check {{ display: grid; grid-template-columns: auto 1fr; gap: 11px; padding: 14px; border: 1px solid var(--line); border-radius: var(--radius); background: var(--navy-900); }}
    .check-copy strong {{ display: block; margin-bottom: 3px; }}
    .check-copy span {{ color: var(--muted); font-size: 12px; }}
    .link-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .artifact-link {{ color: var(--blue); border-bottom: 1px solid #436991; text-decoration: none; padding: 5px 0; margin-right: 14px; }}
    .artifact-link:hover {{ color: var(--ink); }}
    .human-panel {{ border: 1px solid #9b7737; border-left: 4px solid var(--amber); background: #161b25; padding: 24px; border-radius: var(--radius); }}
    .human-panel h2 {{ margin: 0 0 8px; font-size: 23px; }}
    .human-panel p {{ color: #d7dee8; max-width: 850px; }}
    .decision-actions {{ display: flex; flex-wrap: wrap; gap: 9px; margin-top: 20px; }}
    .decision-button {{ min-height: 40px; border: 1px solid #45617d; border-radius: var(--radius); color: var(--ink); background: var(--navy-800); padding: 8px 14px; cursor: pointer; }}
    .decision-button:hover {{ border-color: var(--teal); }}
    .decision-button[data-action="Accept for Experiment"] {{ background: var(--teal-soft); border-color: #2a8077; }}
    .decision-state {{ min-height: 24px; margin-top: 12px; color: var(--amber); }}
    .empty {{ color: var(--muted); font-style: italic; }}
    @media (max-width: 1050px) {{
      .app-shell {{ grid-template-columns: 220px minmax(0, 1fr); }}
      .metric-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .two-column {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 720px) {{
      .app-shell {{ display: block; }}
      .sidebar {{ position: static; width: 100%; height: auto; padding: 18px; border-right: 0; border-bottom: 1px solid var(--line); }}
      .domain-switch {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .sidebar-footer {{ display: none; }}
      .hero {{ padding: 30px 20px 26px; }}
      .content {{ padding: 18px 20px 42px; }}
      .metric-grid, .checks {{ grid-template-columns: 1fr; }}
      .detail-grid {{ grid-template-columns: 1fr; gap: 4px; }}
      .section-header {{ align-items: start; flex-direction: column; }}
    }}
  </style>
</head>
<body>
  <div class="app-shell">
    <aside class="sidebar">
      <div class="brand-mark">
        <div class="brand-icon" aria-hidden="true">SM</div>
        <div><div class="brand-name">Scientific Method</div><div class="brand-kicker">Research Lab</div></div>
      </div>
      <nav aria-label="Forecasting domain">
        <div class="nav-label">Forecasting domain</div>
        <div class="domain-switch" id="domain-switch"></div>
      </nav>
      <div class="sidebar-footer">Offline evidence dashboard<br>No network connection required</div>
    </aside>
    <main class="main">
      <header class="hero">
        <div class="eyebrow">Controlled evidence, accountable decisions</div>
        <h1>The Scientific Method for AI</h1>
        <p class="subtitle">The world changes. Most prediction models don&rsquo;t.</p>
        <p class="hero-note">Deterministic evidence establishes the trusted comparison. GPT-5.6 may rank only prevalidated controlled experiments; semantic validation and human review remain authoritative.</p>
      </header>
      <div class="content">
        <section class="section" aria-labelledby="comparison-heading">
          <div class="section-header"><div><h2 class="section-title" id="comparison-heading">Executive comparison</h2><p class="section-note" id="comparison-note"></p></div><span id="classification-badge" class="badge"></span></div>
          <div class="metric-grid" id="metrics"></div>
        </section>
        <section class="section" aria-labelledby="change-heading">
          <div class="section-header"><div><h2 class="section-title" id="change-heading">Exact model change</h2><p class="section-note">One documented model variable changed between versions.</p></div></div>
          <div class="panel"><div class="detail-grid" id="model-change"></div></div>
        </section>
        <section class="section" aria-labelledby="recommendation-heading">
          <div class="section-header"><div><h2 class="section-title" id="recommendation-heading">Recommendation comparison</h2><p class="section-note">Trusted fallback beside the bounded GPT-5.6 outcome.</p></div></div>
          <div class="two-column"><article class="panel" id="deterministic-panel"></article><article class="panel" id="openai-panel"></article></div>
        </section>
        <section class="section" aria-labelledby="integrity-heading">
          <div class="section-header"><div><h2 class="section-title" id="integrity-heading">Integrity</h2><p class="section-note">Only checks performed or recorded by the trusted pipeline are marked pass or fail.</p></div></div>
          <div class="checks" id="integrity-checks"></div>
        </section>
        <section class="section" aria-labelledby="evidence-heading">
          <div class="section-header"><div><h2 class="section-title" id="evidence-heading">Evidence and limitations</h2><p class="section-note">Readable trusted references paired with opaque identifiers.</p></div></div>
          <div class="two-column"><article class="panel"><h3>Evidence</h3><div id="evidence-list"></div></article><article class="panel"><h3>Limitations</h3><div id="limitation-list"></div></article></div>
        </section>
        <section class="section" aria-labelledby="artifacts-heading">
          <div class="section-header"><div><h2 class="section-title" id="artifacts-heading">Source artifacts</h2><p class="section-note">Canonical files generated beside this dashboard.</p></div></div>
          <div class="link-row" id="artifact-links"></div>
        </section>
        <section class="section">
          <div class="human-panel"><span class="badge badge-warn">Decision gate</span><h2>Human Review Required</h2><p id="human-statement"></p><div class="decision-actions" id="decision-actions"></div><div class="decision-state" id="decision-state" role="status" aria-live="polite"></div></div>
        </section>
      </div>
    </main>
  </div>
  <script id="dashboard-data" type="application/json">{data_json}</script>
  <script>
    "use strict";
    const dashboard = JSON.parse(document.getElementById("dashboard-data").textContent);
    let activeKey = dashboard.domains[0].key;
    const byId = (id) => document.getElementById(id);
    const node = (tag, text, className) => {{
      const element = document.createElement(tag);
      if (text !== undefined && text !== null) element.textContent = String(text);
      if (className) element.className = className;
      return element;
    }};
    const replace = (target, children) => target.replaceChildren(...children);
    const available = (value) => value !== null && value !== undefined;
    const humanize = (value) => String(value).replaceAll("_", " ");
    const metric = (value) => available(value)
      ? Number(value).toLocaleString(undefined, {{ maximumFractionDigits: 6 }})
      : "Not available";
    const classificationLabel = (value) => ({{
      improved: "Improved",
      regressed: "Declined",
      unchanged: "Remained unchanged",
      mixed: "Inconclusive",
      insufficient_evidence: "Inconclusive",
    }}[value] || humanize(value));
    function addDetails(target, pairs) {{
      const children = [];
      for (const [label, value, mono] of pairs) {{
        children.push(node("div", label, "detail-label"));
        children.push(node("div", available(value) ? value : "Not available", `detail-value${{mono ? " mono" : ""}}`));
      }}
      replace(target, children);
    }}
    function metricCard(label, value, detail, width) {{
      const card = node("article", null, "metric");
      card.append(node("div", label, "metric-label"), node("div", value, "metric-value"), node("div", detail, "metric-detail"));
      if (available(width)) {{
        const bar = node("div", null, "comparison-bar");
        const fill = node("div", null, "comparison-fill");
        fill.style.setProperty("--metric-width", `${{Math.max(0, Math.min(100, Number(width) * 100))}}%`);
        bar.append(fill);
        card.append(bar);
      }}
      return card;
    }}
    function renderList(target, items, emptyText) {{
      if (!items.length) {{ replace(target, [node("div", emptyText, "empty")]); return; }}
      replace(target, items.map((item) => {{
        const row = node("div", null, "list-item");
        row.append(node("div", item.id, "list-id mono"), node("div", item.text, "list-copy"));
        return row;
      }}));
    }}
    function renderRecommendation(domain) {{
      const deterministic = byId("deterministic-panel");
      const d = domain.deterministic;
      deterministic.replaceChildren(node("h3", "Deterministic recommendation"));
      const dBadge = node("span", d.comparison_classification, `badge badge-${{d.comparison_classification}}`);
      deterministic.append(dBadge, node("h3", d.title), node("p", d.hypothesis, "list-copy"));
      const dDetails = node("div", null, "detail-grid");
      addDetails(dDetails, [["Selected candidate", d.candidate_id, true], ["Recommendation status", d.status], ["Evidence basis", d.evidence_basis], ["Material limitations", d.limitation_count], ["Recommendation ID", d.recommendation_id, true]]);
      deterministic.append(dDetails);

      const panel = byId("openai-panel");
      const o = domain.openai;
      panel.replaceChildren(node("h3", "GPT-5.6 recommendation"));
      panel.append(node("span", humanize(o.status), `badge badge-${{o.status}}`));
      if (o.accepted) {{
        const details = node("div", null, "detail-grid");
        addDetails(details, [["Configured model", o.configured_model, true], ["Selected candidate", o.candidate_id, true], ["Comparison", o.agreement ? "Agreement" : "Disagreement"], ["Trusted recommendation ID", o.recommendation_id, true]]);
        panel.append(details);
        for (const [label, values] of [[o.evidence_label, o.evidence_ids], [o.limitation_label, o.limitation_ids]]) {{
          panel.append(node("div", label, "detail-label"), node("div", values.length ? values.join(", ") : "Not available", "detail-value mono"));
        }}
        panel.append(
          node("div", "Selection reason codes", "detail-label"),
          node("div", o.reason_codes_message || (o.reason_codes.length ? o.reason_codes.join(", ") : "Not available"), "detail-value mono"),
        );
      }} else {{
        panel.append(node("p", "No trusted GPT-5.6 recommendation was published. The deterministic fallback remains available.", "list-copy"));
        if (o.configured_model) {{
          const details = node("div", null, "detail-grid");
          addDetails(details, [["Configured model", o.configured_model, true]]);
          panel.append(details);
        }}
        if (o.diagnostics.length) {{
          const details = node("div", null, "detail-grid");
          addDetails(details, o.diagnostics.map((item) => [humanize(item.field), item.value, true]));
          panel.append(details);
        }} else {{
          panel.append(node("p", "No bounded diagnostics were supplied.", "empty"));
        }}
      }}
    }}
    function render(domain) {{
      document.querySelectorAll(".domain-button").forEach((button) => button.setAttribute("aria-selected", String(button.dataset.key === domain.key)));
      byId("comparison-note").textContent = `${{domain.comparison.model_name}} \u00b7 ${{domain.comparison.baseline_version}} to ${{domain.comparison.candidate_version}} \u00b7 ${{domain.comparison.shared_evaluated}} shared events`;
      const badge = byId("classification-badge");
      badge.className = `badge badge-${{domain.comparison.classification}}`;
      badge.textContent = classificationLabel(domain.comparison.classification);
      replace(byId("metrics"), [
        metricCard("Baseline evaluated", domain.comparison.baseline_evaluated, `${{domain.comparison.model_name}} ${{domain.comparison.baseline_version}}`, null),
        metricCard("Candidate evaluated", domain.comparison.candidate_evaluated, `${{domain.comparison.model_name}} ${{domain.comparison.candidate_version}}`, null),
        metricCard(humanize(domain.comparison.primary_metric), metric(domain.comparison.primary_candidate), `Baseline ${{metric(domain.comparison.primary_baseline)}} \u00b7 change ${{metric(domain.comparison.primary_change)}}`, domain.comparison.primary_candidate),
        metricCard(domain.comparison.secondary_metric ? humanize(domain.comparison.secondary_metric) : "Secondary metric", metric(domain.comparison.secondary_candidate), domain.comparison.secondary_metric ? `Baseline ${{metric(domain.comparison.secondary_baseline)}}` : "Not available in trusted report", null),
      ]);
      addDetails(byId("model-change"), [["Changed variable", domain.model_change.variable, true], ["Baseline value", domain.model_change.baseline_value], ["Candidate value", domain.model_change.candidate_value], ["Controlled change", domain.model_change.description], ["Change ID", domain.model_change.change_id, true], ["Experiment candidate", domain.model_change.candidate_id, true]]);
      renderRecommendation(domain);
      replace(byId("integrity-checks"), domain.integrity.map((check) => {{
        const item = node("div", null, "check");
        const checkLabel = check.status === "not_available"
          ? "N/A"
          : check.status === "not_verified" ? "Not verified" : check.status;
        item.append(node("span", checkLabel, `badge badge-${{check.status}}`));
        const copy = node("div", null, "check-copy");
        copy.append(node("strong", check.label), node("span", check.detail));
        item.append(copy);
        return item;
      }}));
      renderList(byId("evidence-list"), domain.evidence, "No trusted evidence available.");
      renderList(byId("limitation-list"), domain.limitations, "No material limitations recorded.");
      replace(byId("artifact-links"), domain.artifacts.length ? domain.artifacts.map((artifact) => {{
        const link = node("a", artifact.label, "artifact-link mono");
        link.href = artifact.href;
        return link;
      }}) : [node("span", "No artifact paths supplied.", "empty")]);
      byId("human-statement").textContent = domain.human_control.statement;
      byId("decision-state").textContent = "";
    }}
    const domainButtons = dashboard.domains.map((domain) => {{
      const button = node("button", domain.label, "domain-button");
      button.type = "button";
      button.dataset.key = domain.key;
      button.setAttribute("aria-selected", String(domain.key === activeKey));
      button.addEventListener("click", () => {{ activeKey = domain.key; render(domain); }});
      return button;
    }});
    replace(byId("domain-switch"), domainButtons);
    const actions = ["Accept for Experiment", "Modify", "Defer", "Reject"].map((action) => {{
      const button = node("button", action, "decision-button");
      button.type = "button";
      button.dataset.action = action;
      button.addEventListener("click", () => {{ byId("decision-state").textContent = `Local demonstration state: ${{action}}. No files or artifacts were changed.`; }});
      return button;
    }});
    replace(byId("decision-actions"), actions);
    render(dashboard.domains[0]);
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
