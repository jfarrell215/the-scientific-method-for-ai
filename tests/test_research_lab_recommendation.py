from __future__ import annotations

import dataclasses
import unittest
from datetime import UTC, datetime, timedelta

from research_lab.analysis_schemas import OutcomeDataset, PredictionDataset
from research_lab.assistant_schemas import (
    EvidenceReference,
    ExperimentCandidate,
    ModelContext,
    SuccessCriterion,
    VersionChange,
)
from research_lab.assistant_serialization import (
    canonical_prompt_payload_json,
    canonical_recommendation_input_json,
    canonical_recommendation_json,
)
from research_lab.comparison import compare_model_versions
from research_lab.demo import run_grounded_demo
from research_lab.exceptions import RecommendationError, ValidationError
from research_lab.matching import match_predictions_to_outcomes
from research_lab.openai_schemas import OPENAI_SELECTION_REASON_CODES
from research_lab.prompting import build_prompt_payload
from research_lab.recommendation import (
    build_recommendation_input,
    generate_fallback_recommendation,
    validate_recommendation_against_input,
)
from research_lab.reporting import build_research_report, run_research_analysis
from research_lab.validation import (
    validate_experiment_record,
    validate_outcome_record,
    validate_prediction_record,
)


class RecommendationInputTests(unittest.TestCase):
    def test_coherent_package_is_immutable_and_canonical(self) -> None:
        first = run_grounded_demo("delivery", stream=_NullStream()).recommendation_input
        second = run_grounded_demo("delivery", stream=_NullStream()).recommendation_input

        self.assertEqual(first, second)
        self.assertEqual(
            canonical_recommendation_input_json(first),
            canonical_recommendation_input_json(second),
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.model_name = "changed"
        with self.assertRaises(TypeError):
            first.baseline_model_context.metadata["secret"] = "value"

    def test_mismatched_models_are_rejected(self) -> None:
        package = run_grounded_demo("delivery", stream=_NullStream()).recommendation_input
        other = dataclasses.replace(
            package.baseline_model_context,
            model_name="other-model",
            context_id="context-other-v1",
        )

        with self.assertRaisesRegex(ValidationError, r"ModelContext names"):
            dataclasses.replace(package, baseline_model_context=other)

    def test_mismatched_versions_are_rejected(self) -> None:
        package = run_grounded_demo("delivery", stream=_NullStream()).recommendation_input
        other = dataclasses.replace(
            package.baseline_model_context,
            model_version="v0",
            context_id="context-delivery-v0",
        )

        with self.assertRaisesRegex(ValidationError, r"Baseline ModelContext version"):
            dataclasses.replace(package, baseline_model_context=other)

    def test_irrelevant_history_is_rejected(self) -> None:
        package = run_grounded_demo("delivery", stream=_NullStream()).recommendation_input
        irrelevant = dataclasses.replace(
            package.relevant_experiments[0],
            experiment_id="experiment-irrelevant",
            previous_version="v8",
            new_version="v9",
        )

        with self.assertRaisesRegex(ValidationError, r"irrelevant experiment"):
            dataclasses.replace(package, relevant_experiments=(irrelevant,))

    def test_history_selection_is_deterministic_for_reordered_inputs(self) -> None:
        result = run_grounded_demo("delivery", stream=_NullStream())
        first_history = result.recommendation_input.relevant_experiments[0]
        second_history = dataclasses.replace(
            first_history,
            experiment_id="experiment-delivery-v1-v2-prior",
            previous_version="v1",
            new_version="v2",
            created_at=first_history.created_at + timedelta(days=1),
        )
        arguments = self._builder_arguments(result)
        first = build_recommendation_input(
            experiment_history=(second_history, first_history),
            **arguments,
        )
        second = build_recommendation_input(
            experiment_history=(first_history, second_history),
            **arguments,
        )

        self.assertEqual(first.relevant_experiments, second.relevant_experiments)
        self.assertEqual(first.package_id, second.package_id)

    def test_context_metadata_secrets_are_rejected_before_sanitizing(self) -> None:
        result = run_grounded_demo("delivery", stream=_NullStream())
        baseline = dataclasses.replace(
            result.baseline_model_context,
            metadata={"api_key": "top-secret", "raw_source_code": "hidden"},
        )
        arguments = self._builder_arguments(result)
        arguments["baseline_context"] = baseline
        with self.assertRaisesRegex(ValidationError, r"secret-bearing field"):
            build_recommendation_input(experiment_history=(), **arguments)

    def test_empty_history_has_an_explicit_limitation(self) -> None:
        package = _binary_package(
            baseline=(True, False, True, False, True),
            candidate=(True, True, True, False, True),
            actual=(True, True, False, False, True),
            permitted=("rule:next_input_quality",),
        )

        self.assertEqual(
            package.historical_limitations,
            ("No relevant prior experiment history was supplied.",),
        )

    @staticmethod
    def _builder_arguments(result):
        return {
            "project_label": "The Scientific Method for AI: delivery",
            "baseline_context": result.baseline_model_context,
            "candidate_context": result.candidate_model_context,
            "version_change": result.version_change,
            "research_report": result.research_report,
            "developer_constraints": result.recommendation_input.developer_constraints,
            "permitted_experiment_scope": result.recommendation_input.permitted_experiment_scope,
        }


class RecommendationSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.result = run_grounded_demo("delivery", stream=_NullStream())
        self.recommendation = self.result.recommendation

    def test_valid_recommendation_has_grounded_lineage(self) -> None:
        validate_recommendation_against_input(
            self.recommendation,
            self.result.recommendation_input,
        )
        self.assertTrue(self.recommendation.requires_human_review)
        self.assertEqual(self.recommendation.provider, "deterministic_fallback")

    def test_more_than_one_primary_variable_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"exactly one"):
            dataclasses.replace(
                self.recommendation,
                variable_to_change=("feature:a", "feature:b"),
            )

    def test_missing_evidence_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"evidence"):
            dataclasses.replace(self.recommendation, evidence=())

    def test_automatic_execution_wording_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"unsupported claim or action"):
            dataclasses.replace(
                self.recommendation,
                proposed_experiment_title="Automatically deploy the model",
            )

    def test_human_review_cannot_be_false(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"always be true"):
            dataclasses.replace(self.recommendation, requires_human_review=False)

    def test_invalid_confidence_level_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"confidence_level"):
            dataclasses.replace(self.recommendation, confidence_level="certain")

    def test_unsupported_provider_and_prompt_version_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"provider"):
            dataclasses.replace(self.recommendation, provider="unknown")
        with self.assertRaisesRegex(ValidationError, r"prompt_version"):
            dataclasses.replace(self.recommendation, prompt_version="99.0")


class PromptBuilderTests(unittest.TestCase):
    def test_prompt_is_stable_and_contains_exact_behavioral_constraints(self) -> None:
        package = run_grounded_demo("delivery", stream=_NullStream()).recommendation_input
        first = build_prompt_payload(package)
        second = build_prompt_payload(package)
        encoded = canonical_prompt_payload_json(first)
        limitation_instruction = (
            "Set limitation_ids to exactly "
            "openai_draft_contract.material_limitation_ids in the supplied order: "
            "include every listed ID exactly once and include no others, regardless "
            "of the selected candidate."
        )
        limitation_description = (
            "Copy the complete openai_draft_contract.material_limitation_ids list "
            "in the supplied order; include every ID exactly once and include no "
            "additional IDs. The required set is package-wide and does not depend "
            "on the selected candidate."
        )
        evidence_order_description = (
            "Return supporting_evidence_ids in lexicographic order; local "
            "normalization remains authoritative."
        )
        reason_order_description = (
            "Return selection_reason_codes in lexicographic order; local "
            "normalization remains authoritative."
        )

        self.assertEqual(first, second)
        self.assertIn("evidence, and limitation identifiers", first.system_prompt)
        self.assertIn("Rank every eligible prevalidated candidate", first.system_prompt)
        self.assertIn(limitation_instruction, first.system_prompt)
        self.assertIn(
            "Return supporting_evidence_ids in lexicographic order.",
            first.system_prompt,
        )
        self.assertIn(
            "Return selection_reason_codes in lexicographic order.",
            first.system_prompt,
        )
        self.assertIn("never free-form scientific conclusions", first.system_prompt)
        self.assertIn("BEGIN_UNTRUSTED_RECOMMENDATION_INPUT_JSON", first.user_prompt)
        self.assertIn("openai_draft_contract", first.user_prompt)
        self.assertNotIn("requires_human_review", encoded)
        self.assertEqual(
            first.response_schema["properties"]["schema_version"],
            {"type": "string", "const": "1.0"},
        )
        self.assertEqual(
            first.response_schema["properties"]["selection_reason_codes"]["items"],
            {
                "type": "string",
                "enum": tuple(sorted(OPENAI_SELECTION_REASON_CODES)),
            },
        )
        self.assertEqual(
            first.response_schema["properties"]["limitation_ids"]["description"],
            limitation_description,
        )
        self.assertEqual(
            first.response_schema["properties"]["supporting_evidence_ids"][
                "description"
            ],
            evidence_order_description,
        )
        self.assertEqual(
            first.response_schema["properties"]["selection_reason_codes"][
                "description"
            ],
            reason_order_description,
        )
        for property_name, property_schema in first.response_schema["properties"].items():
            with self.subTest(property_name=property_name):
                self.assertIn("type", property_schema)
                if property_schema["type"] == "array":
                    self.assertIn("type", property_schema["items"])
        self.assertNotIn("provider", first.response_schema["properties"])
        self.assertNotIn("success_criteria", first.response_schema["properties"])
        self.assertEqual(first.prompt_version, "1.0")

    def test_prompt_rejects_secret_metadata(self) -> None:
        result = run_grounded_demo("delivery", stream=_NullStream())
        baseline = dataclasses.replace(
            result.baseline_model_context,
            metadata={"api_key": "top-secret"},
        )
        arguments = RecommendationInputTests._builder_arguments(result)
        arguments["baseline_context"] = baseline
        with self.assertRaisesRegex(ValidationError, r"secret-bearing field"):
            build_recommendation_input(experiment_history=(), **arguments)


class FallbackRecommendationTests(unittest.TestCase):
    def test_improvement_with_known_limitation_proposes_one_controlled_change(self) -> None:
        recommendation = run_grounded_demo("delivery", stream=_NullStream()).recommendation

        self.assertEqual(recommendation.recommendation_status, "proposed")
        self.assertEqual(
            recommendation.variable_to_change,
            "threshold:traffic_quality_minimum",
        )
        self.assertIsInstance(recommendation.variable_to_change, str)

    def test_regression_uses_distinct_candidate_addressing_current_change(self) -> None:
        package = _binary_package(
            baseline=(True, False, True, False, True),
            candidate=(False, True, False, True, False),
            actual=(True, False, True, False, True),
            permitted=("rule:next_input_quality",),
        )
        recommendation = generate_fallback_recommendation(package)

        self.assertEqual(package.research_report.shared_event_comparison.classification, "regressed")
        self.assertEqual(recommendation.variable_to_change, "rule:next_input_quality")
        self.assertIn("ablation", recommendation.proposed_experiment_title.lower())

    def test_mixed_result_is_explicit(self) -> None:
        package = _numeric_mixed_package()
        recommendation = generate_fallback_recommendation(package)

        self.assertEqual(package.research_report.shared_event_comparison.classification, "mixed")
        self.assertIn("mixed-metric", recommendation.proposed_experiment_title.lower())

    def test_insufficient_evidence_recommends_additional_controlled_evidence(self) -> None:
        package = _binary_package(
            baseline=(True,),
            candidate=(False,),
            actual=(True,),
            permitted=("rule:outcome_collection_window",),
        )
        recommendation = generate_fallback_recommendation(package)

        self.assertEqual(
            package.research_report.shared_event_comparison.classification,
            "insufficient shared evidence",
        )
        self.assertEqual(recommendation.variable_to_change, "rule:outcome_collection_window")

    def test_insufficient_model_context_does_not_invent_a_variable(self) -> None:
        package = _binary_package(
            baseline=(True, False, True, False, True),
            candidate=(True, True, True, False, True),
            actual=(True, True, False, False, True),
            permitted=(),
        )
        recommendation = generate_fallback_recommendation(package)

        self.assertEqual(recommendation.recommendation_status, "insufficient_context")
        self.assertIsNone(recommendation.variable_to_change)
        self.assertEqual(recommendation.success_criteria, ())

    def test_fallback_recommendation_id_and_json_are_stable(self) -> None:
        package = _binary_package(
            baseline=(True, False, True, False, True),
            candidate=(True, True, True, False, True),
            actual=(True, True, False, False, True),
            permitted=("rule:next_input_quality",),
        )
        first = generate_fallback_recommendation(package)
        second = generate_fallback_recommendation(package)

        self.assertEqual(first.recommendation_id, second.recommendation_id)
        self.assertEqual(
            canonical_recommendation_json(first),
            canonical_recommendation_json(second),
        )


def _binary_package(*, baseline, candidate, actual, permitted):
    predictions = []
    outcomes = []
    for index, actual_value in enumerate(actual, start=1):
        event_id = f"event-{index}"
        outcomes.append(_outcome(index, event_id, actual_value))
        for version, values in (("v1", baseline), ("v2", candidate)):
            predictions.append(_prediction(index, event_id, version, "binary", values[index - 1]))
    report = run_research_analysis(
        PredictionDataset("predictions.csv", tuple(predictions)),
        OutcomeDataset("outcomes.csv", tuple(outcomes)),
        model_name="model",
        baseline_version="v1",
        candidate_version="v2",
        prediction_type="binary",
    )
    baseline_context, candidate_context, change = _generic_context_change(
        metric_name="accuracy",
        target=0.7,
        permitted=permitted,
    )
    return build_recommendation_input(
        project_label="Synthetic project",
        baseline_context=baseline_context,
        candidate_context=candidate_context,
        version_change=change,
        research_report=report,
        experiment_history=(),
        developer_constraints=("Keep the target fixed.",),
        permitted_experiment_scope=permitted,
    )


def _numeric_mixed_package():
    predictions = (
        _prediction(1, "event-1", "v1", "numeric", 0.0),
        _prediction(2, "event-2", "v1", "numeric", 4.0),
        _prediction(1, "event-1", "v2", "numeric", 2.0),
        _prediction(2, "event-2", "v2", "numeric", 3.0),
    )
    outcomes = (
        _outcome(1, "event-1", 0.0),
        _outcome(2, "event-2", 0.0),
    )
    prediction_dataset = PredictionDataset("predictions.csv", predictions)
    outcome_dataset = OutcomeDataset("outcomes.csv", outcomes)
    matched = match_predictions_to_outcomes(prediction_dataset, outcome_dataset)
    comparison = compare_model_versions(
        matched,
        model_name="model",
        baseline_version="v1",
        candidate_version="v2",
        prediction_type="numeric",
        minimum_shared_events=2,
    )
    report = build_research_report(
        prediction_dataset,
        outcome_dataset,
        matched,
        comparison,
    )
    baseline_context, candidate_context, change = _generic_context_change(
        metric_name="mean_absolute_error",
        target=2.0,
        permitted=("component:residual_calibration",),
    )
    return build_recommendation_input(
        project_label="Synthetic numeric project",
        baseline_context=baseline_context,
        candidate_context=candidate_context,
        version_change=change,
        research_report=report,
        experiment_history=(),
        developer_constraints=("Keep the target fixed.",),
        permitted_experiment_scope=("component:residual_calibration",),
    )


def _generic_context_change(*, metric_name, target, permitted):
    permitted = tuple(permitted)
    extra_features = tuple(
        sorted(
            reference.split(":", 1)[1]
            for reference in permitted
            if reference.startswith("feature:")
            and reference != "feature:changed_input"
        )
    )
    rules = {
        reference.split(":", 1)[1]: "Documented synthetic rule."
        for reference in permitted
        if reference.startswith("rule:")
    }
    thresholds = {
        reference.split(":", 1)[1]: 0.5
        for reference in permitted
        if reference.startswith("threshold:")
    }
    components = {
        reference.split(":", 1)[1]: "Documented synthetic component."
        for reference in permitted
        if reference.startswith("component:")
    }
    common = {
        "model_name": "model",
        "prediction_target": "synthetic target",
        "model_description": "Developer-supplied context.",
        "known_constraints": ("Keep the target fixed.",),
        "known_data_limitations": ("The synthetic sample is limited.",),
        "prohibited_inputs": ("private identity",),
        "developer_hypothesis": "One documented input may add information.",
        "created_at": datetime(2026, 1, 1, tzinfo=UTC),
    }
    baseline = ModelContext(
        context_id="context-model-v1",
        model_version="v1",
        input_features=("base_input", *extra_features),
        feature_descriptions={
            "base_input": "Baseline input.",
            **{name: "Grounded next-test input." for name in extra_features},
        },
        version_changes=(),
        rules=rules,
        thresholds=thresholds,
        components=components,
        **common,
    )
    candidate = ModelContext(
        context_id="context-model-v2",
        model_version="v2",
        input_features=("base_input", "changed_input", *extra_features),
        feature_descriptions={
            "base_input": "Baseline input.",
            "changed_input": "Controlled candidate input.",
            **{name: "Grounded next-test input." for name in extra_features},
        },
        version_changes=("feature:changed_input",),
        rules=rules,
        thresholds=thresholds,
        components=components,
        **common,
    )
    available = {
        "feature:base_input",
        "feature:changed_input",
        *(f"feature:{name}" for name in extra_features),
        *permitted,
    }
    direction = "increase" if metric_name == "accuracy" else "decrease"
    candidates = tuple(
        ExperimentCandidate(
            candidate_id=(
                "candidate-" + reference.replace(":", "-").replace("_", "-")
            ),
            variable_id=reference,
            variable_kind=reference.split(":", 1)[0],
            hypothesis="The grounded variable may improve the supported target metric.",
            evidence_refs=(
                EvidenceReference(
                    "model_context",
                    "context-model-v2",
                    relationship="defines_candidate_variable",
                    related_variable_id=reference,
                ),
                EvidenceReference(
                    "version_change",
                    "change-model-v1-v2",
                    relationship="addresses_current_change",
                    related_variable_id="feature:changed_input",
                ),
            ),
            limitation_refs=("The synthetic sample is limited.",),
            variables_to_hold_constant=tuple(sorted(available - {reference})),
            prediction_target="synthetic target",
            target_metric=metric_name,
            success_direction=direction,
            target_value=target,
            minimum_change=0.01,
            risk="The synthetic sample may remain too small.",
            priority=100 - index,
            permitted=True,
        )
        for index, reference in enumerate(permitted)
    )
    change = VersionChange(
        change_id="change-model-v1-v2",
        model_name="model",
        baseline_version="v1",
        candidate_version="v2",
        objective="Evaluate one controlled change.",
        hypothesis="The changed input may alter the target metric.",
        variables_changed=("feature:changed_input",),
        variables_held_constant=("feature:base_input",),
        implementation_summary="Only changed_input differs.",
        expected_effect="The metric may improve.",
        risks=("The synthetic sample is limited.",),
        success_criteria=(
            SuccessCriterion(
                criterion_id="metric-target",
                metric_name=metric_name,
                operator="gte" if metric_name == "accuracy" else "lte",
                target_value=target,
                evaluation_scope="shared_events",
                prediction_target="synthetic target",
                improvement_direction=direction,
            ),
        ),
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        experiment_candidates=candidates,
    )
    return baseline, candidate, change


def _prediction(index, event_id, version, prediction_type, value):
    return validate_prediction_record(
        {
            "schema_version": "1.0",
            "prediction_id": f"{version}-{index}",
            "event_id": event_id,
            "model_name": "model",
            "model_version": version,
            "prediction_timestamp": "2026-01-02T10:00:00Z",
            "prediction_type": prediction_type,
            "predicted_value": value,
        }
    )


def _outcome(index, event_id, value):
    return validate_outcome_record(
        {
            "schema_version": "1.0",
            "outcome_id": f"outcome-{index}",
            "event_id": event_id,
            "actual_value": value,
            "outcome_timestamp": "2026-01-02T12:00:00Z",
        }
    )


class _NullStream:
    def write(self, value):
        return len(value)

    def flush(self):
        return None


if __name__ == "__main__":
    unittest.main()
