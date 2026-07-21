from __future__ import annotations

import dataclasses
import unittest
from datetime import UTC, datetime

from research_lab.analysis_schemas import OutcomeDataset, PredictionDataset
from research_lab.assistant_schemas import (
    ContextTextChange,
    ModelContext,
    SuccessCriterion,
    VersionChange,
)
from research_lab.assistant_serialization import (
    canonical_model_context_json,
    version_change_from_dict,
    version_change_to_dict,
)
from research_lab.exceptions import (
    LinkageError,
    UnsupportedSchemaVersionError,
    ValidationError,
)
from research_lab.experiment_linkage import (
    find_linked_experiment,
    interpret_experiment_outcome,
    link_experiment_evidence,
    validate_version_change_contexts,
)
from research_lab.reporting import run_research_analysis
from research_lab.validation import (
    validate_experiment_record,
    validate_outcome_record,
    validate_prediction_record,
)


class ModelContextTests(unittest.TestCase):
    def test_valid_context_is_canonical_and_deterministic(self) -> None:
        first = self._context(features=("feature_b", "feature_a"))
        second = self._context(features=("feature_a", "feature_b"))

        self.assertEqual(first.input_features, ("feature_a", "feature_b"))
        self.assertEqual(canonical_model_context_json(first), canonical_model_context_json(second))

    def test_duplicate_features_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"duplicate"):
            self._context(features=("feature_a", "feature_a"))

    def test_unknown_feature_description_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"Unknown feature"):
            self._context(
                features=("feature_a",),
                descriptions={"feature_a": "Known.", "feature_b": "Unknown."},
            )

    def test_mutable_caller_inputs_are_copied(self) -> None:
        descriptions = {"feature_a": "Description."}
        metadata = {"nested": {"tags": ["synthetic"]}}
        context = self._context(
            features=("feature_a",),
            descriptions=descriptions,
            metadata=metadata,
        )
        descriptions["feature_a"] = "Changed."
        metadata["nested"]["tags"].append("changed")

        self.assertEqual(context.feature_descriptions["feature_a"], "Description.")
        self.assertEqual(context.metadata["nested"]["tags"], ("synthetic",))
        with self.assertRaises(TypeError):
            context.metadata["new"] = True
        with self.assertRaises(dataclasses.FrozenInstanceError):
            context.model_version = "changed"

    def test_unsupported_schema_version_fails_closed(self) -> None:
        with self.assertRaises(UnsupportedSchemaVersionError):
            dataclasses.replace(self._context(), schema_version="99.0")

    def test_version_mismatch_fails_linkage(self) -> None:
        baseline = self._context(version="v0")
        candidate = self._context(version="v2", changes=("feature:feature_a",))

        with self.assertRaisesRegex(LinkageError, r"Baseline.*version"):
            validate_version_change_contexts(baseline, candidate, self._change())

    @staticmethod
    def _context(
        *,
        version="v1",
        model="model",
        features=None,
        descriptions=None,
        changes=(),
        metadata=None,
        rules=None,
        thresholds=None,
        components=None,
        model_description="Developer-supplied model documentation.",
        known_constraints=None,
        known_data_limitations=None,
        prohibited_inputs=None,
    ):
        if features is None:
            features = (
                ("base_feature", "feature_a")
                if version == "v2"
                else ("base_feature",)
            )
        descriptions = descriptions or {item: f"Description for {item}." for item in features}
        return ModelContext(
            context_id=f"context-{model}-{version}",
            model_name=model,
            model_version=version,
            prediction_target="synthetic target",
            model_description=model_description,
            input_features=features,
            feature_descriptions=descriptions,
            version_changes=changes,
            known_constraints=(
                ("Keep the target fixed.",)
                if known_constraints is None
                else known_constraints
            ),
            known_data_limitations=(
                ("Synthetic sample is limited.",)
                if known_data_limitations is None
                else known_data_limitations
            ),
            prohibited_inputs=(
                ("private identity",)
                if prohibited_inputs is None
                else prohibited_inputs
            ),
            developer_hypothesis="One documented input may add useful information.",
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
            rules=rules or {"target_definition": "Keep the target definition fixed."},
            thresholds=thresholds or {"quality": 0.5},
            components=components or {"engine": "Synthetic evaluation engine."},
            metadata=metadata or {},
        )

    @staticmethod
    def _change(*, model="model", baseline="v1", candidate="v2", changed=("feature:feature_a",)):
        return VersionChange(
            change_id="change-v1-v2",
            model_name=model,
            baseline_version=baseline,
            candidate_version=candidate,
            objective="Evaluate one documented change.",
            hypothesis="The change may improve the target metric.",
            variables_changed=changed,
            variables_held_constant=("rule:target_definition",),
            implementation_summary="Only the documented variable changes.",
            expected_effect="The target metric may improve.",
            risks=("The sample may be limited.",),
            success_criteria=(
                SuccessCriterion(
                    criterion_id="accuracy-target",
                    metric_name="accuracy",
                    operator="gte",
                    target_value=0.7,
                    evaluation_scope="shared_events",
                    prediction_target="synthetic target",
                    improvement_direction="increase",
                ),
            ),
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
        )


class VersionChangeTests(unittest.TestCase):
    def test_valid_single_controlled_change(self) -> None:
        baseline = ModelContextTests._context(version="v1")
        candidate = ModelContextTests._context(
            version="v2",
            changes=("feature:feature_a",),
        )
        change = ModelContextTests._change()

        delta = validate_version_change_contexts(baseline, candidate, change)

        self.assertEqual(change.variables_changed, ("feature:feature_a",))
        self.assertEqual(delta.features_added, ("feature_a",))

    def test_undeclared_feature_addition_is_rejected(self) -> None:
        baseline = ModelContextTests._context(version="v1")
        candidate = ModelContextTests._context(
            version="v2",
            features=("base_feature", "feature_a", "feature_b"),
            changes=("feature:feature_a",),
        )

        with self.assertRaisesRegex(LinkageError, r"Exactly one actual primary"):
            validate_version_change_contexts(
                baseline,
                candidate,
                ModelContextTests._change(),
            )

    def test_undeclared_feature_removal_is_rejected(self) -> None:
        baseline = ModelContextTests._context(
            version="v1",
            features=("base_feature", "removed_feature"),
        )
        candidate = ModelContextTests._context(
            version="v2",
            features=("base_feature", "feature_a"),
            changes=("feature:feature_a",),
        )

        with self.assertRaisesRegex(LinkageError, r"Exactly one actual primary"):
            validate_version_change_contexts(
                baseline,
                candidate,
                ModelContextTests._change(),
            )

    def test_changed_held_constant_description_is_rejected(self) -> None:
        baseline = ModelContextTests._context(version="v1")
        candidate = ModelContextTests._context(
            version="v2",
            descriptions={
                "base_feature": "Changed held description.",
                "feature_a": "Description for feature_a.",
            },
            changes=("feature:feature_a",),
        )
        change = dataclasses.replace(
            ModelContextTests._change(),
            variables_held_constant=("feature:base_feature",),
        )

        with self.assertRaisesRegex(LinkageError, r"Exactly one actual primary"):
            validate_version_change_contexts(baseline, candidate, change)

    def test_changed_held_constant_threshold_is_rejected(self) -> None:
        baseline = ModelContextTests._context(version="v1")
        candidate = ModelContextTests._context(
            version="v2",
            changes=("feature:feature_a",),
            thresholds={"quality": 0.75},
        )
        change = dataclasses.replace(
            ModelContextTests._change(),
            variables_held_constant=("threshold:quality",),
        )

        with self.assertRaisesRegex(LinkageError, r"Exactly one actual primary"):
            validate_version_change_contexts(baseline, candidate, change)

    def test_two_primary_changes_are_rejected(self) -> None:
        baseline = ModelContextTests._context(version="v1")
        candidate = ModelContextTests._context(
            version="v2",
            features=("base_feature", "feature_a"),
            changes=("feature:feature_a",),
            rules={"target_definition": "Changed target rule."},
        )

        with self.assertRaisesRegex(LinkageError, r"Exactly one actual primary"):
            validate_version_change_contexts(
                baseline,
                candidate,
                ModelContextTests._change(),
            )

    def test_editorial_only_description_correction_is_allowed(self) -> None:
        baseline = ModelContextTests._context(
            version="v1",
            descriptions={"base_feature": "Typo in documentation."},
        )
        candidate = ModelContextTests._context(
            version="v2",
            descriptions={
                "base_feature": "Corrected documentation.",
                "feature_a": "Description for feature_a.",
            },
            changes=("feature:feature_a",),
        )
        change = dataclasses.replace(
            ModelContextTests._change(),
            editorial_only_changes=("feature_description:base_feature",),
        )

        delta = validate_version_change_contexts(baseline, candidate, change)

        self.assertEqual(delta.feature_descriptions_changed, ("base_feature",))

    def test_added_limitation_is_explicitly_classified(self) -> None:
        baseline = ModelContextTests._context(version="v1")
        candidate = ModelContextTests._context(
            version="v2",
            changes=("feature:feature_a",),
            known_data_limitations=(
                "Candidate coverage is narrower.",
                "Synthetic sample is limited.",
            ),
        )
        declaration = ContextTextChange(
            field_name="known_data_limitations",
            change_type="added",
            value="Candidate coverage is narrower.",
            classification="experimental_condition_affecting",
        )

        delta = validate_version_change_contexts(
            baseline,
            candidate,
            dataclasses.replace(
                ModelContextTests._change(),
                context_text_changes=(declaration,),
            ),
        )

        self.assertEqual(
            delta.data_limitations_added,
            ("Candidate coverage is narrower.",),
        )

    def test_removed_limitation_is_explicitly_classified(self) -> None:
        baseline = ModelContextTests._context(
            version="v1",
            known_data_limitations=(
                "Legacy labels are incomplete.",
                "Synthetic sample is limited.",
            ),
        )
        candidate = ModelContextTests._context(
            version="v2",
            changes=("feature:feature_a",),
        )
        declaration = ContextTextChange(
            field_name="known_data_limitations",
            change_type="removed",
            value="Legacy labels are incomplete.",
            classification="experimental_condition_affecting",
        )

        delta = validate_version_change_contexts(
            baseline,
            candidate,
            dataclasses.replace(
                ModelContextTests._change(),
                context_text_changes=(declaration,),
            ),
        )

        self.assertEqual(
            delta.data_limitations_removed,
            ("Legacy labels are incomplete.",),
        )

    def test_changed_constraint_is_explicitly_classified(self) -> None:
        baseline = ModelContextTests._context(version="v1")
        candidate = ModelContextTests._context(
            version="v2",
            changes=("feature:feature_a",),
            known_constraints=("Keep the documented target fixed.",),
        )
        declarations = self._context_text_changes(
            ("known_constraints", "added", "Keep the documented target fixed."),
            ("known_constraints", "removed", "Keep the target fixed."),
        )

        delta = validate_version_change_contexts(
            baseline,
            candidate,
            dataclasses.replace(
                ModelContextTests._change(),
                context_text_changes=declarations,
            ),
        )

        self.assertEqual(delta.constraints_added, ("Keep the documented target fixed.",))
        self.assertEqual(delta.constraints_removed, ("Keep the target fixed.",))

    def test_changed_prohibited_input_is_explicitly_classified(self) -> None:
        baseline = ModelContextTests._context(version="v1")
        candidate = ModelContextTests._context(
            version="v2",
            changes=("feature:feature_a",),
            prohibited_inputs=("private customer identity",),
        )
        declarations = self._context_text_changes(
            ("prohibited_inputs", "added", "private customer identity"),
            ("prohibited_inputs", "removed", "private identity"),
        )

        delta = validate_version_change_contexts(
            baseline,
            candidate,
            dataclasses.replace(
                ModelContextTests._change(),
                context_text_changes=declarations,
            ),
        )

        self.assertEqual(delta.prohibited_inputs_added, ("private customer identity",))
        self.assertEqual(delta.prohibited_inputs_removed, ("private identity",))

    def test_declared_editorial_constraint_correction_is_allowed(self) -> None:
        baseline = ModelContextTests._context(
            version="v1",
            known_constraints=("Keep the targte fixed.",),
        )
        candidate = ModelContextTests._context(
            version="v2",
            changes=("feature:feature_a",),
        )
        declarations = self._context_text_changes(
            (
                "known_constraints",
                "added",
                "Keep the target fixed.",
                "editorial_only",
            ),
            (
                "known_constraints",
                "removed",
                "Keep the targte fixed.",
                "editorial_only",
            ),
        )

        validate_version_change_contexts(
            baseline,
            candidate,
            dataclasses.replace(
                ModelContextTests._change(),
                context_text_changes=declarations,
            ),
        )

    def test_model_affecting_context_text_identifies_primary_variable(self) -> None:
        baseline = ModelContextTests._context(version="v1")
        candidate = ModelContextTests._context(
            version="v2",
            changes=("feature:feature_a",),
            known_constraints=(
                "Keep the target fixed.",
                "Apply the feature_a quality gate.",
            ),
        )
        declaration = ContextTextChange(
            field_name="known_constraints",
            change_type="added",
            value="Apply the feature_a quality gate.",
            classification="model_affecting",
            related_variable_id="feature:feature_a",
        )

        change = dataclasses.replace(
            ModelContextTests._change(),
            context_text_changes=(declaration,),
        )
        validate_version_change_contexts(
            baseline,
            candidate,
            change,
        )
        self.assertEqual(version_change_from_dict(version_change_to_dict(change)), change)

        with self.assertRaisesRegex(ValidationError, r"related primary variable"):
            dataclasses.replace(declaration, related_variable_id=None)

    def test_undeclared_limitation_change_fails_closed(self) -> None:
        baseline = ModelContextTests._context(version="v1")
        candidate = ModelContextTests._context(
            version="v2",
            changes=("feature:feature_a",),
            known_data_limitations=(
                "Candidate coverage is narrower.",
                "Synthetic sample is limited.",
            ),
        )

        with self.assertRaisesRegex(LinkageError, r"must exactly classify"):
            validate_version_change_contexts(
                baseline,
                candidate,
                ModelContextTests._change(),
            )

    @staticmethod
    def _context_text_changes(*items):
        changes = []
        for item in items:
            field_name, change_type, value, *classification = item
            changes.append(
                ContextTextChange(
                    field_name=field_name,
                    change_type=change_type,
                    value=value,
                    classification=(
                        classification[0]
                        if classification
                        else "experimental_condition_affecting"
                    ),
                )
            )
        return tuple(
            sorted(
                changes,
                key=lambda item: (
                    item.field_name,
                    item.change_type,
                    item.value,
                    item.classification,
                ),
            )
        )

    def test_same_versions_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"must differ"):
            ModelContextTests._change(candidate="v1")

    def test_changed_and_constant_overlap_is_rejected(self) -> None:
        change = ModelContextTests._change()
        with self.assertRaisesRegex(ValidationError, r"overlap"):
            dataclasses.replace(
                change,
                variables_held_constant=("feature:feature_a",),
            )

    def test_unknown_changed_feature_is_rejected_by_context_linkage(self) -> None:
        baseline = ModelContextTests._context(version="v1")
        candidate = ModelContextTests._context(version="v2", changes=())
        change = ModelContextTests._change(changed=("feature:unknown",))

        with self.assertRaisesRegex(LinkageError, r"Unknown feature"):
            validate_version_change_contexts(baseline, candidate, change)

    def test_malformed_success_criteria_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"SuccessCriterion"):
            dataclasses.replace(
                ModelContextTests._change(),
                success_criteria=({"metric_name": "accuracy"},),
            )

    def test_model_mismatch_is_rejected(self) -> None:
        baseline = ModelContextTests._context(version="v1")
        candidate = ModelContextTests._context(version="v2", changes=("feature:feature_a",))

        with self.assertRaisesRegex(LinkageError, r"model_name"):
            validate_version_change_contexts(
                baseline,
                candidate,
                ModelContextTests._change(model="other-model"),
            )


class ExperimentLinkageTests(unittest.TestCase):
    def test_coherent_linked_experiment(self) -> None:
        baseline, candidate, change, report, experiment = self._linked_evidence()
        linkage = link_experiment_evidence(baseline, candidate, change, report, experiment)

        self.assertEqual(linkage.report_id, report.report_id)
        self.assertEqual(linkage.experiment_id, experiment.experiment_id)

    def test_version_mismatch_is_rejected(self) -> None:
        baseline, candidate, change, report, experiment = self._linked_evidence()
        mismatched = dataclasses.replace(experiment, previous_version="v0")

        with self.assertRaisesRegex(LinkageError, r"previous_version"):
            link_experiment_evidence(baseline, candidate, change, report, mismatched)

    def test_metrics_mismatch_is_rejected(self) -> None:
        baseline, candidate, change, report, experiment = self._linked_evidence()
        mismatched = dataclasses.replace(
            experiment,
            after_metrics={**dict(experiment.after_metrics), "accuracy": 0.0},
        )

        with self.assertRaisesRegex(LinkageError, r"after_metrics.accuracy"):
            link_experiment_evidence(baseline, candidate, change, report, mismatched)

    def test_report_linked_id_mismatch_is_rejected(self) -> None:
        baseline, candidate, change, report, experiment = self._linked_evidence()
        mismatched = dataclasses.replace(experiment, experiment_id="experiment-other")

        with self.assertRaisesRegex(LinkageError, r"linked_experiment_id"):
            link_experiment_evidence(baseline, candidate, change, report, mismatched)

    def test_regression_cannot_claim_unsupported_success(self) -> None:
        baseline, candidate, change, report, experiment = self._linked_evidence(
            baseline_values=(True, False, True, False, True),
            candidate_values=(False, True, False, True, False),
            actual_values=(True, False, True, False, True),
        )
        successful = dataclasses.replace(
            experiment,
            outcome="succeeded",
            conclusion="The experiment succeeded.",
        )

        with self.assertRaisesRegex(LinkageError, r"outcome contradicts"):
            link_experiment_evidence(baseline, candidate, change, report, successful)

    def test_missing_referenced_experiment_is_rejected(self) -> None:
        _, _, _, report, _ = self._linked_evidence()

        with self.assertRaisesRegex(LinkageError, r"Missing referenced experiment"):
            find_linked_experiment(report, [])

    def test_future_current_experiment_is_rejected(self) -> None:
        baseline, candidate, change, report, experiment = self._linked_evidence()
        future = dataclasses.replace(
            experiment,
            created_at=report.generated_timestamp.replace(year=2027),
        )

        with self.assertRaisesRegex(LinkageError, r"cannot be later"):
            link_experiment_evidence(baseline, candidate, change, report, future)

    def test_arbitrary_outcome_words_are_not_interpreted(self) -> None:
        _, _, _, _, experiment = self._linked_evidence()

        for outcome in ("won", "accepted", "met_target"):
            with self.subTest(outcome=outcome):
                with self.assertRaisesRegex(LinkageError, r"explicit normalized"):
                    interpret_experiment_outcome(
                        dataclasses.replace(experiment, outcome=outcome)
                    )

    @staticmethod
    def _linked_evidence(
        *,
        baseline_values=(True, False, True, False, True),
        candidate_values=(True, True, True, False, True),
        actual_values=(True, True, False, False, True),
    ):
        baseline = ModelContextTests._context(version="v1")
        candidate = ModelContextTests._context(
            version="v2",
            changes=("feature:feature_a",),
        )
        change = ModelContextTests._change()
        predictions = []
        outcomes = []
        for index, actual in enumerate(actual_values, start=1):
            event_id = f"event-{index}"
            outcomes.append(
                validate_outcome_record(
                    {
                        "schema_version": "1.0",
                        "outcome_id": f"outcome-{index}",
                        "event_id": event_id,
                        "actual_value": actual,
                        "outcome_timestamp": "2026-01-02T12:00:00Z",
                    }
                )
            )
            for version, values in (("v1", baseline_values), ("v2", candidate_values)):
                predictions.append(
                    validate_prediction_record(
                        {
                            "schema_version": "1.0",
                            "prediction_id": f"{version}-{index}",
                            "event_id": event_id,
                            "model_name": "model",
                            "model_version": version,
                            "prediction_timestamp": "2026-01-02T10:00:00Z",
                            "prediction_type": "binary",
                            "predicted_value": values[index - 1],
                        }
                    )
                )
        report = run_research_analysis(
            PredictionDataset("predictions.csv", tuple(predictions)),
            OutcomeDataset("outcomes.csv", tuple(outcomes)),
            model_name="model",
            baseline_version="v1",
            candidate_version="v2",
            prediction_type="binary",
            linked_experiment_id="experiment-current",
        )
        experiment = validate_experiment_record(
            {
                "schema_version": "1.0",
                "experiment_id": "experiment-current",
                "model_name": "model",
                "previous_version": "v1",
                "new_version": "v2",
                "created_at": "2026-01-02T12:00:00Z",
                "objective": "Evaluate the linked controlled change.",
                "variables_changed": ["feature:feature_a"],
                "hypothesis": "The controlled change may improve accuracy.",
                "before_metrics": {
                    key: value
                    for key, value in report.baseline_evaluation.metrics.items()
                    if value is not None
                },
                "after_metrics": {
                    key: value
                    for key, value in report.candidate_evaluation.metrics.items()
                    if value is not None
                },
                "outcome": "succeeded",
                "conclusion": "The conclusion follows the deterministic comparison.",
                "ai_suggested": False,
                "human_decision": "accepted",
                "human_decision_reason": "Reviewed by a researcher.",
            }
        )
        return baseline, candidate, change, report, experiment


if __name__ == "__main__":
    unittest.main()
