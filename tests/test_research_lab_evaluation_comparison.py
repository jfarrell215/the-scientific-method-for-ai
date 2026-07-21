from __future__ import annotations

import dataclasses
import unittest

from research_lab.analysis_schemas import MatchResult
from research_lab.comparison import compare_model_versions
from research_lab.evaluation import evaluate_model_versions, evaluate_prediction_group
from research_lab.exceptions import ComparisonError, ValidationError
from research_lab.validation import validate_prediction_record


class ResearchLabEvaluationTests(unittest.TestCase):
    def test_each_supported_prediction_type_uses_distinct_metrics(self) -> None:
        cases = [
            ("binary", True, True, None, "accuracy", 1.0),
            ("classification", "late", "late", None, "accuracy", 1.0),
            ("probability", True, True, 0.8, "brier_score", 0.04),
            ("numeric", 3.0, 5.0, None, "mean_absolute_error", 2.0),
        ]
        for prediction_type, predicted, actual, probability, metric, expected in cases:
            with self.subTest(prediction_type=prediction_type):
                record = self._prediction(
                    "p1",
                    "e1",
                    "v1",
                    prediction_type,
                    predicted,
                    actual,
                    probability,
                )
                result = evaluate_prediction_group(
                    [record],
                    model_name="model",
                    model_version="v1",
                    prediction_type=prediction_type,
                )
                self.assertAlmostEqual(result.metrics[metric], expected)

    def test_versions_and_mixed_types_are_kept_separate(self) -> None:
        records = (
            self._prediction("p1", "e1", "v1", "binary", True, True),
            self._prediction("p2", "e2", "v2", "binary", False, False),
            self._prediction("p3", "e3", "v2", "numeric", 2.0, 3.0),
        )
        result = evaluate_model_versions(self._match(records))

        self.assertEqual(
            [(item.model_version, item.prediction_type) for item in result],
            [("v1", "binary"), ("v2", "binary"), ("v2", "numeric")],
        )

    def test_pending_count_is_included_but_excluded_from_metrics(self) -> None:
        evaluated = self._prediction("p1", "e1", "v1", "binary", True, True)
        pending = self._prediction("p2", "e2", "v1", "binary", False, None)

        result = evaluate_model_versions(
            MatchResult((), (pending,), (), ())
        )[0]
        combined = evaluate_prediction_group(
            [pending, evaluated],
            model_name="model",
            model_version="v1",
            prediction_type="binary",
        )

        self.assertEqual(result.total_pending, 1)
        self.assertEqual(combined.total_predictions, 2)
        self.assertEqual(combined.total_evaluated, 1)
        self.assertEqual(combined.metrics["accuracy"], 1.0)

    def test_empty_evaluation_contract_is_explicit(self) -> None:
        self.assertEqual(evaluate_model_versions(MatchResult((), (), (), ())), ())
        empty = evaluate_prediction_group(
            [],
            model_name="model",
            model_version="v1",
            prediction_type="numeric",
        )
        self.assertEqual(empty.total_predictions, 0)
        self.assertIsNone(empty.metrics["mean_absolute_error"])
        self.assertTrue(empty.warnings)

    def test_numeric_evaluation_rejects_impossible_metric_relationship(self) -> None:
        evaluation = evaluate_prediction_group(
            [self._prediction("p1", "e1", "v1", "numeric", 1.0, 0.0)],
            model_name="model",
            model_version="v1",
            prediction_type="numeric",
        )

        with self.assertRaisesRegex(ValidationError, r"MAE squared"):
            dataclasses.replace(
                evaluation,
                metrics={
                    "mean_absolute_error": 2.0,
                    "mean_squared_error": 1.0,
                    "root_mean_squared_error": 1.0,
                },
            )

    @staticmethod
    def _match(records):
        return MatchResult(tuple(records), (), (), ())

    @staticmethod
    def _prediction(
        prediction_id,
        event_id,
        version,
        prediction_type,
        predicted,
        actual,
        probability=None,
    ):
        data = {
            "schema_version": "1.0",
            "prediction_id": prediction_id,
            "event_id": event_id,
            "model_name": "model",
            "model_version": version,
            "prediction_timestamp": "2026-01-01T10:00:00Z",
            "prediction_type": prediction_type,
            "predicted_value": predicted,
            "predicted_probability": probability,
        }
        if actual is not None:
            data["actual_value"] = actual
            data["outcome_timestamp"] = "2026-01-01T12:00:00Z"
        return validate_prediction_record(data)


class ResearchLabComparisonTests(unittest.TestCase):
    def test_coherent_comparison_is_valid(self) -> None:
        comparison = self._binary_comparison(
            [True, False, True, False, True],
            [True, True, True, False, True],
            [True, True, False, False, True],
        )

        self.assertEqual(comparison.model_name, "model")
        self.assertEqual(comparison.baseline_evaluation.model_version, "v1")
        self.assertEqual(comparison.candidate_evaluation.model_version, "v2")
        self.assertEqual(comparison.shared_event_count, 5)

    def test_swapped_baseline_and_candidate_evaluations_are_rejected(self) -> None:
        comparison = self._coherent_comparison()

        with self.assertRaisesRegex(ValidationError, r"baseline_evaluation.*version"):
            dataclasses.replace(
                comparison,
                baseline_evaluation=comparison.candidate_evaluation,
                candidate_evaluation=comparison.baseline_evaluation,
            )

    def test_swapped_shared_evaluations_are_rejected(self) -> None:
        comparison = self._coherent_comparison()

        with self.assertRaisesRegex(ValidationError, r"shared_baseline_evaluation.*version"):
            dataclasses.replace(
                comparison,
                shared_baseline_evaluation=comparison.shared_candidate_evaluation,
                shared_candidate_evaluation=comparison.shared_baseline_evaluation,
            )

    def test_baseline_version_mismatch_is_rejected(self) -> None:
        comparison = self._coherent_comparison()
        mismatched = dataclasses.replace(
            comparison.baseline_evaluation,
            model_version="unexpected",
        )

        with self.assertRaisesRegex(ValidationError, r"baseline_evaluation.*version"):
            dataclasses.replace(comparison, baseline_evaluation=mismatched)

    def test_candidate_version_mismatch_is_rejected(self) -> None:
        comparison = self._coherent_comparison()
        mismatched = dataclasses.replace(
            comparison.candidate_evaluation,
            model_version="unexpected",
        )

        with self.assertRaisesRegex(ValidationError, r"candidate_evaluation.*version"):
            dataclasses.replace(comparison, candidate_evaluation=mismatched)

    def test_mismatched_model_name_is_rejected(self) -> None:
        comparison = self._coherent_comparison()
        mismatched = dataclasses.replace(
            comparison.baseline_evaluation,
            model_name="other-model",
        )

        with self.assertRaisesRegex(ValidationError, r"baseline_evaluation.*model_name"):
            dataclasses.replace(comparison, baseline_evaluation=mismatched)

    def test_mismatched_prediction_type_is_rejected(self) -> None:
        comparison = self._coherent_comparison()
        mismatched = dataclasses.replace(
            comparison.baseline_evaluation,
            prediction_type="classification",
        )

        with self.assertRaisesRegex(ValidationError, r"baseline_evaluation.*prediction_type"):
            dataclasses.replace(comparison, baseline_evaluation=mismatched)

    def test_shared_count_larger_than_evaluated_count_is_rejected(self) -> None:
        comparison = self._coherent_comparison()

        with self.assertRaisesRegex(ValidationError, r"shared baseline evaluation"):
            dataclasses.replace(comparison, shared_event_count=6)

    def test_contradictory_coverage_counts_are_rejected(self) -> None:
        comparison = self._coherent_comparison()

        with self.assertRaisesRegex(ValidationError, r"Baseline shared.*coverage"):
            dataclasses.replace(comparison, baseline_only_event_count=1)

    def test_incorrect_metric_change_is_rejected(self) -> None:
        comparison = self._coherent_comparison()

        with self.assertRaisesRegex(ValidationError, r"metric_changes"):
            dataclasses.replace(comparison, metric_changes={"accuracy": 0.123})

    def test_incorrect_absolute_metric_change_is_rejected(self) -> None:
        comparison = self._coherent_comparison()

        with self.assertRaisesRegex(ValidationError, r"absolute_metric_changes"):
            dataclasses.replace(
                comparison,
                absolute_metric_changes={"accuracy": 0.123},
            )

    def test_contradictory_classification_is_rejected(self) -> None:
        comparison = self._coherent_comparison()

        with self.assertRaisesRegex(ValidationError, r"classification contradicts"):
            dataclasses.replace(comparison, classification="regressed")

    def test_required_coverage_warning_cannot_be_omitted(self) -> None:
        comparison = self._coverage_comparison()

        with self.assertRaisesRegex(ValidationError, r"warnings must exactly reflect"):
            dataclasses.replace(comparison, warnings=())

    def test_required_evidence_limitation_cannot_be_omitted(self) -> None:
        comparison = self._binary_comparison([True], [True], [True])

        with self.assertRaisesRegex(ValidationError, r"limitations must reflect"):
            dataclasses.replace(comparison, limitations=comparison.limitations[:-1])

    def test_candidate_improvement_and_accuracy_direction(self) -> None:
        baseline = [True, False, False, False, True]
        candidate = [True, True, True, False, True]
        actual = [True, True, True, False, False]

        comparison = self._binary_comparison(baseline, candidate, actual)

        self.assertEqual(comparison.classification, "improved")
        self.assertAlmostEqual(comparison.metric_changes["accuracy"], 0.4)
        self.assertAlmostEqual(comparison.absolute_metric_changes["accuracy"], 0.4)

    def test_candidate_regression(self) -> None:
        comparison = self._binary_comparison(
            [True, True, False, False, True],
            [False, False, True, False, True],
            [True, True, False, False, False],
        )
        self.assertEqual(comparison.classification, "regressed")

    def test_unchanged_result(self) -> None:
        comparison = self._binary_comparison(
            [True, False, True, False, True],
            [True, False, True, False, True],
            [True, False, False, False, True],
        )
        self.assertEqual(comparison.classification, "unchanged")
        self.assertEqual(comparison.metric_changes["accuracy"], 0.0)

    def test_numeric_metrics_can_produce_mixed_result(self) -> None:
        records = [
            self._record("b1", "e1", "v1", "numeric", 0.0, 0.0),
            self._record("b2", "e2", "v1", "numeric", 4.0, 0.0),
            self._record("c1", "e1", "v2", "numeric", 2.0, 0.0),
            self._record("c2", "e2", "v2", "numeric", 3.0, 0.0),
        ]

        comparison = compare_model_versions(
            MatchResult(tuple(records), (), (), ()),
            model_name="model",
            baseline_version="v1",
            candidate_version="v2",
            prediction_type="numeric",
            minimum_shared_events=2,
        )

        self.assertEqual(comparison.classification, "mixed")
        self.assertGreater(comparison.metric_changes["mean_absolute_error"], 0)
        self.assertLess(comparison.metric_changes["mean_squared_error"], 0)

    def test_probability_lower_brier_score_is_improvement(self) -> None:
        records = []
        for index, actual in enumerate([True, False, True, False, True], start=1):
            event_id = f"e{index}"
            records.append(
                self._record(f"b{index}", event_id, "v1", "probability", actual, actual, 0.55)
            )
            candidate_probability = 0.85 if actual else 0.15
            records.append(
                self._record(
                    f"c{index}", event_id, "v2", "probability", actual, actual, candidate_probability
                )
            )

        comparison = compare_model_versions(
            MatchResult(tuple(records), (), (), ()),
            model_name="model",
            baseline_version="v1",
            candidate_version="v2",
            prediction_type="probability",
        )

        self.assertEqual(comparison.classification, "improved")
        self.assertLess(comparison.metric_changes["brier_score"], 0)

    def test_unequal_coverage_warning_and_shared_subset(self) -> None:
        comparison = self._coverage_comparison()

        self.assertEqual(comparison.shared_event_count, 1)
        self.assertEqual(comparison.baseline_only_event_count, 1)
        self.assertEqual(comparison.candidate_only_event_count, 2)
        self.assertEqual(comparison.candidate_evaluation.total_evaluated, 3)
        self.assertEqual(comparison.shared_candidate_evaluation.total_evaluated, 1)
        self.assertTrue(any("unequal sample sizes" in warning for warning in comparison.warnings))
        self.assertTrue(any("coverage differs" in warning for warning in comparison.warnings))
        self.assertTrue(any("not covered by candidate" in finding for finding in comparison.findings))
        self.assertTrue(any("not covered by baseline" in finding for finding in comparison.findings))

    def test_reordered_inputs_produce_stable_findings(self) -> None:
        records = self._coverage_records()
        forward = self._compare_records(records, minimum_shared_events=1)
        reordered = self._compare_records(
            list(reversed(records)),
            minimum_shared_events=1,
        )

        self.assertEqual(forward, reordered)
        self.assertEqual(forward.findings, reordered.findings)

    def test_requested_mismatched_model_name_fails_explicitly(self) -> None:
        records = self._coverage_records()

        with self.assertRaisesRegex(ComparisonError, r"No predictions found"):
            self._compare_records(records, model_name="other-model")

    def test_requested_mismatched_prediction_type_fails_explicitly(self) -> None:
        records = self._coverage_records()

        with self.assertRaisesRegex(ComparisonError, r"No predictions found"):
            self._compare_records(records, prediction_type="classification")

    def test_no_shared_events_is_insufficient_evidence(self) -> None:
        records = [
            self._record("b1", "e1", "v1", "binary", True, True),
            self._record("c1", "e2", "v2", "binary", True, True),
        ]
        comparison = compare_model_versions(
            MatchResult(tuple(records), (), (), ()),
            model_name="model",
            baseline_version="v1",
            candidate_version="v2",
            prediction_type="binary",
        )

        self.assertEqual(comparison.classification, "insufficient shared evidence")
        self.assertIsNone(comparison.metric_changes["accuracy"])

    def test_small_shared_sample_is_insufficient_evidence(self) -> None:
        comparison = self._binary_comparison([False], [True], [True])
        self.assertEqual(comparison.classification, "insufficient shared evidence")
        self.assertTrue(any("too small" in finding for finding in comparison.findings))

    def test_invalid_minimum_shared_events_uses_dedicated_exception(self) -> None:
        match_result = MatchResult(
            (
                self._record("b1", "e1", "v1", "binary", True, True),
                self._record("c1", "e1", "v2", "binary", True, True),
            ),
            (),
            (),
            (),
        )
        with self.assertRaises(ComparisonError):
            compare_model_versions(
                match_result,
                model_name="model",
                baseline_version="v1",
                candidate_version="v2",
                prediction_type="binary",
                minimum_shared_events="five",
            )

    def _binary_comparison(self, baseline, candidate, actual):
        records = []
        for index, actual_value in enumerate(actual, start=1):
            event_id = f"e{index}"
            records.extend(
                [
                    self._record(
                        f"b{index}", event_id, "v1", "binary", baseline[index - 1], actual_value
                    ),
                    self._record(
                        f"c{index}", event_id, "v2", "binary", candidate[index - 1], actual_value
                    ),
                ]
            )
        return compare_model_versions(
            MatchResult(tuple(records), (), (), ()),
            model_name="model",
            baseline_version="v1",
            candidate_version="v2",
            prediction_type="binary",
        )

    def _coherent_comparison(self):
        return self._binary_comparison(
            [True, False, True, False, True],
            [True, True, True, False, True],
            [True, True, False, False, True],
        )

    def _coverage_comparison(self):
        return self._compare_records(
            self._coverage_records(),
            minimum_shared_events=1,
        )

    def _coverage_records(self):
        return [
            self._record("b1", "shared", "v1", "binary", True, True),
            self._record("c1", "shared", "v2", "binary", True, True),
            self._record("b2", "baseline-only", "v1", "binary", False, False),
            self._record("c2", "candidate-only", "v2", "binary", False, False),
            self._record("c3", "candidate-only-2", "v2", "binary", True, True),
        ]

    @staticmethod
    def _compare_records(
        records,
        *,
        model_name="model",
        prediction_type="binary",
        minimum_shared_events=5,
    ):
        return compare_model_versions(
            MatchResult(tuple(records), (), (), ()),
            model_name=model_name,
            baseline_version="v1",
            candidate_version="v2",
            prediction_type=prediction_type,
            minimum_shared_events=minimum_shared_events,
        )

    @staticmethod
    def _record(
        prediction_id,
        event_id,
        version,
        prediction_type,
        predicted,
        actual,
        probability=None,
    ):
        return ResearchLabEvaluationTests._prediction(
            prediction_id,
            event_id,
            version,
            prediction_type,
            predicted,
            actual,
            probability,
        )


if __name__ == "__main__":
    unittest.main()
