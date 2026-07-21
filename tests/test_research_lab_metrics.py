import unittest

from research_lab.metrics import (
    classification_metrics,
    numeric_metrics,
    probability_metrics,
)
from research_lab.exceptions import UnsupportedPredictionTypeError, ValidationError


PREDICTED_AT = "2026-07-01T12:00:00Z"
OUTCOME_AT = "2026-07-02T12:00:00Z"


def base_prediction(**overrides):
    record = {
        "schema_version": "1.0",
        "prediction_id": "prediction-1",
        "model_name": "generic-model",
        "model_version": "v1",
        "prediction_timestamp": PREDICTED_AT,
        "event_id": "event-1",
        "prediction_type": "classification",
        "predicted_value": "yes",
        "actual_value": "yes",
        "outcome_timestamp": OUTCOME_AT,
    }
    record.update(overrides)
    return record


class ResearchLabMetricsTests(unittest.TestCase):
    def test_classification_metrics_count_correct_and_incorrect(self):
        metrics = classification_metrics(
            [
                base_prediction(prediction_id="correct", predicted_value="yes", actual_value="yes"),
                base_prediction(prediction_id="wrong", predicted_value="no", actual_value="yes"),
                base_prediction(
                    prediction_id="pending",
                    actual_value=None,
                    outcome_timestamp=None,
                ),
                base_prediction(
                    prediction_id="binary",
                    prediction_type="binary",
                    predicted_value=True,
                    actual_value=True,
                ),
            ]
        )

        self.assertEqual(metrics.total_evaluated, 3)
        self.assertEqual(metrics.correct, 2)
        self.assertEqual(metrics.incorrect, 1)
        self.assertAlmostEqual(metrics.accuracy, 2 / 3)

    def test_classification_metrics_reject_wrong_prediction_type(self):
        with self.assertRaisesRegex(
            UnsupportedPredictionTypeError,
            "classification_metrics",
        ):
            classification_metrics(
                [
                    base_prediction(
                        prediction_type="numeric",
                        predicted_value=1.0,
                        actual_value=1.25,
                    )
                ]
            )

    def test_probability_metrics_calculate_brier_score(self):
        metrics = probability_metrics(
            [
                base_prediction(
                    prediction_id="probability-1",
                    prediction_type="probability",
                    predicted_value=True,
                    predicted_probability=0.8,
                    actual_value=True,
                ),
                base_prediction(
                    prediction_id="probability-2",
                    prediction_type="probability",
                    predicted_value=True,
                    predicted_probability=0.3,
                    actual_value=False,
                ),
                base_prediction(
                    prediction_id="probability-pending",
                    prediction_type="probability",
                    predicted_value=True,
                    predicted_probability=0.4,
                    actual_value=None,
                    outcome_timestamp=None,
                ),
            ]
        )

        self.assertEqual(metrics.total_evaluated, 2)
        self.assertAlmostEqual(metrics.brier_score, ((0.8 - 1.0) ** 2 + (0.3 - 0.0) ** 2) / 2)
        self.assertAlmostEqual(metrics.average_predicted_probability, 0.55)
        self.assertAlmostEqual(metrics.observed_positive_rate, 0.5)

    def test_numeric_metrics_calculate_error_values(self):
        metrics = numeric_metrics(
            [
                base_prediction(
                    prediction_id="numeric-1",
                    prediction_type="numeric",
                    predicted_value=10.0,
                    actual_value=8.0,
                ),
                base_prediction(
                    prediction_id="numeric-2",
                    prediction_type="numeric",
                    predicted_value=2.0,
                    actual_value=5.0,
                ),
            ]
        )

        self.assertEqual(metrics.total_evaluated, 2)
        self.assertAlmostEqual(metrics.mean_absolute_error, 2.5)
        self.assertAlmostEqual(metrics.mean_squared_error, 6.5)
        self.assertAlmostEqual(metrics.root_mean_squared_error, 6.5 ** 0.5)

    def test_no_evaluated_records_return_none_for_undefined_rates(self):
        classification = classification_metrics([])
        probability = probability_metrics([])
        numeric = numeric_metrics([])

        self.assertEqual(classification.total_evaluated, 0)
        self.assertEqual(classification.correct, 0)
        self.assertEqual(classification.incorrect, 0)
        self.assertIsNone(classification.accuracy)
        self.assertEqual(probability.total_evaluated, 0)
        self.assertIsNone(probability.brier_score)
        self.assertIsNone(probability.average_predicted_probability)
        self.assertIsNone(probability.observed_positive_rate)
        self.assertEqual(numeric.total_evaluated, 0)
        self.assertIsNone(numeric.mean_absolute_error)
        self.assertIsNone(numeric.mean_squared_error)
        self.assertIsNone(numeric.root_mean_squared_error)

    def test_pending_records_follow_empty_evaluation_contract(self):
        classification = classification_metrics(
            [base_prediction(actual_value=None, outcome_timestamp=None)]
        )
        probability = probability_metrics(
            [
                base_prediction(
                    prediction_type="probability",
                    predicted_value=True,
                    predicted_probability=0.5,
                    actual_value=None,
                    outcome_timestamp=None,
                )
            ]
        )
        numeric = numeric_metrics(
            [
                base_prediction(
                    prediction_type="numeric",
                    predicted_value=10.0,
                    actual_value=None,
                    outcome_timestamp=None,
                )
            ]
        )

        self.assertEqual(classification.total_evaluated, 0)
        self.assertIsNone(classification.accuracy)
        self.assertEqual(probability.total_evaluated, 0)
        self.assertIsNone(probability.brier_score)
        self.assertEqual(numeric.total_evaluated, 0)
        self.assertIsNone(numeric.mean_absolute_error)

    def test_literal_mixed_prediction_collections_are_rejected(self):
        cases = [
            (
                classification_metrics,
                [
                    base_prediction(),
                    base_prediction(
                        prediction_id="numeric",
                        prediction_type="numeric",
                        predicted_value=1.0,
                        actual_value=1.0,
                    ),
                ],
            ),
            (
                probability_metrics,
                [
                    base_prediction(
                        prediction_id="probability",
                        prediction_type="probability",
                        predicted_value=True,
                        predicted_probability=0.7,
                        actual_value=True,
                    ),
                    base_prediction(prediction_id="classification"),
                ],
            ),
            (
                numeric_metrics,
                [
                    base_prediction(
                        prediction_id="numeric",
                        prediction_type="numeric",
                        predicted_value=1.0,
                        actual_value=1.0,
                    ),
                    base_prediction(prediction_id="classification"),
                ],
            ),
        ]

        for metric_function, records in cases:
            with self.subTest(metric_function=metric_function.__name__):
                with self.assertRaises(UnsupportedPredictionTypeError):
                    metric_function(records)

    def test_invalid_records_raise_validation_error(self):
        invalid = base_prediction()
        del invalid["schema_version"]

        with self.assertRaises(ValidationError):
            classification_metrics([invalid])

    def test_metrics_exceptions_share_common_validation_base(self):
        with self.assertRaises(ValidationError) as caught:
            probability_metrics(
                [
                    base_prediction(
                        prediction_type="numeric",
                        predicted_value=1.0,
                        actual_value=1.0,
                    )
                ]
            )

        self.assertIsInstance(caught.exception, UnsupportedPredictionTypeError)


if __name__ == "__main__":
    unittest.main()
