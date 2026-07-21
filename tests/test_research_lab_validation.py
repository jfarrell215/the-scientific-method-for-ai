import unittest
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

from research_lab.exceptions import (
    ResearchLabError,
    UnsupportedPredictionTypeError,
    UnsupportedSchemaVersionError,
    ValidationError,
)
from research_lab.schemas import PredictionRecord
from research_lab.serialization import (
    canonical_experiment_record_json,
    canonical_prediction_record_json,
)
from research_lab.validation import (
    ResearchLabValidationError,
    validate_experiment_record,
    validate_prediction_record,
)


PREDICTED_AT = "2026-07-01T12:00:00Z"
OUTCOME_AT = "2026-07-02T12:00:00Z"


def prediction(**overrides):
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
        "metadata": {"source": "unit-test"},
    }
    record.update(overrides)
    return record


def experiment(**overrides):
    record = {
        "schema_version": "1.0",
        "experiment_id": "experiment-1",
        "model_name": "generic-model",
        "previous_version": "v1",
        "new_version": "v2",
        "created_at": PREDICTED_AT,
        "objective": "Improve holdout accuracy.",
        "variables_changed": ["feature_weight"],
        "hypothesis": "The new feature weight improves accuracy.",
        "before_metrics": {"accuracy": 0.5},
        "after_metrics": {"accuracy": 0.75},
        "outcome": "completed",
        "conclusion": "Accuracy improved on the holdout set.",
        "ai_suggested": True,
        "human_decision": "approved",
        "human_decision_reason": "Evidence was deterministic and reviewable.",
    }
    record.update(overrides)
    return record


class ResearchLabValidationTests(unittest.TestCase):
    def test_prediction_validation_returns_typed_record_and_preserves_metadata(self):
        record = validate_prediction_record(
            prediction(metadata={"prediction_id": "metadata-cannot-replace", "league": "sample"})
        )

        self.assertIsInstance(record, PredictionRecord)
        self.assertEqual(record.prediction_id, "prediction-1")
        self.assertEqual(record.prediction_timestamp.tzinfo, UTC)
        self.assertEqual(record.metadata["prediction_id"], "metadata-cannot-replace")
        self.assertEqual(record.metadata["league"], "sample")

    def test_metadata_does_not_fill_required_fields(self):
        data = prediction(metadata={"prediction_id": "metadata-only"})
        del data["prediction_id"]

        with self.assertRaisesRegex(ResearchLabValidationError, "prediction_id"):
            validate_prediction_record(data)

    def test_unsupported_prediction_type_is_rejected(self):
        with self.assertRaisesRegex(
            UnsupportedPredictionTypeError,
            "Unsupported prediction_type",
        ) as caught:
            validate_prediction_record(prediction(prediction_type="sports_total"))
        self.assertIsInstance(caught.exception, ValidationError)
        self.assertIsInstance(caught.exception, ResearchLabError)

    def test_unsupported_schema_version_is_rejected(self):
        with self.assertRaisesRegex(
            UnsupportedSchemaVersionError,
            "Unsupported schema_version",
        ):
            validate_prediction_record(prediction(schema_version="9.9"))

        with self.assertRaisesRegex(
            UnsupportedSchemaVersionError,
            "Unsupported schema_version",
        ):
            validate_experiment_record(experiment(schema_version="9.9"))

    def test_missing_schema_version_is_rejected(self):
        data = prediction()
        del data["schema_version"]

        with self.assertRaisesRegex(UnsupportedSchemaVersionError, "schema_version"):
            validate_prediction_record(data)

    def test_invalid_timestamp_is_rejected(self):
        for timestamp in ["2026-07-01 12:00:00", "not-a-time", " 2026-07-01T12:00:00Z"]:
            with self.subTest(timestamp=timestamp):
                with self.assertRaises(ResearchLabValidationError):
                    validate_prediction_record(
                        prediction(prediction_timestamp=timestamp)
                    )

    def test_actual_value_requires_outcome_timestamp(self):
        with self.assertRaisesRegex(ResearchLabValidationError, "outcome_timestamp"):
            validate_prediction_record(prediction(outcome_timestamp=None))

    def test_numeric_prediction_rejects_string_numbers(self):
        with self.assertRaisesRegex(ResearchLabValidationError, "predicted_value"):
            validate_prediction_record(
                prediction(
                    prediction_type="numeric",
                    predicted_value="1.25",
                    actual_value=1.0,
                )
            )

    def test_probability_prediction_requires_valid_probability(self):
        for probability in [None, -0.1, 1.1, "0.7"]:
            with self.subTest(probability=probability):
                with self.assertRaises(ResearchLabValidationError):
                    validate_prediction_record(
                        prediction(
                            prediction_type="probability",
                            predicted_value=True,
                            actual_value=False,
                            predicted_probability=probability,
                        )
                    )

    def test_non_finite_prediction_values_raise_validation_error(self):
        for value in [float("nan"), float("inf"), float("-inf")]:
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    validate_prediction_record(
                        prediction(
                            prediction_type="numeric",
                            predicted_value=value,
                            actual_value=1.0,
                        )
                    )

    def test_non_finite_metadata_values_raise_validation_error(self):
        for value in [float("nan"), float("inf"), float("-inf")]:
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    validate_prediction_record(
                        prediction(metadata={"non_finite": value})
                    )

    def test_extreme_prediction_integer_is_normalized_to_validation_error(self):
        with self.assertRaises(ValidationError) as caught:
            validate_prediction_record(
                prediction(
                    prediction_type="numeric",
                    predicted_value=10**1000,
                    actual_value=1.0,
                )
            )

        self.assertIsInstance(caught.exception.__cause__, OverflowError)

    def test_extreme_metric_integer_is_normalized_to_validation_error(self):
        with self.assertRaises(ValidationError) as caught:
            validate_experiment_record(
                experiment(before_metrics={"extreme": 10**1000})
            )

        self.assertIsInstance(caught.exception.__cause__, ValidationError)
        self.assertIsInstance(caught.exception.__cause__.__cause__, OverflowError)

    def test_extreme_metadata_integer_serialization_uses_validation_error(self):
        with self.assertRaises(ValidationError) as caught:
            canonical_prediction_record_json(
                prediction(metadata={"extreme": 10**10000})
            )

        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_experiment_validation_returns_typed_record(self):
        record = validate_experiment_record(experiment())

        self.assertEqual(record.schema_version, "1.0")
        self.assertEqual(record.experiment_id, "experiment-1")
        self.assertEqual(record.variables_changed, ("feature_weight",))
        self.assertEqual(record.before_metrics["accuracy"], 0.5)
        self.assertTrue(record.ai_suggested)

    def test_prediction_record_is_immutable_and_copies_nested_metadata(self):
        metadata = {
            "league": "sample",
            "nested": {"source": "initial"},
            "tags": ["alpha"],
        }
        record = validate_prediction_record(prediction(metadata=metadata))

        with self.assertRaises(FrozenInstanceError):
            record.prediction_id = "changed"
        metadata["league"] = "changed"
        metadata["nested"]["source"] = "changed"
        metadata["tags"].append("beta")

        self.assertEqual(record.metadata["league"], "sample")
        self.assertEqual(record.metadata["nested"]["source"], "initial")
        self.assertEqual(record.metadata["tags"], ("alpha",))
        with self.assertRaises(TypeError):
            record.metadata["league"] = "changed"
        with self.assertRaises(TypeError):
            record.metadata["nested"]["source"] = "changed"

    def test_experiment_record_is_immutable_and_copies_nested_inputs(self):
        variables_changed = ["feature_weight"]
        before_metrics = {"accuracy": 0.5}
        after_metrics = {"accuracy": 0.75}
        record = validate_experiment_record(
            experiment(
                variables_changed=variables_changed,
                before_metrics=before_metrics,
                after_metrics=after_metrics,
            )
        )

        variables_changed.append("late_change")
        before_metrics["accuracy"] = 0.1
        after_metrics["loss"] = 10.0

        self.assertEqual(record.variables_changed, ("feature_weight",))
        self.assertEqual(record.before_metrics["accuracy"], 0.5)
        self.assertNotIn("loss", record.after_metrics)
        with self.assertRaises(FrozenInstanceError):
            record.objective = "changed"
        with self.assertRaises(AttributeError):
            record.variables_changed.append("late_change")
        with self.assertRaises(TypeError):
            record.before_metrics["accuracy"] = 0.1

    def test_canonical_serialization_is_deterministic(self):
        first = experiment(
            created_at="2026-07-01T12:00:00Z",
            before_metrics={"z_metric": 2, "a_metric": 1},
        )
        second = experiment(
            created_at="2026-07-01T08:00:00-04:00",
            before_metrics={"a_metric": 1, "z_metric": 2},
        )

        serialized = canonical_experiment_record_json(first)

        self.assertEqual(serialized, canonical_experiment_record_json(second))
        self.assertTrue(serialized.startswith('{"schema_version":"1.0"'))
        self.assertIn('"created_at":"2026-07-01T12:00:00Z"', serialized)
        self.assertIn('"before_metrics":{"a_metric":1.0,"z_metric":2.0}', serialized)
        self.assertNotIn(": ", serialized)

    def test_experiment_rejects_incomplete_human_decision(self):
        with self.assertRaisesRegex(ResearchLabValidationError, "human_decision_reason"):
            validate_experiment_record(experiment(human_decision_reason=""))

    def test_experiment_rejects_non_boolean_ai_suggested(self):
        with self.assertRaisesRegex(ResearchLabValidationError, "ai_suggested"):
            validate_experiment_record(experiment(ai_suggested="true"))


class ResearchLabDataclassValidationTests(unittest.TestCase):
    def test_dataclass_instances_are_revalidated(self):
        record = PredictionRecord(
            prediction_id="prediction-2",
            model_name="generic-model",
            model_version="v1",
            prediction_timestamp=datetime(2026, 7, 1, 12, 0, tzinfo=UTC),
            event_id="event-2",
            prediction_type="binary",
            predicted_value=True,
            actual_value=False,
            outcome_timestamp=datetime(2026, 7, 2, 12, 0, tzinfo=UTC),
        )

        validated = validate_prediction_record(record)

        self.assertEqual(validated.schema_version, "1.0")
        self.assertEqual(validated.prediction_id, "prediction-2")
        self.assertFalse(validated.actual_value)


if __name__ == "__main__":
    unittest.main()
