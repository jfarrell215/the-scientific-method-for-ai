from __future__ import annotations

import csv
import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from research_lab.exceptions import (
    ConflictingOutcomeError,
    ConflictingPredictionError,
    DuplicateOutcomeError,
    DuplicatePredictionError,
    IngestionError,
    MatchingError,
    UnsupportedPredictionTypeError,
    UnsupportedSchemaVersionError,
    ValidationError,
)
from research_lab.ingestion import ingest_outcomes_csv, ingest_predictions_csv
from research_lab.matching import match_predictions_to_outcomes
from research_lab.serialization import canonical_outcome_record_json
from research_lab.validation import validate_outcome_record, validate_prediction_record


PREDICTION_HEADERS = [
    "schema_version",
    "prediction_id",
    "event_id",
    "model_name",
    "model_version",
    "prediction_timestamp",
    "prediction_type",
    "predicted_value",
    "metadata",
]
OUTCOME_HEADERS = [
    "schema_version",
    "outcome_id",
    "event_id",
    "actual_value",
    "outcome_timestamp",
    "metadata",
]


class ResearchLabIngestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_valid_prediction_and_outcome_csv(self) -> None:
        predictions_path = self._csv(
            "predictions.csv",
            PREDICTION_HEADERS,
            [self._prediction(metadata='{"nested":{"b":2,"a":1}}')],
        )
        outcomes_path = self._csv(
            "outcomes.csv",
            OUTCOME_HEADERS,
            [self._outcome_row(metadata='{"synthetic":true}')],
        )

        predictions = ingest_predictions_csv(predictions_path)
        outcomes = ingest_outcomes_csv(outcomes_path)

        self.assertEqual(predictions.source_filename, "predictions.csv")
        self.assertEqual(predictions.records[0].metadata["nested"]["a"], 1)
        self.assertEqual(outcomes.records[0].actual_value, True)

    def test_missing_required_header_fails_with_header_row(self) -> None:
        path = self._csv(
            "predictions.csv",
            PREDICTION_HEADERS[:-2] + ["metadata"],
            [self._prediction()[:-2] + [""]],
        )

        with self.assertRaisesRegex(IngestionError, r"predictions\.csv: row 1:.*missing"):
            ingest_predictions_csv(path)

    def test_duplicate_header_fails_closed(self) -> None:
        headers = list(PREDICTION_HEADERS)
        headers[-1] = "prediction_id"
        path = self._csv("predictions.csv", headers, [self._prediction()])

        with self.assertRaisesRegex(IngestionError, r"row 1: duplicate headers"):
            ingest_predictions_csv(path)

    def test_unknown_header_policy_rejects_ambiguous_columns(self) -> None:
        path = self._csv(
            "predictions.csv",
            PREDICTION_HEADERS + ["league"],
            [self._prediction() + ["example"]],
        )

        with self.assertRaisesRegex(IngestionError, r"Store extra context in metadata"):
            ingest_predictions_csv(path)

    def test_malformed_row_length_is_never_skipped(self) -> None:
        path = self._csv(
            "predictions.csv",
            PREDICTION_HEADERS,
            [self._prediction()[:-1]],
        )

        with self.assertRaisesRegex(IngestionError, r"row 2: expected 9 columns"):
            ingest_predictions_csv(path)

    def test_malformed_csv_reports_physical_row(self) -> None:
        path = self.root / "predictions.csv"
        path.write_text(
            ",".join(PREDICTION_HEADERS) + "\n" + '1.0,"unterminated\n',
            encoding="utf-8",
        )

        with self.assertRaisesRegex(IngestionError, r"row 2: malformed CSV"):
            ingest_predictions_csv(path)

    def test_invalid_utf8_reports_physical_row(self) -> None:
        path = self.root / "predictions.csv"
        path.write_bytes((",".join(PREDICTION_HEADERS) + "\n").encode() + b"1.0,\xff")

        with self.assertRaisesRegex(IngestionError, r"row 2: invalid UTF-8"):
            ingest_predictions_csv(path)

    def test_invalid_timestamp_reports_source_and_row(self) -> None:
        row = self._prediction()
        row[5] = "not-a-timestamp"
        path = self._csv("predictions.csv", PREDICTION_HEADERS, [row])

        with self.assertRaisesRegex(IngestionError, r"predictions\.csv: row 2:"):
            ingest_predictions_csv(path)

    def test_unsupported_schema_preserves_dedicated_exception_and_row(self) -> None:
        row = self._prediction()
        row[0] = "99.0"
        path = self._csv("predictions.csv", PREDICTION_HEADERS, [row])

        with self.assertRaisesRegex(
            UnsupportedSchemaVersionError,
            r"predictions\.csv: row 2: Unsupported schema_version",
        ):
            ingest_predictions_csv(path)

    def test_unsupported_prediction_type_preserves_dedicated_exception(self) -> None:
        row = self._prediction()
        row[6] = "ranking"
        row[7] = "first"
        path = self._csv("predictions.csv", PREDICTION_HEADERS, [row])

        with self.assertRaisesRegex(UnsupportedPredictionTypeError, r"row 2:"):
            ingest_predictions_csv(path)

    def test_malformed_metadata_json_fails_closed(self) -> None:
        path = self._csv(
            "predictions.csv",
            PREDICTION_HEADERS,
            [self._prediction(metadata='{"broken":')],
        )

        with self.assertRaisesRegex(IngestionError, r"row 2:"):
            ingest_predictions_csv(path)

    def test_duplicate_prediction_id_raises_dedicated_exception(self) -> None:
        row = self._prediction()
        path = self._csv("predictions.csv", PREDICTION_HEADERS, [row, row])

        with self.assertRaises(DuplicatePredictionError):
            ingest_predictions_csv(path)

    def test_conflicting_prediction_id_raises_dedicated_exception(self) -> None:
        first = self._prediction()
        second = self._prediction()
        second[2] = "event-002"
        path = self._csv("predictions.csv", PREDICTION_HEADERS, [first, second])

        with self.assertRaises(ConflictingPredictionError):
            ingest_predictions_csv(path)

    def test_duplicate_outcome_id_raises_dedicated_exception(self) -> None:
        row = self._outcome_row()
        path = self._csv("outcomes.csv", OUTCOME_HEADERS, [row, row])

        with self.assertRaises(DuplicateOutcomeError):
            ingest_outcomes_csv(path)

    def test_equivalent_repeated_event_is_an_explicit_duplicate_error(self) -> None:
        first = self._outcome_row()
        second = self._outcome_row(outcome_id="outcome-002")
        path = self._csv("outcomes.csv", OUTCOME_HEADERS, [first, second])

        with self.assertRaises(DuplicateOutcomeError):
            ingest_outcomes_csv(path)

    def test_conflicting_outcomes_for_event_fail_closed(self) -> None:
        first = self._outcome_row()
        second = self._outcome_row(outcome_id="outcome-002", actual_value="false")
        path = self._csv("outcomes.csv", OUTCOME_HEADERS, [first, second])

        with self.assertRaises(ConflictingOutcomeError):
            ingest_outcomes_csv(path)

    def test_outcome_record_is_immutable_and_copies_nested_metadata(self) -> None:
        nested = {"tags": ["synthetic"], "context": {"priority": 1}}
        record = validate_outcome_record(
            {
                "schema_version": "1.0",
                "outcome_id": "outcome-001",
                "event_id": "event-001",
                "actual_value": True,
                "outcome_timestamp": "2026-01-01T12:00:00Z",
                "metadata": nested,
            }
        )
        nested["tags"].append("changed")
        nested["context"]["priority"] = 2

        self.assertEqual(record.metadata["tags"], ("synthetic",))
        self.assertEqual(record.metadata["context"]["priority"], 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            record.actual_value = False
        with self.assertRaises(TypeError):
            record.metadata["new"] = "value"

    def test_outcome_canonical_serialization_is_stable(self) -> None:
        first = validate_outcome_record(
            {
                "schema_version": "1.0",
                "outcome_id": "outcome-001",
                "event_id": "event-001",
                "actual_value": 2,
                "outcome_timestamp": "2026-01-01T07:00:00-05:00",
                "metadata": {"b": 2, "a": [1, {"z": None, "y": True}]},
            }
        )
        second = validate_outcome_record(
            {
                "schema_version": "1.0",
                "outcome_id": "outcome-001",
                "event_id": "event-001",
                "actual_value": 2.0,
                "outcome_timestamp": "2026-01-01T12:00:00Z",
                "metadata": {"a": [1, {"y": True, "z": None}], "b": 2},
            }
        )

        self.assertEqual(
            canonical_outcome_record_json(first),
            canonical_outcome_record_json(second),
        )

    def test_boolean_outcome_is_rejected_for_numeric_prediction(self) -> None:
        prediction_row = self._prediction()
        prediction_row[6] = "numeric"
        prediction_row[7] = "1.0"
        predictions = ingest_predictions_csv(
            self._csv("predictions.csv", PREDICTION_HEADERS, [prediction_row])
        )
        outcomes = ingest_outcomes_csv(
            self._csv(
                "outcomes.csv",
                OUTCOME_HEADERS,
                [self._outcome_row(actual_value="true")],
            )
        )

        with self.assertRaisesRegex(MatchingError, r"incompatible"):
            match_predictions_to_outcomes(predictions, outcomes)

    def test_python_boolean_is_not_accepted_as_numeric(self) -> None:
        with self.assertRaisesRegex(ValidationError, r"finite number"):
            validate_prediction_record(
                {
                    "schema_version": "1.0",
                    "prediction_id": "prediction-001",
                    "event_id": "event-001",
                    "model_name": "model",
                    "model_version": "v1",
                    "prediction_timestamp": "2026-01-01T10:00:00Z",
                    "prediction_type": "numeric",
                    "predicted_value": True,
                }
            )

    def test_json_quoted_classification_scalars_remain_string_labels(self) -> None:
        for label in ("0", "1", "true", "false"):
            with self.subTest(label=label):
                prediction_row = self._prediction()
                prediction_row[6] = "classification"
                prediction_row[7] = label
                predictions = ingest_predictions_csv(
                    self._csv(
                        "predictions.csv",
                        PREDICTION_HEADERS,
                        [prediction_row],
                    )
                )
                outcomes = ingest_outcomes_csv(
                    self._csv(
                        "outcomes.csv",
                        OUTCOME_HEADERS,
                        [self._outcome_row(actual_value=json.dumps(label))],
                    )
                )

                self.assertIsInstance(outcomes.records[0].actual_value, str)
                self.assertEqual(outcomes.records[0].actual_value, label)
                matched = match_predictions_to_outcomes(predictions, outcomes)
                self.assertEqual(matched.evaluated_predictions[0].actual_value, label)

    def test_unquoted_json_scalars_do_not_become_classification_labels(self) -> None:
        for scalar in ("0", "1", "true", "false"):
            with self.subTest(scalar=scalar):
                prediction_row = self._prediction()
                prediction_row[6] = "classification"
                prediction_row[7] = scalar
                predictions = ingest_predictions_csv(
                    self._csv(
                        "predictions.csv",
                        PREDICTION_HEADERS,
                        [prediction_row],
                    )
                )
                outcomes = ingest_outcomes_csv(
                    self._csv(
                        "outcomes.csv",
                        OUTCOME_HEADERS,
                        [self._outcome_row(actual_value=scalar)],
                    )
                )

                self.assertNotIsInstance(outcomes.records[0].actual_value, str)
                with self.assertRaisesRegex(MatchingError, r"incompatible"):
                    match_predictions_to_outcomes(predictions, outcomes)

    def _csv(self, name: str, headers: list[str], rows: list[list[str]]) -> Path:
        path = self.root / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(headers)
            writer.writerows(rows)
        return path

    @staticmethod
    def _prediction(*, metadata: str = "") -> list[str]:
        return [
            "1.0",
            "prediction-001",
            "event-001",
            "model",
            "v1",
            "2026-01-01T10:00:00Z",
            "binary",
            "true",
            metadata,
        ]

    @staticmethod
    def _outcome_row(
        *,
        outcome_id: str = "outcome-001",
        actual_value: str = "true",
        metadata: str = "",
    ) -> list[str]:
        return [
            "1.0",
            outcome_id,
            "event-001",
            actual_value,
            "2026-01-01T12:00:00Z",
            metadata,
        ]


if __name__ == "__main__":
    unittest.main()
