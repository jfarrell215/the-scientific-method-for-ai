from __future__ import annotations

import unittest

from research_lab.exceptions import ConflictingOutcomeError, MatchingError
from research_lab.matching import match_predictions_to_outcomes
from research_lab.validation import validate_outcome_record, validate_prediction_record


class ResearchLabMatchingTests(unittest.TestCase):
    def test_preserves_evaluated_pending_and_orphan_records(self) -> None:
        evaluated = self._prediction("p1", "e1")
        pending = self._prediction("p2", "e2")
        matching_outcome = self._make_outcome("o1", "e1", True)
        orphan_outcome = self._make_outcome("o3", "e3", False)

        result = match_predictions_to_outcomes(
            [pending, evaluated],
            [orphan_outcome, matching_outcome],
        )

        self.assertEqual([record.prediction_id for record in result.evaluated_predictions], ["p1"])
        self.assertEqual([record.prediction_id for record in result.pending_predictions], ["p2"])
        self.assertEqual([record.outcome_id for record in result.orphan_outcomes], ["o3"])
        self.assertEqual(result.match_count, 1)
        self.assertEqual(result.pending_count, 1)
        self.assertEqual(result.orphan_count, 1)
        self.assertEqual(len(result.integrity_warnings), 2)

    def test_one_outcome_evaluates_multiple_model_versions(self) -> None:
        predictions = [
            self._prediction("p-v1", "e1", version="v1"),
            self._prediction("p-v2", "e1", version="v2"),
        ]

        result = match_predictions_to_outcomes(
            predictions,
            [self._make_outcome("o1", "e1", True)],
        )

        self.assertEqual(result.match_count, 2)
        self.assertEqual(len(result.matched_outcomes), 1)
        self.assertTrue(all(record.actual_value is True for record in result.evaluated_predictions))

    def test_matching_is_order_independent(self) -> None:
        predictions = [
            self._prediction("p2", "e2"),
            self._prediction("p1", "e1"),
        ]
        outcomes = [
            self._make_outcome("o2", "e2", False),
            self._make_outcome("o1", "e1", True),
        ]

        forward = match_predictions_to_outcomes(predictions, outcomes)
        reversed_result = match_predictions_to_outcomes(
            reversed(predictions),
            reversed(outcomes),
        )

        self.assertEqual(forward, reversed_result)

    def test_incompatible_actual_value_fails_closed(self) -> None:
        with self.assertRaisesRegex(MatchingError, r"incompatible"):
            match_predictions_to_outcomes(
                [self._prediction("p1", "e1")],
                [self._make_outcome("o1", "e1", "late")],
            )

    def test_conflicting_outcomes_fail_closed(self) -> None:
        with self.assertRaises(ConflictingOutcomeError):
            match_predictions_to_outcomes(
                [self._prediction("p1", "e1")],
                [
                    self._make_outcome("o1", "e1", True),
                    self._make_outcome("o2", "e1", False),
                ],
            )

    def test_outcome_cannot_predate_prediction(self) -> None:
        outcome = validate_outcome_record(
            {
                "schema_version": "1.0",
                "outcome_id": "o1",
                "event_id": "e1",
                "actual_value": True,
                "outcome_timestamp": "2026-01-01T09:00:00Z",
            }
        )

        with self.assertRaisesRegex(MatchingError, r"predates"):
            match_predictions_to_outcomes([self._prediction("p1", "e1")], [outcome])

    @staticmethod
    def _prediction(prediction_id: str, event_id: str, *, version: str = "v1"):
        return validate_prediction_record(
            {
                "schema_version": "1.0",
                "prediction_id": prediction_id,
                "event_id": event_id,
                "model_name": "model",
                "model_version": version,
                "prediction_timestamp": "2026-01-01T10:00:00Z",
                "prediction_type": "binary",
                "predicted_value": True,
            }
        )

    @staticmethod
    def _make_outcome(outcome_id: str, event_id: str, actual_value: object):
        return validate_outcome_record(
            {
                "schema_version": "1.0",
                "outcome_id": outcome_id,
                "event_id": event_id,
                "actual_value": actual_value,
                "outcome_timestamp": "2026-01-01T12:00:00Z",
            }
        )


if __name__ == "__main__":
    unittest.main()
