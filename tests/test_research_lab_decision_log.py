from __future__ import annotations

import dataclasses
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from research_lab.assistant_schemas import HumanDecision, ReplacementExperiment
from research_lab.assistant_serialization import canonical_human_decision_json
from research_lab.decision_log import (
    append_human_decision,
    read_human_decisions,
    validate_human_decision,
)
from research_lab.demo import run_grounded_demo
from research_lab.exceptions import (
    ConflictingDecisionError,
    DuplicateDecisionError,
    IntegrityError,
    RecommendationError,
    ValidationError,
)


class HumanDecisionSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.result = run_grounded_demo("delivery", stream=_NullStream())

    def test_accepted_decision(self) -> None:
        decision = self._decision("accepted")
        self.assertEqual(decision.decision, "accepted")
        self.assertIsNone(decision.modified_experiment)

    def test_rejected_decision_requires_and_preserves_reason(self) -> None:
        decision = self._decision("rejected", reason="Evidence is not sufficient for this team.")
        self.assertEqual(decision.reason, "Evidence is not sufficient for this team.")

        with self.assertRaisesRegex(ValidationError, r"requires a reason"):
            self._decision("rejected")

    def test_modified_decision_requires_replacement_experiment(self) -> None:
        decision = self._decision(
            "modified",
            reason="Narrow the permitted threshold before testing.",
            modified_experiment=self._replacement(),
        )
        self.assertIsNotNone(decision.modified_experiment)
        validate_human_decision(
            decision,
            self.result.recommendation,
            self.result.recommendation_input,
        )

        with self.assertRaisesRegex(ValidationError, r"modified_experiment"):
            self._decision("modified", reason="Missing replacement.")

    def test_deferred_decision_requires_reason(self) -> None:
        decision = self._decision("deferred", reason="Await more matched outcomes.")
        self.assertEqual(decision.decision, "deferred")

        with self.assertRaisesRegex(ValidationError, r"requires a reason"):
            self._decision("deferred")

    def test_decision_id_uses_strict_segmented_format(self) -> None:
        valid = self._decision("accepted")
        invalid_ids = (
            "decision-",
            "decision-..",
            "decision--one",
            " decision-one",
            "decision-one ",
            "decision-one/two",
            "decision-one-",
        )
        for decision_id in invalid_ids:
            with self.subTest(decision_id=decision_id):
                with self.assertRaisesRegex(ValidationError, r"decision_id"):
                    dataclasses.replace(valid, decision_id=decision_id)

    def _decision(self, decision, *, reason=None, modified_experiment=None):
        return HumanDecision(
            decision_id=f"decision-{decision}",
            recommendation_id=self.result.recommendation.recommendation_id,
            decided_at=datetime(2026, 2, 3, tzinfo=UTC),
            decision=decision,
            modified_experiment=modified_experiment,
            reason=reason,
            decided_by="researcher@example.invalid",
            metadata={"synthetic": True},
        )

    def _replacement(self):
        recommendation = self.result.recommendation
        package = self.result.recommendation_input
        return ReplacementExperiment(
            replacement_id="replacement-delivery-v3-human",
            linked_report_id=recommendation.linked_report_id,
            model_context_id=package.candidate_model_context.context_id,
            model_name=package.model_name,
            baseline_version=package.version_change.candidate_version,
            candidate_version="v3",
            objective="Evaluate a human-narrowed quality threshold.",
            hypothesis="The narrower threshold may improve documented accuracy.",
            variable_to_change="threshold:traffic_quality_minimum",
            variables_to_hold_constant=(
                "component:classification_engine",
                "feature:distance_km",
                "feature:route_category",
                "feature:scheduled_departure_hour",
                "feature:traffic_condition",
                "rule:rural_traffic_coverage",
            ),
            success_criteria=recommendation.success_criteria,
            risks=("The stricter threshold may reduce coverage.",),
        )


class HumanDecisionLogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary_directory.name) / "decisions.jsonl"
        self.result = run_grounded_demo("delivery", stream=_NullStream())
        recommendation = self.result.recommendation
        self.decision = HumanDecision(
            decision_id="decision-001",
            recommendation_id=recommendation.recommendation_id,
            decided_at=datetime(2026, 2, 3, tzinfo=UTC),
            decision="accepted",
            modified_experiment=None,
            reason="Approved for a controlled synthetic test.",
            decided_by="researcher@example.invalid",
            metadata={"synthetic": True},
        )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_append_only_round_trip(self) -> None:
        first = dataclasses.replace(
            self.decision,
            decision="deferred",
            reason="Wait for more outcomes.",
        )
        self._append(first)
        first_bytes = self.path.read_bytes()
        second = dataclasses.replace(
            self.decision,
            decision_id="decision-002",
        )
        self._append(second)

        self.assertTrue(self.path.read_bytes().startswith(first_bytes))
        self.assertEqual(read_human_decisions(self.path), [first, second])
        self.assertEqual(
            canonical_human_decision_json(read_human_decisions(self.path)[0]),
            canonical_human_decision_json(first),
        )

    def test_duplicate_decision_id_fails_closed(self) -> None:
        self._append(self.decision)

        with self.assertRaises(DuplicateDecisionError):
            self._append(self.decision)

    def test_conflicting_decision_id_fails_closed(self) -> None:
        self._append(self.decision)
        conflicting = dataclasses.replace(
            self.decision,
            decision="rejected",
            reason="Rejected after review.",
        )

        with self.assertRaises(ConflictingDecisionError):
            self._append(conflicting)

    def test_corruption_is_detected(self) -> None:
        self._append(self.decision)
        original = self.path.read_text(encoding="utf-8")
        marker = '"record_hash":"'
        index = original.index(marker) + len(marker)
        replacement = "0" if original[index] != "0" else "1"
        self.path.write_text(
            original[:index] + replacement + original[index + 1 :],
            encoding="utf-8",
        )

        with self.assertRaisesRegex(IntegrityError, r"record_hash mismatch"):
            read_human_decisions(self.path)

    def test_second_final_decision_fails_closed(self) -> None:
        self._append(self.decision)
        second = dataclasses.replace(
            self.decision,
            decision_id="decision-002",
            decision="rejected",
            reason="A second final decision is not allowed.",
        )

        with self.assertRaisesRegex(ConflictingDecisionError, r"already exists"):
            self._append(second)

    def test_decision_timestamp_cannot_precede_recommendation(self) -> None:
        too_early = dataclasses.replace(
            self.decision,
            decided_at=self.result.recommendation.generated_at.replace(year=2025),
        )

        with self.assertRaisesRegex(RecommendationError, r"cannot precede"):
            self._append(too_early)

    def test_nonexistent_recommendation_is_rejected(self) -> None:
        unknown = dataclasses.replace(
            self.decision,
            recommendation_id="recommendation-000000000000000000000000",
        )

        with self.assertRaisesRegex(RecommendationError, r"does not identify"):
            self._append(unknown)

    def test_unrelated_modified_experiment_is_rejected(self) -> None:
        schema_tests = HumanDecisionSchemaTests(methodName="test_accepted_decision")
        schema_tests.result = self.result
        replacement = dataclasses.replace(
            schema_tests._replacement(),
            linked_report_id="report-unrelated",
        )
        modified = dataclasses.replace(
            self.decision,
            decision="modified",
            modified_experiment=replacement,
            reason="Use an unrelated experiment.",
        )

        with self.assertRaisesRegex(RecommendationError, r"report lineage"):
            self._append(modified)

    def test_concurrent_final_append_allows_exactly_one(self) -> None:
        second = dataclasses.replace(
            self.decision,
            decision_id="decision-002",
            decision="rejected",
            reason="Alternative final review.",
        )

        def attempt(decision):
            try:
                self._append(decision)
                return "appended"
            except ConflictingDecisionError:
                return "conflict"

        with ThreadPoolExecutor(max_workers=2) as executor:
            outcomes = list(executor.map(attempt, (self.decision, second)))

        self.assertEqual(sorted(outcomes), ["appended", "conflict"])
        self.assertEqual(len(read_human_decisions(self.path)), 1)

    def _append(self, decision):
        return append_human_decision(
            self.path,
            decision,
            recommendation=self.result.recommendation,
            package=self.result.recommendation_input,
        )


class _NullStream:
    def write(self, value):
        return len(value)

    def flush(self):
        return None


if __name__ == "__main__":
    unittest.main()
