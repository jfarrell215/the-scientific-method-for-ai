from __future__ import annotations

import dataclasses
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from datetime import timedelta
from pathlib import Path

from research_lab.analysis_schemas import OutcomeDataset, PredictionDataset
from research_lab.assistant_schemas import HumanDecision
from research_lab.assistant_serialization import (
    canonical_human_decision_json,
    canonical_recommendation_input_json,
    canonical_recommendation_json,
)
from research_lab.demo import main, run_demo, run_grounded_demo
from research_lab.exceptions import OutputError, ValidationError
from research_lab.reporting import run_research_analysis
from research_lab.serialization import (
    _derive_research_report_id,
    canonical_research_report_json,
)
from research_lab.validation import validate_outcome_record, validate_prediction_record


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ROOT = REPOSITORY_ROOT / "sample_data"


class ResearchLabReportDemoTests(unittest.TestCase):
    def test_delivery_grounded_recommendation_completes(self) -> None:
        result = run_grounded_demo("delivery", stream=io.StringIO())

        self.assertEqual(result.recommendation.recommendation_status, "proposed")
        self.assertEqual(result.recommendation.provider, "deterministic_fallback")
        self.assertTrue(result.recommendation.requires_human_review)
        self.assertEqual(
            result.version_change.variables_changed,
            ("feature:traffic_condition",),
        )

    def test_soccer_grounded_recommendation_uses_generic_engine(self) -> None:
        result = run_grounded_demo("soccer", stream=io.StringIO())

        self.assertEqual(result.recommendation.recommendation_status, "proposed")
        self.assertEqual(
            result.version_change.variables_changed,
            ("feature:lineup_availability",),
        )
        self.assertTrue(result.recommendation.requires_human_review)

    def test_delivery_demo_completes_and_writes_canonical_json(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "delivery-report.json"
            stream = io.StringIO()

            report = run_demo("delivery", output_path=output_path, stream=stream)

            self.assertEqual(report.shared_event_comparison.classification, "improved")
            self.assertEqual(report.matching_summary.pending_predictions, 1)
            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                canonical_research_report_json(report) + "\n",
            )
            self.assertIn("The Scientific Method for AI", stream.getvalue())

    def test_soccer_demo_completes_with_same_generic_engine(self) -> None:
        report = run_demo("soccer", stream=io.StringIO())

        self.assertEqual(report.shared_event_comparison.classification, "improved")
        self.assertEqual(report.matching_summary.pending_predictions, 1)
        self.assertEqual(report.matching_summary.orphan_outcomes, 1)

    def test_report_is_deeply_immutable(self) -> None:
        report = run_demo("delivery", stream=io.StringIO())

        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.report_id = "changed"
        with self.assertRaises(TypeError):
            report.baseline_evaluation.metrics["accuracy"] = 0.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.prediction_dataset.total_records = 0

    def test_canonical_report_is_stable_for_identical_logical_inputs(self) -> None:
        first = run_demo("delivery", stream=io.StringIO())
        second = run_demo("delivery", stream=io.StringIO())

        self.assertEqual(first, second)
        self.assertEqual(
            canonical_research_report_json(first),
            canonical_research_report_json(second),
        )
        parsed = json.loads(canonical_research_report_json(first))
        self.assertEqual(list(parsed)[:4], [
            "schema_version",
            "report_id",
            "generated_timestamp",
            "integrity_status",
        ])

    def test_report_rejects_unsupported_schema_version(self) -> None:
        report = run_demo("delivery", stream=io.StringIO())

        with self.assertRaisesRegex(ValidationError, r"Unsupported schema_version"):
            dataclasses.replace(report, schema_version="99.0")

    def test_report_rejects_mutable_nested_section(self) -> None:
        report = run_demo("delivery", stream=io.StringIO())

        with self.assertRaisesRegex(ValidationError, r"prediction_dataset"):
            dataclasses.replace(report, prediction_dataset={})

    def test_report_rejects_top_level_evaluation_that_differs_from_comparison(self) -> None:
        report = run_demo("delivery", stream=io.StringIO())

        with self.assertRaisesRegex(ValidationError, r"Top-level baseline_evaluation"):
            dataclasses.replace(
                report,
                baseline_evaluation=report.candidate_evaluation,
            )

    def test_report_rejects_candidate_evaluation_that_differs_from_comparison(self) -> None:
        report = run_demo("delivery", stream=io.StringIO())

        with self.assertRaisesRegex(ValidationError, r"Top-level candidate_evaluation"):
            dataclasses.replace(
                report,
                candidate_evaluation=report.baseline_evaluation,
            )

    def test_valid_status_rejects_warnings(self) -> None:
        report = run_demo("delivery", stream=io.StringIO())

        with self.assertRaisesRegex(ValidationError, r"valid.*requires no warnings"):
            dataclasses.replace(report, integrity_status="valid")

    def test_valid_with_warnings_status_requires_warning(self) -> None:
        report = self._coherent_report()

        with self.assertRaisesRegex(ValidationError, r"requires at least one warning"):
            dataclasses.replace(report, integrity_status="valid_with_warnings")

    def test_matching_counts_must_reconcile_with_dataset_summaries(self) -> None:
        report = self._coherent_report()
        mismatched_summary = dataclasses.replace(
            report.matching_summary,
            total_predictions=report.matching_summary.total_predictions + 1,
            pending_predictions=report.matching_summary.pending_predictions + 1,
        )

        with self.assertRaisesRegex(ValidationError, r"prediction dataset total"):
            dataclasses.replace(report, matching_summary=mismatched_summary)

    def test_report_findings_must_equal_comparison_findings(self) -> None:
        report = self._coherent_report()

        with self.assertRaisesRegex(ValidationError, r"deterministic_findings"):
            dataclasses.replace(
                report,
                deterministic_findings=tuple(reversed(report.deterministic_findings)),
            )

    def test_invalid_report_cannot_be_serialized_or_receive_an_id(self) -> None:
        report = run_demo("delivery", stream=io.StringIO())
        invalid = dataclasses.replace(report, integrity_status="invalid")

        with self.assertRaisesRegex(ValidationError, r"cannot receive a report ID"):
            _derive_research_report_id(invalid)
        with self.assertRaisesRegex(ValidationError, r"cannot receive a report ID"):
            canonical_research_report_json(invalid)

    def test_mismatched_report_id_cannot_be_serialized(self) -> None:
        report = self._coherent_report()
        mismatched = dataclasses.replace(
            report,
            report_id="report-000000000000000000000000",
        )

        with self.assertRaisesRegex(ValidationError, r"does not match"):
            canonical_research_report_json(mismatched)

    def test_reordered_prediction_and_outcome_inputs_produce_identical_reports(self) -> None:
        first = self._coherent_report()
        second = self._coherent_report(reverse_inputs=True)

        self.assertEqual(first, second)
        self.assertEqual(first.report_id, second.report_id)
        self.assertEqual(
            canonical_research_report_json(first),
            canonical_research_report_json(second),
        )

    def test_modified_sample_input_changes_report_even_when_metrics_do_not(self) -> None:
        baseline = run_demo("delivery", stream=io.StringIO())
        with tempfile.TemporaryDirectory() as temporary_directory:
            copied_root = Path(temporary_directory) / "sample_data"
            shutil.copytree(SAMPLE_ROOT, copied_root)
            predictions_path = copied_root / "delivery" / "predictions.csv"
            original = predictions_path.read_text(encoding="utf-8")
            predictions_path.write_text(
                original.replace(",0.71,", ",0.72,", 1),
                encoding="utf-8",
            )

            modified = run_demo(
                "delivery",
                sample_root=copied_root,
                stream=io.StringIO(),
            )

        self.assertEqual(
            baseline.shared_event_comparison.metric_changes,
            modified.shared_event_comparison.metric_changes,
        )
        self.assertNotEqual(
            baseline.prediction_dataset.content_hash,
            modified.prediction_dataset.content_hash,
        )
        self.assertNotEqual(baseline.report_id, modified.report_id)

    def test_invalid_demo_input_returns_nonzero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            copied_root = Path(temporary_directory) / "sample_data"
            shutil.copytree(SAMPLE_ROOT, copied_root)
            predictions_path = copied_root / "delivery" / "predictions.csv"
            predictions_path.write_text("schema_version,prediction_id\n", encoding="utf-8")
            stderr = io.StringIO()

            exit_code = main(
                ["--dataset", "delivery"],
                sample_root=copied_root,
                stdout=io.StringIO(),
                stderr=stderr,
            )

        self.assertEqual(exit_code, 1)
        self.assertIn("Research Lab error:", stderr.getvalue())

    def test_existing_output_without_overwrite_fails_and_preserves_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "report.json"
            sentinel = b"existing sentinel\r\n\x00"
            output_path.write_bytes(sentinel)
            stdout = io.StringIO()
            stderr = io.StringIO()

            exit_code = main(
                ["--dataset", "delivery", "--output", str(output_path)],
                stdout=stdout,
                stderr=stderr,
            )

            self.assertEqual(exit_code, 1)
            self.assertEqual(output_path.read_bytes(), sentinel)
            self.assertEqual(stdout.getvalue(), "")
            self.assertIn("use --overwrite", stderr.getvalue())

    def test_explicit_overwrite_replaces_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "report.json"
            output_path.write_text("sentinel", encoding="utf-8")
            stdout = io.StringIO()

            exit_code = main(
                [
                    "--dataset",
                    "delivery",
                    "--output",
                    str(output_path),
                    "--overwrite",
                ],
                stdout=stdout,
                stderr=io.StringIO(),
            )

            self.assertEqual(exit_code, 0)
            self.assertNotEqual(output_path.read_text(encoding="utf-8"), "sentinel")
            self.assertEqual(
                json.loads(output_path.read_text(encoding="utf-8"))["report_id"],
                run_demo("delivery", stream=io.StringIO()).report_id,
            )
            self.assertIn("Canonical report:", stdout.getvalue())

    def test_directory_output_path_fails_without_success_message(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            stdout = io.StringIO()
            stderr = io.StringIO()

            exit_code = main(
                ["--dataset", "delivery", "--output", temporary_directory],
                stdout=stdout,
                stderr=stderr,
            )

            self.assertEqual(exit_code, 1)
            self.assertEqual(stdout.getvalue(), "")
            self.assertIn("is a directory", stderr.getvalue())

    def test_subprocess_succeeds_outside_repository_when_importable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            environment = dict(os.environ)
            environment["PYTHONPATH"] = str(REPOSITORY_ROOT)
            environment["PYTHONDONTWRITEBYTECODE"] = "1"
            completed = subprocess.run(
                [sys.executable, "-m", "research_lab.demo", "--dataset", "delivery"],
                cwd=temporary_directory,
                env=environment,
                text=True,
                capture_output=True,
                check=False,
            )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("The Scientific Method for AI", completed.stdout)
        self.assertEqual(completed.stderr, "")

    def test_all_three_canonical_artifacts_can_be_written(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            bundle = root / "artifacts"

            result = run_grounded_demo(
                "delivery",
                output_dir=bundle,
                stream=io.StringIO(),
            )

            self.assertEqual(
                (bundle / "research_report.json").read_text(encoding="utf-8"),
                canonical_research_report_json(result.research_report) + "\n",
            )
            self.assertEqual(
                (bundle / "recommendation_input.json").read_text(encoding="utf-8"),
                canonical_recommendation_input_json(result.recommendation_input) + "\n",
            )
            self.assertEqual(
                (bundle / "recommendation.json").read_text(encoding="utf-8"),
                canonical_recommendation_json(result.recommendation) + "\n",
            )

    def test_mid_publication_failure_leaves_no_final_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            bundle = root / "artifacts"
            writes = 0

            def fail_after_first(destination, content):
                nonlocal writes
                writes += 1
                if writes == 2:
                    raise OSError("injected write failure")
                destination.write_text(content, encoding="utf-8")

            with mock.patch(
                "research_lab.demo._write_bundle_file",
                side_effect=fail_after_first,
            ):
                with self.assertRaisesRegex(OutputError, r"artifact bundle"):
                    run_grounded_demo(
                        "delivery",
                        output_dir=bundle,
                        stream=io.StringIO(),
                    )

            self.assertFalse(bundle.exists())
            self.assertEqual(list(root.glob(".artifacts.tmp-*")), [])

    def test_bundle_overwrite_policy_preserves_then_replaces(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            bundle = Path(temporary_directory) / "artifacts"
            bundle.mkdir()
            sentinel = bundle / "sentinel.txt"
            sentinel.write_text("keep", encoding="utf-8")

            with self.assertRaisesRegex(OutputError, r"use --overwrite"):
                run_grounded_demo(
                    "delivery",
                    output_dir=bundle,
                    stream=io.StringIO(),
                )
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

            run_grounded_demo(
                "delivery",
                output_dir=bundle,
                overwrite=True,
                stream=io.StringIO(),
            )

            self.assertFalse(sentinel.exists())
            self.assertEqual(
                sorted(path.name for path in bundle.iterdir()),
                [
                    "recommendation.json",
                    "recommendation_input.json",
                    "research_report.json",
                ],
            )
            self.assertEqual(list(bundle.parent.glob(".artifacts.backup-*")), [])
            self.assertEqual(list(bundle.parent.glob(".artifacts.tmp-*")), [])

    def test_publish_failure_restores_previous_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            bundle = root / "artifacts"
            bundle.mkdir()
            sentinel = bundle / "sentinel.txt"
            sentinel.write_text("previous-valid-bundle", encoding="utf-8")
            stream = io.StringIO()
            original_replace = os.replace
            calls = 0

            def fail_publish(source, destination):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("injected publish failure")
                return original_replace(source, destination)

            with mock.patch("research_lab.demo.os.replace", side_effect=fail_publish):
                with self.assertRaisesRegex(OutputError, r"previous bundle restored"):
                    run_grounded_demo(
                        "delivery",
                        output_dir=bundle,
                        overwrite=True,
                        stream=stream,
                    )

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "previous-valid-bundle")
            self.assertEqual(list(root.glob(".artifacts.backup-*")), [])
            self.assertEqual(list(root.glob(".artifacts.tmp-*")), [])
            self.assertEqual(stream.getvalue(), "")

    def test_publish_and_rollback_failure_preserves_recoverable_backup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            bundle = root / "artifacts"
            bundle.mkdir()
            (bundle / "sentinel.txt").write_text(
                "previous-valid-bundle",
                encoding="utf-8",
            )
            stream = io.StringIO()
            original_replace = os.replace
            calls = 0

            def fail_publish_and_rollback(source, destination):
                nonlocal calls
                calls += 1
                if calls in {2, 3}:
                    raise OSError(f"injected replace failure {calls}")
                return original_replace(source, destination)

            with mock.patch(
                "research_lab.demo.os.replace",
                side_effect=fail_publish_and_rollback,
            ):
                with self.assertRaisesRegex(
                    OutputError,
                    r"previous valid bundle is preserved at",
                ) as raised:
                    run_grounded_demo(
                        "delivery",
                        output_dir=bundle,
                        overwrite=True,
                        stream=stream,
                    )

            backups = list(root.glob(".artifacts.backup-*"))
            self.assertFalse(bundle.exists())
            self.assertEqual(len(backups), 1)
            self.assertEqual(
                (backups[0] / "sentinel.txt").read_text(encoding="utf-8"),
                "previous-valid-bundle",
            )
            self.assertIn(str(backups[0]), str(raised.exception))
            self.assertEqual(list(root.glob(".artifacts.tmp-*")), [])
            self.assertEqual(stream.getvalue(), "")

    def test_backup_cleanup_failure_preserves_both_valid_bundles(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            bundle = root / "artifacts"
            bundle.mkdir()
            (bundle / "sentinel.txt").write_text(
                "previous-valid-bundle",
                encoding="utf-8",
            )
            stream = io.StringIO()

            with mock.patch(
                "research_lab.demo._remove_path",
                side_effect=OSError("injected backup cleanup failure"),
            ):
                with self.assertRaisesRegex(
                    OutputError,
                    r"obsolete previous bundle.*remains at",
                ) as raised:
                    run_grounded_demo(
                        "delivery",
                        output_dir=bundle,
                        overwrite=True,
                        stream=stream,
                    )

            backups = list(root.glob(".artifacts.backup-*"))
            self.assertTrue((bundle / "research_report.json").is_file())
            self.assertEqual(len(backups), 1)
            self.assertEqual(
                (backups[0] / "sentinel.txt").read_text(encoding="utf-8"),
                "previous-valid-bundle",
            )
            self.assertIn(str(backups[0]), str(raised.exception))
            self.assertEqual(stream.getvalue(), "")

    def test_optional_human_decision_is_published_in_bundle(self) -> None:
        baseline = run_grounded_demo("delivery", stream=io.StringIO())
        decision = HumanDecision(
            decision_id="decision-demo-accepted",
            recommendation_id=baseline.recommendation.recommendation_id,
            decided_at=baseline.recommendation.generated_at + timedelta(minutes=1),
            decision="accepted",
            modified_experiment=None,
            reason="Approved for a controlled synthetic demonstration.",
            decided_by="demo-reviewer",
            metadata={"synthetic": True},
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            bundle = Path(temporary_directory) / "artifacts"
            run_grounded_demo(
                "delivery",
                output_dir=bundle,
                human_decision=decision,
                stream=io.StringIO(),
            )

            self.assertEqual(
                (bundle / "human_decision.json").read_text(encoding="utf-8"),
                canonical_human_decision_json(decision) + "\n",
            )

    def test_artifact_preflight_preserves_all_outputs_on_existing_path_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            report_path = root / "report.json"
            recommendation_path = root / "recommendation.json"
            sentinel = b"existing recommendation sentinel"
            recommendation_path.write_bytes(sentinel)
            stdout = io.StringIO()

            exit_code = main(
                [
                    "--dataset",
                    "delivery",
                    "--output",
                    str(report_path),
                    "--recommendation-output",
                    str(recommendation_path),
                ],
                stdout=stdout,
                stderr=io.StringIO(),
            )

            self.assertEqual(exit_code, 1)
            self.assertFalse(report_path.exists())
            self.assertEqual(recommendation_path.read_bytes(), sentinel)
            self.assertEqual(stdout.getvalue(), "")

    def test_context_change_changes_package_and_recommendation(self) -> None:
        baseline = run_grounded_demo("delivery", stream=io.StringIO())
        with tempfile.TemporaryDirectory() as temporary_directory:
            copied_root = Path(temporary_directory) / "sample_data"
            shutil.copytree(SAMPLE_ROOT, copied_root)
            change_path = copied_root / "delivery" / "version_change.json"
            change_data = json.loads(change_path.read_text(encoding="utf-8"))
            change_data["risks"].append("A newly documented synthetic context risk.")
            change_path.write_text(
                json.dumps(change_data, indent=2) + "\n",
                encoding="utf-8",
            )

            modified = run_grounded_demo(
                "delivery",
                sample_root=copied_root,
                stream=io.StringIO(),
            )

        self.assertEqual(baseline.research_report, modified.research_report)
        self.assertNotEqual(
            baseline.recommendation_input.package_id,
            modified.recommendation_input.package_id,
        )
        self.assertNotEqual(
            baseline.recommendation.recommendation_id,
            modified.recommendation.recommendation_id,
        )

    def test_invalid_model_context_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            copied_root = Path(temporary_directory) / "sample_data"
            shutil.copytree(SAMPLE_ROOT, copied_root)
            context_path = copied_root / "delivery" / "model_context.json"
            contexts = json.loads(context_path.read_text(encoding="utf-8"))
            contexts[0]["feature_descriptions"]["unknown_feature"] = "Unsupported."
            context_path.write_text(
                json.dumps(contexts, indent=2) + "\n",
                encoding="utf-8",
            )
            stderr = io.StringIO()

            exit_code = main(
                ["--dataset", "delivery"],
                sample_root=copied_root,
                stdout=io.StringIO(),
                stderr=stderr,
            )

        self.assertEqual(exit_code, 1)
        self.assertIn("Unknown feature descriptions", stderr.getvalue())

    @staticmethod
    def _coherent_report(*, reverse_inputs: bool = False):
        predictions = []
        outcomes = []
        for index in range(1, 6):
            event_id = f"event-{index}"
            actual = index % 2 == 1
            outcomes.append(
                validate_outcome_record(
                    {
                        "schema_version": "1.0",
                        "outcome_id": f"outcome-{index}",
                        "event_id": event_id,
                        "actual_value": actual,
                        "outcome_timestamp": "2026-01-01T12:00:00Z",
                    }
                )
            )
            for version in ("v1", "v2"):
                predictions.append(
                    validate_prediction_record(
                        {
                            "schema_version": "1.0",
                            "prediction_id": f"{version}-{index}",
                            "event_id": event_id,
                            "model_name": "model",
                            "model_version": version,
                            "prediction_timestamp": "2026-01-01T10:00:00Z",
                            "prediction_type": "binary",
                            "predicted_value": actual,
                        }
                    )
                )
        if reverse_inputs:
            predictions.reverse()
            outcomes.reverse()
        return run_research_analysis(
            PredictionDataset("predictions.csv", tuple(predictions)),
            OutcomeDataset("outcomes.csv", tuple(outcomes)),
            model_name="model",
            baseline_version="v1",
            candidate_version="v2",
            prediction_type="binary",
        )


if __name__ == "__main__":
    unittest.main()
