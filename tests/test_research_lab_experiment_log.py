import json
import multiprocessing
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import research_lab._file_lock as file_lock
import research_lab.experiment_log as experiment_log_module
from research_lab._file_lock import exclusive_file_lock
from research_lab.exceptions import (
    ConflictingDuplicateError,
    DuplicateRecordError,
    IntegrityError,
    LockAcquisitionError,
    UnsupportedSchemaVersionError,
)
from research_lab.experiment_log import (
    append_experiment,
    read_experiment_history,
)
from research_lab.schemas import ExperimentRecord
from research_lab.serialization import (
    canonical_experiment_history_row_json,
    canonical_experiment_record_json,
    experiment_history_row_to_dict,
    experiment_record_hash,
)


CREATED_AT = "2026-07-01T12:00:00Z"


def experiment(**overrides):
    record = {
        "schema_version": "1.0",
        "experiment_id": "experiment-1",
        "model_name": "generic-model",
        "previous_version": "v1",
        "new_version": "v2",
        "created_at": CREATED_AT,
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


def _process_append_worker(
    path,
    record,
    role,
    first_at_append,
    release_first,
    second_lock_attempt,
    outcomes,
):
    original_append_line = experiment_log_module._append_line
    original_try_lock = file_lock._try_lock

    if role == "first":
        def held_append(history_path, line):
            first_at_append.set()
            if not release_first.wait(timeout=5.0):
                raise RuntimeError("Cross-process test did not release first append.")
            return original_append_line(history_path, line)

        experiment_log_module._append_line = held_append
    else:
        def observed_try_lock(handle):
            second_lock_attempt.set()
            return original_try_lock(handle)

        file_lock._try_lock = observed_try_lock

    try:
        append_experiment(path, record)
        outcomes.put("appended")
    except Exception as exc:
        outcomes.put(type(exc).__name__)


class ResearchLabExperimentLogTests(unittest.TestCase):
    def test_append_and_read_returns_typed_records_and_hash_envelope(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")

            appended = append_experiment(path, experiment())
            records = read_experiment_history(path)
            with open(path, "r", encoding="utf-8") as handle:
                row = json.loads(handle.readline())
            with open(path, "rb") as handle:
                encoded = handle.read()

            self.assertIsInstance(appended, ExperimentRecord)
            self.assertFalse(hasattr(appended, "record_hash"))
            self.assertEqual(len(records), 1)
            self.assertIsInstance(records[0], ExperimentRecord)
            self.assertEqual(records[0].experiment_id, "experiment-1")
            self.assertEqual(records[0].variables_changed, ("feature_weight",))
            self.assertEqual(set(row), {"record_hash", "record"})
            self.assertEqual(row["record_hash"], experiment_record_hash(row["record"]))
            self.assertNotIn("record_hash", row["record"])
            self.assertEqual(
                encoded,
                (canonical_experiment_history_row_json(experiment()) + "\n").encode(
                    "utf-8"
                ),
            )

    def test_concurrent_identical_appends_cannot_both_succeed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            first_at_append = threading.Event()
            release_first = threading.Event()
            second_lock_attempt = threading.Event()
            outcomes = []
            outcomes_lock = threading.Lock()
            original_append_line = experiment_log_module._append_line
            original_try_lock = file_lock._try_lock

            def held_append(history_path, line):
                if threading.current_thread().name == "first-appender":
                    first_at_append.set()
                    if not release_first.wait(timeout=2.0):
                        raise RuntimeError("Concurrency test did not release first append.")
                return original_append_line(history_path, line)

            def observed_try_lock(handle):
                if threading.current_thread().name == "second-appender":
                    second_lock_attempt.set()
                return original_try_lock(handle)

            def worker():
                try:
                    append_experiment(path, experiment())
                    outcome = "appended"
                except Exception as exc:
                    outcome = type(exc).__name__
                with outcomes_lock:
                    outcomes.append(outcome)

            with patch.object(
                experiment_log_module,
                "_append_line",
                side_effect=held_append,
            ), patch.object(
                file_lock,
                "_try_lock",
                side_effect=observed_try_lock,
            ):
                first = threading.Thread(target=worker, name="first-appender")
                second = threading.Thread(target=worker, name="second-appender")
                first.start()
                self.assertTrue(first_at_append.wait(timeout=2.0))
                second.start()
                self.assertTrue(second_lock_attempt.wait(timeout=2.0))
                release_first.set()
                first.join(timeout=2.0)
                second.join(timeout=2.0)

            self.assertFalse(first.is_alive())
            self.assertFalse(second.is_alive())
            self.assertCountEqual(outcomes, ["appended", "DuplicateRecordError"])
            self.assertEqual(len(read_experiment_history(path)), 1)

    def test_cross_process_identical_appends_cannot_both_succeed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            context = multiprocessing.get_context("spawn")
            first_at_append = context.Event()
            release_first = context.Event()
            second_lock_attempt = context.Event()
            outcomes = context.Queue()
            first = context.Process(
                target=_process_append_worker,
                args=(
                    path,
                    experiment(),
                    "first",
                    first_at_append,
                    release_first,
                    second_lock_attempt,
                    outcomes,
                ),
            )
            second = context.Process(
                target=_process_append_worker,
                args=(
                    path,
                    experiment(),
                    "second",
                    first_at_append,
                    release_first,
                    second_lock_attempt,
                    outcomes,
                ),
            )

            first.start()
            self.assertTrue(first_at_append.wait(timeout=5.0))
            second.start()
            self.assertTrue(second_lock_attempt.wait(timeout=5.0))
            release_first.set()
            first.join(timeout=5.0)
            second.join(timeout=5.0)

            self.assertEqual(first.exitcode, 0)
            self.assertEqual(second.exitcode, 0)
            self.assertCountEqual(
                [outcomes.get(timeout=1.0), outcomes.get(timeout=1.0)],
                ["appended", "DuplicateRecordError"],
            )
            self.assertEqual(len(read_experiment_history(path)), 1)

    def test_lock_acquisition_timeout_uses_dedicated_exception(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiments.jsonl"
            with exclusive_file_lock(path, timeout_seconds=1.0):
                with patch.object(
                    experiment_log_module,
                    "_LOCK_TIMEOUT_SECONDS",
                    0.02,
                ):
                    with self.assertRaises(LockAcquisitionError):
                        append_experiment(path, experiment())

    def test_lock_is_released_when_duplicate_check_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            append_experiment(path, experiment())

            with self.assertRaises(DuplicateRecordError):
                append_experiment(path, experiment())

            append_experiment(
                path,
                experiment(experiment_id="experiment-2", new_version="v3"),
            )
            self.assertEqual(len(read_experiment_history(path)), 2)

    def test_duplicate_experiment_id_is_rejected_without_rewriting(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            append_experiment(path, experiment())
            with open(path, "rb") as handle:
                original = handle.read()

            with self.assertRaisesRegex(DuplicateRecordError, "experiment-1"):
                append_experiment(path, experiment())

            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), original)

    def test_conflicting_duplicate_experiment_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            append_experiment(path, experiment())

            with self.assertRaisesRegex(ConflictingDuplicateError, "experiment-1"):
                append_experiment(
                    path,
                    experiment(conclusion="Different deterministic conclusion."),
                )

    def test_stable_hashes_for_identical_logical_records(self):
        first = experiment(before_metrics={"loss": 1.0, "accuracy": 0.5})
        second = experiment(before_metrics={"accuracy": 0.5, "loss": 1.0})

        self.assertEqual(experiment_record_hash(first), experiment_record_hash(second))

    def test_changed_content_changes_hash(self):
        first = experiment()
        changed = experiment(after_metrics={"accuracy": 0.76})

        self.assertNotEqual(
            experiment_record_hash(first),
            experiment_record_hash(changed),
        )

    def test_full_read_write_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            first = experiment()
            second = experiment(
                experiment_id="experiment-2",
                new_version="v3",
                conclusion="Second deterministic conclusion.",
            )

            append_experiment(path, first)
            append_experiment(path, second)
            records = read_experiment_history(path)

            self.assertEqual(len(records), 2)
            self.assertEqual(
                [canonical_experiment_record_json(record) for record in records],
                [
                    canonical_experiment_record_json(first),
                    canonical_experiment_record_json(second),
                ],
            )

    def test_invalid_stored_json_raises_integrity_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("{bad-json\n")

            with self.assertRaisesRegex(IntegrityError, "invalid JSON"):
                read_experiment_history(path)

    def test_empty_history_file_is_valid(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            with open(path, "wb"):
                pass

            self.assertEqual(read_experiment_history(path), [])

    def test_valid_json_without_trailing_newline_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(canonical_experiment_history_row_json(experiment()))

            with self.assertRaisesRegex(IntegrityError, "unterminated JSONL row"):
                read_experiment_history(path)

    def test_truncated_final_json_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            row = canonical_experiment_history_row_json(experiment())
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(row[:-10] + "\n")

            with self.assertRaisesRegex(IntegrityError, "invalid JSON"):
                read_experiment_history(path)

    def test_invalid_utf8_is_normalized_to_integrity_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            with open(path, "wb") as handle:
                handle.write(b"\xff\n")

            with self.assertRaisesRegex(
                IntegrityError,
                r":1: invalid UTF-8 at row byte 1",
            ):
                read_experiment_history(path)

    def test_duplicate_record_hash_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            row = canonical_experiment_history_row_json(experiment())
            duplicate = row.replace(
                '{"record_hash":',
                '{"record_hash":"' + ("0" * 64) + '","record_hash":',
                1,
            )
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(duplicate + "\n")

            with self.assertRaisesRegex(
                IntegrityError,
                "duplicate JSON object key 'record_hash'",
            ):
                read_experiment_history(path)

    def test_duplicate_record_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            record_json = canonical_experiment_record_json(experiment())
            duplicate = (
                '{"record_hash":"'
                + ("0" * 64)
                + '","record":'
                + record_json
                + ',"record":'
                + record_json
                + "}\n"
            )
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(duplicate)

            with self.assertRaisesRegex(
                IntegrityError,
                "duplicate JSON object key 'record'",
            ):
                read_experiment_history(path)

    def test_duplicate_nested_metric_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            row = canonical_experiment_history_row_json(experiment())
            duplicate = row.replace(
                '"before_metrics":{"accuracy":0.5}',
                '"before_metrics":{"accuracy":0.5,"accuracy":0.6}',
                1,
            )
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(duplicate + "\n")

            with self.assertRaisesRegex(
                IntegrityError,
                "duplicate JSON object key 'accuracy'",
            ):
                read_experiment_history(path)

    def test_invalid_stored_schema_raises_integrity_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "record_hash": "0" * 64,
                            "record": {
                                "schema_version": "1.0",
                                "experiment_id": "experiment-1",
                            },
                        }
                    )
                    + "\n"
                )

            with self.assertRaisesRegex(IntegrityError, "invalid experiment row"):
                read_experiment_history(path)

    def test_duplicate_rows_in_stored_history_raise_integrity_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            row = canonical_experiment_history_row_json(experiment())
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(row + "\n")
                handle.write(row + "\n")

            with self.assertRaisesRegex(DuplicateRecordError, "duplicate experiment_id"):
                read_experiment_history(path)

    def test_conflicting_duplicate_rows_in_stored_history_raise_specific_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(canonical_experiment_history_row_json(experiment()) + "\n")
                handle.write(
                    canonical_experiment_history_row_json(
                        experiment(conclusion="Different deterministic conclusion.")
                    )
                    + "\n"
                )

            with self.assertRaisesRegex(
                ConflictingDuplicateError,
                "conflicting duplicate",
            ):
                read_experiment_history(path)

    def test_blank_stored_row_raises_integrity_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("\n")

            with self.assertRaisesRegex(IntegrityError, "empty JSONL row"):
                read_experiment_history(path)

    def test_corrupted_stored_hash_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            row = experiment_history_row_to_dict(experiment())
            row["record_hash"] = "0" * 64
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")

            with self.assertRaisesRegex(IntegrityError, "record_hash mismatch"):
                read_experiment_history(path)

    def test_missing_stored_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            row = experiment_history_row_to_dict(experiment())
            del row["record_hash"]
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")

            with self.assertRaisesRegex(IntegrityError, "record_hash is required"):
                read_experiment_history(path)

    def test_null_stored_hash_is_rejected(self):
        self._assert_invalid_hash(None, "record_hash must be a string")

    def test_numeric_stored_hash_is_rejected(self):
        self._assert_invalid_hash(123, "record_hash must be a string")

    def test_short_stored_hash_is_rejected(self):
        self._assert_invalid_hash("0" * 63, "exactly 64 characters")

    def test_long_stored_hash_is_rejected(self):
        self._assert_invalid_hash("0" * 65, "exactly 64 characters")

    def test_non_hex_stored_hash_is_rejected(self):
        self._assert_invalid_hash("g" * 64, "lowercase hexadecimal")

    def test_uppercase_stored_hash_is_rejected(self):
        canonical_hash = experiment_record_hash(experiment())
        uppercase_hash = canonical_hash.upper()
        self.assertNotEqual(uppercase_hash, canonical_hash)
        self._assert_invalid_hash(uppercase_hash, "lowercase hexadecimal")

    def test_duplicate_with_manipulated_hash_fails_before_duplicate_check(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            row = experiment_history_row_to_dict(experiment())
            row["record_hash"] = "0" * 64
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(canonical_experiment_history_row_json(experiment()) + "\n")
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")

            with self.assertRaisesRegex(IntegrityError, "record_hash mismatch"):
                read_experiment_history(path)

    def test_append_validates_later_corruption_before_duplicate_check(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            corrupted = experiment_history_row_to_dict(
                experiment(experiment_id="experiment-2", new_version="v3")
            )
            corrupted["record_hash"] = "0" * 64
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(canonical_experiment_history_row_json(experiment()) + "\n")
                handle.write(json.dumps(corrupted, separators=(",", ":")) + "\n")
            with open(path, "rb") as handle:
                original = handle.read()

            with self.assertRaisesRegex(IntegrityError, r":2: record_hash mismatch"):
                append_experiment(path, experiment())

            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), original)

    def test_valid_records_before_and_after_corrupted_row_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            corrupted = experiment_history_row_to_dict(
                experiment(experiment_id="experiment-2", new_version="v3")
            )
            corrupted["record_hash"] = "0" * 64
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(canonical_experiment_history_row_json(experiment()) + "\n")
                handle.write(json.dumps(corrupted, separators=(",", ":")) + "\n")
                handle.write(
                    canonical_experiment_history_row_json(
                        experiment(experiment_id="experiment-3", new_version="v4")
                    )
                    + "\n"
                )

            with self.assertRaisesRegex(IntegrityError, r":2: record_hash mismatch"):
                read_experiment_history(path)

    def test_malformed_envelope_row_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(experiment()) + "\n")

            with self.assertRaisesRegex(IntegrityError, "must contain only"):
                read_experiment_history(path)

    def test_unsupported_stored_schema_version_preserves_specific_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            row = experiment()
            row["schema_version"] = "9.9"
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {"record_hash": "0" * 64, "record": row},
                        separators=(",", ":"),
                    )
                    + "\n"
                )

            with self.assertRaisesRegex(
                UnsupportedSchemaVersionError,
                "Unsupported schema_version",
            ):
                read_experiment_history(path)

    def _assert_invalid_hash(self, value, message):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "experiments.jsonl")
            row = experiment_history_row_to_dict(experiment())
            row["record_hash"] = value
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")

            with self.assertRaisesRegex(IntegrityError, message):
                read_experiment_history(path)


if __name__ == "__main__":
    unittest.main()
