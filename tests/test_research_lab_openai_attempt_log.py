from __future__ import annotations

import dataclasses
from hashlib import sha256
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

from research_lab.assistant_schemas import PROMPT_VERSION
from research_lab.demo import run_grounded_demo
from research_lab.exceptions import (
    ConflictingOpenAIAttemptError,
    DuplicateOpenAIAttemptError,
    IntegrityError,
    OpenAIContractError,
    UnsupportedSchemaVersionError,
    ValidationError,
)
from research_lab.openai_attempt_log import (
    OpenAIRecommendationAttemptLog,
    append_openai_recommendation_attempt,
    read_openai_recommendation_attempts,
    validate_openai_recommendation_attempt,
)
from research_lab.openai_contract import (
    finalize_openai_recommendation,
    openai_candidate_evidence_catalog,
    openai_material_limitation_ids,
)
from research_lab.openai_schemas import (
    LIVE_API_PROVENANCE,
    OPENAI_API_EXCEPTION_CATEGORIES,
    OPENAI_ATTEMPT_STATUSES,
    OPENAI_DRAFT_SCHEMA_VERSION,
    OPENAI_INCOMPLETE_REASONS,
    OPENAI_PROVIDER_ERROR_IDENTIFIER_MAX_LENGTH,
    OPENAI_SAFE_ERROR_SUMMARY_MAX_LENGTH,
    OPENAI_SCHEMA_INVALID_ARRAY_FIELDS,
    OPENAI_SCHEMA_INVALID_CODES,
    OPENAI_SCHEMA_INVALID_STAGES,
    OPENAI_SEMANTIC_INVALID_CODES,
    SIMULATED_OFFLINE_PROVENANCE,
    OpenAIRecommendationAttempt,
    OpenAIRecommendationDraft,
)
from research_lab.serialization import _canonical_json
from research_lab.openai_serialization import (
    canonical_openai_recommendation_attempt_history_row_json,
    canonical_openai_recommendation_attempt_json,
    openai_recommendation_attempt_from_dict,
    openai_recommendation_attempt_hash,
    openai_recommendation_attempt_to_dict,
    openai_recommendation_draft_hash,
    parse_openai_recommendation_attempt_json,
    recommendation_input_hash,
)


_FAILURE_EXPECTATIONS = {
    "refused": ("not_validated", "provider_refusal"),
    "incomplete": ("not_validated", "incomplete_response"),
    "transport_error": ("not_validated", "transport_failure"),
    "rate_limited": ("not_validated", "rate_limit"),
    "schema_invalid": ("schema_rejected", "schema_validation"),
    "semantic_invalid": ("semantic_rejected", "semantic_validation"),
    "configuration_error": ("not_validated", "configuration"),
}

_SCHEMA_DIAGNOSTIC_EXPECTATIONS = {
    "response_structure": {
        "unsafe_response_metadata",
        "output_cardinality",
        "unexpected_output_item",
        "message_role",
        "message_status",
        "content_cardinality",
        "unexpected_content_type",
        "annotations_present",
        "text_missing",
        "text_not_string",
        "text_empty",
        "text_oversized",
    },
    "json_parse": {
        "json_syntax",
        "duplicate_object_key",
        "nonfinite_number",
        "non_object_root",
    },
    "draft_validation": {
        "missing_field",
        "unknown_field",
        "wrong_field_type",
        "invalid_identifier",
        "invalid_hash",
        "empty_required_array",
        "duplicate_array_value",
        "array_order",
        "unsupported_reason_code",
        "invalid_schema_version",
    },
}

_SEMANTIC_DIAGNOSTIC_EXPECTATIONS = frozenset(
    {
        "input_id_mismatch",
        "input_hash_mismatch",
        "no_eligible_candidate",
        "candidate_ranking_mismatch",
        "selected_candidate_not_first",
        "evidence_scope_mismatch",
        "substantive_evidence_missing",
        "limitation_set_mismatch",
        "reason_code_incompatible",
        "finalized_recommendation_invariant",
        "live_binding_invariant",
    }
)


class OpenAIAttemptSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.result, self.package, self.draft, self.recommendation = _fixture()

    def test_accepted_attempt_requires_complete_validated_lineage(self) -> None:
        attempt = _accepted_attempt(
            self.package,
            self.draft,
            self.recommendation,
        )

        validate_openai_recommendation_attempt(
            attempt,
            self.package,
            recommendation=self.recommendation,
            draft=self.draft,
        )
        self.assertEqual(attempt.status, "accepted")
        self.assertEqual(attempt.provenance_mode, SIMULATED_OFFLINE_PROVENANCE)
        self.assertIsNone(attempt.server_request_id)
        self.assertEqual(attempt.recommendation_id, self.recommendation.recommendation_id)
        self.assertEqual(attempt.response_hash, openai_recommendation_draft_hash(self.draft))
        self.assertIsNone(attempt.semantic_invalid_code)
        self.assertNotIn(
            "semantic_invalid_code",
            openai_recommendation_attempt_to_dict(attempt),
        )
        self.assertEqual(
            openai_recommendation_attempt_to_dict(attempt)["provenance_mode"],
            SIMULATED_OFFLINE_PROVENANCE,
        )

    def test_every_failure_status_is_representable_without_recommendation(self) -> None:
        self.assertEqual(
            OPENAI_ATTEMPT_STATUSES,
            frozenset({"accepted", *_FAILURE_EXPECTATIONS}),
        )
        for index, (status, (result, category)) in enumerate(
            _FAILURE_EXPECTATIONS.items(),
            start=1,
        ):
            with self.subTest(status=status):
                invalid_draft = dataclasses.replace(self.draft, limitation_ids=())
                parsed_draft = invalid_draft if status == "semantic_invalid" else None
                attempt = _failed_attempt(
                    self.package,
                    status=status,
                    validation_result=result,
                    rejection_category=category,
                    suffix=f"{index:03d}",
                    response_hash=(
                        openai_recommendation_draft_hash(invalid_draft)
                        if parsed_draft is not None
                        else None
                    ),
                )
                validate_openai_recommendation_attempt(
                    attempt,
                    self.package,
                    draft=parsed_draft,
                )
                self.assertIsNone(attempt.recommendation_id)
                self.assertIsNone(attempt.semantic_invalid_code)
                self.assertNotIn(
                    "semantic_invalid_code",
                    openai_recommendation_attempt_to_dict(attempt),
                )

    def test_status_result_and_rejection_category_must_agree(self) -> None:
        with self.assertRaisesRegex(OpenAIContractError, r"requires validation_result"):
            _failed_attempt(
                self.package,
                status="schema_invalid",
                validation_result="not_validated",
                rejection_category="schema_validation",
            )
        with self.assertRaisesRegex(OpenAIContractError, r"incompatible"):
            _failed_attempt(
                self.package,
                status="transport_error",
                validation_result="not_validated",
                rejection_category="rate_limit",
            )

    def test_failed_attempt_cannot_reference_trusted_recommendation(self) -> None:
        with self.assertRaisesRegex(OpenAIContractError, r"failed.*trusted recommendation"):
            dataclasses.replace(
                _failed_attempt(self.package),
                recommendation_id=self.recommendation.recommendation_id,
            )
        attempt = _failed_attempt(self.package)
        with self.assertRaisesRegex(OpenAIContractError, r"failed attempt cannot be linked"):
            validate_openai_recommendation_attempt(
                attempt,
                self.package,
                recommendation=self.recommendation,
            )

    def test_accepted_attempt_rejects_wrong_recommendation_and_response_lineage(self) -> None:
        attempt = _accepted_attempt(self.package, self.draft, self.recommendation)
        with self.assertRaisesRegex(OpenAIContractError, r"semantic-validation lineage"):
            validate_openai_recommendation_attempt(
                attempt,
                self.package,
                recommendation=dataclasses.replace(self.recommendation),
                draft=self.draft,
            )
        wrong_response = dataclasses.replace(attempt, response_hash="0" * 64)
        with self.assertRaisesRegex(OpenAIContractError, r"response_hash"):
            validate_openai_recommendation_attempt(
                wrong_response,
                self.package,
                recommendation=self.recommendation,
                draft=self.draft,
            )
        wrong_id = dataclasses.replace(
            attempt,
            recommendation_id="recommendation-" + "0" * 24,
        )
        with self.assertRaisesRegex(OpenAIContractError, r"recommendation_id"):
            validate_openai_recommendation_attempt(
                wrong_id,
                self.package,
                recommendation=self.recommendation,
                draft=self.draft,
            )

    def test_attempt_rejects_wrong_input_lineage(self) -> None:
        attempt = _failed_attempt(self.package)
        with self.assertRaisesRegex(OpenAIContractError, r"recommendation_input_id"):
            validate_openai_recommendation_attempt(
                dataclasses.replace(
                    attempt,
                    recommendation_input_id="recommendation-input-" + "0" * 24,
                ),
                self.package,
            )
        with self.assertRaisesRegex(OpenAIContractError, r"recommendation_input_hash"):
            validate_openai_recommendation_attempt(
                dataclasses.replace(attempt, recommendation_input_hash="0" * 64),
                self.package,
            )

    def test_chronology_token_counts_and_strict_ids_fail_closed(self) -> None:
        attempt = _failed_attempt(self.package)
        with self.assertRaisesRegex(OpenAIContractError, r"cannot precede"):
            dataclasses.replace(
                attempt,
                completed_at=attempt.started_at - timedelta(seconds=1),
            )
        for field_name in ("input_token_count", "output_token_count"):
            with self.subTest(field_name=field_name):
                with self.assertRaisesRegex(OpenAIContractError, r"non-negative integer"):
                    dataclasses.replace(attempt, **{field_name: -1})
        for field_name, value in (
            ("attempt_id", "ATTEMPT bad"),
            ("client_request_id", "client request bad"),
            ("model_id", "model id with spaces"),
            ("server_request_id", "server/request"),
        ):
            with self.subTest(field_name=field_name):
                with self.assertRaises(OpenAIContractError):
                    dataclasses.replace(attempt, **{field_name: value})

    def test_external_identifiers_reject_secret_path_payload_and_control_content(self) -> None:
        unsafe_values = (
            "sk-abcdefghijklmnopqrstuvwxyz123456",
            "Bearer abcdefghijklmnopqrstuvwxyz",
            "Authorization: Bearer abcdefghijklmnopqrstuvwxyz",
            "https://user:password@example.invalid/request",
            r"C:\Users\operator\request.txt",
            "-----BEGIN-PRIVATE-KEY-----",
            "line1\nline2",
            "x" * 129,
            '{"provider":"raw-payload"}',
        )
        attempt = _failed_attempt(self.package)
        for field_name in ("model_id", "client_request_id", "server_request_id"):
            for value in unsafe_values:
                with self.subTest(field_name=field_name, value=value[:32]):
                    with self.assertRaises(OpenAIContractError):
                        dataclasses.replace(attempt, **{field_name: value})

    def test_legitimate_identifiers_and_both_provenance_modes_are_accepted(self) -> None:
        attempt = dataclasses.replace(
            _failed_attempt(self.package),
            model_id="gpt-4.1-mini-2026-01-01",
            client_request_id="client-request-offline-20260719",
            server_request_id=None,
        )
        self.assertEqual(attempt.provenance_mode, SIMULATED_OFFLINE_PROVENANCE)
        self.assertIsNone(attempt.server_request_id)
        live_attempt = dataclasses.replace(attempt, provenance_mode="live_api")
        self.assertEqual(live_attempt.provenance_mode, "live_api")
        with self.assertRaisesRegex(OpenAIContractError, r"live provider metadata"):
            dataclasses.replace(attempt, server_request_id="request-legitimate-001")

    def test_safe_error_summary_rejects_secrets_paths_and_source_code(self) -> None:
        unsafe_values = (
            "api_key=sk-examplevalue1234567890",
            r"Failure at C:\Users\operator\project\adapter.py",
            "Authorization: Bearer abcdefghijklmnop",
            "Failure in def send_request(payload):",
            "-----BEGIN PRIVATE KEY-----",
            "password=not-safe-to-persist",
            "line one\nline two",
            '{"error":{"message":"raw provider body"}}',
            "HTTP/1.1 500 Internal Server Error",
            'Provider response: {"error":"raw body"}',
            "BEGIN_UNTRUSTED_RECOMMENDATION_INPUT_JSON",
            "x" * (OPENAI_SAFE_ERROR_SUMMARY_MAX_LENGTH + 1),
            '{"error":"' + "x" * OPENAI_SAFE_ERROR_SUMMARY_MAX_LENGTH + '"}',
        )
        for value in unsafe_values:
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    dataclasses.replace(
                        _failed_attempt(self.package),
                        safe_error_summary=value,
                    )

    def test_safe_error_summary_has_documented_rejection_limit(self) -> None:
        accepted = dataclasses.replace(
            _failed_attempt(self.package),
            safe_error_summary="x" * OPENAI_SAFE_ERROR_SUMMARY_MAX_LENGTH,
        )
        self.assertEqual(
            len(accepted.safe_error_summary or ""),
            OPENAI_SAFE_ERROR_SUMMARY_MAX_LENGTH,
        )

    def test_api_exception_diagnostics_validate_and_round_trip(self) -> None:
        attempt = _live_api_failure_attempt(self.package)

        encoded = canonical_openai_recommendation_attempt_json(attempt)
        decoded = parse_openai_recommendation_attempt_json(encoded)
        data = openai_recommendation_attempt_to_dict(attempt)

        self.assertEqual(decoded, attempt)
        self.assertEqual(data["exception_category"], "authentication_error")
        self.assertEqual(data["http_status"], 401)
        self.assertEqual(data["provider_error_type"], "authentication_error")
        self.assertEqual(data["provider_error_code"], "invalid_api_key")

        boundary = dataclasses.replace(
            attempt,
            provider_error_type="t" * OPENAI_PROVIDER_ERROR_IDENTIFIER_MAX_LENGTH,
            provider_error_code="c" * OPENAI_PROVIDER_ERROR_IDENTIFIER_MAX_LENGTH,
        )
        self.assertEqual(
            len(boundary.provider_error_type or ""),
            OPENAI_PROVIDER_ERROR_IDENTIFIER_MAX_LENGTH,
        )
        self.assertEqual(
            len(boundary.provider_error_code or ""),
            OPENAI_PROVIDER_ERROR_IDENTIFIER_MAX_LENGTH,
        )

        missing_metadata = dataclasses.replace(
            attempt,
            http_status=None,
            provider_error_type=None,
            provider_error_code=None,
        )
        missing_data = openai_recommendation_attempt_to_dict(missing_metadata)
        self.assertIsNone(missing_data["http_status"])
        self.assertIsNone(missing_data["provider_error_type"])
        self.assertIsNone(missing_data["provider_error_code"])

        partial = dict(data)
        del partial["provider_error_code"]
        with self.assertRaisesRegex(OpenAIContractError, r"missing required API exception"):
            openai_recommendation_attempt_from_dict(partial)
        null_category = dict(data)
        null_category["exception_category"] = None
        with self.assertRaisesRegex(OpenAIContractError, r"non-null exception_category"):
            openai_recommendation_attempt_from_dict(null_category)

    def test_incomplete_reason_validates_and_round_trips(self) -> None:
        self.assertEqual(
            OPENAI_INCOMPLETE_REASONS,
            frozenset({"max_output_tokens", "content_filter"}),
        )
        for reason in sorted(OPENAI_INCOMPLETE_REASONS):
            with self.subTest(reason=reason):
                attempt = _live_incomplete_attempt(self.package, reason)
                encoded = canonical_openai_recommendation_attempt_json(attempt)
                decoded = parse_openai_recommendation_attempt_json(encoded)

                self.assertEqual(decoded, attempt)
                self.assertEqual(
                    openai_recommendation_attempt_to_dict(attempt)[
                        "incomplete_reason"
                    ],
                    reason,
                )
        null_reason = openai_recommendation_attempt_to_dict(
            _live_incomplete_attempt(self.package, "max_output_tokens")
        )
        null_reason["incomplete_reason"] = None
        parsed = openai_recommendation_attempt_from_dict(null_reason)
        self.assertIsNone(parsed.incomplete_reason)
        self.assertNotIn(
            "incomplete_reason",
            openai_recommendation_attempt_to_dict(parsed),
        )

    def test_incomplete_reason_rejects_invalid_status_provenance_and_values(self) -> None:
        with self.assertRaises(OpenAIContractError):
            dataclasses.replace(
                _failed_attempt(
                    self.package,
                    status="incomplete",
                    rejection_category="incomplete_response",
                ),
                incomplete_reason="max_output_tokens",
            )
        with self.assertRaisesRegex(OpenAIContractError, r"only for incomplete"):
            dataclasses.replace(
                _live_api_failure_attempt(self.package),
                incomplete_reason="max_output_tokens",
            )
        non_incomplete_data = openai_recommendation_attempt_to_dict(
            _live_api_failure_attempt(self.package)
        )
        non_incomplete_data["incomplete_reason"] = None
        with self.assertRaisesRegex(OpenAIContractError, r"only for incomplete"):
            openai_recommendation_attempt_from_dict(non_incomplete_data)
        for value in (
            "unknown_reason",
            "max_output_tokens provider sentence",
            "x" * 1_000,
            {"reason": "max_output_tokens"},
            ["max_output_tokens"],
            123,
        ):
            with self.subTest(value=str(value)[:24]):
                with self.assertRaisesRegex(OpenAIContractError, r"supported incomplete"):
                    dataclasses.replace(
                        _live_incomplete_attempt(self.package, "content_filter"),
                        incomplete_reason=value,
                    )

    def test_schema_invalid_diagnostics_validate_and_round_trip(self) -> None:
        self.assertEqual(
            OPENAI_SCHEMA_INVALID_STAGES,
            frozenset(_SCHEMA_DIAGNOSTIC_EXPECTATIONS),
        )
        self.assertEqual(
            OPENAI_SCHEMA_INVALID_CODES,
            frozenset().union(*_SCHEMA_DIAGNOSTIC_EXPECTATIONS.values()),
        )
        for stage, codes in _SCHEMA_DIAGNOSTIC_EXPECTATIONS.items():
            for code in sorted(codes):
                with self.subTest(stage=stage, code=code):
                    attempt = _live_schema_invalid_attempt(
                        self.package,
                        stage,
                        code,
                    )
                    encoded = canonical_openai_recommendation_attempt_json(attempt)
                    decoded = parse_openai_recommendation_attempt_json(encoded)
                    data = openai_recommendation_attempt_to_dict(attempt)

                    self.assertEqual(decoded, attempt)
                    self.assertEqual(data["schema_invalid_stage"], stage)
                    self.assertEqual(data["schema_invalid_code"], code)
                    self.assertEqual(
                        canonical_openai_recommendation_attempt_json(decoded),
                        encoded,
                    )

    def test_schema_invalid_diagnostics_reject_malformed_combinations(self) -> None:
        attempt = _live_schema_invalid_attempt(
            self.package,
            "response_structure",
            "unexpected_output_item",
        )
        for changes in (
            {"schema_invalid_stage": None},
            {"schema_invalid_code": None},
            {"schema_invalid_stage": "provider_stage"},
            {"schema_invalid_code": "provider_code"},
            {"schema_invalid_stage": ["json_parse"]},
            {"schema_invalid_code": {"code": "json_syntax"}},
            {"schema_invalid_code": "x" * 1_000},
            {
                "schema_invalid_stage": "json_parse",
                "schema_invalid_code": "unexpected_output_item",
            },
            {"status": "transport_error"},
            {"provenance_mode": SIMULATED_OFFLINE_PROVENANCE},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(OpenAIContractError):
                    dataclasses.replace(attempt, **changes)

        data = openai_recommendation_attempt_to_dict(attempt)
        for missing_field in ("schema_invalid_stage", "schema_invalid_code"):
            malformed = dict(data)
            del malformed[missing_field]
            with self.subTest(missing_field=missing_field):
                with self.assertRaisesRegex(
                    OpenAIContractError,
                    r"missing required schema-invalid diagnostic",
                ):
                    openai_recommendation_attempt_from_dict(malformed)

        null_diagnostics = dict(data)
        null_diagnostics["schema_invalid_stage"] = None
        null_diagnostics["schema_invalid_code"] = None
        parsed = openai_recommendation_attempt_from_dict(null_diagnostics)
        self.assertIsNone(parsed.schema_invalid_stage)
        self.assertIsNone(parsed.schema_invalid_code)
        self.assertNotIn(
            "schema_invalid_stage",
            openai_recommendation_attempt_to_dict(parsed),
        )

    def test_schema_invalid_array_field_validates_and_round_trips(self) -> None:
        expected_fields = frozenset(
            {
                "supporting_evidence_ids",
                "limitation_ids",
                "selection_reason_codes",
            }
        )
        self.assertEqual(OPENAI_SCHEMA_INVALID_ARRAY_FIELDS, expected_fields)
        for field_name in sorted(expected_fields):
            with self.subTest(field_name=field_name):
                attempt = _live_schema_invalid_attempt(
                    self.package,
                    "draft_validation",
                    "array_order",
                    field=field_name,
                )
                encoded = canonical_openai_recommendation_attempt_json(attempt)
                decoded = parse_openai_recommendation_attempt_json(encoded)

                self.assertEqual(decoded, attempt)
                self.assertEqual(decoded.schema_invalid_field, field_name)
                self.assertEqual(
                    openai_recommendation_attempt_to_dict(decoded)[
                        "schema_invalid_field"
                    ],
                    field_name,
                )

    def test_schema_invalid_array_field_rejects_unsafe_combinations(self) -> None:
        attempt = _live_schema_invalid_attempt(
            self.package,
            "draft_validation",
            "array_order",
            field="supporting_evidence_ids",
        )
        for changes in (
            {"schema_invalid_field": "provider_field"},
            {"schema_invalid_field": 123},
            {"schema_invalid_field": ["supporting_evidence_ids"]},
            {"schema_invalid_field": "x" * 1_000},
            {
                "schema_invalid_stage": "response_structure",
                "schema_invalid_code": "output_cardinality",
            },
            {
                "schema_invalid_stage": "json_parse",
                "schema_invalid_code": "json_syntax",
            },
            {"schema_invalid_code": "missing_field"},
            {"status": "semantic_invalid"},
            {"status": "accepted"},
            {"provenance_mode": SIMULATED_OFFLINE_PROVENANCE},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(OpenAIContractError):
                    dataclasses.replace(attempt, **changes)

        data = openai_recommendation_attempt_to_dict(attempt)
        data["schema_invalid_field"] = None
        with self.assertRaisesRegex(OpenAIContractError, r"non-null closed local field"):
            openai_recommendation_attempt_from_dict(data)

        for removed_field in ("schema_invalid_stage", "schema_invalid_code"):
            malformed = openai_recommendation_attempt_to_dict(attempt)
            del malformed[removed_field]
            with self.subTest(removed_field=removed_field):
                with self.assertRaises(OpenAIContractError):
                    openai_recommendation_attempt_from_dict(malformed)

    def test_schema_invalid_array_field_is_absent_for_all_other_outcomes(self) -> None:
        attempts = (
            _live_schema_invalid_attempt(
                self.package,
                "response_structure",
                "output_cardinality",
            ),
            _live_schema_invalid_attempt(
                self.package,
                "json_parse",
                "json_syntax",
            ),
            _live_schema_invalid_attempt(
                self.package,
                "draft_validation",
                "missing_field",
            ),
            _live_semantic_invalid_attempt(
                self.package,
                "limitation_set_mismatch",
            ),
            _accepted_attempt(self.package, self.draft, self.recommendation),
        )
        for attempt in attempts:
            with self.subTest(status=attempt.status):
                self.assertIsNone(attempt.schema_invalid_field)
                self.assertNotIn(
                    "schema_invalid_field",
                    openai_recommendation_attempt_to_dict(attempt),
                )

    def test_semantic_invalid_codes_validate_and_round_trip(self) -> None:
        self.assertEqual(
            OPENAI_SEMANTIC_INVALID_CODES,
            _SEMANTIC_DIAGNOSTIC_EXPECTATIONS,
        )
        for code in sorted(OPENAI_SEMANTIC_INVALID_CODES):
            with self.subTest(code=code):
                attempt = _live_semantic_invalid_attempt(self.package, code)
                encoded = canonical_openai_recommendation_attempt_json(attempt)
                decoded = parse_openai_recommendation_attempt_json(encoded)

                self.assertEqual(decoded, attempt)
                self.assertEqual(
                    openai_recommendation_attempt_to_dict(attempt)[
                        "semantic_invalid_code"
                    ],
                    code,
                )
                self.assertEqual(
                    canonical_openai_recommendation_attempt_json(decoded),
                    encoded,
                )

    def test_semantic_invalid_code_rejects_wrong_status_provenance_and_values(self) -> None:
        attempt = _live_semantic_invalid_attempt(
            self.package,
            "limitation_set_mismatch",
        )
        for changes in (
            {"status": "schema_invalid"},
            {"provenance_mode": SIMULATED_OFFLINE_PROVENANCE},
            {"semantic_invalid_code": "provider_semantic_error"},
            {"semantic_invalid_code": 123},
            {"semantic_invalid_code": {"code": "limitation_set_mismatch"}},
            {"semantic_invalid_code": "x" * 1_000},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(OpenAIContractError):
                    dataclasses.replace(attempt, **changes)

        data = openai_recommendation_attempt_to_dict(attempt)
        data["semantic_invalid_code"] = None
        with self.assertRaisesRegex(OpenAIContractError, r"non-null closed local code"):
            openai_recommendation_attempt_from_dict(data)

        without_code = dict(openai_recommendation_attempt_to_dict(attempt))
        del without_code["semantic_invalid_code"]
        parsed = openai_recommendation_attempt_from_dict(without_code)
        self.assertIsNone(parsed.semantic_invalid_code)
        self.assertNotIn(
            "semantic_invalid_code",
            openai_recommendation_attempt_to_dict(parsed),
        )

    def test_api_exception_diagnostics_reject_unsafe_or_inconsistent_values(self) -> None:
        attempt = _live_api_failure_attempt(self.package)
        unsafe_values = (
            "sentence like error",
            "https://example.invalid/error",
            r"C:\provider\error",
            "sk-abcdefghijklmnopqrstuvwxyz123456",
            '{"raw":"payload"}',
            "x" * (OPENAI_PROVIDER_ERROR_IDENTIFIER_MAX_LENGTH + 1),
        )
        for field_name in ("provider_error_type", "provider_error_code"):
            for value in unsafe_values:
                with self.subTest(field_name=field_name, value=value[:24]):
                    with self.assertRaises(OpenAIContractError):
                        dataclasses.replace(attempt, **{field_name: value})
        for value in (False, "401", 399, 600, 403):
            with self.subTest(http_status=value):
                with self.assertRaises(OpenAIContractError):
                    dataclasses.replace(attempt, http_status=value)
        with self.assertRaises(OpenAIContractError):
            dataclasses.replace(attempt, exception_category="AuthenticationError")
        with self.assertRaises(OpenAIContractError):
            dataclasses.replace(attempt, provenance_mode=SIMULATED_OFFLINE_PROVENANCE)
        with self.assertRaisesRegex(OpenAIContractError, r"require exception_category"):
            dataclasses.replace(
                _failed_attempt(self.package),
                http_status=400,
            )
        self.assertIn("authentication_error", OPENAI_API_EXCEPTION_CATEGORIES)

    def test_legacy_live_attempt_log_without_diagnostics_retains_canonical_hash(self) -> None:
        legacy_attempt = dataclasses.replace(
            _failed_attempt(
                self.package,
                status="configuration_error",
                rejection_category="configuration",
            ),
            provenance_mode=LIVE_API_PROVENANCE,
        )
        canonical_record = canonical_openai_recommendation_attempt_json(legacy_attempt)
        record = openai_recommendation_attempt_to_dict(legacy_attempt)
        self.assertIsNone(legacy_attempt.incomplete_reason)
        self.assertIsNone(legacy_attempt.schema_invalid_field)
        self.assertIsNone(legacy_attempt.semantic_invalid_code)
        self.assertNotIn("incomplete_reason", record)
        self.assertEqual(
            sha256(canonical_record.encode("utf-8")).hexdigest(),
            "dfd53151697c75fdc3549795efab92ae1730407de8feacbcc68e02140cecc7aa",
        )
        for field_name in (
            "exception_category",
            "http_status",
            "provider_error_type",
            "provider_error_code",
            "incomplete_reason",
            "schema_invalid_stage",
            "schema_invalid_code",
            "schema_invalid_field",
            "semantic_invalid_code",
        ):
            self.assertNotIn(field_name, record)
        legacy_row = _canonical_json(
            {
                "record_hash": sha256(canonical_record.encode("utf-8")).hexdigest(),
                "record": record,
            }
        )

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy-attempts.jsonl"
            path.write_text(legacy_row + "\n", encoding="utf-8", newline="")
            self.assertEqual(read_openai_recommendation_attempts(path), [legacy_attempt])

    def test_failed_response_hash_requires_one_invalid_structured_draft(self) -> None:
        with self.assertRaisesRegex(OpenAIContractError, r"SHA-256"):
            dataclasses.replace(
                _failed_attempt(self.package),
                response_hash="raw provider response",
            )
        invalid_draft = dataclasses.replace(self.draft, limitation_ids=())
        semantic_attempt = _failed_attempt(
            self.package,
            status="semantic_invalid",
            validation_result="semantic_rejected",
            rejection_category="semantic_validation",
            response_hash=openai_recommendation_draft_hash(invalid_draft),
        )
        validate_openai_recommendation_attempt(
            semantic_attempt,
            self.package,
            draft=invalid_draft,
        )
        with self.assertRaisesRegex(OpenAIContractError, r"must reference a draft that fails"):
            validate_openai_recommendation_attempt(
                dataclasses.replace(
                    semantic_attempt,
                    response_hash=openai_recommendation_draft_hash(self.draft),
                ),
                self.package,
                draft=self.draft,
            )
        with self.assertRaisesRegex(OpenAIContractError, r"response_hash"):
            validate_openai_recommendation_attempt(
                semantic_attempt,
                self.package,
            )

    def test_attempt_is_immutable_and_canonical_round_trip_is_stable(self) -> None:
        attempt = _accepted_attempt(self.package, self.draft, self.recommendation)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            attempt.status = "transport_error"  # type: ignore[misc]
        encoded = canonical_openai_recommendation_attempt_json(attempt)
        decoded = parse_openai_recommendation_attempt_json(encoded)
        self.assertEqual(decoded, attempt)
        self.assertEqual(
            openai_recommendation_attempt_from_dict(
                openai_recommendation_attempt_to_dict(attempt)
            ),
            attempt,
        )
        self.assertEqual(canonical_openai_recommendation_attempt_json(decoded), encoded)

    def test_attempt_parser_rejects_unknown_duplicate_and_missing_fields(self) -> None:
        attempt = _failed_attempt(self.package)
        data = openai_recommendation_attempt_to_dict(attempt)
        data["raw_prompt"] = "never persist this"
        with self.assertRaisesRegex(OpenAIContractError, r"unknown fields"):
            parse_openai_recommendation_attempt_json(json.dumps(data))
        data = openai_recommendation_attempt_to_dict(attempt)
        del data["schema_version"]
        with self.assertRaisesRegex(OpenAIContractError, r"missing required fields"):
            parse_openai_recommendation_attempt_json(json.dumps(data))
        with self.assertRaisesRegex(OpenAIContractError, r"duplicate JSON key"):
            parse_openai_recommendation_attempt_json(
                '{"schema_version":"1.0","schema_version":"1.0"}'
            )

    def test_attempt_parser_rejects_unsupported_schema_version(self) -> None:
        data = openai_recommendation_attempt_to_dict(_failed_attempt(self.package))
        data["schema_version"] = "99.0"
        with self.assertRaises(UnsupportedSchemaVersionError):
            parse_openai_recommendation_attempt_json(json.dumps(data))


class OpenAIAttemptLogTests(unittest.TestCase):
    def setUp(self) -> None:
        _, self.package, self.draft, self.recommendation = _fixture()

    def test_append_read_round_trip_and_facade(self) -> None:
        attempt = _accepted_attempt(self.package, self.draft, self.recommendation)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "attempts.jsonl"
            log = OpenAIRecommendationAttemptLog(path)
            log.append(
                attempt,
                package=self.package,
                recommendation=self.recommendation,
                draft=self.draft,
            )

            self.assertEqual(log.read(), [attempt])
            raw = path.read_bytes()
            self.assertTrue(raw.endswith(b"\n"))
            row = json.loads(raw.decode("utf-8"))
            self.assertEqual(row["record_hash"], openai_recommendation_attempt_hash(attempt))
            self.assertEqual(
                raw.decode("utf-8"),
                canonical_openai_recommendation_attempt_history_row_json(attempt) + "\n",
            )

    def test_identical_and_conflicting_duplicates_fail_with_dedicated_errors(self) -> None:
        attempt = _failed_attempt(self.package)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "attempts.jsonl"
            append_openai_recommendation_attempt(path, attempt, package=self.package)
            with self.assertRaises(DuplicateOpenAIAttemptError):
                append_openai_recommendation_attempt(path, attempt, package=self.package)
            with self.assertRaises(ConflictingOpenAIAttemptError):
                append_openai_recommendation_attempt(
                    path,
                    dataclasses.replace(attempt, output_token_count=1),
                    package=self.package,
                )

    def test_malformed_missing_hash_and_malformed_hash_rows_fail_closed(self) -> None:
        attempt = _failed_attempt(self.package)
        rows = (
            b'{"record":not-json}\n',
            (json.dumps({"record": openai_recommendation_attempt_to_dict(attempt)}) + "\n").encode(),
            (
                json.dumps(
                    {
                        "record_hash": "ABC",
                        "record": openai_recommendation_attempt_to_dict(attempt),
                    }
                )
                + "\n"
            ).encode(),
        )
        for row in rows:
            with self.subTest(row=row[:30]):
                with tempfile.TemporaryDirectory() as temporary:
                    path = Path(temporary) / "attempts.jsonl"
                    path.write_bytes(row)
                    with self.assertRaises(IntegrityError):
                        read_openai_recommendation_attempts(path)

    def test_duplicate_json_key_in_log_row_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "attempts.jsonl"
            path.write_text(
                '{"record_hash":"' + "0" * 64 + '","record_hash":"' + "0" * 64
                + '","record":{}}\n',
                encoding="utf-8",
                newline="",
            )
            with self.assertRaisesRegex(IntegrityError, r"duplicate JSON object key"):
                read_openai_recommendation_attempts(path)

    def test_corrupted_middle_row_blocks_valid_later_row(self) -> None:
        attempts = tuple(
            _failed_attempt(self.package, suffix=f"{index:03d}")
            for index in range(1, 4)
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "attempts.jsonl"
            for attempt in attempts:
                append_openai_recommendation_attempt(path, attempt, package=self.package)
            rows = path.read_text(encoding="utf-8").splitlines()
            middle = json.loads(rows[1])
            middle["record"]["model_id"] = "tampered-model"
            rows[1] = json.dumps(middle, separators=(",", ":"), sort_keys=True)
            path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="")

            with self.assertRaisesRegex(IntegrityError, r":2: record_hash mismatch"):
                read_openai_recommendation_attempts(path)

    def test_unterminated_final_row_fails_closed(self) -> None:
        attempt = _failed_attempt(self.package)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "attempts.jsonl"
            path.write_text(
                canonical_openai_recommendation_attempt_history_row_json(attempt),
                encoding="utf-8",
                newline="",
            )
            with self.assertRaisesRegex(IntegrityError, r"unterminated JSONL row"):
                read_openai_recommendation_attempts(path)

    def test_concurrent_identical_append_allows_exactly_one(self) -> None:
        attempt = _failed_attempt(self.package)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "attempts.jsonl"

            def append_once() -> str:
                try:
                    append_openai_recommendation_attempt(path, attempt, package=self.package)
                except DuplicateOpenAIAttemptError:
                    return "duplicate"
                return "appended"

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(lambda _: append_once(), range(2)))

            self.assertCountEqual(results, ["appended", "duplicate"])
            self.assertEqual(read_openai_recommendation_attempts(path), [attempt])

    def test_concurrent_conflicting_append_allows_exactly_one(self) -> None:
        first = _failed_attempt(self.package)
        second = dataclasses.replace(first, output_token_count=1)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "attempts.jsonl"

            def append_once(attempt: OpenAIRecommendationAttempt) -> str:
                try:
                    append_openai_recommendation_attempt(path, attempt, package=self.package)
                except ConflictingOpenAIAttemptError:
                    return "conflict"
                return "appended"

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(append_once, (first, second)))

            self.assertCountEqual(results, ["appended", "conflict"])
            self.assertEqual(len(read_openai_recommendation_attempts(path)), 1)


def _fixture():
    result = run_grounded_demo("delivery", stream=_NullStream())
    package = result.recommendation_input
    selected = package.experiment_candidates[0]
    evidence_ids = tuple(sorted(openai_candidate_evidence_catalog(selected)))
    reasons = ["tests_unresolved_limitation", "validates_observed_improvement"]
    if any(item.source_type == "experiment" for item in selected.evidence_refs):
        reasons.append("strongest_relevant_prior_experiment")
    draft = OpenAIRecommendationDraft(
        schema_version=OPENAI_DRAFT_SCHEMA_VERSION,
        recommendation_input_id=package.package_id,
        recommendation_input_hash=recommendation_input_hash(package),
        ranked_candidate_ids=tuple(
            item.candidate_id for item in package.experiment_candidates
        ),
        selected_candidate_id=selected.candidate_id,
        supporting_evidence_ids=evidence_ids,
        limitation_ids=openai_material_limitation_ids(package),
        selection_reason_codes=tuple(sorted(reasons)),
    )
    recommendation = finalize_openai_recommendation(package, draft)
    return result, package, draft, recommendation


def _accepted_attempt(package, draft, recommendation):
    started_at = package.generated_at + timedelta(seconds=1)
    return OpenAIRecommendationAttempt(
        attempt_id="attempt-accepted-001",
        recommendation_input_id=package.package_id,
        recommendation_input_hash=recommendation_input_hash(package),
        provenance_mode=SIMULATED_OFFLINE_PROVENANCE,
        model_id="gpt-offline-test",
        prompt_version=PROMPT_VERSION,
        response_schema_version=OPENAI_DRAFT_SCHEMA_VERSION,
        client_request_id="client-request-001",
        server_request_id=None,
        started_at=started_at,
        completed_at=started_at + timedelta(seconds=1),
        status="accepted",
        input_token_count=100,
        output_token_count=20,
        response_hash=openai_recommendation_draft_hash(draft),
        recommendation_id=recommendation.recommendation_id,
        validation_result="validated",
        rejection_category=None,
        safe_error_summary=None,
    )


def _failed_attempt(
    package,
    *,
    status="transport_error",
    validation_result="not_validated",
    rejection_category="transport_failure",
    suffix="001",
    response_hash=None,
):
    started_at = package.generated_at + timedelta(seconds=1)
    return OpenAIRecommendationAttempt(
        attempt_id=f"attempt-failed-{suffix}",
        recommendation_input_id=package.package_id,
        recommendation_input_hash=recommendation_input_hash(package),
        provenance_mode=SIMULATED_OFFLINE_PROVENANCE,
        model_id="gpt-offline-test",
        prompt_version=PROMPT_VERSION,
        response_schema_version=OPENAI_DRAFT_SCHEMA_VERSION,
        client_request_id=f"client-request-{suffix}",
        server_request_id=None,
        started_at=started_at,
        completed_at=started_at + timedelta(seconds=1),
        status=status,
        input_token_count=None,
        output_token_count=None,
        response_hash=response_hash,
        recommendation_id=None,
        validation_result=validation_result,
        rejection_category=rejection_category,
        safe_error_summary="Safe simulated provider failure.",
    )


def _live_api_failure_attempt(package):
    return dataclasses.replace(
        _failed_attempt(
            package,
            status="configuration_error",
            rejection_category="configuration",
        ),
        provenance_mode=LIVE_API_PROVENANCE,
        model_id="gpt-live-test",
        exception_category="authentication_error",
        http_status=401,
        provider_error_type="authentication_error",
        provider_error_code="invalid_api_key",
    )


def _live_incomplete_attempt(package, reason):
    return dataclasses.replace(
        _failed_attempt(
            package,
            status="incomplete",
            rejection_category="incomplete_response",
        ),
        provenance_mode=LIVE_API_PROVENANCE,
        provider_response_status="incomplete",
        incomplete_reason=reason,
    )


def _live_schema_invalid_attempt(package, stage, code, *, field=None):
    return dataclasses.replace(
        _failed_attempt(
            package,
            status="schema_invalid",
            validation_result="schema_rejected",
            rejection_category="schema_validation",
        ),
        provenance_mode=LIVE_API_PROVENANCE,
        provider_response_status="completed",
        schema_invalid_stage=stage,
        schema_invalid_code=code,
        schema_invalid_field=field,
    )


def _live_semantic_invalid_attempt(package, code):
    return dataclasses.replace(
        _failed_attempt(
            package,
            status="semantic_invalid",
            validation_result="semantic_rejected",
            rejection_category="semantic_validation",
            response_hash="0" * 64,
        ),
        provenance_mode=LIVE_API_PROVENANCE,
        provider_response_status="completed",
        semantic_invalid_code=code,
    )


class _NullStream:
    def write(self, value: str) -> int:
        return len(value)


if __name__ == "__main__":
    unittest.main()
