from __future__ import annotations

import contextlib
import dataclasses
from datetime import timedelta
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import httpx
import openai

from research_lab.assistant_serialization import (
    canonical_openai_recommendation_json,
    openai_recommendation_to_dict,
    recommendation_to_dict,
)
from research_lab.demo import main, run_grounded_demo
from research_lab.exceptions import (
    OpenAIContractError,
    OutputError,
    ResearchLabError,
    ValidationError,
)
from research_lab.live_openai import (
    DEFAULT_OPENAI_MODEL,
    LiveOpenAIRecommendationResult,
    OPENAI_API_BASE_URL,
    OPENAI_MAX_OUTPUT_TOKENS,
    OPENAI_MAX_STRUCTURED_OUTPUT_CHARACTERS,
    _safe_api_status_diagnostics,
    request_live_openai_recommendation,
)
from research_lab.openai_attempt_log import read_openai_recommendation_attempts
from research_lab.openai_contract import (
    openai_candidate_evidence_catalog,
    openai_material_limitation_ids,
)
from research_lab.openai_schemas import (
    LIVE_API_PROVENANCE,
    OPENAI_DRAFT_SCHEMA_VERSION,
    OPENAI_SCHEMA_INVALID_ARRAY_FIELDS,
    OPENAI_SCHEMA_INVALID_CODES,
    OPENAI_SCHEMA_INVALID_STAGES,
    OPENAI_SEMANTIC_INVALID_CODES,
    OPENAI_SELECTION_REASON_CODES,
    OpenAIRecommendationAttempt,
    OpenAIRecommendationDraft,
)
from research_lab.openai_serialization import (
    canonical_openai_recommendation_attempt_json,
    canonical_openai_recommendation_draft_json,
    openai_recommendation_attempt_to_dict,
    parse_openai_recommendation_attempt_json,
    recommendation_input_hash,
)
from research_lab.prompting import build_prompt_payload
from research_lab.recommendation import eligible_recommendation_candidates
from research_lab.serialization import _json_value


class LiveOpenAIAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.package = _package()
        self.draft = _valid_draft(self.package)

    def _assert_schema_diagnostic(
        self,
        response,
        stage,
        code,
        *,
        field=None,
        raw_markers=(),
    ):
        factory = _FakeClientFactory(response=response)
        result = _request(self.package, factory=factory)

        self.assertEqual(result.status, "schema_invalid")
        self.assertIn(stage, OPENAI_SCHEMA_INVALID_STAGES)
        self.assertIn(code, OPENAI_SCHEMA_INVALID_CODES)
        self.assertEqual(result.attempt.schema_invalid_stage, stage)
        self.assertEqual(result.attempt.schema_invalid_code, code)
        self.assertEqual(result.attempt.schema_invalid_field, field)
        self.assertIsNone(result.draft)
        self.assertIsNone(result.recommendation)
        self.assertIsNone(result.attempt.semantic_invalid_code)
        self.assertEqual(factory.calls, 1)
        self.assertEqual(factory.client_kwargs["max_retries"], 0)
        encoded = canonical_openai_recommendation_attempt_json(result.attempt)
        self.assertIn(f'"schema_invalid_stage":"{stage}"', encoded)
        self.assertIn(f'"schema_invalid_code":"{code}"', encoded)
        if field is None:
            self.assertNotIn("schema_invalid_field", encoded)
        else:
            self.assertIn(f'"schema_invalid_field":"{field}"', encoded)
        for marker in raw_markers:
            self.assertNotIn(marker, encoded)
        return result

    def test_completed_response_is_accepted_with_exact_request_contract(self) -> None:
        response = _response(self.draft)
        factory = _FakeClientFactory(response=response)

        result = _request(self.package, factory=factory)

        self.assertEqual(result.status, "accepted")
        self.assertEqual(factory.calls, 1)
        self.assertEqual(factory.client_kwargs["max_retries"], 0)
        self.assertEqual(factory.client_kwargs["timeout"], 60.0)
        self.assertEqual(factory.client_kwargs["base_url"], OPENAI_API_BASE_URL)
        self.assertEqual(factory.client_kwargs["admin_api_key"], "")
        self.assertEqual(factory.client_kwargs["organization"], "")
        self.assertEqual(factory.client_kwargs["project"], "")
        self.assertEqual(factory.client_kwargs["webhook_secret"], "")
        self.assertEqual(factory.client_kwargs["default_headers"], {})
        self.assertNotIn("api_key", canonical_openai_recommendation_attempt_json(result.attempt))
        request = factory.request_kwargs
        prompt = build_prompt_payload(self.package)
        limitation_instruction = (
            "Set limitation_ids to exactly "
            "openai_draft_contract.material_limitation_ids in the supplied order: "
            "include every listed ID exactly once and include no others, regardless "
            "of the selected candidate."
        )
        limitation_description = (
            "Copy the complete openai_draft_contract.material_limitation_ids list "
            "in the supplied order; include every ID exactly once and include no "
            "additional IDs. The required set is package-wide and does not depend "
            "on the selected candidate."
        )
        evidence_order_description = (
            "Return supporting_evidence_ids in lexicographic order; local "
            "normalization remains authoritative."
        )
        reason_order_description = (
            "Return selection_reason_codes in lexicographic order; local "
            "normalization remains authoritative."
        )
        self.assertEqual(DEFAULT_OPENAI_MODEL, "gpt-5.6-terra")
        self.assertEqual(request["model"], DEFAULT_OPENAI_MODEL)
        self.assertEqual(request["instructions"], prompt.system_prompt)
        self.assertEqual(request["input"], prompt.user_prompt)
        self.assertIn(limitation_instruction, request["instructions"])
        self.assertIn(
            "Return supporting_evidence_ids in lexicographic order.",
            request["instructions"],
        )
        self.assertIn(
            "Return selection_reason_codes in lexicographic order.",
            request["instructions"],
        )
        self.assertNotIn("test-key-not-real", request["instructions"])
        self.assertNotIn("test-key-not-real", request["input"])
        self.assertEqual(OPENAI_MAX_OUTPUT_TOKENS, 4000)
        self.assertEqual(request["max_output_tokens"], 4000)
        self.assertEqual(
            set(request),
            {
                "model",
                "instructions",
                "input",
                "text",
                "reasoning",
                "tools",
                "parallel_tool_calls",
                "background",
                "store",
                "stream",
                "max_output_tokens",
                "extra_headers",
            },
        )
        self.assertEqual(request["reasoning"], {"effort": "none"})
        self.assertEqual(request["tools"], [])
        self.assertIs(request["parallel_tool_calls"], False)
        self.assertIs(request["background"], False)
        self.assertIs(request["store"], False)
        self.assertIs(request["stream"], False)
        for omitted in (
            "conversation",
            "previous_response_id",
            "prompt_cache_key",
            "prompt_cache_options",
            "prompt_cache_retention",
        ):
            self.assertNotIn(omitted, request)
        self.assertEqual(
            request["extra_headers"],
            {"X-Client-Request-Id": "client-request-live-test-001"},
        )
        response_format = request["text"]["format"]
        self.assertEqual(set(request["text"]), {"format"})
        self.assertEqual(
            set(response_format),
            {"type", "name", "strict", "schema"},
        )
        self.assertEqual(response_format["type"], "json_schema")
        self.assertEqual(response_format["name"], "openai_recommendation_draft")
        self.assertIs(response_format["strict"], True)
        self.assertEqual(response_format["schema"], _json_value(prompt.response_schema))
        self.assertEqual(
            response_format["schema"]["properties"]["schema_version"],
            {"const": "1.0", "type": "string"},
        )
        self.assertEqual(
            response_format["schema"]["properties"]["selection_reason_codes"][
                "items"
            ],
            {
                "enum": sorted(OPENAI_SELECTION_REASON_CODES),
                "type": "string",
            },
        )
        self.assertEqual(
            response_format["schema"]["properties"]["supporting_evidence_ids"][
                "description"
            ],
            evidence_order_description,
        )
        self.assertEqual(
            response_format["schema"]["properties"]["selection_reason_codes"][
                "description"
            ],
            reason_order_description,
        )
        self.assertEqual(
            response_format["schema"]["properties"]["limitation_ids"][
                "description"
            ],
            limitation_description,
        )
        self.assertNotIn("uniqueItems", json.dumps(response_format["schema"]))
        self.assertEqual(result.attempt.input_token_count, 123)
        self.assertEqual(result.attempt.output_token_count, 45)
        self.assertEqual(result.attempt.response_id, "resp_test_001")
        self.assertEqual(result.attempt.server_request_id, "req_test_001")
        self.assertEqual(result.attempt.provenance_mode, LIVE_API_PROVENANCE)
        self.assertEqual(result.recommendation.provenance_mode, LIVE_API_PROVENANCE)

    def test_real_sdk_accepts_request_shape_through_mock_transport(self) -> None:
        captured = {}
        draft_json = canonical_openai_recommendation_draft_json(self.draft)
        result = _request(
            self.package,
            factory=_sdk_client_factory(
                [_sdk_message_payload(draft_json)],
                captured=captured,
            ),
        )

        self.assertEqual(result.status, "accepted")
        self.assertEqual(captured["body"]["model"], "gpt-5.6-terra")
        self.assertEqual(captured["body"]["reasoning"], {"effort": "none"})
        self.assertEqual(captured["body"]["max_output_tokens"], 4000)
        self.assertEqual(captured["body"]["store"], False)
        self.assertEqual(captured["body"]["background"], False)
        self.assertEqual(captured["body"]["tools"], [])
        self.assertEqual(captured["body"]["parallel_tool_calls"], False)
        self.assertEqual(
            captured["body"]["text"]["format"]["type"],
            "json_schema",
        )
        self.assertEqual(
            captured["body"]["text"]["format"]["schema"],
            _json_value(build_prompt_payload(self.package).response_schema),
        )
        self.assertEqual(
            captured["client_request_id"],
            "client-request-live-test-001",
        )
        self.assertEqual(result.attempt.server_request_id, "req_sdk_mock_001")

    def test_real_sdk_rejects_valid_json_plus_function_call(self) -> None:
        draft_json = canonical_openai_recommendation_draft_json(self.draft)
        with tempfile.TemporaryDirectory() as directory:
            attempt_log = Path(directory) / "attempts.jsonl"
            result = _request(
                self.package,
                factory=_sdk_client_factory(
                    [
                        _sdk_message_payload(draft_json),
                        {
                            "id": "fc_sdk_mock_001",
                            "type": "function_call",
                            "status": "completed",
                            "call_id": "call_sdk_mock_001",
                            "name": "raw_provider_function_marker",
                            "arguments": "{\"raw\":\"provider-content\"}",
                        },
                    ]
                ),
                attempt_log_path=attempt_log,
            )
            persisted = attempt_log.read_text(encoding="utf-8")

        self.assertEqual(result.status, "schema_invalid")
        self.assertIsNone(result.recommendation)
        self.assertIsNone(result.attempt.recommendation_id)
        encoded = canonical_openai_recommendation_attempt_json(result.attempt)
        self.assertNotIn("raw_provider_function_marker", encoded)
        self.assertNotIn("provider-content", encoded)
        self.assertNotIn("raw_provider_function_marker", persisted)
        self.assertNotIn("provider-content", persisted)

    def test_model_override_timeout_and_returned_model_mismatch_are_recorded(self) -> None:
        response = _response(self.draft, model="gpt-5-mini-returned-snapshot")
        factory = _FakeClientFactory(response=response)
        result = _request(
            self.package,
            factory=factory,
            environ={
                "OPENAI_API_KEY": "test-key-not-real",
                "RESEARCH_LAB_OPENAI_MODEL": "gpt-5-mini-configured-alias",
                "RESEARCH_LAB_OPENAI_TIMEOUT_SECONDS": "12.5",
            },
        )

        self.assertEqual(result.status, "accepted")
        self.assertEqual(factory.client_kwargs["timeout"], 12.5)
        self.assertEqual(result.attempt.model_id, "gpt-5-mini-configured-alias")
        self.assertEqual(result.attempt.returned_model_id, "gpt-5-mini-returned-snapshot")
        self.assertEqual(result.recommendation.model_identifier, "gpt-5-mini-returned-snapshot")

    def test_missing_request_ids_usage_and_returned_model_are_bounded(self) -> None:
        response = _response(
            self.draft,
            response_id=None,
            request_id=None,
            model=None,
            usage=None,
        )
        result = _request(self.package, factory=_FakeClientFactory(response=response))

        self.assertEqual(result.status, "accepted")
        self.assertIsNone(result.attempt.response_id)
        self.assertIsNone(result.attempt.server_request_id)
        self.assertIsNone(result.attempt.returned_model_id)
        self.assertIsNone(result.attempt.input_token_count)
        self.assertIsNone(result.attempt.output_token_count)
        self.assertEqual(result.recommendation.model_identifier, DEFAULT_OPENAI_MODEL)

    def test_refusal_never_persists_refusal_text(self) -> None:
        response = _response(
            self.draft,
            output_text=None,
            output=[
                _assistant_message(
                    content=[
                        SimpleNamespace(
                            type="refusal",
                            refusal="raw refusal with test-key-not-real",
                        )
                    ]
                )
            ],
        )
        result = _request(self.package, factory=_FakeClientFactory(response=response))

        self.assertEqual(result.status, "refused")
        encoded = canonical_openai_recommendation_attempt_json(result.attempt)
        self.assertNotIn("raw refusal", encoded)
        self.assertNotIn("test-key-not-real", encoded)

    def test_unexpected_output_structures_fail_closed_without_raw_storage(self) -> None:
        draft_json = canonical_openai_recommendation_draft_json(self.draft)
        message = _assistant_message(draft_json)
        cases = {
            "unknown_item": [
                message,
                SimpleNamespace(
                    type="unknown_provider_item",
                    raw="raw-unknown-output-marker",
                ),
            ],
            "reasoning_item": [
                SimpleNamespace(
                    type="reasoning",
                    encrypted_content="raw-reasoning-output-marker",
                ),
                message,
            ],
            "two_messages": [
                message,
                _assistant_message(draft_json),
            ],
            "extra_plain_text": [
                _assistant_message(
                    content=[
                        _output_text_part(draft_json),
                        _output_text_part("raw-extra-text-marker"),
                    ]
                )
            ],
            "empty_output": [],
        }
        for label, output in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                attempt_log = Path(directory) / "attempts.jsonl"
                result = _request(
                    self.package,
                    factory=_FakeClientFactory(
                        response=_response(
                            self.draft,
                            output_text=draft_json,
                            output=output,
                        )
                    ),
                    attempt_log_path=attempt_log,
                )

                self.assertEqual(result.status, "schema_invalid")
                self.assertIsNone(result.recommendation)
                self.assertIsNone(result.draft)
                self.assertIsNone(result.attempt.recommendation_id)
                persisted = attempt_log.read_text(encoding="utf-8")
                self.assertNotIn("raw-unknown-output-marker", persisted)
                self.assertNotIn("raw-reasoning-output-marker", persisted)
                self.assertNotIn("raw-extra-text-marker", persisted)
                self.assertNotIn(draft_json, persisted)

    def test_response_structure_diagnostic_codes_map_every_branch(self) -> None:
        draft_json = canonical_openai_recommendation_draft_json(self.draft)
        wrong_role = _assistant_message(draft_json)
        wrong_role.role = "provider-role-marker"
        wrong_status = _assistant_message(draft_json)
        wrong_status.status = "in_progress"
        cases = (
            (
                "unsafe_response_metadata",
                _response(
                    self.draft,
                    response_id="raw provider response marker",
                ),
                ("raw provider response marker",),
            ),
            (
                "output_cardinality",
                _response(self.draft, output=[]),
                (),
            ),
            (
                "unexpected_output_item",
                _response(
                    self.draft,
                    output=[
                        SimpleNamespace(
                            type="reasoning",
                            encrypted_content="raw-reasoning-marker",
                        )
                    ],
                ),
                ("raw-reasoning-marker",),
            ),
            ("message_role", _response(self.draft, output=[wrong_role]), ()),
            ("message_status", _response(self.draft, output=[wrong_status]), ()),
            (
                "content_cardinality",
                _response(
                    self.draft,
                    output=[_assistant_message(content=[])],
                ),
                (),
            ),
            (
                "unexpected_content_type",
                _response(
                    self.draft,
                    output=[
                        _assistant_message(
                            content=[
                                SimpleNamespace(
                                    type="provider_content",
                                    raw="raw-content-marker",
                                )
                            ]
                        )
                    ],
                ),
                ("raw-content-marker",),
            ),
            (
                "annotations_present",
                _response(
                    self.draft,
                    output=[
                        _assistant_message(
                            content=[
                                SimpleNamespace(
                                    type="output_text",
                                    text=draft_json,
                                    annotations=["raw-annotation-marker"],
                                )
                            ]
                        )
                    ],
                ),
                ("raw-annotation-marker",),
            ),
            (
                "text_missing",
                _response(
                    self.draft,
                    output=[
                        _assistant_message(
                            content=[SimpleNamespace(type="output_text", annotations=[])]
                        )
                    ],
                ),
                (),
            ),
            (
                "text_not_string",
                _response(
                    self.draft,
                    output=[
                        _assistant_message(
                            content=[
                                SimpleNamespace(
                                    type="output_text",
                                    text={"raw": "provider-marker"},
                                    annotations=[],
                                )
                            ]
                        )
                    ],
                ),
                ("provider-marker",),
            ),
            ("text_empty", _response(self.draft, output_text=""), ()),
            (
                "text_oversized",
                _response(self.draft, output_text="raw-oversized-marker" * 5_000),
                ("raw-oversized-marker",),
            ),
        )
        for code, response, markers in cases:
            with self.subTest(code=code):
                self._assert_schema_diagnostic(
                    response,
                    "response_structure",
                    code,
                    raw_markers=markers,
                )

    def test_json_parse_diagnostic_codes_map_every_branch(self) -> None:
        cases = (
            ("json_syntax", '{"raw":"provider-marker"'),
            (
                "duplicate_object_key",
                '{"schema_version":"1.0","schema_version":"raw-marker"}',
            ),
            ("nonfinite_number", '{"schema_version":NaN}'),
            ("non_object_root", '["raw-provider-marker"]'),
        )
        for code, output_text in cases:
            with self.subTest(code=code):
                self._assert_schema_diagnostic(
                    _response(self.draft, output_text=output_text),
                    "json_parse",
                    code,
                    raw_markers=("raw", "provider-marker"),
                )

    def test_data_driven_json_decoder_limits_use_bounded_diagnostic(self) -> None:
        cases = (
            (
                "oversized_integer",
                '{"schema_version":' + ("9" * 5_000) + "}",
                ValueError,
            ),
            (
                "deeply_nested",
                ("[" * 10_000) + '"raw-deep-provider-marker"' + ("]" * 10_000),
                RecursionError,
            ),
        )
        for name, output_text, expected_decoder_error in cases:
            with self.subTest(name=name):
                self.assertLessEqual(
                    len(output_text),
                    OPENAI_MAX_STRUCTURED_OUTPUT_CHARACTERS,
                )
                with self.assertRaises(expected_decoder_error) as raised:
                    json.loads(output_text)
                self.assertIs(type(raised.exception), expected_decoder_error)
                result = self._assert_schema_diagnostic(
                    _response(self.draft, output_text=output_text),
                    "json_parse",
                    "json_syntax",
                    raw_markers=(
                        output_text,
                        "raw-deep-provider-marker",
                        "Exceeds the limit",
                        "maximum recursion depth",
                        "Traceback",
                    ),
                )
                self.assertEqual(
                    result.attempt.safe_error_summary,
                    "OpenAI response did not match the required structured draft schema.",
                )

    def test_active_draft_validation_diagnostic_codes_map_every_branch(self) -> None:
        base = json.loads(canonical_openai_recommendation_draft_json(self.draft))

        def variant(**changes):
            value = json.loads(json.dumps(base))
            value.update(changes)
            return value

        missing = variant()
        del missing["selected_candidate_id"]
        unknown = variant(raw_provider_field="raw-provider-marker")
        first_reason = base["selection_reason_codes"][0]
        cases = (
            ("missing_field", missing),
            ("unknown_field", unknown),
            ("wrong_field_type", variant(ranked_candidate_ids="candidate-invalid")),
            ("invalid_identifier", variant(recommendation_input_id="invalid")),
            ("invalid_hash", variant(recommendation_input_hash="0" * 63)),
            ("empty_required_array", variant(ranked_candidate_ids=[])),
            (
                "duplicate_array_value",
                variant(selection_reason_codes=[first_reason, first_reason]),
            ),
            (
                "unsupported_reason_code",
                variant(selection_reason_codes=["unsupported_local_reason"]),
            ),
            ("invalid_schema_version", variant(schema_version="2.0")),
        )
        for code, payload in cases:
            with self.subTest(code=code):
                self._assert_schema_diagnostic(
                    _response(
                        self.draft,
                        output_text=json.dumps(payload, separators=(",", ":")),
                    ),
                    "draft_validation",
                    code,
                    raw_markers=("raw-provider-marker", "unsupported_local_reason"),
                )
        self.assertIn("array_order", OPENAI_SCHEMA_INVALID_CODES)

    def test_live_adapter_canonicalizes_each_set_like_array(self) -> None:
        self.assertEqual(
            OPENAI_SCHEMA_INVALID_ARRAY_FIELDS,
            frozenset(
                {
                    "supporting_evidence_ids",
                    "limitation_ids",
                    "selection_reason_codes",
                }
            ),
        )
        base = json.loads(canonical_openai_recommendation_draft_json(self.draft))
        for field_name in sorted(OPENAI_SCHEMA_INVALID_ARRAY_FIELDS):
            with self.subTest(field_name=field_name):
                payload = json.loads(json.dumps(base))
                payload[field_name] = list(reversed(payload[field_name]))
                factory = _FakeClientFactory(
                    response=_response(
                        self.draft,
                        output_text=json.dumps(payload, separators=(",", ":")),
                    )
                )
                result = _request(self.package, factory=factory)

                self.assertEqual(result.status, "accepted")
                self.assertEqual(
                    getattr(result.draft, field_name),
                    tuple(sorted(payload[field_name])),
                )
                self.assertIsNone(result.attempt.schema_invalid_stage)
                self.assertIsNone(result.attempt.schema_invalid_code)
                self.assertIsNone(result.attempt.schema_invalid_field)
                self.assertEqual(factory.calls, 1)
                self.assertEqual(factory.client_kwargs["max_retries"], 0)

    def test_provider_controlled_semantic_failures_receive_fixed_local_codes(self) -> None:
        ranked = self.draft.ranked_candidate_ids
        semantic_drafts = (
            (
                "input_id_mismatch",
                dataclasses.replace(
                    self.draft,
                    recommendation_input_id="recommendation-input-" + "0" * 24,
                ),
            ),
            (
                "input_hash_mismatch",
                dataclasses.replace(self.draft, recommendation_input_hash="0" * 64),
            ),
            (
                "candidate_ranking_mismatch",
                dataclasses.replace(
                    self.draft,
                    ranked_candidate_ids=("candidate-unknown", ranked[1]),
                    selected_candidate_id="candidate-unknown",
                ),
            ),
            (
                "selected_candidate_not_first",
                dataclasses.replace(self.draft, selected_candidate_id=ranked[1]),
            ),
            (
                "evidence_scope_mismatch",
                dataclasses.replace(
                    self.draft,
                    supporting_evidence_ids=("evidence-unknown",),
                ),
            ),
            (
                "limitation_set_mismatch",
                dataclasses.replace(
                    self.draft,
                    limitation_ids=("limitation-unknown",),
                ),
            ),
            (
                "candidate_ranking_mismatch",
                dataclasses.replace(
                    self.draft,
                    ranked_candidate_ids=(ranked[0],),
                ),
            ),
            (
                "reason_code_incompatible",
                dataclasses.replace(
                    self.draft,
                    selection_reason_codes=("addresses_documented_regression",),
                ),
            ),
        )
        for code, draft in semantic_drafts:
            with self.subTest(code=code):
                factory = _FakeClientFactory(response=_response(draft))
                result = _request(self.package, factory=factory)
                self.assertEqual(result.status, "semantic_invalid")
                self.assertIn(code, OPENAI_SEMANTIC_INVALID_CODES)
                self.assertEqual(result.attempt.semantic_invalid_code, code)
                self.assertIsNone(result.attempt.schema_invalid_stage)
                self.assertIsNone(result.attempt.schema_invalid_code)
                self.assertIsNotNone(result.attempt.response_hash)
                self.assertEqual(factory.calls, 1)
                self.assertEqual(factory.client_kwargs["max_retries"], 0)

    def test_semantic_invariants_are_bounded_and_untyped_errors_propagate(self) -> None:
        invariant_cases = (
            (
                "research_lab.openai_contract.validate_openai_recommendation_artifact",
                "finalized_recommendation_invariant",
            ),
            (
                "research_lab.openai_contract._bind_live_execution_validated",
                "live_binding_invariant",
            ),
        )
        for target, code in invariant_cases:
            with self.subTest(code=code):
                factory = _FakeClientFactory(response=_response(self.draft))
                with mock.patch(
                    target,
                    side_effect=OpenAIContractError("raw-internal-provider-marker"),
                ):
                    result = _request(self.package, factory=factory)
                self.assertEqual(result.status, "semantic_invalid")
                self.assertEqual(result.attempt.semantic_invalid_code, code)
                self.assertEqual(factory.calls, 1)
                self.assertEqual(factory.client_kwargs["max_retries"], 0)
                self.assertNotIn(
                    "raw-internal-provider-marker",
                    canonical_openai_recommendation_attempt_json(result.attempt),
                )

        for error in (ValueError("untyped-value"), RecursionError("untyped-recursion")):
            with self.subTest(error=type(error).__name__):
                factory = _FakeClientFactory(response=_response(self.draft))
                with mock.patch(
                    "research_lab.live_openai.finalize_openai_recommendation",
                    side_effect=error,
                ):
                    with self.assertRaises(type(error)):
                        _request(self.package, factory=factory)
                self.assertEqual(factory.calls, 1)
                self.assertEqual(factory.client_kwargs["max_retries"], 0)

    def test_noncompleted_response_states_fail_as_incomplete(self) -> None:
        for provider_status in ("incomplete", "failed", "cancelled", "queued"):
            with self.subTest(provider_status=provider_status):
                response = _response(self.draft, status=provider_status)
                result = _request(
                    self.package,
                    factory=_FakeClientFactory(response=response),
                )
                self.assertEqual(result.status, "incomplete")
                self.assertEqual(
                    result.attempt.provider_response_status,
                    provider_status,
                )
                self.assertIsNone(result.attempt.incomplete_reason)

    def test_incomplete_response_retains_only_closed_reason(self) -> None:
        for reason in ("max_output_tokens", "content_filter"):
            with self.subTest(reason=reason):
                factory = _FakeClientFactory(
                    response=_response(
                        self.draft,
                        status="incomplete",
                        output_text="raw-incomplete-output-marker",
                        incomplete_details=SimpleNamespace(reason=reason),
                    )
                )
                result = _request(
                    self.package,
                    factory=factory,
                )

                self.assertEqual(result.status, "incomplete")
                self.assertEqual(factory.calls, 1)
                self.assertEqual(factory.request_kwargs["max_output_tokens"], 4000)
                self.assertEqual(result.attempt.incomplete_reason, reason)
                encoded = canonical_openai_recommendation_attempt_json(result.attempt)
                self.assertIn(f'"incomplete_reason":"{reason}"', encoded)
                self.assertNotIn("raw-incomplete-output-marker", encoded)

    def test_missing_or_unsafe_incomplete_reason_is_discarded(self) -> None:
        missing_details = _response(self.draft, status="incomplete")
        del missing_details.incomplete_details
        responses = (
            missing_details,
            _response(
                self.draft,
                status="incomplete",
                incomplete_details=SimpleNamespace(),
            ),
            _response(
                self.draft,
                status="incomplete",
                incomplete_details=SimpleNamespace(reason=None),
            ),
            *(
                _response(
                    self.draft,
                    status="incomplete",
                    incomplete_details=SimpleNamespace(reason=reason),
                )
                for reason in (
                    "unknown_reason",
                    "max_output_tokens provider sentence",
                    "x" * 1_000,
                    {"reason": "max_output_tokens"},
                    123,
                )
            ),
        )
        for response in responses:
            with self.subTest(response=response):
                result = _request(
                    self.package,
                    factory=_FakeClientFactory(response=response),
                )

                self.assertEqual(result.status, "incomplete")
                self.assertIsNone(result.attempt.incomplete_reason)
                encoded = canonical_openai_recommendation_attempt_json(result.attempt)
                self.assertNotIn("incomplete_reason", encoded)
                self.assertNotIn("provider sentence", encoded)

    def test_missing_and_schema_invalid_output_fail_without_raw_storage(self) -> None:
        for output_text in (None, "", '{"raw":"provider-content"}', "x" * 65_537):
            with self.subTest(size=len(output_text or "")):
                response = _response(self.draft, output_text=output_text)
                result = _request(
                    self.package,
                    factory=_FakeClientFactory(response=response),
                )
                self.assertEqual(result.status, "schema_invalid")
                encoded = canonical_openai_recommendation_attempt_json(result.attempt)
                self.assertNotIn("provider-content", encoded)
                self.assertIsNone(result.draft)

    def test_semantic_invalid_draft_is_hashed_but_not_trusted(self) -> None:
        invalid = dataclasses.replace(self.draft, limitation_ids=())
        response = _response(invalid)
        result = _request(self.package, factory=_FakeClientFactory(response=response))

        self.assertEqual(result.status, "semantic_invalid")
        self.assertEqual(
            result.attempt.semantic_invalid_code,
            "limitation_set_mismatch",
        )
        self.assertEqual(result.draft, invalid)
        self.assertIsNotNone(result.attempt.response_hash)
        self.assertIsNone(result.recommendation)
        self.assertIsNone(result.attempt.recommendation_id)

    def test_missing_key_invalid_model_and_invalid_timeout_never_construct_client(self) -> None:
        environments = (
            {},
            {"OPENAI_API_KEY": "test-key-not-real", "RESEARCH_LAB_OPENAI_MODEL": "C:\\secret"},
            {"OPENAI_API_KEY": "test-key-not-real", "RESEARCH_LAB_OPENAI_TIMEOUT_SECONDS": "nan"},
            {"OPENAI_API_KEY": "test-key-not-real", "RESEARCH_LAB_OPENAI_TIMEOUT_SECONDS": "301"},
        )
        for environment in environments:
            with self.subTest(environment=tuple(environment)):
                factory = _FakeClientFactory(response=_response(self.draft))
                result = _request(
                    self.package,
                    factory=factory,
                    environ=environment,
                )
                self.assertEqual(result.status, "configuration_error")
                self.assertEqual(factory.calls, 0)

    def test_missing_sdk_is_a_configuration_error(self) -> None:
        result = _request(
            self.package,
            sdk_loader=lambda: (_ for _ in ()).throw(ImportError("missing")),
        )
        self.assertEqual(result.status, "configuration_error")
        self.assertNotIn("missing", result.attempt.safe_error_summary)

    def test_sdk_constructor_error_is_bounded_configuration_error(self) -> None:
        def failing_factory(**kwargs):
            raise openai.OpenAIError("raw constructor detail test-key-not-real")

        result = _request(self.package, factory=failing_factory)

        self.assertEqual(result.status, "configuration_error")
        encoded = canonical_openai_recommendation_attempt_json(result.attempt)
        self.assertNotIn("constructor detail", encoded)
        self.assertNotIn("test-key-not-real", encoded)

    def test_ambient_custom_headers_fail_closed_before_client_construction(self) -> None:
        factory = mock.Mock()
        with mock.patch.dict(
            "os.environ",
            {"OPENAI_CUSTOM_HEADERS": '{"Authorization":"Bearer secret"}'},
        ):
            result = request_live_openai_recommendation(
                self.package,
                environ={"OPENAI_API_KEY": "test-key-not-real"},
                _clock=lambda: self.package.generated_at + timedelta(seconds=1),
                _identifier_factory=lambda prefix: f"{prefix}-live-test-001",
                _sdk_loader=lambda: SimpleNamespace(OpenAI=factory),
            )

        self.assertEqual(result.status, "configuration_error")
        factory.assert_not_called()
        encoded = canonical_openai_recommendation_attempt_json(result.attempt)
        self.assertNotIn("Authorization", encoded)
        self.assertNotIn("Bearer secret", encoded)

    def test_official_sdk_errors_map_without_leaking_exception_content(self) -> None:
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        cases = (
            (
                openai.RateLimitError(
                    "raw body test-key-not-real",
                    response=httpx.Response(429, request=request),
                    body={"secret": "test-key-not-real"},
                ),
                "rate_limited",
            ),
            (openai.APITimeoutError(request=request), "transport_error"),
            (openai.APIConnectionError(request=request), "transport_error"),
            (
                openai.AuthenticationError(
                    "raw auth body",
                    response=httpx.Response(401, request=request),
                    body={"raw": "secret"},
                ),
                "configuration_error",
            ),
            (
                openai.BadRequestError(
                    "raw configuration body",
                    response=httpx.Response(400, request=request),
                    body={"raw": "secret"},
                ),
                "configuration_error",
            ),
        )
        for error, expected_status in cases:
            with self.subTest(error=type(error).__name__):
                result = _request(
                    self.package,
                    factory=_FakeClientFactory(error=error),
                )
                self.assertEqual(result.status, expected_status)
                encoded = canonical_openai_recommendation_attempt_json(result.attempt)
                self.assertNotIn("test-key-not-real", encoded)
                self.assertNotIn("raw body", encoded)
                self.assertNotIn("raw auth", encoded)

    def test_api_status_errors_capture_only_bounded_diagnostics(self) -> None:
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        cases = (
            (
                openai.AuthenticationError,
                401,
                "authentication_error",
                "configuration_error",
            ),
            (
                openai.PermissionDeniedError,
                403,
                "permission_denied",
                "configuration_error",
            ),
            (
                openai.BadRequestError,
                400,
                "bad_request",
                "configuration_error",
            ),
            (
                openai.NotFoundError,
                404,
                "not_found",
                "configuration_error",
            ),
            (
                openai.UnprocessableEntityError,
                422,
                "unprocessable_entity",
                "configuration_error",
            ),
            (openai.ConflictError, 409, "conflict", "transport_error"),
            (
                openai.InternalServerError,
                500,
                "internal_server_error",
                "transport_error",
            ),
            (openai.APIStatusError, 418, "api_status_error", "transport_error"),
        )
        for error_type, http_status, exception_category, expected_status in cases:
            with self.subTest(exception_category=exception_category):
                provider_type = "invalid_request_error"
                provider_code = f"{exception_category}_code"
                raw_marker = f"raw-provider-message-{exception_category}"
                response = httpx.Response(
                    http_status,
                    request=request,
                    headers={"x-request-id": f"req_{exception_category}_001"},
                )
                error = error_type(
                    raw_marker,
                    response=response,
                    body={
                        "type": provider_type,
                        "code": provider_code,
                        "provider_payload": {"secret": "test-key-not-real"},
                    },
                )
                factory = _FakeClientFactory(error=error)

                result = _request(self.package, factory=factory)

                self.assertEqual(factory.calls, 1)
                self.assertEqual(result.status, expected_status)
                self.assertEqual(
                    result.attempt.exception_category,
                    exception_category,
                )
                self.assertEqual(result.attempt.http_status, http_status)
                self.assertEqual(result.attempt.provider_error_type, provider_type)
                self.assertEqual(result.attempt.provider_error_code, provider_code)
                encoded = canonical_openai_recommendation_attempt_json(result.attempt)
                self.assertNotIn(raw_marker, encoded)
                self.assertNotIn("provider_payload", encoded)
                self.assertNotIn("test-key-not-real", encoded)

    def test_rate_limit_diagnostics_preserve_rate_limited_outcome(self) -> None:
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        error = openai.RateLimitError(
            "raw rate-limit response body",
            response=httpx.Response(429, request=request),
            body={
                "type": "rate_limit_error",
                "code": "rate_limit_exceeded",
                "raw": "provider-content",
            },
        )

        result = _request(
            self.package,
            factory=_FakeClientFactory(error=error),
        )

        self.assertEqual(result.status, "rate_limited")
        self.assertEqual(result.attempt.exception_category, "rate_limited")
        self.assertEqual(result.attempt.http_status, 429)
        self.assertEqual(result.attempt.provider_error_type, "rate_limit_error")
        self.assertEqual(result.attempt.provider_error_code, "rate_limit_exceeded")
        encoded = canonical_openai_recommendation_attempt_json(result.attempt)
        self.assertNotIn("raw rate-limit", encoded)
        self.assertNotIn("provider-content", encoded)

    def test_missing_api_status_metadata_is_recorded_as_null(self) -> None:
        class AuthenticationError(Exception):
            pass

        error = AuthenticationError("raw message must not be inspected")
        diagnostics = _safe_api_status_diagnostics(
            error,
            SimpleNamespace(AuthenticationError=AuthenticationError),
        )

        self.assertEqual(
            diagnostics,
            {
                "exception_category": "authentication_error",
                "http_status": None,
                "provider_error_type": None,
                "provider_error_code": None,
            },
        )

    def test_malicious_provider_type_and_code_are_dropped_without_fallback(self) -> None:
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        unsafe_pairs = (
            ("sentence like provider error", "https://example.invalid/error"),
            (r"C:\provider\error", "x" * 65),
            ("sk-abcdefghijklmnopqrstuvwxyz123456", '{"raw":"payload"}'),
        )
        for provider_type, provider_code in unsafe_pairs:
            with self.subTest(provider_type=provider_type[:24]):
                error = openai.BadRequestError(
                    "raw exception message test-key-not-real",
                    response=httpx.Response(400, request=request),
                    body={
                        "type": provider_type,
                        "code": provider_code,
                        "raw": "raw-provider-body",
                    },
                )

                result = _request(
                    self.package,
                    factory=_FakeClientFactory(error=error),
                )

                self.assertEqual(result.attempt.exception_category, "bad_request")
                self.assertEqual(result.attempt.http_status, 400)
                self.assertIsNone(result.attempt.provider_error_type)
                self.assertIsNone(result.attempt.provider_error_code)
                encoded = canonical_openai_recommendation_attempt_json(result.attempt)
                self.assertNotIn(provider_type, encoded)
                self.assertNotIn(provider_code, encoded)
                self.assertNotIn("raw exception message", encoded)
                self.assertNotIn("raw-provider-body", encoded)

    def test_unexpected_programming_error_is_not_swallowed(self) -> None:
        factory = _FakeClientFactory(error=RuntimeError("programming failure"))
        with self.assertRaisesRegex(RuntimeError, "programming failure"):
            _request(self.package, factory=factory)

    def test_unrelated_value_and_recursion_errors_are_not_swallowed(self) -> None:
        for error in (
            ValueError("unrelated value failure"),
            RecursionError("unrelated recursion failure"),
        ):
            with self.subTest(error_type=type(error).__name__):
                factory = _FakeClientFactory(error=error)
                with self.assertRaises(type(error)):
                    _request(self.package, factory=factory)
                self.assertEqual(factory.calls, 1)
                self.assertEqual(factory.client_kwargs["max_retries"], 0)

    def test_attempt_log_uses_shared_integrity_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "attempts.jsonl"
            result = _request(
                self.package,
                factory=_FakeClientFactory(response=_response(self.draft)),
                attempt_log_path=path,
            )

            self.assertEqual(read_openai_recommendation_attempts(path), [result.attempt])
            row = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(len(row["record_hash"]), 64)

    def test_live_attempt_round_trip_includes_bounded_provider_metadata(self) -> None:
        result = _request(
            self.package,
            factory=_FakeClientFactory(response=_response(self.draft)),
        )
        encoded = canonical_openai_recommendation_attempt_json(result.attempt)
        decoded = parse_openai_recommendation_attempt_json(encoded)

        self.assertEqual(decoded, result.attempt)
        data = openai_recommendation_attempt_to_dict(decoded)
        self.assertEqual(data["response_id"], "resp_test_001")
        self.assertEqual(data["provider_response_status"], "completed")


class LiveOpenAIContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.package = _package()
        self.draft = _valid_draft(self.package)
        self.result = _request(
            self.package,
            factory=_FakeClientFactory(response=_response(self.draft)),
        )

    def test_live_serialization_requires_all_four_exact_artifacts(self) -> None:
        with self.assertRaisesRegex(OpenAIContractError, r"accepted live attempt"):
            canonical_openai_recommendation_json(
                self.package,
                self.draft,
                self.result.recommendation,
            )
        encoded = canonical_openai_recommendation_json(
            self.package,
            self.draft,
            self.result.recommendation,
            self.result.attempt,
        )
        self.assertIn('"provenance_mode":"live_api"', encoded)
        with self.assertRaises(OpenAIContractError):
            canonical_openai_recommendation_json(
                self.package,
                dataclasses.replace(self.draft, limitation_ids=()),
                self.result.recommendation,
                self.result.attempt,
            )
        with self.assertRaises(OpenAIContractError):
            canonical_openai_recommendation_json(
                self.package,
                self.draft,
                self.result.recommendation,
                dataclasses.replace(
                    self.result.attempt,
                    response_hash="0" * 64,
                ),
            )

    def test_generic_serializer_rejects_live_openai_artifact(self) -> None:
        with self.assertRaises(ValidationError):
            recommendation_to_dict(self.result.recommendation, self.package)

    def test_reconstructed_or_relabelled_recommendation_cannot_serialize(self) -> None:
        forged = dataclasses.replace(
            self.result.recommendation,
            model_identifier="gpt-forged-model",
        )
        object.__setattr__(forged, "_validated_package_id", self.package.package_id)
        object.__setattr__(forged, "_validated_provider", "openai")
        with self.assertRaises(OpenAIContractError):
            openai_recommendation_to_dict(
                self.package,
                self.draft,
                forged,
                self.result.attempt,
            )

    def test_live_attempt_cannot_be_relabelled_simulated(self) -> None:
        with self.assertRaises(OpenAIContractError):
            dataclasses.replace(
                self.result.attempt,
                provenance_mode="simulated_offline",
            )


class LiveOpenAIDemoTests(unittest.TestCase):
    def test_deterministic_mode_never_invokes_live_requester(self) -> None:
        calls = 0

        def forbidden(_package):
            nonlocal calls
            calls += 1
            raise AssertionError("live requester must not be called")

        result = run_grounded_demo(
            "delivery",
            recommendation_mode="deterministic",
            live_requester=forbidden,
            stream=io.StringIO(),
        )
        self.assertEqual(calls, 0)
        self.assertEqual(result.recommendation.provider, "deterministic_fallback")

    def test_conflicting_output_arguments_make_zero_requester_calls(self) -> None:
        spy = _RequesterSpy()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exit_code = main(
                [
                    "--dataset",
                    "delivery",
                    "--recommendation-mode",
                    "openai",
                    "--output-dir",
                    str(root / "bundle"),
                    "--output",
                    str(root / "report.json"),
                ],
                stdout=io.StringIO(),
                stderr=io.StringIO(),
                live_requester=spy,
            )
        self.assertEqual(exit_code, 1)
        self.assertEqual(spy.calls, 0)

    def test_missing_bundle_parent_makes_zero_requester_calls(self) -> None:
        spy = _RequesterSpy()
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "missing" / "bundle"
            exit_code = main(
                [
                    "--dataset",
                    "delivery",
                    "--recommendation-mode",
                    "openai",
                    "--output-dir",
                    str(bundle),
                ],
                stdout=io.StringIO(),
                stderr=io.StringIO(),
                live_requester=spy,
            )
            self.assertFalse(bundle.exists())
        self.assertEqual(exit_code, 1)
        self.assertEqual(spy.calls, 0)

    def test_bundle_target_file_makes_zero_requester_calls(self) -> None:
        spy = _RequesterSpy()
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle"
            bundle.write_text("existing-file", encoding="utf-8")
            exit_code = main(
                [
                    "--dataset",
                    "delivery",
                    "--recommendation-mode",
                    "openai",
                    "--output-dir",
                    str(bundle),
                    "--overwrite",
                ],
                stdout=io.StringIO(),
                stderr=io.StringIO(),
                live_requester=spy,
            )
            self.assertEqual(bundle.read_text(encoding="utf-8"), "existing-file")
        self.assertEqual(exit_code, 1)
        self.assertEqual(spy.calls, 0)

    def test_existing_bundle_without_overwrite_makes_zero_requester_calls(self) -> None:
        spy = _RequesterSpy()
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle"
            bundle.mkdir()
            sentinel = bundle / "sentinel.txt"
            sentinel.write_text("keep", encoding="utf-8")
            exit_code = main(
                [
                    "--dataset",
                    "delivery",
                    "--recommendation-mode",
                    "both",
                    "--output-dir",
                    str(bundle),
                ],
                stdout=io.StringIO(),
                stderr=io.StringIO(),
                live_requester=spy,
            )
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
        self.assertEqual(exit_code, 1)
        self.assertEqual(spy.calls, 0)

    def test_invalid_mode_and_dataset_make_zero_requester_calls(self) -> None:
        for arguments in (
            ["--dataset", "delivery", "--recommendation-mode", "invalid"],
            ["--dataset", "invalid", "--recommendation-mode", "openai"],
        ):
            with self.subTest(arguments=arguments):
                spy = _RequesterSpy()
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        main(arguments, live_requester=spy)
                self.assertEqual(spy.calls, 0)

    def test_invalid_input_artifact_makes_zero_requester_calls(self) -> None:
        spy = _RequesterSpy()
        with tempfile.TemporaryDirectory() as directory:
            missing_sample_root = Path(directory) / "missing-sample-data"
            exit_code = main(
                ["--dataset", "delivery", "--recommendation-mode", "openai"],
                sample_root=missing_sample_root,
                stdout=io.StringIO(),
                stderr=io.StringIO(),
                live_requester=spy,
            )
        self.assertEqual(exit_code, 1)
        self.assertEqual(spy.calls, 0)

    def test_invalid_individual_artifact_plan_makes_zero_requester_calls(self) -> None:
        spy = _RequesterSpy()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exit_code = main(
                [
                    "--dataset",
                    "delivery",
                    "--recommendation-mode",
                    "both",
                    "--output",
                    str(root / "report.json"),
                    "--recommendation-output",
                    str(root / "recommendation.json"),
                ],
                stdout=io.StringIO(),
                stderr=io.StringIO(),
                live_requester=spy,
            )
            self.assertEqual(list(root.iterdir()), [])
        self.assertEqual(exit_code, 1)
        self.assertEqual(spy.calls, 0)

    def test_unwritable_output_parent_makes_zero_requester_calls(self) -> None:
        spy = _RequesterSpy()
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle"
            with mock.patch("research_lab.demo.os.access", return_value=False):
                exit_code = main(
                    [
                        "--dataset",
                        "delivery",
                        "--recommendation-mode",
                        "openai",
                        "--output-dir",
                        str(bundle),
                    ],
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                    live_requester=spy,
                )
            self.assertFalse(bundle.exists())
        self.assertEqual(exit_code, 1)
        self.assertEqual(spy.calls, 0)

    def test_invalid_attempt_log_paths_make_zero_requester_calls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            malformed = root / "malformed.jsonl"
            malformed.write_text("raw-malformed-attempt-log", encoding="utf-8")
            paths = (root / "missing" / "attempts.jsonl", malformed)
            for path in paths:
                with self.subTest(path=path):
                    spy = _RequesterSpy()
                    with self.assertRaises(ResearchLabError):
                        run_grounded_demo(
                            "delivery",
                            recommendation_mode="openai",
                            live_requester=spy,
                            openai_attempt_log_path=path,
                            stream=io.StringIO(),
                        )
                    self.assertEqual(spy.calls, 0)

    def test_attempt_log_cannot_overlap_bundle_before_request(self) -> None:
        spy = _RequesterSpy()
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle"
            bundle.mkdir()
            sentinel = bundle / "sentinel.txt"
            sentinel.write_text("keep", encoding="utf-8")
            with self.assertRaises(OutputError):
                run_grounded_demo(
                    "delivery",
                    recommendation_mode="both",
                    live_requester=spy,
                    output_dir=bundle,
                    openai_attempt_log_path=bundle / "attempts.jsonl",
                    overwrite=True,
                    stream=io.StringIO(),
                )
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
        self.assertEqual(spy.calls, 0)

    def test_openai_mode_failure_exits_nonzero_without_fallback_display(self) -> None:
        stream = io.StringIO()
        errors = io.StringIO()
        exit_code = main(
            ["--dataset", "delivery", "--recommendation-mode", "openai"],
            stdout=stream,
            stderr=errors,
            live_requester=_failed_requester,
        )
        self.assertEqual(exit_code, 1)
        self.assertEqual(stream.getvalue(), "")
        self.assertIn("configuration_error", errors.getvalue())
        self.assertNotIn("test-key-not-real", errors.getvalue())

    def test_openai_failure_leaves_no_preflighted_bundle_residue(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            with self.assertRaises(OpenAIContractError):
                run_grounded_demo(
                    "delivery",
                    recommendation_mode="openai",
                    live_requester=_failed_requester,
                    output_dir=bundle,
                    stream=io.StringIO(),
                )

            self.assertFalse(bundle.exists())
            self.assertEqual(list(root.glob(".bundle.tmp-*")), [])
            self.assertEqual(list(root.glob(".bundle.backup-*")), [])

    def test_openai_mode_accepts_exact_live_result_and_artifacts(self) -> None:
        def accepted_requester(package):
            draft = _valid_draft(package)
            return _request(
                package,
                factory=_FakeClientFactory(response=_response(draft)),
            )

        with tempfile.TemporaryDirectory() as temporary_directory:
            bundle = Path(temporary_directory) / "bundle"
            stream = io.StringIO()
            result = run_grounded_demo(
                "delivery",
                recommendation_mode="openai",
                live_requester=accepted_requester,
                output_dir=bundle,
                stream=stream,
            )

            self.assertEqual(result.recommendation.provider, "openai")
            self.assertEqual(
                result.recommendation.provenance_mode,
                LIVE_API_PROVENANCE,
            )
            self.assertIn("OpenAI result: accepted (live_api)", stream.getvalue())
            self.assertTrue((bundle / "openai_attempt.json").is_file())
            self.assertTrue((bundle / "openai_recommendation.json").is_file())
            manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["recommendation_mode"], "openai")
            self.assertIs(manifest["openai"]["accepted"], True)

    def test_both_mode_preserves_deterministic_output_after_live_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            bundle = Path(temporary_directory) / "bundle"
            stream = io.StringIO()
            result = run_grounded_demo(
                "delivery",
                recommendation_mode="both",
                live_requester=_failed_requester,
                output_dir=bundle,
                stream=stream,
            )

            self.assertEqual(result.recommendation.provider, "deterministic_fallback")
            self.assertIn("OpenAI unavailable or rejected", stream.getvalue())
            self.assertTrue((bundle / "openai_attempt.json").is_file())
            self.assertTrue((bundle / "manifest.json").is_file())
            self.assertFalse((bundle / "openai_recommendation.json").exists())
            manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["recommendation_mode"], "both")
            self.assertIs(manifest["openai"]["accepted"], False)

    def test_incomplete_reason_bundle_matches_attempt_and_preserves_fallback(self) -> None:
        factories = []

        def incomplete_requester(package):
            factory = _FakeClientFactory(
                response=_response(
                    _valid_draft(package),
                    status="incomplete",
                    output_text="raw-incomplete-bundle-marker",
                    incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                )
            )
            factories.append(factory)
            return _request(package, factory=factory)

        with tempfile.TemporaryDirectory() as temporary_directory:
            bundle = Path(temporary_directory) / "bundle"
            result = run_grounded_demo(
                "delivery",
                recommendation_mode="both",
                live_requester=incomplete_requester,
                output_dir=bundle,
                stream=io.StringIO(),
            )

            attempt_text = (bundle / "openai_attempt.json").read_text(encoding="utf-8")
            manifest_text = (bundle / "manifest.json").read_text(encoding="utf-8")
            attempt = json.loads(attempt_text)
            manifest = json.loads(manifest_text)["openai"]
            self.assertEqual(result.recommendation.provider, "deterministic_fallback")
            self.assertEqual(len(factories), 1)
            self.assertEqual(factories[0].calls, 1)
            self.assertEqual(factories[0].client_kwargs["max_retries"], 0)
            self.assertEqual(attempt["incomplete_reason"], "max_output_tokens")
            self.assertEqual(
                manifest["incomplete_reason"],
                attempt["incomplete_reason"],
            )
            self.assertFalse((bundle / "openai_recommendation.json").exists())
            self.assertNotIn(
                "raw-incomplete-bundle-marker",
                attempt_text + manifest_text,
            )

    def test_refusal_bundle_contains_only_safe_attempt_artifact(self) -> None:
        def refused_requester(package):
            response = _response(
                _valid_draft(package),
                output_text=None,
                output=[
                    _assistant_message(
                        content=[
                            SimpleNamespace(
                                type="refusal",
                                refusal="raw-refusal-bundle-marker",
                            )
                        ]
                    )
                ],
            )
            return _request(
                package,
                factory=_FakeClientFactory(response=response),
            )

        self._assert_attempt_only_bundle(refused_requester, "refused")

    def test_api_status_failure_bundle_contains_bounded_diagnostics(self) -> None:
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")

        def rejected_requester(package):
            return _request(
                package,
                factory=_FakeClientFactory(
                    error=openai.PermissionDeniedError(
                        "raw permission response",
                        response=httpx.Response(403, request=request),
                        body={
                            "type": "permission_error",
                            "code": "project_not_permitted",
                            "raw": "provider-payload-marker",
                        },
                    )
                ),
            )

        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle"
            result = run_grounded_demo(
                "delivery",
                recommendation_mode="both",
                live_requester=rejected_requester,
                output_dir=bundle,
                stream=io.StringIO(),
            )

            self.assertEqual(result.recommendation.provider, "deterministic_fallback")
            self.assertFalse((bundle / "openai_recommendation.json").exists())
            attempt_text = (bundle / "openai_attempt.json").read_text(encoding="utf-8")
            manifest_text = (bundle / "manifest.json").read_text(encoding="utf-8")
            attempt = json.loads(attempt_text)
            manifest = json.loads(manifest_text)["openai"]
            for document in (attempt, manifest):
                self.assertEqual(document["exception_category"], "permission_denied")
                self.assertEqual(document["http_status"], 403)
                self.assertEqual(document["provider_error_type"], "permission_error")
                self.assertEqual(
                    document["provider_error_code"],
                    "project_not_permitted",
                )
            encoded = attempt_text + manifest_text
            self.assertNotIn("raw permission response", encoded)
            self.assertNotIn("provider-payload-marker", encoded)

    def test_timeout_bundle_contains_only_safe_attempt_artifact(self) -> None:
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")

        def timeout_requester(package):
            return _request(
                package,
                factory=_FakeClientFactory(
                    error=openai.APITimeoutError(request=request)
                ),
            )

        self._assert_attempt_only_bundle(timeout_requester, "transport_error")

    def test_schema_invalid_bundle_contains_only_safe_attempt_artifact(self) -> None:
        def schema_invalid_requester(package):
            return _request(
                package,
                factory=_FakeClientFactory(
                    response=_response(
                        _valid_draft(package),
                        output_text='{\"raw\":\"schema-bundle-marker\"}',
                    )
                ),
            )

        self._assert_attempt_only_bundle(
            schema_invalid_requester,
            "schema_invalid",
            schema_diagnostic=("draft_validation", "missing_field"),
        )

    def test_normalized_provider_ids_are_not_persisted_after_semantic_rejection(self) -> None:
        factories = []

        def semantic_invalid_requester(package):
            draft = _valid_draft(package)
            payload = json.loads(canonical_openai_recommendation_draft_json(draft))
            payload["supporting_evidence_ids"] = [
                "evidence-raw-array-order-z",
                "evidence-raw-array-order-a",
            ]
            factory = _FakeClientFactory(
                response=_response(
                    draft,
                    output_text=json.dumps(payload, separators=(",", ":")),
                )
            )
            factories.append(factory)
            return _request(package, factory=factory)

        self._assert_attempt_only_bundle(
            semantic_invalid_requester,
            "semantic_invalid",
            semantic_diagnostic="evidence_scope_mismatch",
        )
        self.assertEqual(len(factories), 1)
        self.assertEqual(factories[0].calls, 1)
        self.assertEqual(factories[0].client_kwargs["max_retries"], 0)

    def test_escaped_json_failures_publish_safe_verified_bundles(self) -> None:
        cases = (
            (
                "oversized-integer",
                '{"schema_version":' + ("9" * 5_000) + "}",
            ),
            (
                "deeply-nested",
                ("[" * 10_000) + '"raw-deep-provider-marker"' + ("]" * 10_000),
            ),
        )
        for name, output_text in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                factories = []

                def requester(package):
                    factory = _FakeClientFactory(
                        response=_response(
                            _valid_draft(package),
                            output_text=output_text,
                        )
                    )
                    factories.append(factory)
                    return _request(package, factory=factory)

                bundle = Path(directory) / "bundle"
                stream = io.StringIO()
                result = run_grounded_demo(
                    "delivery",
                    recommendation_mode="both",
                    live_requester=requester,
                    output_dir=bundle,
                    stream=stream,
                )

                self.assertEqual(result.recommendation.provider, "deterministic_fallback")
                self.assertEqual(len(factories), 1)
                factory = factories[0]
                self.assertEqual(factory.calls, 1)
                self.assertEqual(factory.client_kwargs["max_retries"], 0)
                self.assertTrue((bundle / "openai_attempt.json").is_file())
                self.assertTrue((bundle / "manifest.json").is_file())
                self.assertFalse((bundle / "openai_recommendation.json").exists())
                attempt_text = (bundle / "openai_attempt.json").read_text(
                    encoding="utf-8"
                )
                manifest_text = (bundle / "manifest.json").read_text(
                    encoding="utf-8"
                )
                attempt = json.loads(attempt_text)
                manifest = json.loads(manifest_text)["openai"]
                for document in (attempt, manifest):
                    self.assertEqual(document["status"], "schema_invalid")
                    self.assertEqual(document["schema_invalid_stage"], "json_parse")
                    self.assertEqual(document["schema_invalid_code"], "json_syntax")
                persisted_and_printed = attempt_text + manifest_text + stream.getvalue()
                for forbidden in (
                    output_text,
                    "raw-deep-provider-marker",
                    "Exceeds the limit",
                    "maximum recursion depth",
                    "Traceback",
                    "provider payload",
                ):
                    self.assertNotIn(forbidden, persisted_and_printed)

    def test_semantic_invalid_bundle_contains_only_safe_attempt_artifact(self) -> None:
        def semantic_invalid_requester(package):
            invalid = dataclasses.replace(
                _valid_draft(package),
                supporting_evidence_ids=("evidence-raw-provider-semantic-marker",),
            )
            return _request(
                package,
                factory=_FakeClientFactory(response=_response(invalid)),
            )

        self._assert_attempt_only_bundle(
            semantic_invalid_requester,
            "semantic_invalid",
            semantic_diagnostic="evidence_scope_mismatch",
        )

    def test_both_mode_disagreement_is_explicit_and_artifacts_are_exact(self) -> None:
        def disagreeing_requester(package):
            draft = _valid_draft(package, selected_index=1)
            return _request(
                package,
                factory=_FakeClientFactory(response=_response(draft)),
            )

        with tempfile.TemporaryDirectory() as temporary_directory:
            bundle = Path(temporary_directory) / "bundle"
            stream = io.StringIO()
            result = run_grounded_demo(
                "delivery",
                recommendation_mode="both",
                live_requester=disagreeing_requester,
                output_dir=bundle,
                stream=stream,
            )

            self.assertEqual(result.recommendation.provider, "deterministic_fallback")
            self.assertIn("OpenAI comparison: disagreement", stream.getvalue())
            self.assertTrue((bundle / "openai_recommendation.json").is_file())
            manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["openai"]["recommendation_hash"]), 64)

    def test_both_mode_agreement_is_explicit(self) -> None:
        def agreeing_requester(package):
            deterministic = run_grounded_demo("delivery", stream=io.StringIO())
            deterministic_id = deterministic.recommendation.candidate_id
            eligible = eligible_recommendation_candidates(package)
            selected_index = next(
                index
                for index, candidate in enumerate(eligible)
                if candidate.candidate_id == deterministic_id
            )
            draft = _valid_draft(package, selected_index=selected_index)
            return _request(
                package,
                factory=_FakeClientFactory(response=_response(draft)),
            )

        stream = io.StringIO()
        run_grounded_demo(
            "delivery",
            recommendation_mode="both",
            live_requester=agreeing_requester,
            stream=stream,
        )
        self.assertIn("OpenAI comparison: agreement", stream.getvalue())

    def test_openai_bundle_write_failure_keeps_atomic_behavior(self) -> None:
        def accepted_requester(package):
            draft = _valid_draft(package)
            return _request(
                package,
                factory=_FakeClientFactory(response=_response(draft)),
            )

        with tempfile.TemporaryDirectory() as temporary_directory:
            bundle = Path(temporary_directory) / "bundle"
            with mock.patch(
                "research_lab.demo._write_bundle_file",
                side_effect=OSError("injected live bundle write failure"),
            ):
                with self.assertRaises(OutputError):
                    run_grounded_demo(
                        "delivery",
                        recommendation_mode="openai",
                        live_requester=accepted_requester,
                        output_dir=bundle,
                        stream=io.StringIO(),
                    )
            self.assertFalse(bundle.exists())

    def _assert_attempt_only_bundle(
        self,
        requester,
        expected_status,
        *,
        schema_diagnostic=None,
        semantic_diagnostic=None,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle"
            stream = io.StringIO()
            result = run_grounded_demo(
                "delivery",
                recommendation_mode="both",
                live_requester=requester,
                output_dir=bundle,
                stream=stream,
            )

            self.assertEqual(result.recommendation.provider, "deterministic_fallback")
            self.assertTrue((bundle / "openai_attempt.json").is_file())
            self.assertTrue((bundle / "manifest.json").is_file())
            self.assertFalse((bundle / "openai_recommendation.json").exists())
            attempt = json.loads(
                (bundle / "openai_attempt.json").read_text(encoding="utf-8")
            )
            manifest = json.loads(
                (bundle / "manifest.json").read_text(encoding="utf-8")
            )["openai"]
            self.assertEqual(attempt["status"], expected_status)
            self.assertIsNone(attempt["recommendation_id"])
            if schema_diagnostic is not None:
                expected_stage, expected_code, *expected_fields = schema_diagnostic
                expected_field = expected_fields[0] if expected_fields else None
                for document in (attempt, manifest):
                    self.assertEqual(
                        document["schema_invalid_stage"],
                        expected_stage,
                    )
                    self.assertEqual(
                        document["schema_invalid_code"],
                        expected_code,
                    )
                    if expected_field is None:
                        self.assertNotIn("schema_invalid_field", document)
                    else:
                        self.assertEqual(
                            document["schema_invalid_field"],
                            expected_field,
                        )
            if semantic_diagnostic is not None:
                for document in (attempt, manifest):
                    self.assertEqual(
                        document["semantic_invalid_code"],
                        semantic_diagnostic,
                    )
            for field_name in (
                "exception_category",
                "http_status",
                "provider_error_type",
                "provider_error_code",
                "incomplete_reason",
                *(
                    ()
                    if schema_diagnostic is not None
                    else ("schema_invalid_stage", "schema_invalid_code")
                ),
                *(
                    ()
                    if schema_diagnostic is not None and len(schema_diagnostic) == 3
                    else ("schema_invalid_field",)
                ),
                *(
                    ()
                    if semantic_diagnostic is not None
                    else ("semantic_invalid_code",)
                ),
            ):
                self.assertNotIn(field_name, attempt)
                self.assertNotIn(field_name, manifest)
            encoded = json.dumps(attempt) + json.dumps(manifest) + stream.getvalue()
            for raw_marker in (
                "raw-refusal-bundle-marker",
                "schema-bundle-marker",
                "raw-provider-semantic-marker",
                "raw-array-order",
                "test-key-not-real",
            ):
                self.assertNotIn(raw_marker, encoded)


def _package():
    return run_grounded_demo("delivery", stream=io.StringIO()).recommendation_input


def _valid_draft(package, *, selected_index=0):
    eligible = eligible_recommendation_candidates(package)
    selected = eligible[selected_index]
    ranked = (selected,) + tuple(item for item in eligible if item != selected)
    references = openai_candidate_evidence_catalog(selected)
    relationships = {item.relationship for item in references.values()}
    source_types = {item.source_type for item in references.values()}
    reasons = []
    if relationships & {"defines_candidate_variable", "tests_candidate_variable"}:
        reasons.append("strongest_direct_evidence")
    if selected.limitation_refs and "documents_candidate_limitation" in relationships:
        reasons.append("tests_unresolved_limitation")
    classification = package.research_report.shared_event_comparison.classification
    if classification == "improved":
        reasons.append("validates_observed_improvement")
    elif classification == "regressed" and "addresses_current_change" in relationships:
        reasons.append("addresses_documented_regression")
    elif classification == "mixed":
        reasons.append("resolves_conflicting_metrics")
    if "experiment" in source_types:
        reasons.append("strongest_relevant_prior_experiment")
    if selected.priority == max(item.priority for item in eligible):
        reasons.append("highest_expected_information_gain")
    return OpenAIRecommendationDraft(
        schema_version=OPENAI_DRAFT_SCHEMA_VERSION,
        recommendation_input_id=package.package_id,
        recommendation_input_hash=recommendation_input_hash(package),
        ranked_candidate_ids=tuple(item.candidate_id for item in ranked),
        selected_candidate_id=selected.candidate_id,
        supporting_evidence_ids=tuple(sorted(references)),
        limitation_ids=openai_material_limitation_ids(package),
        selection_reason_codes=tuple(sorted(reasons)),
    )


def _response(
    draft,
    *,
    status="completed",
    output_text=...,
    output=None,
    response_id="resp_test_001",
    request_id="req_test_001",
    model=DEFAULT_OPENAI_MODEL,
    usage=...,
    incomplete_details=None,
):
    if output_text is ...:
        output_text = canonical_openai_recommendation_draft_json(draft)
    if output is None:
        output = (
            [_assistant_message(output_text)]
            if isinstance(output_text, str)
            else []
        )
    if usage is ...:
        usage = SimpleNamespace(input_tokens=123, output_tokens=45)
    return SimpleNamespace(
        status=status,
        output_text=output_text,
        output=output,
        id=response_id,
        _request_id=request_id,
        model=model,
        usage=usage,
        incomplete_details=incomplete_details,
    )


def _output_text_part(text):
    return SimpleNamespace(type="output_text", text=text, annotations=[])


def _assistant_message(text=None, *, content=None):
    if content is None:
        content = [_output_text_part(text)]
    return SimpleNamespace(
        id="msg_test_001",
        type="message",
        status="completed",
        role="assistant",
        content=content,
    )


def _sdk_message_payload(text):
    return {
        "id": "msg_sdk_mock_001",
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [
            {
                "type": "output_text",
                "text": text,
                "annotations": [],
            }
        ],
    }


def _sdk_client_factory(output, *, captured=None):
    captured = {} if captured is None else captured

    def handler(request):
        captured["body"] = json.loads(request.content)
        captured["client_request_id"] = request.headers.get("x-client-request-id")
        return httpx.Response(
            200,
            headers={"x-request-id": "req_sdk_mock_001"},
            json={
                "id": "resp_sdk_mock_001",
                "object": "response",
                "created_at": 1_700_000_000,
                "status": "completed",
                "model": DEFAULT_OPENAI_MODEL,
                "output": output,
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": [],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                },
            },
            request=request,
        )

    def factory(**kwargs):
        return openai.OpenAI(
            **kwargs,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    return factory


def _request(
    package,
    *,
    factory=None,
    environ=None,
    sdk_loader=None,
    attempt_log_path=None,
):
    return request_live_openai_recommendation(
        package,
        attempt_log_path=attempt_log_path,
        environ=(
            {"OPENAI_API_KEY": "test-key-not-real"}
            if environ is None
            else environ
        ),
        _client_factory=factory,
        _clock=lambda: package.generated_at + timedelta(seconds=1),
        _identifier_factory=lambda prefix: f"{prefix}-live-test-001",
        _sdk_loader=sdk_loader,
    )


class _FakeResponses:
    def __init__(self, owner, *, response=None, error=None):
        self.owner = owner
        self.response = response
        self.error = error

    def create(self, **kwargs):
        self.owner.calls += 1
        self.owner.request_kwargs = kwargs
        if self.error is not None:
            raise self.error
        return self.response


class _FakeClient:
    def __init__(self, owner, *, response=None, error=None):
        self.responses = _FakeResponses(owner, response=response, error=error)
        self.closed = False

    def close(self):
        self.closed = True


class _FakeClientFactory:
    def __init__(self, *, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = 0
        self.client_kwargs = None
        self.request_kwargs = None

    def __call__(self, **kwargs):
        self.client_kwargs = kwargs
        return _FakeClient(self, response=self.response, error=self.error)


class _RequesterSpy:
    def __init__(self):
        self.calls = 0

    def __call__(self, _package):
        self.calls += 1
        raise AssertionError("live requester must not run before local preflight")


def _failed_requester(package):
    return _request(package, environ={})


if __name__ == "__main__":
    unittest.main()
