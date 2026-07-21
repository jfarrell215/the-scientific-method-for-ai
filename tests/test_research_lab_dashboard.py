from __future__ import annotations

from datetime import timedelta
import io
import json
from pathlib import Path
import re
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

from research_lab.dashboard import (
    SUBTITLE,
    SUPPORTED_OPENAI_STATES,
    TITLE,
    _safe_json_for_html,
    build_dashboard_html,
    generate_dashboard,
    main,
)
from research_lab.demo import run_grounded_demo
from research_lab.exceptions import OpenAIContractError, OutputError
from research_lab.live_openai import DEFAULT_OPENAI_MODEL, request_live_openai_recommendation
from research_lab.openai_artifacts import build_validated_openai_bundle_artifacts
from research_lab.openai_contract import (
    openai_candidate_evidence_catalog,
    openai_material_limitation_ids,
)
from research_lab.openai_schemas import OPENAI_DRAFT_SCHEMA_VERSION, OpenAIRecommendationDraft
from research_lab.openai_serialization import (
    canonical_openai_recommendation_draft_json,
    recommendation_input_hash,
)
from research_lab.recommendation import eligible_recommendation_candidates
from research_lab.assistant_serialization import (
    canonical_recommendation_input_json,
    canonical_recommendation_json,
)
from research_lab.serialization import canonical_research_report_json


class DashboardTests(unittest.TestCase):
    def test_command_generates_nonempty_self_contained_dashboard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "artifacts" / "dashboard" / "index.html"
            stdout = io.StringIO()

            with mock.patch(
                "research_lab.live_openai.request_live_openai_recommendation",
                side_effect=AssertionError("dashboard must not make an OpenAI request"),
            ):
                with mock.patch("sys.stdout", stdout):
                    result = main(["--output", str(output)])

            self.assertEqual(result, 0)
            html = output.read_text(encoding="utf-8")
            self.assertGreater(len(html), 10_000)
            self.assertTrue(html.startswith("<!doctype html>"))
            self.assertIn(str(output), stdout.getvalue())
            for dataset in ("delivery", "soccer"):
                for filename in (
                    "research_report.json",
                    "recommendation_input.json",
                    "recommendation.json",
                ):
                    self.assertTrue((output.parent / dataset / filename).is_file())

    def test_both_domains_titles_ids_and_switching_data_are_embedded(self) -> None:
        data = _dashboard_data(build_dashboard_html())

        self.assertEqual(data["title"], TITLE)
        self.assertEqual(data["subtitle"], SUBTITLE)
        self.assertEqual(
            [domain["label"] for domain in data["domains"]],
            ["Delivery Forecasting", "Soccer Forecasting"],
        )
        self.assertEqual(
            [domain["deterministic"]["recommendation_id"] for domain in data["domains"]],
            [
                "recommendation-bce5c1e820c5c9cbb7ac6446",
                "recommendation-5d1bcb2d73dcd7acd6bdd262",
            ],
        )
        html = build_dashboard_html()
        self.assertIn("domain-button", html)
        self.assertIn('button.addEventListener("click"', html)
        self.assertIn("render(domain)", html)

    def test_accepted_and_nonaccepted_openai_states_render_safely(self) -> None:
        package = _package("delivery")
        soccer_package = _package("soccer")
        accepted_factory = _FakeClientFactory(_response(_valid_draft(package)))
        accepted = _request(package, factory=accepted_factory)
        rejected = request_live_openai_recommendation(
            soccer_package,
            environ={},
            _clock=lambda: soccer_package.generated_at + timedelta(seconds=1),
            _identifier_factory=lambda prefix: f"{prefix}-dashboard-rejected",
        )

        data = _dashboard_data(
            build_dashboard_html(
                openai_results={"delivery": accepted, "soccer": rejected}
            )
        )

        delivery, soccer = data["domains"]
        self.assertEqual(accepted_factory.calls, 1)
        self.assertEqual(delivery["openai"]["status"], "accepted")
        self.assertTrue(delivery["openai"]["accepted"])
        self.assertEqual(
            delivery["openai"]["recommendation_id"],
            accepted.recommendation.recommendation_id,
        )
        self.assertEqual(soccer["openai"]["status"], "configuration_error")
        self.assertFalse(soccer["openai"]["accepted"])
        self.assertTrue(soccer["openai"]["fallback_preserved"])
        self.assertIn(
            "safe_error_summary",
            {item["field"] for item in soccer["openai"]["diagnostics"]},
        )
        agreement_check = next(
            check
            for check in delivery["integrity"]
            if check["label"] == "Attempt / manifest agreement"
        )
        self.assertEqual(agreement_check["status"], "not_verified")
        self.assertIn("no validated manifest evidence", agreement_check["detail"])

    def test_verified_accepted_bundle_is_ingested_and_copied_safely(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "verified-bundle"
            demo, accepted, factory = _write_verified_bundle(bundle)
            output = root / "dashboard" / "index.html"

            with mock.patch(
                "research_lab.live_openai.request_live_openai_recommendation",
                side_effect=AssertionError("dashboard must not make an OpenAI request"),
            ):
                generate_dashboard(output, openai_bundle=bundle)

            html = output.read_text(encoding="utf-8")
            data = _dashboard_data(html)
            delivery = data["domains"][0]
            openai = delivery["openai"]
            self.assertEqual(factory.calls, 1)
            self.assertEqual(openai["status"], "accepted")
            self.assertEqual(openai["configured_model"], DEFAULT_OPENAI_MODEL)
            self.assertEqual(
                openai["candidate_id"], accepted.recommendation.candidate_id
            )
            self.assertTrue(openai["agreement"])
            self.assertEqual(
                openai["recommendation_id"],
                accepted.recommendation.recommendation_id,
            )
            self.assertEqual(
                openai["evidence_ids"],
                [item.source_id for item in accepted.recommendation.evidence],
            )
            self.assertEqual(
                openai["limitation_ids"],
                list(openai_material_limitation_ids(demo.recommendation_input)),
            )
            self.assertEqual(len(openai["limitation_ids"]), 7)
            self.assertEqual(openai["reason_codes"], [])
            self.assertEqual(
                openai["reason_codes_message"],
                "Not persisted in the verified artifact bundle",
            )
            agreement_check = next(
                check
                for check in delivery["integrity"]
                if check["label"] == "Attempt / manifest agreement"
            )
            self.assertEqual(agreement_check["status"], "pass")
            copied_names = {item["label"] for item in delivery["artifacts"]}
            self.assertEqual(
                copied_names,
                {
                    "manifest.json",
                    "openai_attempt.json",
                    "openai_recommendation.json",
                    "recommendation.json",
                    "recommendation_input.json",
                    "research_report.json",
                },
            )
            for artifact in delivery["artifacts"]:
                self.assertFalse(artifact["href"].startswith(("/", "http:")))
                self.assertTrue((output.parent / artifact["href"]).is_file())
            self.assertIn("GPT-selected supporting evidence", html)
            self.assertIn("Package-wide required limitations", html)
            self.assertIn("Human Review Required", html)
            self.assertNotIn("test-key-not-real", html)
            for reason_code in accepted.draft.selection_reason_codes:
                self.assertNotIn(reason_code, html)

    def test_unverifiable_bundle_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "verified-bundle"
            _write_verified_bundle(bundle)
            manifest = bundle / "manifest.json"
            manifest.write_text(
                manifest.read_text(encoding="utf-8").replace(
                    '"accepted":true', '"accepted":false'
                ),
                encoding="utf-8",
            )

            with self.assertRaises((OpenAIContractError, OutputError)):
                generate_dashboard(root / "dashboard" / "index.html", openai_bundle=bundle)

            manifest.write_text(
                manifest.read_text(encoding="utf-8").replace(
                    '"accepted":false', '"accepted":true'
                ),
                encoding="utf-8",
            )
            (bundle / "unexpected.json").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(OutputError):
                generate_dashboard(root / "other" / "index.html", openai_bundle=bundle)

    def test_verified_bundle_generation_is_byte_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "verified-bundle"
            _write_verified_bundle(bundle)
            first = root / "first" / "index.html"
            second = root / "second" / "index.html"

            generate_dashboard(first, openai_bundle=bundle)
            generate_dashboard(second, openai_bundle=bundle)

            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_cli_accepts_verified_openai_bundle_without_api_calls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "verified-bundle"
            _write_verified_bundle(bundle)
            output = root / "dashboard" / "index.html"

            with mock.patch(
                "research_lab.live_openai.request_live_openai_recommendation",
                side_effect=AssertionError("dashboard must not make an OpenAI request"),
            ):
                result = main(
                    [
                        "--openai-bundle",
                        str(bundle),
                        "--output",
                        str(output),
                    ]
                )

            self.assertEqual(result, 0)
            self.assertTrue(output.is_file())

    def test_schema_diagnostics_never_include_raw_provider_content(self) -> None:
        package = _package()
        marker = "RAW_PROVIDER_BODY_DO_NOT_RENDER"
        factory = _FakeClientFactory(_response(_valid_draft(package), output_text=marker))
        result = _request(package, factory=factory)

        html = build_dashboard_html(openai_results={"delivery": result})
        data = _dashboard_data(html)

        self.assertEqual(result.status, "schema_invalid")
        self.assertEqual(factory.calls, 1)
        self.assertNotIn(marker, html)
        self.assertEqual(data["domains"][0]["openai"]["status"], "schema_invalid")
        diagnostic_fields = {
            item["field"] for item in data["domains"][0]["openai"]["diagnostics"]
        }
        self.assertIn("schema_invalid_stage", diagnostic_fields)
        self.assertIn("schema_invalid_code", diagnostic_fields)
        for forbidden in (
            "raw_response",
            "provider_payload",
            "request_arguments",
            "traceback",
            "api_key",
        ):
            self.assertNotIn(forbidden, html.lower())

    def test_artifact_derived_html_is_script_safe_and_rendered_with_text_content(self) -> None:
        hostile = "</script><script>window.compromised=true</script>&"
        encoded = _safe_json_for_html({"value": hostile})

        self.assertNotIn("<script>", encoded)
        self.assertNotIn("</script>", encoded)
        self.assertNotIn("&", encoded)
        self.assertEqual(json.loads(encoded)["value"], hostile)
        html = build_dashboard_html()
        self.assertIn("element.textContent = String(text)", html)
        self.assertNotIn("innerHTML", html)

    def test_dashboard_has_no_external_dependencies_or_network_urls(self) -> None:
        html = build_dashboard_html()

        self.assertIsNone(re.search(r"https?://", html, flags=re.IGNORECASE))
        self.assertNotIn("<link", html.lower())
        self.assertNotIn("<script src=", html.lower())
        self.assertNotIn("@import", html.lower())
        self.assertNotIn("fetch(", html)
        self.assertNotIn("XMLHttpRequest", html)

    def test_human_review_and_no_automatic_execution_are_explicit(self) -> None:
        html = build_dashboard_html()
        data = _dashboard_data(html)

        self.assertIn("Human Review Required", html)
        self.assertIn("Accept for Experiment", html)
        self.assertIn("Modify", html)
        self.assertIn("Defer", html)
        self.assertIn("Reject", html)
        for domain in data["domains"]:
            statement = domain["human_control"]["statement"]
            self.assertTrue(domain["human_control"]["required"])
            self.assertIn("never edits, retrains, deploys, or executes", statement)
            no_execution = next(
                check
                for check in domain["integrity"]
                if check["label"] == "No automatic execution"
            )
            self.assertEqual(no_execution["status"], "pass")

    def test_identical_inputs_generate_byte_identical_html(self) -> None:
        first = build_dashboard_html()
        second = build_dashboard_html()

        self.assertEqual(first.encode("utf-8"), second.encode("utf-8"))

    def test_generated_artifact_links_are_relative_and_existing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dashboard" / "index.html"
            generate_dashboard(output)
            data = _dashboard_data(output.read_text(encoding="utf-8"))

            for domain in data["domains"]:
                self.assertEqual(
                    [item["label"] for item in domain["artifacts"]],
                    [
                        "research_report.json",
                        "recommendation_input.json",
                        "recommendation.json",
                    ],
                )
                for item in domain["artifacts"]:
                    self.assertFalse(item["href"].startswith(("/", "http:")))
                    self.assertTrue((output.parent / item["href"]).is_file())

    def test_all_public_openai_states_are_declared(self) -> None:
        self.assertEqual(
            SUPPORTED_OPENAI_STATES,
            (
                "accepted",
                "semantic_invalid",
                "schema_invalid",
                "incomplete",
                "rejected",
                "configuration_error",
                "transport_error",
                "rate_limited",
                "simulated_offline",
                "not_supplied",
            ),
        )

    def test_malformed_dashboard_inputs_fail_closed(self) -> None:
        with self.assertRaises(OpenAIContractError):
            build_dashboard_html(openai_results={"unknown": object()})
        with self.assertRaises(OpenAIContractError):
            build_dashboard_html(openai_results={"delivery": object()})
        with self.assertRaises(OutputError):
            build_dashboard_html(
                artifact_links={
                    "delivery": (
                        {
                            "label": "research_report.json",
                            "href": "https://example.invalid/report.json",
                        },
                    )
                }
            )


def _dashboard_data(html: str):
    match = re.search(
        r'<script id="dashboard-data" type="application/json">(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    if match is None:
        raise AssertionError("dashboard data block is missing")
    return json.loads(match.group(1))


def _package(dataset="delivery"):
    return run_grounded_demo(dataset, stream=io.StringIO()).recommendation_input


def _valid_draft(package):
    eligible = eligible_recommendation_candidates(package)
    selected = eligible[0]
    references = openai_candidate_evidence_catalog(selected)
    reasons = [
        "highest_expected_information_gain",
        "strongest_relevant_prior_experiment",
        "tests_unresolved_limitation",
        "validates_observed_improvement",
    ]
    return OpenAIRecommendationDraft(
        schema_version=OPENAI_DRAFT_SCHEMA_VERSION,
        recommendation_input_id=package.package_id,
        recommendation_input_hash=recommendation_input_hash(package),
        ranked_candidate_ids=tuple(item.candidate_id for item in eligible),
        selected_candidate_id=selected.candidate_id,
        supporting_evidence_ids=tuple(references),
        limitation_ids=openai_material_limitation_ids(package),
        selection_reason_codes=tuple(reasons),
    )


def _response(draft, *, output_text=...):
    if output_text is ...:
        output_text = canonical_openai_recommendation_draft_json(draft)
    message = SimpleNamespace(
        id="msg_dashboard_001",
        type="message",
        status="completed",
        role="assistant",
        content=[
            SimpleNamespace(type="output_text", text=output_text, annotations=[])
        ],
    )
    return SimpleNamespace(
        status="completed",
        output_text=output_text,
        output=[message],
        id="resp_dashboard_001",
        _request_id="req_dashboard_001",
        model=DEFAULT_OPENAI_MODEL,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        incomplete_details=None,
    )


def _request(package, *, factory):
    return request_live_openai_recommendation(
        package,
        environ={"OPENAI_API_KEY": "test-key-not-real"},
        _client_factory=factory,
        _clock=lambda: package.generated_at + timedelta(seconds=1),
        _identifier_factory=lambda prefix: f"{prefix}-dashboard-test",
    )


class _FakeResponses:
    def __init__(self, owner, response):
        self.owner = owner
        self.response = response

    def create(self, **kwargs):
        self.owner.calls += 1
        self.owner.request = kwargs
        return self.response


class _FakeClient:
    def __init__(self, owner, response):
        self.responses = _FakeResponses(owner, response)

    def close(self):
        return None


class _FakeClientFactory:
    def __init__(self, response):
        self.response = response
        self.calls = 0
        self.request = None
        self.client_kwargs = None

    def __call__(self, **kwargs):
        self.client_kwargs = kwargs
        return _FakeClient(self, self.response)


def _write_verified_bundle(directory: Path):
    demo = run_grounded_demo("delivery", stream=io.StringIO())
    package = demo.recommendation_input
    factory = _FakeClientFactory(_response(_valid_draft(package)))
    accepted = _request(package, factory=factory)
    artifacts = {
        "research_report.json": canonical_research_report_json(
            demo.research_report
        )
        + "\n",
        "recommendation_input.json": canonical_recommendation_input_json(package)
        + "\n",
        "recommendation.json": canonical_recommendation_json(
            demo.recommendation,
            package,
        )
        + "\n",
    }
    artifacts.update(
        build_validated_openai_bundle_artifacts(
            package,
            accepted,
            recommendation_mode="both",
        )
    )
    directory.mkdir(parents=True)
    for filename, content in artifacts.items():
        (directory / filename).write_text(content, encoding="utf-8", newline="\n")
    return demo, accepted, factory


if __name__ == "__main__":
    unittest.main()
