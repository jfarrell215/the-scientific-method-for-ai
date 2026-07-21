# The Scientific Method for AI

## An Evidence-Based Research Platform

The Scientific Method for AI pursues truth through verified data, AI-assisted
reasoning, and human judgment.

**Evidence Before Automation.**

## Why We Built This

Modern AI can generate ideas quickly. Speed is useful, but it is not evidence.
Trustworthy adoption also requires reproducible evaluation, explicit lineage,
integrity checks, conservative failure behavior, and accountable human review.

The Scientific Method for AI turns those requirements into a research workflow.
It helps a team compare model versions, preserve the evidence behind a proposed
experiment, and ask AI to reason only within a verified decision boundary.

## The Problem

An opaque recommendation can sound confident while relying on incomplete data,
an uncontrolled comparison, invented evidence, or assumptions that cannot be
reproduced. If that recommendation is allowed to alter a production system
automatically, a weak inference can become an irreversible action.

Research decisions need a visible chain from input records to evaluation,
comparison, recommendation, integrity verification, and final human judgment.

## The Solution

This repository implements a domain-independent Research Lab that:

1. Strictly ingests versioned prediction and outcome records.
2. Matches outcomes to predictions and evaluates model versions deterministically.
3. Compares versions on shared events and produces a canonical research report.
4. Builds a validated `RecommendationInput` containing controlled experiment
   candidates, trusted evidence, constraints, and material limitations.
5. Produces a deterministic fallback recommendation.
6. Optionally asks GPT-5.6 to rank only the prevalidated candidates and return
   only approved identifiers through strict Structured Outputs.
7. Revalidates the response against the exact input, lineage, evidence,
   limitations, ranking rules, and integrity hashes before trusting it.
8. Presents the evidence in a local dashboard for explicit human review.

The platform does not deploy, retrain, edit, or execute a model automatically.

## Workflow

```mermaid
flowchart LR
    A[Verified data and context] --> B[Deterministic research engine]
    B --> C[Canonical report and RecommendationInput]
    C --> D[Deterministic fallback]
    C --> E[GPT-5.6 identifier-only analysis]
    E --> F[Structural and semantic validation]
    D --> G[Integrity-verified artifacts]
    F --> G
    G --> H[Human review]
    H --> I[Decision]
```

## Build Week Demonstration

The repository includes two isolated demonstration domains that use the same
Research Lab code:

- **Delivery forecasting:** synthetic late-delivery predictions compare model
  versions before proposing one controlled follow-up experiment.
- **Soccer forecasting:** sanitized synthetic event-total classifications show
  that the same schemas, evaluation, recommendation, and integrity workflow can
  operate in a second domain.

Both datasets under `sample_data/` are synthetic demonstration data. Their
metrics are reproducible examples, not claims of real-world model performance or
validated production outcomes.

## Core Principles

- **Evidence before conclusions:** recommendations must cite trusted records.
- **Deterministic validation:** the same canonical inputs produce the same local
  report and deterministic recommendation.
- **Transparent lineage:** report, package, experiment, evidence, and
  recommendation identifiers remain linked.
- **Reproducibility:** canonical serialization and pinned API dependencies make
  results inspectable and repeatable.
- **Fail-closed behavior:** malformed, unsupported, corrupted, ambiguous, or
  semantically inconsistent inputs are rejected.
- **Human accountability:** every recommendation requires human review.
- **AI as collaborator:** GPT-5.6 may rank bounded options; it is not an
  autonomous authority.

## GPT-5.6 Integration

The optional live adapter uses the OpenAI Responses API with the default model
`gpt-5.6-terra`. It makes one synchronous request with SDK retries disabled,
reasoning effort `none`, `store=False`, `background=False`, `stream=False`, and
no tools or parallel tool calls. The maximum output-token budget is `4000`.

GPT-5.6 receives a canonical, safety-checked recommendation package and a strict
identifier-only JSON Schema. It may rank eligible experiment candidates, select
one candidate, cite supplied evidence IDs, reproduce the package-wide limitation
IDs, and choose from approved reason codes. It cannot supply trusted prose,
metrics, model changes, success criteria, provider identity, or authorization to
act. Local parsing and semantic finalization remain authoritative.

The deterministic mode is the default and requires no API key. Live mode requires
`OPENAI_API_KEY` in the process environment. Raw prompts, responses, provider
payloads, and API keys are not persisted in the verified artifact bundle.

## How Codex Was Used

Codex accelerated implementation, test creation, adversarial auditing, live
adapter iteration, dashboard development, documentation, and verification. The
human project owner retained product direction, approved each milestone, made
the final judgment calls, and controlled every commit and live request.

## Safety and Boundaries

The platform does not automatically:

- deploy code;
- retrain production models;
- change production systems;
- make irreversible decisions;
- bypass human review.

The dashboard's review buttons update local visual state only. They do not write
files, publish artifacts, or execute experiments.

## Dashboard

Generate the dependency-free static dashboard from the repository root:

```powershell
python -m research_lab.dashboard --output artifacts/dashboard/index.html
```

For a repeated generation, add `--overwrite`. To display a persisted accepted
OpenAI result, supply a previously verified public bundle:

```powershell
python -m research_lab.dashboard --openai-bundle path/to/verified-bundle --output artifacts/dashboard/index.html --overwrite
```

Serve the generated directory locally so its relative artifact links resolve:

```powershell
python -m http.server 8000 --directory artifacts/dashboard
```

Then open `http://localhost:8000/`. The dashboard makes no network requests and
uses no CDN or external runtime dependency.

## Installation and Usage

The current verified environment uses Python `3.12.13`. From the repository
root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The requirements include the official OpenAI SDK pinned to `openai==2.45.0`.

Run deterministic synthetic demonstrations:

```powershell
python -m research_lab.demo --dataset delivery --recommendation-mode deterministic
python -m research_lab.demo --dataset soccer --recommendation-mode deterministic
```

Publish a local deterministic artifact bundle:

```powershell
python -m research_lab.demo --dataset delivery --recommendation-mode deterministic --output-dir artifacts/delivery-demo
```

After setting `OPENAI_API_KEY` through a secure process-environment mechanism,
run the bounded live path with deterministic fallback retained:

```powershell
python -m research_lab.demo --dataset delivery --recommendation-mode both --output-dir artifacts/delivery-both
```

Optional live configuration variables are:

- `RESEARCH_LAB_OPENAI_MODEL`, default `gpt-5.6-terra`
- `RESEARCH_LAB_OPENAI_TIMEOUT_SECONDS`, default `60`, accepted range `1` to
  `300`

Run the complete test suite:

```powershell
python -m unittest discover -s tests -v
```

Current standalone verification on July 20, 2026: **424 tests passed with zero
failures and zero errors**.

## Repository Structure

| Path | Purpose |
| --- | --- |
| `research_lab/` | Domain-neutral schemas, ingestion, evaluation, comparison, recommendations, OpenAI boundary, integrity logs, and dashboard |
| `sample_data/delivery/` | Synthetic non-sports delivery demonstration |
| `sample_data/soccer/` | Sanitized synthetic soccer demonstration |
| `tests/test_research_lab*.py` | Research Lab unit, contract, integrity, adapter, and dashboard tests |
| `docs/build-week/` | Build Week demo, production, Devpost, and submission materials |

## Testing and Integrity

Persistent JSONL logs use canonical records with SHA-256 integrity hashes.
Duplicate conflicts, malformed rows, unsupported schema versions, and corrupted
history fail closed. Recommendation artifacts are validated against their exact
input package before publication. The dashboard accepts a persisted OpenAI bundle
only after verifying its exact public file set, canonical bytes, hashes, lineage,
attempt/manifest agreement, and accepted recommendation binding.

The test suite covers deterministic evaluation, cross-domain matching, immutable
schemas, canonical serialization, append-only logs, recommendation grounding,
prompt safety, mocked OpenAI Responses API behavior, bounded diagnostics,
artifact publication, and dashboard rendering.

## Build Week Origin

This standalone Build Week research platform was created in days using
principles developed during several months of work on the broader Systemic Edge
forecasting research project. This public repository contains only the isolated,
domain-independent Research Lab, its synthetic demonstrations, tests, dashboard,
and submission documentation. The broader forecasting project is prior work and
is intentionally not included here.

## Vision

AI should strengthen scientific thinking rather than replace it. The goal is a
future in which machine reasoning helps people ask better questions, preserve
better evidence, and make more accountable decisions.

**Evidence Before Automation.**
