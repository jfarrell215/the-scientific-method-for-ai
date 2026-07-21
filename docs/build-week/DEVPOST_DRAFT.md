# Devpost Draft

## Project Title

The Scientific Method for AI

## Tagline

Evidence Before Automation.

## One-Line Description

An evidence-based research platform that combines deterministic evaluation,
bounded GPT-5.6 reasoning, verified artifacts, and accountable human review.

## Inspiration

Modern AI can propose changes faster than teams can verify them. That speed is
valuable, but a confident recommendation is not automatically reproducible,
grounded, or safe to act on. We wanted to explore a different relationship with
AI: one in which machine reasoning strengthens the scientific method instead of
replacing it.

The project is guided by a simple principle: **Evidence Before Automation.**
Before a recommendation is trusted, its inputs, comparison, evidence, lineage,
limitations, and integrity should be inspectable. Before anyone acts, a human
should remain accountable for the decision.

## What It Does

The Scientific Method for AI is a domain-independent Research Lab for comparing
model versions and proposing controlled follow-up experiments.

It:

- ingests strict, versioned prediction and outcome records;
- matches outcomes and evaluates model versions deterministically;
- compares versions on shared events;
- produces a canonical research report with explicit lineage;
- constructs controlled experiment candidates with trusted evidence,
  constraints, and package-wide limitations;
- always provides a deterministic recommendation;
- can optionally ask GPT-5.6 to rank only the validated candidates and cite only
  supplied identifiers;
- revalidates the complete structured response locally before trusting it;
- publishes integrity-checked artifacts; and
- presents the result in a static dashboard for human review.

The platform does not automatically deploy code, retrain a production model,
change a production system, or make an irreversible decision.

## Build Week Demonstration

The repository includes two isolated synthetic examples:

1. A non-sports delivery forecasting example compares late-delivery prediction
   versions and proposes one controlled experiment.
2. A soccer forecasting example exercises the same schemas, evaluation,
   recommendation, and integrity workflow in a different domain.

These examples demonstrate the platform's behavior. They are not production
performance claims or real-world validation results.

## How We Built It

The platform is implemented as a domain-neutral Python package. Its workflow is
split into strict boundaries:

1. Versioned schemas and validation establish trusted inputs.
2. Deterministic ingestion, matching, evaluation, and comparison produce a
   canonical report.
3. Recommendation construction permits candidates that represent one controlled
   model-affecting change while holding other relevant variables constant.
4. Canonical serialization and SHA-256 integrity hashes protect persistent
   records and append-only logs.
5. An optional OpenAI Responses API adapter requests strict identifier-only
   output.
6. Complete-response validation, local draft parsing, exact-input
   reconciliation, and semantic finalization fail closed.
7. A dependency-free static HTML dashboard renders deterministic and verified
   persisted results without external network or CDN dependencies.

The same Research Lab code runs both demonstration domains.

## How GPT-5.6 Is Used

The optional live adapter uses `gpt-5.6-terra` through the OpenAI Responses API.
GPT-5.6 receives a canonical, safety-checked recommendation package and a strict
JSON Schema. It may rank eligible candidate IDs, select one candidate, cite
trusted evidence IDs, reproduce the required limitation IDs, and choose approved
reason codes.

Its authority is deliberately narrow. GPT-5.6 cannot invent trusted metrics,
rewrite the experiment, provide deployable code, change provider identity, or
authorize an action. The adapter uses no tools, disables SDK retries, does not
store the provider request, and retains deterministic fallback behavior. A live
draft becomes a trusted recommendation only after complete local structural and
semantic validation against the exact input package.

## How Codex Was Used

Codex accelerated the Build Week implementation by helping inspect the existing
codebase, implement the isolated Research Lab, write focused tests, run
adversarial audits, harden the OpenAI boundary, iterate on bounded diagnostics,
build and visually inspect the dashboard, and prepare the submission materials.

The human project owner set the product direction, approved each milestone,
controlled live requests and commits, and retained final judgment throughout.

## Challenges

### Preserving deterministic trust around generative output

The central challenge was allowing GPT-5.6 to contribute useful reasoning
without letting provider output become authority by default. We addressed this
with strict identifier-only output, exact package binding, complete-response
inspection, local canonicalization for set-like arrays, semantic revalidation,
and deterministic fallback.

### Failing closed without retaining unsafe diagnostics

Provider failures must be understandable without persisting raw prompts,
responses, payloads, exception messages, or credentials. The adapter records
small closed diagnostic enums for rejection, incomplete, schema-invalid, and
semantic-invalid outcomes while discarding provider-controlled content.

### Making the workflow domain-independent

The Research Lab had to express evaluation, evidence, controlled changes,
limitations, and decisions without embedding sports or delivery logic. Running
the same pipeline over two synthetic domains helped expose assumptions and keep
the core contracts neutral.

### Communicating trust honestly

The dashboard distinguishes deterministic results, verified persisted OpenAI
artifacts, unavailable fields, package-wide limitations, and local-only human
review controls. It does not display an integrity PASS unless a manifest was
actually loaded and verified.

## Accomplishments

- Built a standalone deterministic research workflow over strict versioned
  schemas.
- Added canonical serialization, immutable records, SHA-256 integrity, and
  append-only JSONL verification.
- Implemented a bounded live GPT-5.6 adapter with strict Structured Outputs,
  complete-response validation, semantic finalization, and no autonomous tools.
- Preserved deterministic behavior for every live failure mode.
- Added safe, closed diagnostics without persisting raw provider content.
- Demonstrated the same code across synthetic delivery and soccer domains.
- Built a responsive, dependency-free dashboard with verified artifact bundle
  ingestion and explicit human review.
- Established a broad automated test suite covering successful and adversarial
  paths.

## What We Learned

Structured output is only one layer of trust. A response can satisfy a provider
schema and still conflict with the exact input, omit required grounding, or
misrepresent a limitation. The most important boundary is semantic: every
identifier and relationship must reconcile to the same verified package.

We also learned that useful observability does not require saving raw provider
content. Closed, locally generated diagnostic codes can identify the failed
validation branch while preserving privacy and fail-closed behavior.

Finally, deterministic fallback is not merely error handling. It creates a
stable baseline against which AI-assisted reasoning can be compared honestly.

## What's Next

- Add more synthetic and user-supplied research domains through the same strict
  contracts.
- Improve dashboard accessibility and evidence exploration.
- Add documented import adapters without weakening core validation.
- Study how human reviewers use deterministic and AI-assisted recommendations
  together.
- Extend reproducible experiment tracking while keeping execution outside the
  recommendation boundary.

The next steps will preserve the project's central constraint: recommendations
inform accountable decisions; they do not take irreversible action themselves.

## Built With

- Python 3.12
- OpenAI Responses API
- GPT-5.6 Terra
- OpenAI Python SDK 2.45.0
- Codex
- Python `unittest`
- Static HTML, CSS, and JavaScript
- Canonical JSON, JSONL, and SHA-256 integrity verification

## Prior Work Disclosure

This standalone Build Week Research Lab was created in days using principles
developed during several months of work on the broader Systemic Edge forecasting
research project. This clean public repository contains only the Build Week
deliverable: the isolated, domain-independent Research Lab, its OpenAI
integration, tests, dashboard, synthetic examples, and submission materials.
The broader forecasting project is prior work and is not included here.

## Links

- Repository: _Add the new public repository URL after final approval and creation._
- Demo video: _Add the public YouTube URL after final approval and upload._

**Evidence Before Automation.**
