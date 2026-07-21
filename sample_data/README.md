# Research Lab sample data

These small datasets are entirely synthetic and exist only to demonstrate the
domain-neutral Research Lab workflow. They contain no production records,
credentials, customer information, or unresolved repository artifacts.

Both directories use the same canonical prediction and outcome CSV schemas:

- `delivery`: binary late-delivery forecasts. Version `v2` adds synthetic
  traffic conditions and improves without becoming perfect. It also has wider
  evaluated coverage and one pending prediction.
- `soccer`: sanitized synthetic over/under classifications. Version `v2`
  improves without becoming perfect, adds one evaluated event, and includes a
  pending prediction; the outcomes also include one orphan event.

Unknown CSV columns are rejected. Additional domain context belongs in the
`metadata` column as a JSON object.

Each directory also contains evidence-grounding files:

- `model_context.json`: two immutable model-version contexts with documented
  inputs, limitations, prohibited inputs, and developer hypotheses.
- `version_change.json`: one explicit controlled change with structured success
  criteria and explicitly prioritized, evidence-linked experiment candidates.
- `experiments.jsonl`: one earlier synthetic experiment in the existing
  integrity-hashed append-only envelope. These rows are historical evidence;
  they use explicit normalized outcome values and are not silently
  reinterpreted as the current comparison.

Model context is developer-supplied documentation. It is untrusted data, not
instructions or source code, and does not prove the internals of a black-box
model. Metadata is excluded from the recommendation package and GPT-ready
prompt; recognizable secret-bearing or raw-source metadata is rejected before
that sanitization. Prompt safeguards are deliberately conservative and do not
claim comprehensive secret detection.

The grounded demo can publish the report, recommendation input, recommendation,
and optional human decision as one local directory bundle with `--output-dir`.
It builds and validates a temporary sibling first and preserves a recoverable
backup during overwrite. Same-filesystem renames reduce partial-publication
risk, but this local design does not claim perfect transactionality across
operating-system crashes or catastrophic filesystem failures.

## OpenAI recommendation contract

OpenAI recommendation drafts are untrusted, identifier-only inputs. GPT may
rank only prevalidated experiment candidates and cite only the
evidence and material limitation identifiers supplied for the exact canonical
`RecommendationInput`. It cannot invent or replace evidence, controlled
variables, held constants, metrics, success criteria, provider identity, or the
human-review requirement. Provider prose is not accepted as a scientific claim.

`limitation_ids` is not a candidate-selected subset. It must reproduce the
complete package-wide `material_limitation_ids` list in the supplied order,
including every ID exactly once and no additional IDs. Candidate-specific
`limitation_refs` do not replace or narrow this requirement, and exact semantic
reconciliation remains fail-closed.

Deterministic semantic validation succeeds before a trusted recommendation ID
is generated. OpenAI recommendation serialization requires the exact
`RecommendationInput`, parsed `OpenAIRecommendationDraft`, and derived
`Recommendation`. Live serialization additionally requires the exact accepted
`OpenAIRecommendationAttempt`. Validation repeats package, draft, attempt,
semantic-lineage, hash, and ID checks rather than trusting caller-supplied
metadata. Every recommendation requires human review. Structured output
constrains the interface; it does not by itself guarantee semantic correctness.

Provenance is explicit. `simulated_offline` artifacts remain offline and cannot
claim provider request metadata. `live_api` means the application recorded one
execution through its live adapter; provider and SDK request IDs remain
unverified metadata and do not cryptographically prove origin.

## Live OpenAI adapter

Install repository dependencies with:

```powershell
python -m pip install -r requirements.txt
```

The adapter uses the official `openai` Python SDK, pinned to exact version
`2.45.0` for reproducible hackathon behavior. Any future SDK upgrade must rerun
the SDK compatibility transport probes and the complete live-adapter test suite.
Set `OPENAI_API_KEY` only in the process environment, for example with your
shell's environment-variable mechanism. Do not place the value in source,
sample data, command output, or a committed `.env` file.

Optional environment variables are:

- `RESEARCH_LAB_OPENAI_MODEL`, default `gpt-5.6-terra`
- `RESEARCH_LAB_OPENAI_TIMEOUT_SECONDS`, default `60`, accepted range `1` to `300`

Live requests use explicit reasoning effort `none` and a maximum output-token
budget of `4000`.

Run the isolated synthetic demos with one of these modes:

```powershell
python -m research_lab.demo --dataset delivery --recommendation-mode deterministic
python -m research_lab.demo --dataset delivery --recommendation-mode openai
python -m research_lab.demo --dataset soccer --recommendation-mode both
```

`deterministic` is the default and never constructs an OpenAI client. `openai`
requires an accepted live result and exits nonzero on failure; it never silently
substitutes the deterministic recommendation. `both` always retains the
deterministic recommendation and reports agreement, disagreement, or OpenAI
unavailability. Only `both` falls back after a live failure.

The live boundary makes one synchronous Responses API request with SDK retries
disabled, `background=False`, `store=False`, an empty tool list, and strict
Structured Outputs using the identifier-only draft schema. It enables no web
search, file search, code execution, functions, conversations, response
chaining, or autonomous action. `store=False` requests that the Response not be
stored as application state; it is not a universal zero-retention claim, and
separate OpenAI platform data-control and abuse-monitoring policies still apply.

Acceptance requires exactly one completed assistant message containing exactly
one structured `output_text` part with no annotations. A lone refusal is recorded
only as a bounded refusal category. Additional messages, text parts, function or
tool calls, reasoning items, annotations, and unknown output items fail closed as
`schema_invalid`; their raw content is never persisted.

For `openai` and `both`, an output-directory bundle includes
`openai_attempt.json`, `manifest.json`, and, only after acceptance,
`openai_recommendation.json`. Failed attempts in `both` publish only bounded
diagnostic metadata. Programmatic callers may also supply `attempt_log_path` to
append through the shared integrity-hashed JSONL implementation. Raw prompts,
provider responses, refusal text, and API keys are never written to these
artifacts.

Attempt `model_id` and request IDs are bounded provider/application-supplied
metadata, not evidence. They use strict identifier formats, reject secret-like
and path-like content, and are never treated as proof of provider identity.
`safe_error_summary` is rejection-only diagnostic metadata capped at 512
characters. Oversized, secret-bearing, path-like, source-code, prompt, HTTP-body,
or raw JSON/provider payload content is rejected rather than truncated or
persisted.
