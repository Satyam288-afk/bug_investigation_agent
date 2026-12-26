# ProofDriven

**Evidence-based autonomous bug investigation.** A diagnosis is not a fact until executable
evidence supports it.

ProofDriven takes a Python repository and a natural-language bug report. It investigates with a
bounded, tool-using LLM agent and forms competing root-cause hypotheses. It then writes a
discriminating regression test for each hypothesis and runs that test in an isolated Docker sandbox
against the original code, a minimally patched copy and the existing test suite. A
**deterministic verifier, independent of the LLM**, decides whether each hypothesis is `PROVEN`,
`NOT_PROVEN` or `INCONCLUSIVE`. If nothing meets the proof criteria, the report says **NOT PROVEN**.
The model's confidence is reported, but it never sets a verification status.

This is a research prototype built to test one hypothesis, not a general coding agent:

> Requiring executable, independently verified evidence before accepting an LLM-generated root
> cause can reduce confidently incorrect bug diagnoses, possibly at the cost of extra inference and
> execution.

## Status: what works and what has been measured

| Component | Implemented | Tested | Executed for real |
|---|---|---|---|
| Repository tools (search, read with read-tracking, git history, dependencies, sandboxed test runs) | ✅ | ✅ unit | ✅ |
| Bounded investigation loop (steps, tool calls, tokens, wall-clock budgets, forced submission) | ✅ | ✅ with a scripted LLM | ❌ no real-model run yet |
| Hypothesis validation (falsifiable fields, ≥2 competing, unread-code citations flagged) | ✅ | ✅ unit | — |
| Test generation, static validation, one pre-evidence repair, freezing by hash | ✅ | ✅ | ❌ no real-model run yet |
| Docker verifier (no network, cap-drop, read-only rootfs, limits, timeouts, cleanup) | ✅ | ✅ integration | ✅ |
| Deterministic evidence evaluator (baseline, patch checks, patched, regression, repeat runs) | ✅ | ✅ unit + integration | ✅ |
| SQLite persistence, FastAPI API, CLI with text and JSON reports | ✅ | ✅ integration | ✅ |
| 25-bug benchmark with a hidden-ground-truth barrier | ✅ | ✅ leak tests | ✅ all 25 validated in Docker |
| Baselines A/B, metrics, paired statistics, failure analysis, figures | ✅ | ✅ unit + smoke | ❌ no real-model run yet |
| Gemini provider (function calling, thought signatures, rate-limit backoff) | ✅ | ✅ unit (mocked SDK) | ✅ one real call (tool call returned correctly) |
| **Benchmark experiments with a real LLM** | ready to run | — | **NOT RUN** |

**No model results exist yet. None are reported or implied here.** All end-to-end runs so far used
a hand-scripted responder (`app/llm/demo_script.py`, `app/evaluation/smoke.py`). These exercise the
real tools, Docker sandbox, evidence evaluator, persistence and evaluator, but they are not a model.

## Architecture

```mermaid
flowchart TD
    BR[Bug report] --> ING[Repository ingestion<br/>RepoContext, EnvSpec, env image]
    ING --> INV[Investigation agent<br/>bounded Claude tool loop]
    INV -->|search_code / list_files / read_file<br/>git_history / inspect_dependencies<br/>run_existing_tests| INV
    INV --> HYP[Hypotheses H1..H3<br/>validated, unread citations flagged, ranked]
    HYP --> TG[Test generator<br/>pytest file + declared expected failure<br/>static validation, frozen by sha256]
    TG --> A[Phase A: baseline<br/>clean copy, run x2]
    A -->|FAILED_AS_EXPECTED| FX[Fix generator<br/>minimal search/replace edits]
    FX --> B[Phase B: patched<br/>separate clean copy, same test, run x2]
    B --> C[Phase C: regression<br/>existing suite, original vs patched]
    A & B & C --> EV[Deterministic evidence evaluator<br/>no LLM]
    EV --> REP[Diagnosis report<br/>PROVEN / NOT_PROVEN / INCONCLUSIVE<br/>+ LLM confidence, kept separate]
    REP --> DB[(SQLite: runs, traces, tests,<br/>patches, evidence, usage)]
```

**Trust boundaries.** LLM output is untrusted text. It can propose hypotheses, tests and patches,
but cannot run anything or set any status. Repository code and generated tests are untrusted code
and run only in sandbox containers with these settings:

`--network none --cap-drop ALL --security-opt no-new-privileges --read-only --tmpfs /tmp
--memory 1g --pids-limit 256 --cpus 1 --user 65534`

Each container gets a fresh throwaway copy of the repository. No host environment, no credentials
and no Docker socket are passed in. Dependencies are installed only when the environment image is
built; test execution is offline.

### When a hypothesis is PROVEN

Every condition must hold (`app/verifier/evidence.py`):

1. The generated test is statically valid: it parses, has test functions with real assertions, makes
   no network imports, uses no skip/xfail, defines no pytest hooks and does not touch verifier
   internals.
2. On the **original** code, the test fails in **every** repeated run, and each failure matches the
   prediction declared **before** execution:
   * an `AssertionError` raised in the test, or
   * the predicted exception type raised from repository code.

   Import, syntax and name errors, network errors, fixture errors, skips, timeouts and exceptions
   raised by the test's own code never count.
3. The candidate patch applies exactly, parses, changes at most 40 lines in at most 3 files, does not
   touch tests, and edits a file the hypothesis cites.
4. On the **patched** copy, the **byte-identical** test passes in every repeated run, with the same
   number of collected tests.
5. The existing relevant tests show **no new failures** compared with the original code. Suspected
   regressions are re-run to rule out flakiness. A repository with no relevant tests is recorded
   explicitly as `NO_TESTS`.

Anything that could not be executed is `INCONCLUSIVE`. Anything that was executed but fails a
criterion is `NOT_PROVEN`. Both carry a reason and a failure category. A test may be repaired once,
and only if it was invalid **before** it produced evidence (it failed static validation or did not
collect). Every revision is hashed and recorded. A test that ran and passed on buggy code is never
regenerated.

## Repository layout

```
app/
  main.py                 CLI (investigate | demo | serve)
  config.py               env-var configuration (PROOFDRIVEN_*)
  api/routes.py           FastAPI: POST /investigate, GET /runs/{id}, GET /runs/{id}/report, GET /health
  agent/                  investigator (tool loop), hypothesis validation, test + fix generation, prompts,
                          planner (end-to-end orchestration)
  tools/                  search_code, read_file, git_history, run_tests (+inspect_dependencies), code_index
  verifier/               docker_runner (sandbox), test_validator, patching, evidence (deterministic)
                          sandbox_plugin/pd_report_plugin.py  (structured pytest report, runs in-container)
  llm/                    Anthropic and Gemini clients with usage accounting; scripted client for offline tests
  database/               SQLAlchemy models + RunStore
  evaluation/             benchmark (cases, leak-free workspaces, fault regions), baselines, metrics,
                          experiment runner, failure analysis, gt_runner, smoke responder
  schemas/diagnosis.py    all typed data structures
benchmarks/               cases.json (public), ground_truth.json (hidden), validation.json, constructed/
docs/PREREGISTRATION.md   evaluation protocol fixed before any model run
examples/demo_userstore/  small repo with a stale-cache bug used by the demo and integration tests
scripts/                  build_benchmark_manifest, validate_benchmark, run_experiment, make_report
tests/                    unit + Docker integration tests (62 tests)
```

## Setup

Requirements: Python ≥ 3.10, Git, and a running Docker daemon.

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env
```

Credentials: `ant auth login` (or set `ANTHROPIC_API_KEY`). The ant CLI is described at
https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart.

The default model is `claude-opus-5-6` at effort `medium`. Claude Opus 5.6 requires 30-day data
retention; under zero data retention, set `PROOFDRIVEN_MODEL=claude-opus-5-5`. The server-side
refusal fallback is **off** by default (`PROOFDRIVEN_ENABLE_REFUSAL_FALLBACK`), because a fallback
would silently swap models mid-experiment. The model that actually served each call is recorded.

### Using Gemini instead of Claude

ProofDriven can also run on Google Gemini through the official `google-genai` SDK
(`app/llm/gemini.py`). Set these in the project's git-ignored `.env` file:

```
PROOFDRIVEN_PROVIDER=gemini
PROOFDRIVEN_GEMINI_MODEL=gemini-2.5-flash
PROOFDRIVEN_GEMINI_ENV_FILE=/path/to/file/containing/GEMINI_API_KEY   # or export GEMINI_API_KEY
```

How the client behaves:

* **Conversation format:** it converts the harness's tool loop to Gemini function calling and
  replays Gemini's thought signatures unchanged across turns.
* **Tools:** automatic function calling is disabled, because the harness executes tools itself.
* **Retries:** 429 and 5xx errors are retried with backoff, honouring the server's `retryDelay`.
* **Cost:** cost is reported as $0 unless you set `PROOFDRIVEN_GEMINI_PRICE_IN_PER_M` /
  `..._OUT_PER_M`. Token counts are always recorded.

**Record the served model, not the requested one.** In a real test call on 2026-12-26, a request for
`gemini-2.5-flash` was answered by `gemini-3.5-flash-lite` (taken from the response's
`model_version`). The harness stores the served model for every call, in `models_served`.

On Google's free tier, rate limits and daily caps can make a full benchmark run take several
days. The experiment runner resumes where it stopped. Free-tier prompts may be used by Google to
improve its products, so don't send private code on the free tier.

Run the tests (Docker integration tests are skipped automatically if no daemon is running):

```bash
python -m pytest
```

## Usage

Offline demo. This runs the real tools, Docker verification and persistence, with a **scripted**
stand-in for the LLM:

```bash
python -m app.main demo
```

Investigate a real repository (needs credentials):

```bash
python -m app.main investigate --repo ./target_repo --bug "User updates are not reflected in subsequent reads"
```

```bash
python -m app.main investigate --repo ./target_repo --bug-file bug.md --json --regression-tests tests/
```

The text report has nine sections: investigation summary, candidate hypotheses, generated tests,
verification results, root cause (only if PROVEN), rejected hypotheses, LLM confidence, evidence
references (test and patch hashes, commit, image id, run directory) and cost/time. `--json` prints
the full structured `DiagnosisReport`. Artifacts (frozen tests, diffs, evidence, investigation
transcript) are stored in `.proofdriven/runs/<run_id>/`, and records go to `.proofdriven/proofdriven.db`.

API:

```bash
python -m app.main serve --port 8000
```

`POST /investigate {"repo": "<name>", "bug_report": "..."}`, where `<name>` must be a directory
directly inside `PROOFDRIVEN_REPOS_DIR`. Arbitrary host paths are rejected. Poll
`GET /runs/{id}` and fetch `GET /runs/{id}/report`. `GET /health` reports DB, Docker and LLM
configuration. `docker-compose.yml` runs the API in a container; read its security note first,
because the service container holds the Docker socket.

## Benchmark and experiments

```bash
python scripts/validate_benchmark.py
```

This checks, without any LLM, that all 25 cases fail their hidden test on the buggy revision, pass
on the fixed revision, run their regression targets and do not leak the fix. Measured: **25/25
valid** (`benchmarks/validation.json`).

```bash
python scripts/run_experiment.py --split dev --name dev_v1
```

```bash
python scripts/make_report.py experiments/dev_v1
```

The experiment produces `rows.jsonl`, `results.csv/json`, `metrics.json`, `comparison.md` and
`accuracy_false_proof.png`. It resumes after interruption. Run `--split heldout` only once, after
prompts are frozen. The protocol (metrics, the 0.8 confidence threshold, the correctness criterion
and the statistics) was fixed in [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) before any model
run.

### Results

| Metric | A: Single LLM | B: Investigation agent | ProofDriven |
|---|---|---|---|
| Root-cause accuracy | NOT RUN | NOT RUN | NOT RUN |
| Confidently wrong rate | NOT RUN | NOT RUN | NOT RUN |
| False-proof rate | — | — | NOT RUN |
| Proof coverage | — | — | NOT RUN |
| Cost / latency per bug | NOT RUN | NOT RUN | NOT RUN |

These cells will be filled from `experiments/*/comparison.md` once experiments have been run. With
25 cases, Wilson intervals are wide (about ±20 points). Any difference smaller than that should be
read as inconclusive.

## Limitations and threats to validity

* **No model results yet.** Every claim about agent capability is untested.
* **Correctness is judged by localisation** (function level), not by mechanism. Bug reports often
  name the misbehaving public function, so localisation is relatively easy. The "reproducing test
  passes on the hidden real fix" signal partly addresses this, but only for ProofDriven.
* **Benchmark scope:** 13 of the 15 BugsInPy cases come from one project (youtube-dl), and most are
  single-function utility bugs. The constructed cases were written by the system's author. BugsInPy
  bugs may be in model training data.
* **Proof is not truth.** A test can encode a wrong specification. A small patch can special-case
  the test's inputs. Two different hypotheses can both be "proven". The false-proof rate exists
  to measure exactly this. `multiple_proven` is reported.
* **In-sandbox instrumentation.** The structured pytest report is written by a plugin inside the
  untrusted container. It is cross-checked against pytest's exit code, and static checks reject tests
  that reference verifier internals, but a deliberately adversarial test could still tamper with it.
  Generated tests are treated as untrusted but not adversarial.
* **Environment images** are built with network access from requirement files (editable/local
  installs are stripped). Repositories needing compiled extensions or services are out of scope.
* **Cost** is a list-price estimate from token counts. It is not taken from billing.

## Implementation checklist

- [x] Phase 1: configuration, repository tools, LLM tool loop. (Investigating three real bugs with a
  real model: **not run**, no credentials.)
- [x] Phase 2: structured hypotheses, evidence fields, test generation, static and dynamic test validation
- [x] Phase 3: Docker sandbox, baseline, patch application, patched runs, regression, deterministic classification
- [x] Phase 4: SQLite schema, run logging, FastAPI endpoints, CLI (text + JSON)
- [x] Phase 5: benchmark ingestion (25 cases, validated), hidden-ground-truth evaluation, baselines, metrics, runner
- [ ] Phase 5: dev and held-out experiments with a real model: **NOT RUN**
- [x] Phase 6: unit/integration tests, docs, architecture diagram, offline demo
- [ ] Phase 6: experiment report with measured results (blocked on the runs above)
