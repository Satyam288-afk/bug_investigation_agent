# Pre-registration: evaluation protocol

Written on 2026-12-26, **before any LLM-backed system was run on the benchmark**. Any change after
the first held-out run must be recorded in the changelog at the bottom with its date and reason.

## Research question

Does requiring executable, independently verified evidence before accepting an LLM-generated root
cause reduce confidently wrong bug diagnoses, and what does the verification cost?

**Hypothesis (H).** ProofDriven's confidently-wrong rate is lower than Baseline B's (same
investigation, no proof requirement), at the price of lower coverage (it abstains when it cannot
prove) and higher cost and latency. H is a hypothesis to test, not an assumption.

## Benchmark

25 Python bugs with known fixes (`benchmarks/cases.json`, hidden: `benchmarks/ground_truth.json`):

* 15 from BugsInPy: 13 from youtube-dl, 2 from tqdm. All are offline-runnable and validated in
  Docker (`benchmarks/validation.json`).
* 10 independently constructed bugs in three small libraries written for this project
  (`benchmarks/constructed/`). 6 were present from the initial commit and 4 were introduced by a later
  commit (regressions, discoverable through git history). These bugs are free of training-data
  contamination, but **the same person wrote the benchmark and the system**, which is a source of
  bias.

The split was drawn once with seed 1234, stratified by source: **dev = 15, held-out = 10**
(BugsInPy 9/6, constructed 6/4). Prompts, budgets and thresholds may be tuned **only on dev**. The
held-out split is run once per frozen configuration.

Bug reports were written by the benchmark author from the observable behaviour in the ground-truth
failing test, avoiding root-cause language. Most of them name the public function that misbehaves,
as real reports often do. As a result, **function-level localisation is comparatively easy**: in a
harness smoke test, a trivial lexical heuristic localised 2 of 3 cases.

## Information barrier

Systems receive only an `AgentTask`: workspace path, bug report, regression test targets and the
environment spec. Workspaces contain only the history of the buggy commit, and
`assert_no_leak` checks that the fix commit cannot be reached. Hidden tests are never copied into
agent workspaces. `tests/test_evaluation.py` enforces these properties.

## Systems

* **A: Single LLM.** One call with the bug report, the repository file list and about 40k tokens of
  lexically retrieved code. No tools, no execution.
* **B: Investigation agent.** The bounded tool-using investigator. Its diagnosis is its top-ranked
  hypothesis, asserted with the model's stated confidence.
* **ProofDriven.** The same investigation as B (paired: one investigation per case, shared), followed
  by test generation, Docker verification and deterministic evidence evaluation. It asserts a
  diagnosis **only when it is PROVEN**.

All three use the same model and effort setting (default `claude-opus-5-6`, effort `medium`). B and
ProofDriven share their investigation budget: 25 turns, 60 tool calls, 600k input tokens, 80k
output tokens and 900 s. ProofDriven's extra calls (test, repair and fix generation) are reported
separately in its cost.

## Correctness criterion (deterministic)

The fault region is the set of functions of the buggy version touched by the ground-truth fix, after
dropping whitespace-only changes, test files and, where listed, call-site updates outside
`fault_files`. A diagnosis is **correct** iff one of its cited locations, mapped to enclosing
functions by AST, matches a fault-region function. Parent and child functions match, for example
`interpolate` and `interpolate.repl`, or the class `tqdm` and `tqdm.__len__`. A module-level fault
matches a location within ±3 lines of a changed line. A location spanning more than 60 lines counts
only at file level.

This criterion measures **localisation, not mechanism**. A right-function, wrong-explanation
diagnosis counts as correct. For ProofDriven we additionally report whether each reproducing test
**passes on the hidden real fix**, which is a mechanism-sensitive signal.

## Metrics

* **Root-cause accuracy:** asserted and correct, divided by N.
* **Confident:** `llm_confidence ≥ 0.8`. A ProofDriven proof claim is treated as confident.
* **Confidently-wrong rate (primary outcome):** asserted, confident and incorrect, divided by N.
* **False-proof rate:** PROVEN and incorrect, divided by PROVEN.
* **Proof coverage:** PROVEN divided by N.
* **Test reproduction rate:** generated tests with baseline `FAILED_AS_EXPECTED`, divided by all
  generated tests. The **ground-truth-consistent reproduction rate** additionally requires that the
  test passes on the real fix.
* **Fix validation rate:** patches whose patched run passed with no regressions, divided by patches
  proposed.
* Cost (list-price estimate), latency and tokens per bug: mean and median.

## Statistics

Wilson 95% intervals for proportions. For paired system comparisons on the same cases, we report
the exact McNemar test and a paired bootstrap 95% CI of the difference (10,000 resamples, seed
1234). With N ≤ 25, we will not claim a statistically significant improvement unless the
interval excludes zero, and even then we will describe the effect as preliminary.

## Changelog

* 2026-12-26: initial version. No LLM experiment had been run.
