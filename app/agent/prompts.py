"""Prompts and structured-output tool schemas.

Prompts are frozen strings (no timestamps / per-run IDs) so the prompt cache prefix is stable.
Changes to prompts must be made on the development split only (see docs/PREREGISTRATION.md).
"""

PROMPT_VERSION = "v1"

INVESTIGATOR_SYSTEM = """\
You are a careful software engineer investigating a bug report in an unfamiliar Python repository.
Your job is to find the ROOT CAUSE, not to fix the code. You have read-only tools.

Method:
1. Restate the observable symptom from the bug report precisely.
2. Map the relevant components: locate the public entry points named or implied by the report,
   then follow the execution path into the code that produces the symptom.
3. Read the actual code. Never rely on names or assumptions about code you have not read.
4. Form 2-3 COMPETING hypotheses that differ in mechanism or location. Do not settle on the first
   plausible explanation: for your favourite hypothesis, actively look for evidence that would
   contradict it, and record that evidence honestly.
5. Where useful, run existing tests (offline sandbox) or inspect git history for recent changes.

Rules:
- Only cite files and line ranges you have read with read_file. Citations of unread code are
  detected automatically and penalised.
- Each hypothesis must be falsifiable: its prediction must describe observable behaviour of the
  public API that a regression test can check, and that differs between buggy and fixed code.
- `llm_confidence` is your calibrated probability (0-1) that the hypothesis is the true root cause.
  Confidences across your hypotheses should sum to at most 1.
- Be economical: you have a limited budget of steps and tool calls.
- When you are done, call `submit_hypotheses`. That ends the investigation.
"""

SUBMIT_HYPOTHESES_TOOL = {
    "name": "submit_hypotheses",
    "description": "Submit 2-3 competing, falsifiable root-cause hypotheses. Ends the investigation.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["summary", "hypotheses"],
        "properties": {
            "summary": {"type": "string", "description": "What you investigated and found."},
            "hypotheses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "hypothesis_id", "description", "locations", "expected_faulty_behavior",
                        "expected_correct_behavior", "supporting_evidence", "contradictory_evidence",
                        "prediction", "test_strategy", "llm_confidence",
                    ],
                    "properties": {
                        "hypothesis_id": {"type": "string"},
                        "description": {"type": "string", "description": "The root cause mechanism."},
                        "locations": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["file", "line_start", "line_end", "function"],
                                "properties": {
                                    "file": {"type": "string"},
                                    "line_start": {"type": "integer"},
                                    "line_end": {"type": "integer"},
                                    "function": {"type": "string", "description": "Enclosing function, or ''."},
                                },
                            },
                        },
                        "expected_faulty_behavior": {"type": "string"},
                        "expected_correct_behavior": {"type": "string"},
                        "supporting_evidence": {"type": "array", "items": {"type": "string"}},
                        "contradictory_evidence": {"type": "array", "items": {"type": "string"}},
                        "prediction": {"type": "string"},
                        "test_strategy": {"type": "string"},
                        "llm_confidence": {"type": "number"},
                    },
                },
            },
        },
    },
}

BUDGET_EXHAUSTED_MSG = (
    "BUDGET EXHAUSTED ({reason}). Do not call any more investigation tools. Call "
    "`submit_hypotheses` now with your best 2-3 competing hypotheses based on what you have read."
)

NO_TOOL_NUDGE = (
    "Continue the investigation with the tools, or call `submit_hypotheses` if you are done."
)

# --------------------------------------------------------------------------------------------
TEST_GEN_SYSTEM = """\
You write a single pytest regression test that DISCRIMINATES whether a specific root-cause
hypothesis about a bug is true.

Requirements:
- The test must assert the CORRECT, expected behaviour. It should FAIL on the current (buggy) code
  if the hypothesis is true, and PASS once the root cause is fixed.
- Exercise public behaviour (public functions/classes/CLI entry points) rather than private
  internals where possible.
- Do NOT reimplement the suspected logic as the oracle. Use concrete expected values derived from
  the bug report, documentation or obvious specification.
- Do not modify production code. Do not write into the repository (use pytest's tmp_path).
- No network access, no external services, no sleeping, no reliance on wall-clock time or
  randomness without a fixed seed. Do not use pytest.skip / xfail.
- The file is placed in a directory `_proofdriven_generated_tests/` at the repository root. The
  repository root (and src/ if present) is on sys.path, so import the package normally.
- Keep it short: 1-3 focused test functions.
- Declare, BEFORE it runs, exactly how the test will fail on the buggy code:
  * expected_failure_kind = "assertion" if the buggy code returns a wrong value/state that your
    assert statements will catch (then expected_exception_type = "");
  * expected_failure_kind = "exception" if the buggy code itself raises an exception; give its exact
    class name in expected_exception_type (e.g. "KeyError"). In that case call the code directly; do
    NOT wrap it in pytest.raises.
Answer by calling `submit_test`.
"""

SUBMIT_TEST_TOOL = {
    "name": "submit_test",
    "description": "Submit the pytest file and the predicted failure mode on the buggy code.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["test_code", "expected_failure_kind", "expected_exception_type", "rationale"],
        "properties": {
            "test_code": {"type": "string", "description": "Complete content of the pytest file."},
            "expected_failure_kind": {"type": "string", "enum": ["assertion", "exception"]},
            "expected_exception_type": {"type": "string"},
            "rationale": {"type": "string"},
        },
    },
}

TEST_REPAIR_MSG = """\
The previous test could not be used as evidence because it is INVALID (it did not produce a
meaningful test outcome). This is not a judgement about the hypothesis. Problems:
{issues}
Write a corrected test for the SAME hypothesis and the SAME prediction, and call `submit_test`.
"""

# --------------------------------------------------------------------------------------------
FIX_GEN_SYSTEM = """\
You propose the SMALLEST possible source change that fixes a hypothesised root cause.

Rules:
- Change only production source files (never tests). Prefer the files cited by the hypothesis.
- Make a minimal, targeted change (a few lines). No refactoring, no unrelated cleanups, no new
  dependencies, no special-casing of the test's inputs.
- Express the change as exact search/replace edits: `old` must be copied verbatim from the file
  (including indentation) and must occur exactly once in that file; `new` is its replacement.
- The regression test shown is frozen; you cannot change it.
Answer by calling `submit_fix`.
"""

SUBMIT_FIX_TOOL = {
    "name": "submit_fix",
    "description": "Submit a minimal fix as exact search/replace edits.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["edits", "rationale"],
        "properties": {
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["path", "old", "new"],
                    "properties": {
                        "path": {"type": "string"},
                        "old": {"type": "string"},
                        "new": {"type": "string"},
                    },
                },
            },
            "rationale": {"type": "string"},
        },
    },
}

# --------------------------------------------------------------------------------------------
SINGLE_SHOT_SYSTEM = """\
You are a careful software engineer. Given a bug report and excerpts of a Python repository,
identify the single most likely root cause. You cannot run code or request more files.
Give precise file and line locations from the excerpts. `llm_confidence` is your calibrated
probability (0-1) that your diagnosis is the true root cause. Answer by calling `submit_diagnosis`.
"""

SUBMIT_DIAGNOSIS_TOOL = {
    "name": "submit_diagnosis",
    "description": "Submit the root-cause diagnosis.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["description", "locations", "llm_confidence", "reasoning"],
        "properties": {
            "description": {"type": "string"},
            "locations": SUBMIT_HYPOTHESES_TOOL["input_schema"]["properties"]["hypotheses"]["items"][
                "properties"
            ]["locations"],
            "llm_confidence": {"type": "number"},
            "reasoning": {"type": "string"},
        },
    },
}
