"""Deterministic evidence evaluation. No LLM is involved anywhere in this module.

Inputs are sandbox execution reports; outputs are classifications and a VerificationStatus.

PROVEN requires ALL of:
  1. the generated test is statically valid;
  2. on the original code it fails, in every repeated run, and every failing test fails in the way
     that was declared BEFORE execution (assertion in the test, or the predicted exception type
     raised from repository code) - never through import/syntax/name errors, network errors,
     fixture errors, skips or timeouts;
  3. the candidate patch applies cleanly, parses, is small (<= N changed lines / M files), does not
     touch tests, and touches a file cited by the hypothesis;
  4. on the patched copy the same, byte-identical test passes in every repeated run;
  5. the relevant existing test suite shows no new failures relative to the original code
     (or the repository has no relevant tests - recorded explicitly as NO_TESTS).
Anything that could not be executed is INCONCLUSIVE; anything executed that violates a criterion
is NOT_PROVEN. Each outcome carries a reason and a failure category.
"""

from __future__ import annotations

from app.schemas.diagnosis import (
    BaselineClass,
    EvidenceRecord,
    ExecutionResult,
    ExpectedFailure,
    PatchedClass,
    RegressionClass,
    TestCaseResult,
    VerificationStatus,
)
from app.verifier.docker_runner import GENERATED_TESTS_MOUNT

ALWAYS_UNRELATED = {"ImportError", "ModuleNotFoundError", "SyntaxError", "IndentationError", "TabError"}
NETWORK_EXC = {"ConnectionError", "ConnectionRefusedError", "gaierror", "herror", "timeout", "SSLError",
               "URLError", "ConnectTimeout", "ReadTimeout"}
NETWORK_FRAMES = ("/socket.py", "/ssl.py", "/urllib/request.py", "/http/client.py", "/requests/", "/urllib3/")


def _in_generated_tests(path: str | None) -> bool:
    return bool(path) and path.startswith(GENERATED_TESTS_MOUNT + "/")


def _in_repo_code(path: str | None) -> bool:
    return bool(path) and path.startswith("/work/") and not _in_generated_tests(path)


def classify_failure(t: TestCaseResult, expected: ExpectedFailure) -> tuple[str, str]:
    """Classify one failing test report -> ('match'|'unrelated'|'mismatch', explanation)."""
    exc = (t.exc_type or "").split(".")[-1]
    mro = {m.split(".")[-1] for m in (t.exc_mro or [exc])}
    if exc in ALWAYS_UNRELATED or mro & ALWAYS_UNRELATED:
        return "unrelated", f"{exc}: environment/import problem, not a reproduction"
    if mro & NETWORK_EXC or (("OSError" in mro) and any(t.crash_path and f in t.crash_path for f in NETWORK_FRAMES)):
        return "unrelated", f"{exc}: network access attempted in an offline sandbox"
    if exc in ("Failed", "Skipped", "XFailed", "Exit"):
        return "unrelated", f"pytest control-flow exception {exc}"
    if expected.kind == "assertion":
        if "AssertionError" in mro and _in_generated_tests(t.crash_path):
            return "match", "assertion in generated test failed as predicted"
        if "AssertionError" in mro:
            return "mismatch", f"AssertionError raised outside the generated test ({t.crash_path})"
        if _in_generated_tests(t.crash_path):
            return "unrelated", f"{exc} raised by the generated test's own code (test bug)"
        return "mismatch", f"predicted an assertion failure, got {exc} from {t.crash_path}"
    # expected exception
    want = (expected.exception_type or "").split(".")[-1]
    repo_frame = any(_in_repo_code(p) for p in t.traceback_paths) or _in_repo_code(t.crash_path)
    if want and want in mro and repo_frame and not _in_generated_tests(t.crash_path):
        return "match", f"{exc} raised from repository code as predicted"
    if want and want in mro and not repo_frame:
        return "unrelated", f"{exc} was raised, but not from repository code"
    if _in_generated_tests(t.crash_path) and "AssertionError" not in mro:
        return "unrelated", f"{exc} raised by the generated test's own code (test bug)"
    return "mismatch", f"predicted {want}, got {exc or 'no exception'}"


def classify_baseline(res: ExecutionResult, expected: ExpectedFailure) -> tuple[BaselineClass, str]:
    if res.timed_out:
        return BaselineClass.TIMEOUT, "test execution timed out"
    if res.infra_error:
        return BaselineClass.INFRA_ERROR, res.infra_error
    if res.collection_errors:
        c = res.collection_errors[0]
        return BaselineClass.INVALID_COLLECTION, f"collection error ({c.exc_type}): {(c.longrepr or '')[-300:]}"
    if res.collected == 0:
        return BaselineClass.INVALID_NO_TESTS, "no tests collected"
    setup_errors = [t for t in res.tests if t.outcome == "error"]
    if setup_errors:
        t = setup_errors[0]
        return BaselineClass.INVALID_SETUP, f"error in {t.when} ({t.exc_type}): {(t.exc_message or '')[:200]}"
    outcomes = res.outcomes_by_nodeid()
    if outcomes and all(o == "skipped" for o in outcomes.values()):
        return BaselineClass.INVALID_SKIPPED, "all tests skipped"
    failing = [t for t in res.tests if t.outcome == "failed"]
    if not failing:
        return BaselineClass.PASSED, "test passed on the original code: bug not reproduced"
    verdicts = [(t, *classify_failure(t, expected)) for t in failing]
    unrelated = [v for v in verdicts if v[1] == "unrelated"]
    if unrelated:
        return BaselineClass.FAILED_UNRELATED, f"{unrelated[0][0].nodeid}: {unrelated[0][2]}"
    mism = [v for v in verdicts if v[1] == "mismatch"]
    if mism:
        return BaselineClass.FAILED_UNEXPECTED_REASON, f"{mism[0][0].nodeid}: {mism[0][2]}"
    return BaselineClass.FAILED_AS_EXPECTED, "; ".join(sorted({v[2] for v in verdicts}))


def _signature(res: ExecutionResult) -> tuple:
    return tuple(sorted((t.nodeid, t.when, t.outcome, (t.exc_type or "")) for t in res.tests)) + (len(res.collection_errors),)


def classify_baseline_runs(runs: list[ExecutionResult], expected: ExpectedFailure) -> tuple[BaselineClass, str]:
    classes = [classify_baseline(r, expected) for r in runs]
    first_cls, first_reason = classes[0]
    if first_cls in (BaselineClass.TIMEOUT, BaselineClass.INFRA_ERROR):
        return first_cls, first_reason
    for cls, reason in classes[1:]:
        if cls in (BaselineClass.TIMEOUT, BaselineClass.INFRA_ERROR):
            return cls, reason
        if cls != first_cls:
            return BaselineClass.INCONSISTENT, f"repeated runs disagree: {first_cls.value} vs {cls.value}"
    if len({_signature(r) for r in runs}) > 1:
        return BaselineClass.INCONSISTENT, "repeated runs produced different per-test outcomes"
    return first_cls, first_reason


def classify_patched_runs(runs: list[ExecutionResult], baseline_collected: int) -> tuple[PatchedClass, str]:
    verdicts = []
    for r in runs:
        if r.timed_out:
            return PatchedClass.TIMEOUT, "patched execution timed out"
        if r.infra_error:
            return PatchedClass.INFRA_ERROR, r.infra_error
        outcomes = r.outcomes_by_nodeid()
        ok = (
            not r.collection_errors
            and r.collected == baseline_collected
            and r.collected > 0
            and all(o == "passed" for o in outcomes.values())
            and len(outcomes) == r.collected
        )
        verdicts.append(ok)
    if all(verdicts):
        return PatchedClass.PASSED, "generated test passes on the patched code"
    if any(verdicts):
        return PatchedClass.INCONSISTENT, "patched runs disagree (flaky)"
    r = runs[0]
    fails = r.failing() or r.collection_errors
    detail = f"{fails[0].nodeid}: {fails[0].exc_type} {(fails[0].exc_message or '')[:200]}" if fails else "tests not all passing"
    return PatchedClass.FAILED, f"generated test still fails after the patch ({detail})"


def regression_new_failures(base: ExecutionResult, patched: ExecutionResult) -> list[str]:
    b = base.outcomes_by_nodeid()
    p = patched.outcomes_by_nodeid()
    new = [n for n, o in p.items() if o in ("failed", "error") and b.get(n) == "passed"]
    base_coll = {c.nodeid for c in base.collection_errors}
    new += [f"<collection>{c.nodeid}" for c in patched.collection_errors if c.nodeid not in base_coll]
    # tests that disappeared (e.g. module now fails to import)
    new += [f"<missing>{n}" for n, o in b.items() if o == "passed" and n not in p and not patched.collection_errors]
    return sorted(set(new))


def classify_regression(
    targets: list[str], base: ExecutionResult | None, patched: ExecutionResult | None,
    rerun: ExecutionResult | None = None,
) -> tuple[RegressionClass, list[str], str]:
    if not targets:
        return RegressionClass.NO_TESTS, [], "no relevant existing tests configured or found"
    if base is None or patched is None:
        return RegressionClass.NOT_RUN, [], "regression suite not executed"
    for r in (base, patched):
        if r.timed_out:
            return RegressionClass.TIMEOUT, [], f"regression run '{r.label}' timed out"
        if r.infra_error:
            return RegressionClass.INFRA_ERROR, [], f"regression run '{r.label}': {r.infra_error}"
    if base.collected == 0 and not base.collection_errors:
        return RegressionClass.NO_TESTS, [], "existing test targets collected no tests"
    new = regression_new_failures(base, patched)
    if new and rerun is not None and not rerun.infra_error and not rerun.timed_out:
        still = rerun.outcomes_by_nodeid()
        confirmed = [n for n in new if n.startswith("<") or still.get(n) in ("failed", "error")]
        if not confirmed:
            return RegressionClass.PASSED, [], f"{len(new)} new failure(s) did not reproduce on rerun (flaky)"
        new = confirmed
    if new:
        return RegressionClass.REGRESSION, new, f"{len(new)} previously passing test(s) fail after the patch"
    return RegressionClass.PASSED, [], "no new failures in the existing test suite"


def decide(ev: EvidenceRecord) -> EvidenceRecord:
    """Fill ev.status / ev.reason / ev.failure_category from the collected evidence."""
    S, NP, INC = VerificationStatus.PROVEN, VerificationStatus.NOT_PROVEN, VerificationStatus.INCONCLUSIVE

    def done(status: VerificationStatus, reason: str, cat: str | None) -> EvidenceRecord:
        ev.status, ev.reason, ev.failure_category = status, reason, cat
        return ev

    if ev.test_validation is None or ev.test_sha256 is None:
        return done(NP, "no valid test was generated", "weak_or_invalid_test")
    if not ev.test_validation.ok:
        return done(NP, "generated test is invalid: " + "; ".join(ev.test_validation.issues), "weak_or_invalid_test")
    b = ev.baseline_class
    if b is None:
        return done(INC, "baseline not executed", "docker_environment_failure")
    if b in (BaselineClass.INFRA_ERROR,):
        return done(INC, "baseline could not be executed (infrastructure)", "docker_environment_failure")
    if b == BaselineClass.TIMEOUT:
        return done(INC, "baseline timed out", "docker_environment_failure")
    if b == BaselineClass.INCONSISTENT:
        return done(INC, "baseline is not reproducible (flaky)", "weak_or_invalid_test")
    if b == BaselineClass.PASSED:
        return done(NP, "test passes on the original code (bug not reproduced)", "test_passes_on_buggy")
    if b == BaselineClass.FAILED_UNRELATED:
        return done(NP, "test fails for an unrelated reason", "test_fails_unrelated")
    if b == BaselineClass.FAILED_UNEXPECTED_REASON:
        return done(NP, "test fails, but not in the predicted way", "test_fails_unrelated")
    if b != BaselineClass.FAILED_AS_EXPECTED:
        return done(NP, f"test did not execute meaningfully ({b.value})", "weak_or_invalid_test")
    pc = ev.patch_check
    if pc is None:
        return done(NP, "no candidate patch was produced", "candidate_patch_incorrect")
    if not pc.applied:
        return done(NP, f"candidate patch could not be applied: {pc.apply_error}", "candidate_patch_incorrect")
    if not pc.syntax_ok:
        return done(NP, "candidate patch produces invalid Python", "candidate_patch_incorrect")
    if pc.touches_tests:
        return done(NP, "candidate patch modifies test files", "candidate_patch_too_broad")
    if not pc.within_size_limit:
        return done(NP, f"candidate patch too large ({pc.changed_lines} lines, {len(pc.files_touched)} files)", "candidate_patch_too_broad")
    if not pc.relevant:
        return done(NP, "candidate patch does not touch any file cited by the hypothesis", "candidate_patch_too_broad")
    p = ev.patched_class
    if p in (PatchedClass.INFRA_ERROR, PatchedClass.TIMEOUT, PatchedClass.NOT_RUN):
        return done(INC, f"patched run not completed ({p.value})", "docker_environment_failure")
    if p == PatchedClass.INCONSISTENT:
        return done(INC, "patched run is not reproducible (flaky)", "weak_or_invalid_test")
    if p != PatchedClass.PASSED:
        return done(NP, "generated test still fails after the candidate patch", "candidate_patch_incorrect")
    r = ev.regression_class
    if r == RegressionClass.REGRESSION:
        return done(NP, f"candidate patch breaks existing tests: {ev.new_failures[:5]}", "regression_introduced")
    if r in (RegressionClass.INFRA_ERROR, RegressionClass.TIMEOUT, RegressionClass.NOT_RUN):
        return done(INC, f"regression suite not completed ({r.value})", "docker_environment_failure")
    note = " (no relevant existing tests)" if r == RegressionClass.NO_TESTS else ""
    return done(S, "test fails as predicted on original code, passes after a minimal relevant patch, "
                   f"no regressions{note}; reproduced in repeated runs", None)
