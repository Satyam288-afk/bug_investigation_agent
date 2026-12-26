"""Deterministic evidence evaluator: every PROVEN criterion is tested in isolation."""
from app.schemas.diagnosis import (
    BaselineClass, EvidenceRecord, ExecutionResult, ExpectedFailure, PatchCheck, PatchedClass,
    RegressionClass, TestCaseResult, TestValidation, VerificationStatus,
)
from app.verifier.evidence import (
    classify_baseline, classify_baseline_runs, classify_failure, classify_patched_runs,
    classify_regression, decide,
)

T = "/work/_proofdriven_generated_tests/test_pd_h1_r0.py"
ASSERT = ExpectedFailure(kind="assertion")
KEYERR = ExpectedFailure(kind="exception", exception_type="KeyError")


def tc(outcome="failed", exc="AssertionError", mro=None, crash=T, tb=None, when="call", node="t::a"):
    return TestCaseResult(nodeid=node, when=when, outcome=outcome, exc_type=exc,
                          exc_mro=mro or ([exc, "Exception", "BaseException"] if exc else []),
                          crash_path=crash, traceback_paths=tb or [T, crash or ""])


def res(tests, collected=None, **kw):
    return ExecutionResult(label="x", exit_code=1, duration_s=0.1, tests=tests,
                           collected=collected if collected is not None else len({t.nodeid for t in tests}), **kw)


def test_assertion_in_test_matches():
    assert classify_failure(tc(), ASSERT)[0] == "match"


def test_import_error_is_unrelated():
    assert classify_failure(tc(exc="ModuleNotFoundError", mro=["ModuleNotFoundError", "ImportError"]), ASSERT)[0] == "unrelated"


def test_network_error_is_unrelated():
    t = tc(exc="OSError", crash="/usr/local/lib/python3.12/socket.py")
    assert classify_failure(t, ASSERT)[0] == "unrelated"


def test_exception_in_test_code_is_unrelated():
    assert classify_failure(tc(exc="TypeError"), ASSERT)[0] == "unrelated"


def test_expected_exception_from_repo_matches():
    t = tc(exc="KeyError", mro=["KeyError", "LookupError", "Exception"], crash="/work/pkg/mod.py", tb=[T, "/work/pkg/mod.py"])
    assert classify_failure(t, KEYERR)[0] == "match"


def test_expected_exception_subclass_matches():
    t = tc(exc="UserNotFound", mro=["UserNotFound", "KeyError", "LookupError"], crash="/work/pkg/mod.py", tb=[T, "/work/pkg/mod.py"])
    assert classify_failure(t, KEYERR)[0] == "match"


def test_expected_exception_not_from_repo_is_unrelated():
    t = tc(exc="KeyError", mro=["KeyError"], crash=T, tb=[T])
    assert classify_failure(t, KEYERR)[0] == "unrelated"


def test_wrong_exception_is_mismatch():
    t = tc(exc="ValueError", mro=["ValueError"], crash="/work/pkg/mod.py", tb=[T, "/work/pkg/mod.py"])
    assert classify_failure(t, KEYERR)[0] == "mismatch"


def test_baseline_classes():
    assert classify_baseline(res([tc(outcome="passed", exc=None)]), ASSERT)[0] == BaselineClass.PASSED
    assert classify_baseline(res([tc()]), ASSERT)[0] == BaselineClass.FAILED_AS_EXPECTED
    assert classify_baseline(res([], collected=0), ASSERT)[0] == BaselineClass.INVALID_NO_TESTS
    assert classify_baseline(res([tc(outcome="error", when="setup", exc="RuntimeError")]), ASSERT)[0] == BaselineClass.INVALID_SETUP
    assert classify_baseline(res([tc(outcome="skipped", exc="Skipped")]), ASSERT)[0] == BaselineClass.INVALID_SKIPPED
    coll = res([], collected=0, collection_errors=[TestCaseResult(nodeid="f", when="collect", outcome="error", exc_type="ImportError")])
    assert classify_baseline(coll, ASSERT)[0] == BaselineClass.INVALID_COLLECTION
    assert classify_baseline(res([], timed_out=True), ASSERT)[0] == BaselineClass.TIMEOUT
    assert classify_baseline(res([], infra_error="boom"), ASSERT)[0] == BaselineClass.INFRA_ERROR
    # one test fails for the right reason, another for an unrelated one -> unrelated wins
    mixed = res([tc(node="t::a"), tc(node="t::b", exc="NameError")])
    assert classify_baseline(mixed, ASSERT)[0] == BaselineClass.FAILED_UNRELATED


def test_baseline_flakiness_detected():
    a, b = res([tc()]), res([tc(outcome="passed", exc=None)])
    assert classify_baseline_runs([a, b], ASSERT)[0] == BaselineClass.INCONSISTENT
    assert classify_baseline_runs([a, res([tc()])], ASSERT)[0] == BaselineClass.FAILED_AS_EXPECTED


def test_patched_classification():
    ok = res([tc(outcome="passed", exc=None)])
    assert classify_patched_runs([ok, ok], 1)[0] == PatchedClass.PASSED
    assert classify_patched_runs([res([tc()]), res([tc()])], 1)[0] == PatchedClass.FAILED
    assert classify_patched_runs([ok, res([tc()])], 1)[0] == PatchedClass.INCONSISTENT
    # a test disappearing after the patch is not a pass
    assert classify_patched_runs([res([], collected=0), res([], collected=0)], 1)[0] == PatchedClass.FAILED


def test_regression_detection_and_flaky_rerun():
    base = res([tc(node="a", outcome="passed", exc=None), tc(node="b", outcome="failed")])
    patched = res([tc(node="a", outcome="failed"), tc(node="b", outcome="passed", exc=None)])
    cls, new, _ = classify_regression(["tests"], base, patched)
    assert cls == RegressionClass.REGRESSION and new == ["a"]
    rerun_ok = res([tc(node="a", outcome="passed", exc=None)])
    assert classify_regression(["tests"], base, patched, rerun_ok)[0] == RegressionClass.PASSED
    assert classify_regression([], None, None)[0] == RegressionClass.NO_TESTS


def _proven_record(**over) -> EvidenceRecord:
    ev = EvidenceRecord(
        hypothesis_id="H1", test_sha256="x", test_validation=TestValidation(ok=True),
        baseline_class=BaselineClass.FAILED_AS_EXPECTED,
        patch_check=PatchCheck(applied=True, relevant=True, changed_lines=2, files_touched=["a.py"]),
        patched_class=PatchedClass.PASSED, regression_class=RegressionClass.PASSED,
    )
    return ev.model_copy(update=over)


def test_decide_proven_only_when_all_criteria_hold():
    assert decide(_proven_record()).status == VerificationStatus.PROVEN
    assert decide(_proven_record(regression_class=RegressionClass.NO_TESTS)).status == VerificationStatus.PROVEN


def test_decide_each_criterion_blocks_proof():
    NP, INC = VerificationStatus.NOT_PROVEN, VerificationStatus.INCONCLUSIVE
    cases = [
        ({"test_validation": TestValidation(ok=False, issues=["x"])}, NP, "weak_or_invalid_test"),
        ({"baseline_class": BaselineClass.PASSED}, NP, "test_passes_on_buggy"),
        ({"baseline_class": BaselineClass.FAILED_UNRELATED}, NP, "test_fails_unrelated"),
        ({"baseline_class": BaselineClass.FAILED_UNEXPECTED_REASON}, NP, "test_fails_unrelated"),
        ({"baseline_class": BaselineClass.INFRA_ERROR}, INC, "docker_environment_failure"),
        ({"baseline_class": BaselineClass.INCONSISTENT}, INC, "weak_or_invalid_test"),
        ({"patch_check": PatchCheck(applied=False, apply_error="x")}, NP, "candidate_patch_incorrect"),
        ({"patch_check": PatchCheck(applied=True, relevant=False)}, NP, "candidate_patch_too_broad"),
        ({"patch_check": PatchCheck(applied=True, relevant=True, within_size_limit=False)}, NP, "candidate_patch_too_broad"),
        ({"patch_check": PatchCheck(applied=True, relevant=True, touches_tests=True)}, NP, "candidate_patch_too_broad"),
        ({"patched_class": PatchedClass.FAILED}, NP, "candidate_patch_incorrect"),
        ({"patched_class": PatchedClass.TIMEOUT}, INC, "docker_environment_failure"),
        ({"regression_class": RegressionClass.REGRESSION}, NP, "regression_introduced"),
        ({"regression_class": RegressionClass.INFRA_ERROR}, INC, "docker_environment_failure"),
    ]
    for over, status, cat in cases:
        ev = decide(_proven_record(**over))
        assert (ev.status, ev.failure_category) == (status, cat), over
