"""Typed data structures shared by the agent, the verifier, persistence and the API.

The central design rule is encoded here: `llm_confidence` (what the model believes) and
`VerificationStatus` (what executable evidence shows) are separate fields that are produced by
separate components. Nothing the LLM emits can set a VerificationStatus.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ----------------------------------------------------------------------------------------------
# Hypotheses (produced by the LLM)
# ----------------------------------------------------------------------------------------------


class CodeLocation(BaseModel):
    file: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    function: str | None = None


class Hypothesis(BaseModel):
    hypothesis_id: str
    description: str
    locations: list[CodeLocation]
    expected_faulty_behavior: str
    expected_correct_behavior: str
    supporting_evidence: list[str] = Field(default_factory=list)
    contradictory_evidence: list[str] = Field(default_factory=list)
    prediction: str
    test_strategy: str
    llm_confidence: float = Field(ge=0.0, le=1.0)
    # Set deterministically by the harness, not by the LLM:
    unread_locations: list[str] = Field(
        default_factory=list,
        description="Locations citing files/lines the agent never read via read_file.",
    )
    rank: int = 0


# ----------------------------------------------------------------------------------------------
# Generated tests and patches (produced by the LLM, frozen by the harness)
# ----------------------------------------------------------------------------------------------


class ExpectedFailure(BaseModel):
    """Machine-checkable prediction of HOW the test fails on the buggy code, declared before
    the test is executed."""

    kind: Literal["assertion", "exception"]
    exception_type: str | None = Field(
        default=None, description="Required when kind == 'exception', e.g. 'KeyError'."
    )


class GeneratedTest(BaseModel):
    hypothesis_id: str
    code: str
    sha256: str
    filename: str
    expected_failure: ExpectedFailure
    rationale: str = ""
    revision: int = 0
    previous_sha256: str | None = None


class FileEdit(BaseModel):
    path: str
    old: str
    new: str


class CandidatePatch(BaseModel):
    hypothesis_id: str
    edits: list[FileEdit]
    diff: str = ""
    sha256: str = ""
    changed_lines: int = 0
    files_touched: list[str] = Field(default_factory=list)
    rationale: str = ""


# ----------------------------------------------------------------------------------------------
# Execution results (produced by the verifier from container output; never by the LLM)
# ----------------------------------------------------------------------------------------------


class TestCaseResult(BaseModel):
    __test__ = False  # not a pytest test class
    nodeid: str
    when: str  # setup | call | teardown | collect
    outcome: str  # passed | failed | skipped | error
    exc_type: str | None = None
    exc_mro: list[str] = Field(default_factory=list)
    exc_message: str | None = None
    crash_path: str | None = None  # file of the innermost traceback frame
    crash_lineno: int | None = None
    traceback_paths: list[str] = Field(default_factory=list)
    longrepr: str | None = None


class ExecutionResult(BaseModel):
    label: str
    exit_code: int | None
    duration_s: float
    timed_out: bool = False
    infra_error: str | None = None
    stdout: str = ""
    stderr: str = ""
    collected: int = 0
    collection_errors: list[TestCaseResult] = Field(default_factory=list)
    tests: list[TestCaseResult] = Field(default_factory=list)
    image_id: str | None = None
    report_consistent: bool = True

    def failing(self) -> list[TestCaseResult]:
        return [t for t in self.tests if t.outcome in ("failed", "error")]

    def outcomes_by_nodeid(self) -> dict[str, str]:
        """Collapse setup/call/teardown reports into one outcome per test."""
        order = {"passed": 0, "skipped": 1, "failed": 2, "error": 3}
        out: dict[str, str] = {}
        for t in self.tests:
            prev = out.get(t.nodeid)
            if prev is None or order.get(t.outcome, 0) > order.get(prev, 0):
                out[t.nodeid] = t.outcome
        return out


class BaselineClass(str, Enum):
    FAILED_AS_EXPECTED = "FAILED_AS_EXPECTED"
    FAILED_UNEXPECTED_REASON = "FAILED_UNEXPECTED_REASON"  # failed, but not as predicted
    FAILED_UNRELATED = "FAILED_UNRELATED"  # import/name/syntax/network errors etc.
    PASSED = "PASSED"  # bug not reproduced
    INVALID_COLLECTION = "INVALID_COLLECTION"
    INVALID_NO_TESTS = "INVALID_NO_TESTS"
    INVALID_SKIPPED = "INVALID_SKIPPED"
    INVALID_SETUP = "INVALID_SETUP"
    TIMEOUT = "TIMEOUT"
    INFRA_ERROR = "INFRA_ERROR"
    INCONSISTENT = "INCONSISTENT"  # repeated runs disagree (flaky)


class PatchedClass(str, Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"
    INFRA_ERROR = "INFRA_ERROR"
    INCONSISTENT = "INCONSISTENT"
    NOT_RUN = "NOT_RUN"


class RegressionClass(str, Enum):
    PASSED = "PASSED"
    REGRESSION = "REGRESSION"
    NO_TESTS = "NO_TESTS"
    TIMEOUT = "TIMEOUT"
    INFRA_ERROR = "INFRA_ERROR"
    NOT_RUN = "NOT_RUN"


class VerificationStatus(str, Enum):
    PROVEN = "PROVEN"
    NOT_PROVEN = "NOT_PROVEN"
    INCONCLUSIVE = "INCONCLUSIVE"
    UNVERIFIED = "UNVERIFIED"  # report-level only: verification disabled (baselines A/B)


class PatchCheck(BaseModel):
    applied: bool
    apply_error: str | None = None
    syntax_ok: bool = True
    within_size_limit: bool = True
    touches_tests: bool = False
    relevant: bool = False  # touches a file cited by the hypothesis
    changed_lines: int = 0
    files_touched: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (
            self.applied
            and self.syntax_ok
            and self.within_size_limit
            and not self.touches_tests
            and self.relevant
        )


class TestValidation(BaseModel):
    __test__ = False
    ok: bool
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    n_test_functions: int = 0
    n_assertions: int = 0


class EvidenceRecord(BaseModel):
    """One row of executable evidence for one hypothesis. Produced only by the verifier."""

    hypothesis_id: str
    test_sha256: str | None = None
    repo_commit: str | None = None
    env_image_id: str | None = None
    test_validation: TestValidation | None = None
    baseline_runs: list[ExecutionResult] = Field(default_factory=list)
    baseline_class: BaselineClass | None = None
    patch_sha256: str | None = None
    patch_diff: str | None = None
    patch_check: PatchCheck | None = None
    patched_runs: list[ExecutionResult] = Field(default_factory=list)
    patched_class: PatchedClass = PatchedClass.NOT_RUN
    regression_baseline: ExecutionResult | None = None
    regression_patched: ExecutionResult | None = None
    regression_class: RegressionClass = RegressionClass.NOT_RUN
    new_failures: list[str] = Field(default_factory=list)
    status: VerificationStatus = VerificationStatus.NOT_PROVEN
    reason: str = ""
    failure_category: str | None = None
    timestamp: datetime = Field(default_factory=utcnow)


# ----------------------------------------------------------------------------------------------
# Traces, usage and final report
# ----------------------------------------------------------------------------------------------


class ToolCallRecord(BaseModel):
    step: int
    tool: str
    arguments: dict
    ok: bool
    output_preview: str
    duration_s: float
    timestamp: datetime = Field(default_factory=utcnow)


class LLMUsage(BaseModel):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cost_usd: float = 0.0
    models_served: list[str] = Field(default_factory=list)

    def add(self, other: "LLMUsage") -> "LLMUsage":
        return LLMUsage(
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_input_tokens=self.cache_read_input_tokens + other.cache_read_input_tokens,
            cache_creation_input_tokens=self.cache_creation_input_tokens
            + other.cache_creation_input_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            models_served=sorted(set(self.models_served) | set(other.models_served)),
        )


class InvestigationResult(BaseModel):
    hypotheses: list[Hypothesis]
    summary: str
    trace: list[ToolCallRecord]
    files_read: dict[str, list[list[int]]]  # file -> list of [start, end] ranges read
    usage: LLMUsage
    stop_reason: str  # submitted | budget_<kind> | error
    steps: int
    wall_seconds: float
    transcript: list[dict] = Field(default_factory=list)  # full LLM conversation (audit trail)


class HypothesisOutcome(BaseModel):
    hypothesis: Hypothesis
    test: GeneratedTest | None = None
    patch: CandidatePatch | None = None
    evidence: EvidenceRecord


class DiagnosisReport(BaseModel):
    run_id: str
    status: VerificationStatus
    root_cause: str | None = None  # only set when PROVEN
    location: list[CodeLocation] = Field(default_factory=list)
    proven_hypothesis_id: str | None = None
    multiple_proven: bool = False
    llm_confidence: float | None = None  # confidence of the top-ranked hypothesis
    top_hypothesis_id: str | None = None
    verification: dict[str, str] = Field(default_factory=dict)
    summary: str = ""
    hypotheses: list[HypothesisOutcome] = Field(default_factory=list)
    rejected_hypotheses: list[str] = Field(default_factory=list)
    usage: LLMUsage = Field(default_factory=LLMUsage)
    wall_seconds: float = 0.0
    repo_commit: str | None = None
    mode: str = "proofdriven"
    error: str | None = None
