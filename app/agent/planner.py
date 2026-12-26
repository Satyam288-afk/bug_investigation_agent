"""End-to-end orchestration: investigate -> hypothesise -> generate tests -> verify -> report.

The planner is the only component that talks to both the LLM-backed agents and the deterministic
verifier, and it never lets LLM output set a verification status: statuses come exclusively from
app.verifier.evidence.decide().
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.agent.investigator import Investigator
from app.agent.test_generator import FixGenerator, TestGenerator
from app.config import Settings, get_settings
from app.llm.client import LLMClient, LLMError, LLMQuotaExhausted
from app.schemas.diagnosis import (
    BaselineClass,
    DiagnosisReport,
    EvidenceRecord,
    ExecutionResult,
    GeneratedTest,
    Hypothesis,
    HypothesisOutcome,
    InvestigationResult,
    LLMUsage,
    PatchedClass,
    VerificationStatus,
)
from app.tools.base import RepoContext
from app.tools.git_history import head_commit
from app.tools.run_tests import RepoEnvironment
from app.verifier.docker_runner import GENERATED_TESTS_DIRNAME, DockerSandbox, EnvSpec, copy_repo
from app.verifier.evidence import (
    classify_baseline_runs,
    classify_patched_runs,
    classify_regression,
    decide,
    regression_new_failures,
)
from app.verifier.patching import check_and_apply
from app.verifier.test_validator import validate_test_code

log = logging.getLogger(__name__)

REPAIRABLE = {BaselineClass.INVALID_COLLECTION, BaselineClass.INVALID_NO_TESTS}

Mode = str  # "proofdriven" | "investigate_only"


@dataclass
class PipelineResult:
    report: DiagnosisReport
    investigation: InvestigationResult | None
    run_dir: Path
    transcripts: dict[str, list] = field(default_factory=dict)


def detect_regression_targets(repo: Path) -> list[str]:
    for name in ("tests", "test", "testing"):
        if (repo / name).is_dir():
            return [name]
    return sorted(p.name for p in repo.glob("test_*.py"))


@dataclass
class ProofDrivenPipeline:
    client: LLMClient
    settings: Settings = field(default_factory=get_settings)
    sandbox: DockerSandbox | None = None
    on_stage: Callable[[str, str], None] | None = None  # (run_id, stage)

    def __post_init__(self) -> None:
        self.sandbox = self.sandbox or DockerSandbox(self.settings)

    def _stage(self, run_id: str, stage: str) -> None:
        log.info("[%s] %s", run_id, stage)
        if self.on_stage:
            try:
                self.on_stage(run_id, stage)
            except Exception:  # persistence hooks must never break a run
                log.exception("on_stage hook failed")

    # ------------------------------------------------------------------------------------------
    def run(
        self,
        repo: Path,
        bug_report: str,
        *,
        run_id: str | None = None,
        mode: Mode = "proofdriven",
        regression_targets: list[str] | None = None,
        env_spec: EnvSpec | None = None,
        investigation: InvestigationResult | None = None,
    ) -> PipelineResult:
        """Run the pipeline. Passing a precomputed `investigation` lets the evaluation reuse one
        investigation for baseline B and ProofDriven (paired design)."""
        s = self.settings
        run_id = run_id or uuid.uuid4().hex[:12]
        run_dir = s.work_dir.parent / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        repo = repo.resolve()
        ctx = RepoContext(repo)
        commit = head_commit(repo)
        spec = env_spec or EnvSpec.detect(repo, s.default_python_image)
        env = RepoEnvironment(repo, spec, self.sandbox)  # type: ignore[arg-type]
        targets = detect_regression_targets(repo) if regression_targets is None else regression_targets
        transcripts: dict[str, list] = {}
        report = DiagnosisReport(run_id=run_id, status=VerificationStatus.NOT_PROVEN, repo_commit=commit, mode=mode)

        try:
            if investigation is None:
                self._stage(run_id, "investigating")
                investigation = Investigator(self.client, s).run(ctx, bug_report, env)
            else:
                ctx.files_read = {k: [list(r) for r in v] for k, v in investigation.files_read.items()}
            (run_dir / "investigation.json").write_text(investigation.model_dump_json(indent=1))
            usage = investigation.usage
            report.summary = investigation.summary
            hyps = investigation.hypotheses
            if hyps:
                report.top_hypothesis_id = hyps[0].hypothesis_id
                report.llm_confidence = hyps[0].llm_confidence
            if not hyps:
                report.status = VerificationStatus.NOT_PROVEN if mode == "proofdriven" else VerificationStatus.UNVERIFIED
                report.error = f"investigation produced no hypotheses ({investigation.stop_reason})"
                report.usage = usage
                return self._finish(report, investigation, run_dir, t0, transcripts)

            if mode != "proofdriven":
                report.status = VerificationStatus.UNVERIFIED
                report.hypotheses = [HypothesisOutcome(hypothesis=h, evidence=EvidenceRecord(
                    hypothesis_id=h.hypothesis_id, status=VerificationStatus.NOT_PROVEN,
                    reason="verification disabled in this mode")) for h in hyps]
                report.usage = usage
                return self._finish(report, investigation, run_dir, t0, transcripts)

            self._stage(run_id, "verifying")
            regression_base: ExecutionResult | None = None
            if targets:
                self._stage(run_id, "regression_baseline")
                regression_base = env.run_tests(targets, label="regression_original", timeout=s.regression_timeout_s)

            outcomes: list[HypothesisOutcome] = []
            for h in hyps:
                self._stage(run_id, f"verifying_{h.hypothesis_id}")
                outcome, u, tr = self._verify_hypothesis(ctx, env, bug_report, h, run_dir, commit, targets, regression_base)
                usage = usage.add(u)
                transcripts[h.hypothesis_id] = tr
                outcomes.append(outcome)
                (run_dir / f"evidence_{h.hypothesis_id}.json").write_text(outcome.model_dump_json(indent=1))
            report.hypotheses = outcomes
            report.usage = usage
            self._aggregate(report)
        except LLMQuotaExhausted:
            raise
        except LLMError as e:
            report.error = f"LLM error: {e}"
            report.status = VerificationStatus.INCONCLUSIVE if mode == "proofdriven" else VerificationStatus.UNVERIFIED
        except Exception as e:  # graceful failure: always return a report
            log.exception("pipeline failure")
            report.error = f"{type(e).__name__}: {e}"
            report.status = VerificationStatus.INCONCLUSIVE if mode == "proofdriven" else VerificationStatus.UNVERIFIED
        return self._finish(report, investigation, run_dir, t0, transcripts)

    # ------------------------------------------------------------------------------------------
    def _verify_hypothesis(
        self, ctx: RepoContext, env: RepoEnvironment, bug_report: str, h: Hypothesis, run_dir: Path,
        commit: str | None, targets: list[str], regression_base: ExecutionResult | None,
    ) -> tuple[HypothesisOutcome, LLMUsage, list]:
        s = self.settings
        usage = LLMUsage()
        transcript: list = []
        ev = EvidenceRecord(hypothesis_id=h.hypothesis_id, repo_commit=commit)
        tests_dir = run_dir / "tests" / h.hypothesis_id
        gen = TestGenerator(self.client)
        test: GeneratedTest | None = None
        patch = None
        repairs = 0
        llm_error: str | None = None
        try:
            test, u, tr = gen.generate(ctx, bug_report, h, tests_dir)
            usage, transcript = usage.add(u), transcript + tr
            while True:
                ev.test_sha256 = test.sha256
                ev.test_validation = validate_test_code(test.code, test.expected_failure)
                if not ev.test_validation.ok:
                    if repairs < s.max_test_repairs:
                        repairs += 1
                        test, u, tr = gen.repair(ctx, bug_report, h, test, ev.test_validation.issues, tests_dir)
                        usage, transcript = usage.add(u), transcript + tr
                        continue
                    break
                # ---- Phase A: baseline on the original code (repeated) ----
                try:
                    env.ensure_image()
                except Exception as e:
                    ev.baseline_class, ev.reason = BaselineClass.INFRA_ERROR, str(e)
                    break
                ev.env_image_id = self.sandbox.image_id(env.image) if env.image else None  # type: ignore[union-attr]
                runs = [self._run_generated(env, test, tests_dir, f"baseline_{h.hypothesis_id}_{i}") for i in range(s.repro_runs)]
                ev.baseline_runs = runs
                ev.baseline_class, _ = classify_baseline_runs(runs, test.expected_failure)
                if ev.baseline_class in REPAIRABLE and repairs < s.max_test_repairs:
                    repairs += 1
                    issues = [r.collection_errors[0].longrepr or "collection error" for r in runs[:1] if r.collection_errors] or ["no tests were collected"]
                    test, u, tr = gen.repair(ctx, bug_report, h, test, issues, tests_dir)
                    usage, transcript = usage.add(u), transcript + tr
                    ev.baseline_runs, ev.baseline_class = [], None
                    continue
                break

            if ev.baseline_class == BaselineClass.FAILED_AS_EXPECTED and test is not None:
                # ---- Phase B: candidate fix on a separate clean copy ----
                patch, u, tr = FixGenerator(self.client).propose(ctx, bug_report, h, test, ev.baseline_runs[0])
                usage, transcript = usage.add(u), transcript + tr
                patched_master = env.fresh_copy(f"patched-{h.hypothesis_id}")
                ev.patch_check = check_and_apply(patched_master, patch, h, s.max_patch_changed_lines, s.max_patch_files)
                ev.patch_sha256, ev.patch_diff = (patch.sha256 or None), (patch.diff or None)
                if patch.diff:
                    (run_dir / f"patch_{h.hypothesis_id}.diff").write_text(patch.diff)
                if ev.patch_check.ok:
                    pruns = []
                    for i in range(s.repro_runs):
                        cp = copy_repo(patched_master, Path(tempfile.mkdtemp(prefix="pd-prun-", dir=s.work_dir)) / "repo")
                        pruns.append(self._run_generated(env, test, tests_dir, f"patched_{h.hypothesis_id}_{i}", repo_copy=cp))
                    ev.patched_runs = pruns
                    ev.patched_class, _ = classify_patched_runs(pruns, ev.baseline_runs[0].collected)
                    # ---- Phase C: regression validation ----
                    if ev.patched_class == PatchedClass.PASSED and targets:
                        cp = copy_repo(patched_master, patched_master.parent / "regression")
                        ev.regression_baseline = regression_base
                        ev.regression_patched = env.run_tests(targets, label=f"regression_patched_{h.hypothesis_id}",
                                                              repo_copy=cp, timeout=s.regression_timeout_s)
                        rerun = None
                        if regression_base and ev.regression_patched and not ev.regression_patched.infra_error:
                            new = [n for n in regression_new_failures(regression_base, ev.regression_patched) if not n.startswith("<")]
                            if new:
                                cp2 = copy_repo(patched_master, patched_master.parent / "regression_rerun")
                                rerun = env.run_tests(new[:50], label=f"regression_rerun_{h.hypothesis_id}", repo_copy=cp2,
                                                      timeout=s.regression_timeout_s)
                        ev.regression_class, ev.new_failures, _ = classify_regression(targets, regression_base, ev.regression_patched, rerun)
                    elif ev.patched_class == PatchedClass.PASSED:
                        ev.regression_class, ev.new_failures, _ = classify_regression(targets, None, None)
                shutil.rmtree(patched_master.parent, ignore_errors=True)
        except LLMQuotaExhausted:
            raise
        except LLMError as e:
            llm_error = f"LLM error during test/fix generation: {e}"
            log.warning(llm_error)
        decide(ev)
        if llm_error and ev.status != VerificationStatus.PROVEN:
            ev.status, ev.reason, ev.failure_category = VerificationStatus.INCONCLUSIVE, llm_error, "llm_error"
        return HypothesisOutcome(hypothesis=h, test=test, patch=patch, evidence=ev), usage, transcript

    def _run_generated(self, env: RepoEnvironment, test: GeneratedTest, tests_dir: Path, label: str,
                       repo_copy: Path | None = None) -> ExecutionResult:
        # Mount a directory containing ONLY this test file (read-only).
        single = tests_dir / f"_mount_{test.sha256[:12]}"
        single.mkdir(parents=True, exist_ok=True)
        (single / test.filename).write_text(test.code)
        copy = repo_copy or env.fresh_copy(label)
        try:
            return env.run_tests([f"{GENERATED_TESTS_DIRNAME}/{test.filename}"], label=label, repo_copy=copy,
                                 tests_dir=single, timeout=self.settings.test_timeout_s)
        finally:
            shutil.rmtree(copy.parent, ignore_errors=True)

    # ------------------------------------------------------------------------------------------
    @staticmethod
    def _aggregate(report: DiagnosisReport) -> None:
        outs = report.hypotheses
        proven = [o for o in outs if o.evidence.status == VerificationStatus.PROVEN]
        report.rejected_hypotheses = [o.hypothesis.hypothesis_id for o in outs if o.evidence.status == VerificationStatus.NOT_PROVEN]
        if proven:
            best = sorted(proven, key=lambda o: o.hypothesis.rank)[0]
            report.status = VerificationStatus.PROVEN
            report.proven_hypothesis_id = best.hypothesis.hypothesis_id
            report.root_cause = best.hypothesis.description
            report.location = best.hypothesis.locations
            report.multiple_proven = len(proven) > 1
            ev = best.evidence
        elif outs and all(o.evidence.status == VerificationStatus.INCONCLUSIVE for o in outs):
            report.status = VerificationStatus.INCONCLUSIVE
            ev = outs[0].evidence
        else:
            report.status = VerificationStatus.NOT_PROVEN
            ev = sorted(outs, key=lambda o: o.hypothesis.rank)[0].evidence if outs else None
        if ev is not None:
            report.verification = {
                "hypothesis": ev.hypothesis_id,
                "baseline": ev.baseline_class.value if ev.baseline_class else "NOT_RUN",
                "patched": ev.patched_class.value,
                "regression": ev.regression_class.value,
                "reason": ev.reason,
            }

    def _finish(self, report: DiagnosisReport, investigation: InvestigationResult | None, run_dir: Path, t0: float,
                transcripts: dict) -> PipelineResult:
        report.wall_seconds = round(time.monotonic() - t0, 2)
        (run_dir / "report.json").write_text(report.model_dump_json(indent=1))
        if transcripts:
            (run_dir / "llm_transcripts.json").write_text(json.dumps(transcripts, default=str, indent=1))
        return PipelineResult(report=report, investigation=investigation, run_dir=run_dir, transcripts=transcripts)
