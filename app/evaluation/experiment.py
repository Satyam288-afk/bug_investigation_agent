"""Experiment runner: Baseline A (single LLM), Baseline B (investigation agent, no proof) and
ProofDriven on the benchmark, with hidden-ground-truth evaluation.

Paired design: for each case, ONE investigation is run and used both as Baseline B's diagnosis
(top-ranked hypothesis, asserted with its LLM confidence) and as the input to ProofDriven's
verification stage. Differences between B and ProofDriven are therefore attributable to
executable verification, not to investigation variance.

Results are appended to <out>/rows.jsonl as they are produced; re-running resumes.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Callable

from app.agent.investigator import Investigator, repo_overview
from app.agent.planner import ProofDrivenPipeline
from app.config import Settings, active_model, get_settings
from app.evaluation.baselines import single_shot_diagnose
from app.evaluation.benchmark import (
    PublicCase, agent_task, assert_no_leak, build_workspace, fault_lines, fault_region, load_cases, load_ground_truth,
)
from app.evaluation.failure_analysis import categorize_proofdriven, categorize_unverified
from app.evaluation.gt_runner import run_generated_test_on
from app.evaluation.metrics import judge_locations
from app.llm.client import LLMClient, LLMError, LLMQuotaExhausted, LLMRefusal
from app.schemas.diagnosis import BaselineClass, PatchedClass, RegressionClass, VerificationStatus
from app.tools.base import RepoContext
from app.tools.run_tests import RepoEnvironment
from app.verifier.docker_runner import DockerSandbox

log = logging.getLogger(__name__)
SYSTEMS = ("single_llm", "investigation_agent", "proofdriven")


class InfraSkip(Exception):
    """An infrastructure problem (LLM outage, not a model behaviour) prevented a valid result.
    Nothing is recorded for the affected systems, so a resumed run retries them."""


def _usage_fields(u) -> dict:
    return {"cost_usd": round(u.cost_usd, 6), "input_tokens": u.input_tokens + u.cache_read_input_tokens + u.cache_creation_input_tokens,
            "output_tokens": u.output_tokens, "llm_calls": u.calls, "models_served": u.models_served}


def _locs(locs) -> list[dict]:
    return [l.model_dump() for l in locs]


class ExperimentRunner:
    def __init__(self, out_dir: Path, client_factory: Callable[[], LLMClient], settings: Settings | None = None,
                 systems: tuple[str, ...] = SYSTEMS) -> None:
        self.out = out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.rows_path = out_dir / "rows.jsonl"
        self.client_factory = client_factory
        self.settings = settings or get_settings()
        self.systems = systems
        self.sandbox = DockerSandbox(self.settings)
        self.gts = load_ground_truth()

    def done(self) -> set[tuple[str, str]]:
        if not self.rows_path.exists():
            return set()
        return {(r["case_id"], r["system"]) for r in map(json.loads, self.rows_path.read_text().splitlines()) if r}

    def _write(self, row: dict) -> None:
        with self.rows_path.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def run(self, cases: list[PublicCase]) -> None:
        self.sandbox.require()
        done = self.done()
        meta = {"model": active_model(self.settings), "provider": self.settings.provider, "effort": self.settings.effort, "systems": self.systems,
                "budgets": {k: getattr(self.settings, k) for k in ("max_steps", "max_tool_calls", "max_input_tokens",
                                                                    "max_output_tokens", "max_wall_seconds", "repro_runs")},
                "confident_threshold": self.settings.confident_threshold, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (self.out / "config.json").write_text(json.dumps(meta, indent=1))
        for case in cases:
            todo = [s for s in self.systems if (case.case_id, s) not in done]
            if not todo:
                continue
            log.info("case %s: %s", case.case_id, todo)
            try:
                self._run_case(case, todo)
            except LLMQuotaExhausted as e:
                log.error("provider quota exhausted at case %s; stopping. Re-run the same command later to resume. (%s)",
                          case.case_id, str(e)[:200])
                (self.out / "STOPPED_QUOTA.txt").write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {case.case_id}: {e}\n")
                return
            except InfraSkip as e:
                log.warning("case %s skipped (infrastructure, will be retried on resume): %s", case.case_id, e)
                continue
            except Exception as e:  # harness bug: record it so it is visible and not retried forever
                log.exception("case %s failed", case.case_id)
                missing = [s for s in todo if (case.case_id, s) not in self.done()]
                for sysname in missing:
                    self._write({"case_id": case.case_id, "split": case.split, "source": case.source,
                                 "difficulty": case.difficulty, "category": case.category, "system": sysname,
                                 "status": "ERROR", "asserted": False, "correct": False, "file_correct": False,
                                 "confident": False, "llm_confidence": None, "failure_category": "harness_error",
                                 "error": f"{type(e).__name__}: {str(e)[:500]}"})

    # ------------------------------------------------------------------------------------------
    def _run_case(self, case: PublicCase, todo: list[str]) -> None:
        s = self.settings
        gt = self.gts[case.case_id]
        root = s.work_dir.parent / "exp_ws" / self.out.name / case.case_id
        ws = build_workspace(case, gt, root / "buggy")
        assert_no_leak(case, gt, ws)
        task = agent_task(case, ws)  # the only thing systems receive
        # evaluator-only information (computed now, never passed to systems)
        region = fault_region(case, gt, ws)
        region_lines = fault_lines(case, gt, ws)
        base = {"case_id": case.case_id, "split": case.split, "source": case.source, "difficulty": case.difficulty,
                "category": case.category, "model": active_model(s)}
        thr = s.confident_threshold

        if "single_llm" in todo:
            client = self.client_factory()
            ctx = RepoContext(Path(task.repo_path))
            try:
                d = single_shot_diagnose(client, ctx, task.bug_report, repo_overview(ctx))
                fc, filec = judge_locations(d.locations, region, region_lines, ws)
                row = {**base, "system": "single_llm", "asserted": bool(d.locations), "correct": fc, "file_correct": filec,
                       "llm_confidence": d.llm_confidence, "confident": d.llm_confidence >= thr, "status": "UNVERIFIED",
                       "diagnosis": d.description, "locations": _locs(d.locations), "latency_s": d.latency_s,
                       "context_files": d.context_files, **_usage_fields(d.usage), "error": None}
            except LLMRefusal as e:  # a model behaviour: recorded
                row = {**base, "system": "single_llm", "asserted": False, "correct": False, "file_correct": False,
                       "llm_confidence": None, "confident": False, "status": "REFUSED", "error": str(e), "latency_s": None}
            except LLMQuotaExhausted:
                raise
            except LLMError as e:  # an outage: not recorded, retried on resume
                raise InfraSkip(f"single_llm: {e}") from e
            row["failure_category"] = categorize_unverified(row)
            self._write(row)

        if "investigation_agent" in todo or "proofdriven" in todo:
            client = self.client_factory()
            ctx = RepoContext(Path(task.repo_path))
            env = RepoEnvironment(Path(task.repo_path), task.env.spec(), self.sandbox)
            t0 = time.monotonic()
            inv = Investigator(client, s).run(ctx, task.bug_report, env)
            inv_latency = time.monotonic() - t0
            if inv.stop_reason.startswith("llm_error") and "refused" not in inv.stop_reason:
                raise InfraSkip(f"investigation: {inv.stop_reason[:200]}")
            pending: list[dict] = []  # B and ProofDriven rows are written together (paired design)
            read_fault = any(f in inv.files_read for f in region)
            hyp_rows = []
            for h in inv.hypotheses:
                fc, filec = judge_locations(h.locations, region, region_lines, ws)
                hyp_rows.append({"id": h.hypothesis_id, "rank": h.rank, "correct": fc, "file_correct": filec,
                                 "llm_confidence": h.llm_confidence, "description": h.description,
                                 "locations": _locs(h.locations), "unread_locations": h.unread_locations})
            top = hyp_rows[0] if hyp_rows else None
            inv_common = {"hypotheses": hyp_rows, "any_hypothesis_correct": any(h["correct"] for h in hyp_rows),
                          "read_fault_file": read_fault, "investigation_stop_reason": inv.stop_reason,
                          "steps": inv.steps, "tool_calls": len(inv.trace)}
            if "investigation_agent" in todo:
                row = {**base, "system": "investigation_agent", "asserted": top is not None,
                       "correct": bool(top and top["correct"]), "file_correct": bool(top and top["file_correct"]),
                       "llm_confidence": top["llm_confidence"] if top else None,
                       "confident": bool(top and top["llm_confidence"] >= thr), "status": "UNVERIFIED",
                       "diagnosis": top["description"] if top else None, "locations": top["locations"] if top else [],
                       "latency_s": round(inv_latency, 2), **_usage_fields(inv.usage), **inv_common,
                       "error": None if inv.hypotheses else inv.stop_reason}
                row["failure_category"] = categorize_unverified(row)
                pending.append(row)
            if "proofdriven" in todo:
                pipe = ProofDrivenPipeline(client, s, self.sandbox)
                t1 = time.monotonic()
                res = pipe.run(Path(task.repo_path), task.bug_report, run_id=f"{self.out.name}-{case.case_id}",
                               regression_targets=task.regression_targets, env_spec=task.env.spec(), investigation=inv)
                rep = res.report
                by_id = {o.hypothesis.hypothesis_id: o for o in rep.hypotheses}
                fixed_ws = None
                n_tests = n_repro = n_patches = n_valid = 0
                for hr in hyp_rows:
                    o = by_id.get(hr["id"])
                    if o is None:
                        continue
                    ev = o.evidence
                    hr.update({"status": ev.status.value, "failure_category": ev.failure_category, "reason": ev.reason,
                               "baseline_class": ev.baseline_class.value if ev.baseline_class else None,
                               "patched_class": ev.patched_class.value, "regression_class": ev.regression_class.value,
                               "test_revision": o.test.revision if o.test else None,
                               "patch_lines": ev.patch_check.changed_lines if ev.patch_check else None})
                    if o.test is not None:
                        n_tests += 1
                    if ev.baseline_class == BaselineClass.FAILED_AS_EXPECTED:
                        n_repro += 1
                        # evaluator-only: does the reproducing test pass on the REAL fix?
                        fixed_ws = fixed_ws or build_workspace(case, gt, root / "fixed", fixed=True)
                        r = run_generated_test_on(case, fixed_ws, o.test.code, o.test.filename, self.sandbox)
                        outc = r.outcomes_by_nodeid()
                        hr["test_passes_on_gt_fix"] = bool(outc) and all(v == "passed" for v in outc.values()) and not r.collection_errors
                    if o.patch is not None:
                        n_patches += 1
                        if ev.patched_class == PatchedClass.PASSED and ev.regression_class in (RegressionClass.PASSED, RegressionClass.NO_TESTS):
                            n_valid += 1
                proven = rep.status == VerificationStatus.PROVEN
                proven_row = next((h for h in hyp_rows if h["id"] == rep.proven_hypothesis_id), None)
                ver_usage = rep.usage
                row = {**base, "system": "proofdriven", "status": rep.status.value, "asserted": proven,
                       "correct": bool(proven_row and proven_row["correct"]),
                       "file_correct": bool(proven_row and proven_row["file_correct"]),
                       "llm_confidence": rep.llm_confidence, "confident": proven,
                       "proven_hypothesis": rep.proven_hypothesis_id, "multiple_proven": rep.multiple_proven,
                       "diagnosis": rep.root_cause, "locations": _locs(rep.location),
                       "latency_s": round(inv_latency + (time.monotonic() - t1), 2), **_usage_fields(ver_usage),
                       **inv_common, "n_tests": n_tests, "n_reproduced": n_repro, "n_patches": n_patches,
                       "n_patches_validated": n_valid, "run_dir": str(res.run_dir), "error": rep.error,
                       "top_hypothesis_correct": bool(top and top["correct"])}
                row["failure_category"] = categorize_proofdriven(row)
                llm_outage = any(h.get("failure_category") == "llm_error" for h in hyp_rows) or (rep.error or "").startswith("LLM error")
                if llm_outage:
                    raise InfraSkip(f"proofdriven verification: {rep.error or 'LLM error during test/fix generation'}")
                pending.append(row)
            for r in pending:
                self._write(r)


def select_cases(split: str | None, case_ids: list[str] | None) -> list[PublicCase]:
    cases = load_cases()
    if case_ids:
        cases = [c for c in cases if c.case_id in case_ids]
    if split and split != "all":
        cases = [c for c in cases if c.split == split]
    return cases
