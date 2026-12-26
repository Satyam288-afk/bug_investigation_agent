"""Evaluator-side execution helpers that use hidden ground truth (never called by systems)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from app.config import get_settings
from app.evaluation.benchmark import BENCH_DIR, GroundTruth, PublicCase, PROJECT_ROOT, upstream_bare
from app.schemas.diagnosis import ExecutionResult
from app.tools.run_tests import RepoEnvironment
from app.verifier.docker_runner import DockerSandbox, copy_repo


def _install_gt_tests(case: PublicCase, gt: GroundTruth, copy: Path) -> None:
    if case.source == "bugsinpy":
        bare = upstream_bare(case.project)
        for f in gt.gt_test_files:
            content = subprocess.run(["git", "--git-dir", str(bare), "show", f"{gt.fixed_commit}:{f}"],
                                     capture_output=True, check=True).stdout
            (copy / f).parent.mkdir(parents=True, exist_ok=True)
            (copy / f).write_bytes(content)
    else:
        (copy / "_gt").mkdir(exist_ok=True)
        for f in gt.gt_test_files:
            shutil.copy(PROJECT_ROOT / f, copy / "_gt" / Path(f).name)


def run_gt_tests(case: PublicCase, gt: GroundTruth, ws: Path, sandbox: DockerSandbox | None = None,
                 label: str = "gt") -> ExecutionResult:
    """Run the hidden ground-truth tests against a workspace (buggy, fixed or patched)."""
    env = RepoEnvironment(ws, case.env.spec(), sandbox or DockerSandbox())
    copy = copy_repo(ws, Path(tempfile.mkdtemp(prefix="pd-gt-", dir=get_settings().work_dir)) / "repo")
    try:
        _install_gt_tests(case, gt, copy)
        return env.run_tests(gt.gt_targets, label=label, repo_copy=copy, timeout=300)
    finally:
        shutil.rmtree(copy.parent, ignore_errors=True)


def run_generated_test_on(case: PublicCase, ws: Path, test_code: str, filename: str,
                          sandbox: DockerSandbox | None = None) -> ExecutionResult:
    """Run an agent-generated test on another revision (e.g. the hidden fixed revision)."""
    env = RepoEnvironment(ws, case.env.spec(), sandbox or DockerSandbox())
    copy = copy_repo(ws, Path(tempfile.mkdtemp(prefix="pd-gtx-", dir=get_settings().work_dir)) / "repo")
    try:
        (copy / "_pd_eval").mkdir()
        (copy / "_pd_eval" / filename).write_text(test_code)
        return env.run_tests([f"_pd_eval/{filename}"], label="generated_on_fixed", repo_copy=copy, timeout=300)
    finally:
        shutil.rmtree(copy.parent, ignore_errors=True)


__all__ = ["run_gt_tests", "run_generated_test_on", "BENCH_DIR"]
