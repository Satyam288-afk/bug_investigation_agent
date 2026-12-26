"""Benchmark cases, leak-free workspace construction and hidden ground truth.

Information barrier:
  * `PublicCase` holds everything the agent may see: the bug report, the environment and the
    regression test targets. `AgentTask` (built from it) is the ONLY object passed to systems.
  * `GroundTruth` (fixed commit, fix diff, root cause, hidden tests) is read only by the evaluator.
  * Agent workspaces contain only the ancestry of the buggy commit: for upstream projects the
    workspace is created by fetching a ref pointing at the buggy commit into a fresh repository,
    so the fix commit is unreachable (verified by `assert_no_leak`). For constructed projects,
    the history ends at the buggy commit and never contains the fix.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.config import PROJECT_ROOT
from app.tools.code_index import enclosing_function
from app.verifier.docker_runner import EnvSpec

BENCH_DIR = PROJECT_ROOT / "benchmarks"
CACHE_DIR = BENCH_DIR / ".cache"
UPSTREAM = {
    "youtube-dl": "https://github.com/ytdl-org/youtube-dl.git",
    "tqdm": "https://github.com/tqdm/tqdm.git",
}
GIT_ID = ["-c", "user.email=bench@proofdriven.local", "-c", "user.name=proofdriven-bench", "-c", "commit.gpgsign=false"]


class EnvConfig(BaseModel):
    python_image: str = "python:3.8-slim"
    pip_packages: list[str] = Field(default_factory=list)
    pythonpath: list[str] = Field(default_factory=lambda: ["."])

    def spec(self) -> EnvSpec:
        return EnvSpec(python_image=self.python_image, pip_packages=tuple(self.pip_packages), pythonpath=tuple(self.pythonpath))


class PublicCase(BaseModel):
    case_id: str
    source: Literal["bugsinpy", "constructed"]
    project: str
    bug_report: str
    regression_targets: list[str]
    env: EnvConfig
    split: Literal["dev", "heldout"]
    difficulty: str
    category: str


class GroundTruth(BaseModel):
    case_id: str
    buggy_commit: str | None = None  # upstream projects
    fixed_commit: str | None = None
    bug_edits: list[dict] = Field(default_factory=list)  # constructed: base -> buggy edits
    introduce: str = "initial"  # constructed: "initial" | "commit"
    commit_message: str | None = None
    gt_test_files: list[str] = Field(default_factory=list)  # paths (fixed revision / gt dir)
    gt_targets: list[str] = Field(default_factory=list)  # pytest node ids
    root_cause: str
    expected_behavior: str = ""
    fault_files: list[str] | None = None  # optional restriction of the fault region


class AgentTask(BaseModel):
    """What a system under evaluation receives. Nothing else."""

    case_id: str
    repo_path: str
    bug_report: str
    regression_targets: list[str]
    env: EnvConfig


def load_cases(path: Path | None = None) -> list[PublicCase]:
    data = json.loads((path or BENCH_DIR / "cases.json").read_text())
    return [PublicCase(**c) for c in data]


def load_ground_truth(path: Path | None = None) -> dict[str, GroundTruth]:
    data = json.loads((path or BENCH_DIR / "ground_truth.json").read_text())
    return {g["case_id"]: GroundTruth(**g) for g in data}


def _git(cwd: Path, *args: str, check: bool = True) -> str:
    cp = subprocess.run(["git", *GIT_ID, *args], cwd=cwd, capture_output=True, text=True)
    if check and cp.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {cwd}: {cp.stderr.strip()[:500]}")
    return cp.stdout


def upstream_bare(project: str) -> Path:
    bare = CACHE_DIR / "upstream" / f"{project}.git"
    if not bare.exists():
        bare.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--bare", UPSTREAM[project], str(bare)], check=True)
    return bare


def _apply_text_edits(root: Path, edits: list[dict], reverse: bool = False) -> None:
    for e in edits:
        p = root / e["path"]
        text = p.read_text()
        old, new = (e["new"], e["old"]) if reverse else (e["old"], e["new"])
        if text.count(old) != 1:
            raise RuntimeError(f"edit does not apply uniquely to {e['path']}: {old[:60]!r}")
        p.write_text(text.replace(old, new, 1))


def build_workspace(case: PublicCase, gt: GroundTruth, dest: Path, *, fixed: bool = False) -> Path:
    """Create a git repository at `dest` with the buggy (default) or fixed revision checked out.

    Only the buggy workspace may be given to a system under evaluation.
    """
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    if case.source == "bugsinpy":
        bare = upstream_bare(case.project)
        sha = gt.fixed_commit if fixed else gt.buggy_commit
        assert sha
        ref = f"refs/proofdriven/{case.case_id}-{'fixed' if fixed else 'buggy'}"
        _git(bare, "update-ref", ref, sha)
        _git(dest, "init", "-q")
        _git(dest, "fetch", "-q", "--no-tags", str(bare), f"{ref}:refs/heads/main")
        _git(dest, "checkout", "-q", "main")
    else:
        base = BENCH_DIR / "constructed" / case.project / "base"
        shutil.copytree(base, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        _git(dest, "init", "-q", "-b", "main")
        if fixed:
            _git(dest, "add", "-A")
            _git(dest, "commit", "-qm", f"Initial import of {case.project}")
        elif gt.introduce == "initial":
            _apply_text_edits(dest, gt.bug_edits)
            _git(dest, "add", "-A")
            _git(dest, "commit", "-qm", f"Initial import of {case.project}")
        else:
            _git(dest, "add", "-A")
            _git(dest, "commit", "-qm", f"Initial import of {case.project}")
            _apply_text_edits(dest, gt.bug_edits)
            _git(dest, "add", "-A")
            _git(dest, "commit", "-qm", gt.commit_message or "Refactor")
    return dest


def assert_no_leak(case: PublicCase, gt: GroundTruth, ws: Path) -> None:
    """Fail loudly if the agent workspace could reveal the ground truth."""
    if case.source == "bugsinpy" and gt.fixed_commit:
        cp = subprocess.run(["git", "cat-file", "-e", f"{gt.fixed_commit}^{{commit}}"], cwd=ws, capture_output=True)
        if cp.returncode == 0:
            raise AssertionError(f"{case.case_id}: fixed commit reachable in agent workspace")
        refs = _git(ws, "for-each-ref", "--format=%(refname)")
        if any("fixed" in r for r in refs.split()):
            raise AssertionError(f"{case.case_id}: fixed ref present")
    for f in gt.gt_test_files:
        if "gt_tests" in f and (ws / Path(f).name).exists():
            raise AssertionError(f"{case.case_id}: hidden test present in workspace")


def agent_task(case: PublicCase, ws: Path) -> AgentTask:
    return AgentTask(case_id=case.case_id, repo_path=str(ws), bug_report=case.bug_report,
                     regression_targets=case.regression_targets, env=case.env)


# ------------------------------------------------------------------------------------------
# Fault region (evaluator only)
# ------------------------------------------------------------------------------------------

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def changed_old_lines(diff_text: str) -> dict[str, set[int]]:
    """Map file -> line numbers in the OLD (buggy) version touched by a unified diff.

    Whitespace-only changes are ignored. Pure insertions are attributed to the preceding line.
    """
    out: dict[str, set[int]] = {}
    cur: str | None = None
    old_ln = 0
    minus: list[tuple[int, str]] = []
    plus: list[tuple[int, str]] = []

    def flush() -> None:
        if cur is None:
            return
        plus_norm = {re.sub(r"\s+", "", t) for _, t in plus}
        minus_norm = {re.sub(r"\s+", "", t) for _, t in minus}
        for ln, t in minus:
            if re.sub(r"\s+", "", t) not in plus_norm:
                out.setdefault(cur, set()).add(ln)
        for ln, t in plus:
            if re.sub(r"\s+", "", t) not in minus_norm and t.strip():
                out.setdefault(cur, set()).add(max(1, ln))
        minus.clear()
        plus.clear()

    for line in diff_text.splitlines():
        if line.startswith("diff --git"):
            flush()
            cur = None
        elif line.startswith("+++ "):
            path = line[4:].strip()
            cur = path[2:] if path.startswith("b/") else (None if path == "/dev/null" else path)
        elif line.startswith("--- "):
            continue
        elif line.startswith("@@"):
            flush()
            m = _HUNK.match(line)
            old_ln = int(m.group(1)) if m else 0
            if m and m.group(2) == "0":  # pure insertion after line N
                old_ln += 1
        elif cur is not None and line.startswith("-"):
            minus.append((old_ln, line[1:]))
            old_ln += 1
        elif cur is not None and line.startswith("+"):
            plus.append((old_ln - 1, line[1:]))
        elif cur is not None and line.startswith(" "):
            flush()
            old_ln += 1
    flush()
    return out


def is_test_path(p: str) -> bool:
    return bool(re.search(r"(^|/)(tests?)/|(^|/)test_[^/]*\.py$|_test\.py$", p))


def ground_truth_diff(case: PublicCase, gt: GroundTruth, buggy_ws: Path) -> str:
    """Unified diff buggy -> fixed for non-test Python sources."""
    if case.source == "bugsinpy":
        bare = upstream_bare(case.project)
        out = subprocess.run(["git", "--git-dir", str(bare), "diff", "-U0", gt.buggy_commit, gt.fixed_commit, "--", "*.py"],
                             capture_output=True, text=True, check=True).stdout
    else:
        work = buggy_ws.parent / f"{buggy_ws.name}__gtdiff"
        if work.exists():
            shutil.rmtree(work)
        ign = shutil.ignore_patterns(".git", "__pycache__")
        shutil.copytree(buggy_ws, work / "a", ignore=ign)
        shutil.copytree(buggy_ws, work / "b", ignore=ign)
        _apply_text_edits(work / "b", gt.bug_edits, reverse=True)
        out = subprocess.run(["git", "diff", "--no-index", "--no-prefix", "-U0", "a", "b"], cwd=work, capture_output=True,
                             text=True, errors="replace").stdout
        shutil.rmtree(work)
    # drop test files
    chunks = re.split(r"(?=^diff --git )", out, flags=re.M)
    keep = [c for c in chunks if c.strip() and not is_test_path(re.search(r"\+\+\+ b/(\S+)", c).group(1) if re.search(r"\+\+\+ b/(\S+)", c) else "x/test_")]
    return "".join(keep)


def fault_region(case: PublicCase, gt: GroundTruth, buggy_ws: Path) -> dict[str, set[str]]:
    """file -> set of enclosing functions (in the buggy version) changed by the ground-truth fix."""
    lines = changed_old_lines(ground_truth_diff(case, gt, buggy_ws))
    region: dict[str, set[str]] = {}
    for f, lns in lines.items():
        if gt.fault_files and f not in gt.fault_files:
            continue
        p = buggy_ws / f
        if not p.is_file():
            continue
        src = p.read_text(errors="replace")
        funcs = {enclosing_function(src, ln) for ln in lns}
        if len(funcs) > 1:
            funcs.discard("<module>")  # e.g. an added import next to the real change
        region[f] = funcs
    return region


def fault_lines(case: PublicCase, gt: GroundTruth, buggy_ws: Path) -> dict[str, set[int]]:
    lines = changed_old_lines(ground_truth_diff(case, gt, buggy_ws))
    return {f: v for f, v in lines.items() if not gt.fault_files or f in gt.fault_files}
