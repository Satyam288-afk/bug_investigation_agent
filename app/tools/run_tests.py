"""run_existing_tests and inspect_dependencies tools, plus the per-repository execution
environment they share with the verifier."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from app.config import get_settings
from app.schemas.diagnosis import ExecutionResult
from app.tools.base import RepoContext, Tool, ToolError, to_json, truncate
from app.verifier.docker_runner import DockerSandbox, EnvBuildError, EnvSpec, copy_repo

DEP_FILES = [
    "requirements.txt", "requirements-dev.txt", "requirements_dev.txt", "requirements-test.txt",
    "pyproject.toml", "setup.py", "setup.cfg", "Pipfile", "tox.ini", "environment.yml",
]


@dataclass
class RepoEnvironment:
    """Lazily-built Docker environment for one repository."""

    repo: Path
    spec: EnvSpec
    sandbox: DockerSandbox = field(default_factory=DockerSandbox)
    image: str | None = None
    build_error: str | None = None

    def ensure_image(self) -> str:
        if self.image:
            return self.image
        if self.build_error:
            raise EnvBuildError(self.build_error)
        try:
            self.sandbox.require()
            self.image = self.sandbox.ensure_env_image(self.spec, self.repo)
        except Exception as e:
            self.build_error = f"{type(e).__name__}: {e}"
            raise EnvBuildError(self.build_error) from e
        return self.image

    def fresh_copy(self, tag: str) -> Path:
        work = get_settings().work_dir
        dst = Path(tempfile.mkdtemp(prefix=f"pd-{tag}-", dir=work)) / "repo"
        return copy_repo(self.repo, dst)

    def run_tests(
        self,
        targets: list[str],
        *,
        label: str,
        repo_copy: Path | None = None,
        tests_dir: Path | None = None,
        timeout: float | None = None,
    ) -> ExecutionResult:
        try:
            image = self.ensure_image()
        except EnvBuildError as e:
            return ExecutionResult(label=label, exit_code=None, duration_s=0.0, infra_error=str(e))
        copy = repo_copy or self.fresh_copy(label)
        return self.sandbox.run_pytest(
            image=image, repo_copy=copy, targets=targets, label=label, tests_dir=tests_dir,
            pythonpath=self.spec.pythonpath, timeout=timeout,
        )


def validate_targets(ctx: RepoContext, targets: list) -> list[str]:
    if not isinstance(targets, list) or not targets:
        raise ToolError("targets must be a non-empty list of test paths or node ids")
    out = []
    for t in targets[:10]:
        if not isinstance(t, str) or t.startswith("-") or not t.strip():
            raise ToolError(f"invalid target: {t!r}")
        path_part = t.split("::", 1)[0]
        rel = ctx.rel(ctx.resolve(path_part))
        out.append(rel + (t[len(path_part):] if "::" in t else ""))
    return out


def summarize_result(res: ExecutionResult, root_prefix: str = "/work/") -> dict:
    outcomes = res.outcomes_by_nodeid()
    counts: dict[str, int] = {}
    for o in outcomes.values():
        counts[o] = counts.get(o, 0) + 1
    failing = []
    for t in res.failing()[:8]:
        failing.append(
            {
                "test": t.nodeid,
                "phase": t.when,
                "exception": t.exc_type,
                "message": (t.exc_message or "")[:400],
                "crash_site": f"{(t.crash_path or '').replace(root_prefix, '')}:{t.crash_lineno}",
                "traceback_tail": truncate(t.longrepr or "", 1500),
            }
        )
    return {
        "exit_code": res.exit_code,
        "timed_out": res.timed_out,
        "infra_error": res.infra_error,
        "collected": res.collected,
        "counts": counts,
        "collection_errors": [
            {"node": c.nodeid, "exception": c.exc_type, "detail": truncate(c.longrepr or "", 800)}
            for c in res.collection_errors[:5]
        ],
        "failing": failing,
        "duration_s": res.duration_s,
    }


def make_test_tools(ctx: RepoContext, env: RepoEnvironment | None) -> list[Tool]:
    def run_existing_tests(args: dict) -> str:
        if env is None:
            raise ToolError("test execution is disabled for this run")
        targets = validate_targets(ctx, args.get("targets"))
        res = env.run_tests(targets, label="agent_existing_tests")
        return to_json(summarize_result(res))

    def inspect_dependencies(args: dict) -> str:
        found: dict[str, str] = {}
        for name in DEP_FILES:
            p = ctx.root / name
            if p.is_file():
                found[name] = truncate(p.read_text(errors="replace"), 3000)
                ctx.record_read(name, 1, max(1, len(found[name].splitlines())))
        installed = None
        if env is not None and args.get("include_installed", True):
            try:
                image = env.ensure_image()
                code, out = env.sandbox.run_command(image, ["python", "-m", "pip", "list", "--format=json"])
                if code == 0:
                    pkgs = json.loads(out[out.index("["):]) if "[" in out else []
                    installed = {p["name"]: p["version"] for p in pkgs}
                code, pyv = env.sandbox.run_command(image, ["python", "--version"])
                found["python_version_in_sandbox"] = pyv.strip()
            except Exception as e:
                installed = f"unavailable: {e}"
        return to_json({"dependency_files": found, "installed_in_sandbox": installed})

    return [
        Tool(
            "run_existing_tests",
            "Run existing repository tests (paths or pytest node ids, max 10) in an isolated, "
            "offline Docker sandbox. Returns counts and details of failing tests.",
            {
                "type": "object",
                "properties": {
                    "targets": {"type": "array", "items": {"type": "string"},
                                "description": "e.g. ['tests/test_cache.py', 'tests/test_x.py::test_y']"},
                },
                "required": ["targets"],
            },
            run_existing_tests,
        ),
        Tool(
            "inspect_dependencies",
            "Show dependency/configuration files (requirements, pyproject, setup.py...) and the "
            "package versions actually installed in the test sandbox.",
            {
                "type": "object",
                "properties": {"include_installed": {"type": "boolean"}},
                "required": [],
            },
            inspect_dependencies,
        ),
    ]
