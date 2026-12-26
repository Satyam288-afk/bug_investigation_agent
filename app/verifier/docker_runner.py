"""Isolated execution of repository tests in Docker.

Threat model: repository code and LLM-generated tests are untrusted. Every execution:
  * runs in a fresh container from a pre-built environment image (`--rm`, unique name, labelled),
  * has NO network (`--network none`), no added capabilities (`--cap-drop ALL`),
    `no-new-privileges`, a read-only root filesystem with a size-limited /tmp tmpfs,
  * is limited in memory, CPU and PIDs, and killed after a wall-clock timeout,
  * runs as an unprivileged user (65534),
  * receives no host environment variables and no Docker socket,
  * operates on a throwaway copy of the repository, never the original.

Dependencies are installed when the environment image is BUILT (network on, from the repository's
requirements files or an explicit package list). Test execution itself is offline.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings, get_settings
from app.schemas.diagnosis import ExecutionResult, TestCaseResult

log = logging.getLogger(__name__)

PLUGIN_DIR = Path(__file__).resolve().parent / "sandbox_plugin"
RUNNER_VERSION = "1"  # bump to invalidate cached environment images
GENERATED_TESTS_DIRNAME = "_proofdriven_generated_tests"  # mounted read-only inside the repo copy
GENERATED_TESTS_MOUNT = f"/work/{GENERATED_TESTS_DIRNAME}"
COPY_IGNORE = shutil.ignore_patterns(
    ".git", "__pycache__", "*.pyc", ".venv", "venv", "node_modules", ".tox", ".pytest_cache",
    ".mypy_cache", "*.egg-info",
)


class DockerUnavailable(RuntimeError):
    pass


class EnvBuildError(RuntimeError):
    pass


@dataclass(frozen=True)
class EnvSpec:
    python_image: str = "python:3.12-slim"
    pip_packages: tuple[str, ...] = ()
    requirements_files: tuple[str, ...] = ()  # repository-relative
    pythonpath: tuple[str, ...] = (".",)  # repository-relative entries added to PYTHONPATH
    pytest_spec: str = "pytest>=7,<9"

    @staticmethod
    def detect(repo: Path, python_image: str) -> "EnvSpec":
        """Best-effort environment detection for ad-hoc repositories."""
        reqs = tuple(
            sorted(
                p.name
                for p in repo.glob("requirements*.txt")
                if p.is_file() and "doc" not in p.name.lower()
            )
        )
        pp: list[str] = ["."]
        if (repo / "src").is_dir():
            pp.insert(0, "src")
        return EnvSpec(python_image=python_image, requirements_files=reqs, pythonpath=tuple(pp))


def copy_repo(src: Path, dst: Path) -> Path:
    """Copy a repository to a throwaway location that the container may write to."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=COPY_IGNORE, symlinks=True)
    for dirpath, dirnames, filenames in os.walk(dst):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            if p.is_symlink():
                continue
            mode = p.stat().st_mode
            p.chmod(mode | stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH | stat.S_IWOTH
                    | (stat.S_IXGRP | stat.S_IXOTH | stat.S_IXUSR if p.is_dir() else 0))
    dst.chmod(0o777)
    return dst


@dataclass
class DockerSandbox:
    settings: Settings = field(default_factory=get_settings)

    # ------------------------------------------------------------------ helpers
    def _docker(self, argv: list[str], timeout: float, input_text: str | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [self.settings.docker_binary, *argv],
            capture_output=True,
            text=True,
            timeout=timeout,
            input=input_text,
        )

    def available(self) -> tuple[bool, str]:
        try:
            cp = self._docker(["version", "--format", "{{.Server.Version}}"], timeout=20)
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            return False, f"docker unavailable: {e}"
        if cp.returncode != 0:
            return False, (cp.stderr or cp.stdout).strip()[:300]
        return True, cp.stdout.strip()

    def require(self) -> None:
        ok, msg = self.available()
        if not ok:
            raise DockerUnavailable(msg)

    def cleanup_stale(self) -> int:
        """Remove any leftover containers created by ProofDriven (e.g. after a crash)."""
        try:
            cp = self._docker(["ps", "-aq", "--filter", "label=proofdriven=1"], timeout=30)
            ids = cp.stdout.split()
            if ids:
                self._docker(["rm", "-f", *ids], timeout=60)
            return len(ids)
        except Exception:
            return 0

    def image_id(self, tag: str) -> str | None:
        cp = self._docker(["image", "inspect", "-f", "{{.Id}}", tag], timeout=30)
        return cp.stdout.strip() if cp.returncode == 0 else None

    def _staged_plugin_dir(self) -> Path:
        """Copy the in-container pytest plugin into the work dir. Bind-mount sources must be host
        paths; the work dir is the one location shared with the host when the service itself runs
        in a container (see docker-compose.yml)."""
        dst = self.settings.work_dir / "_sandbox_plugin"
        dst.mkdir(parents=True, exist_ok=True)
        src = PLUGIN_DIR / "pd_report_plugin.py"
        target = dst / src.name
        if not target.exists() or target.read_bytes() != src.read_bytes():
            shutil.copy(src, target)
        dst.chmod(0o755)
        target.chmod(0o644)
        return dst

    # ------------------------------------------------------------------ environment images
    def env_tag(self, spec: EnvSpec, repo: Path) -> str:
        h = hashlib.sha256()
        h.update(RUNNER_VERSION.encode())
        h.update(spec.python_image.encode())
        h.update(spec.pytest_spec.encode())
        for pkg in spec.pip_packages:
            h.update(b"pkg:" + pkg.encode())
        for r in spec.requirements_files:
            p = (repo / r).resolve()
            p.relative_to(repo.resolve())
            h.update(b"req:" + r.encode() + b":" + (p.read_bytes() if p.is_file() else b""))
        return f"proofdriven-env:{h.hexdigest()[:16]}"

    def ensure_env_image(self, spec: EnvSpec, repo: Path) -> str:
        tag = self.env_tag(spec, repo)
        if self.image_id(tag):
            return tag
        with tempfile.TemporaryDirectory(prefix="pd-build-") as td:
            ctx = Path(td)
            (ctx / "reqs").mkdir()
            req_args = []
            for i, r in enumerate(spec.requirements_files):
                src = (repo / r).resolve()
                src.relative_to(repo.resolve())
                if src.is_file():
                    # Strip editable/local installs (-e ., file:) - they would execute repository
                    # code at build time with network access.
                    lines = [
                        ln for ln in src.read_text(errors="replace").splitlines()
                        if not ln.strip().startswith(("-e", "--editable", ".", "file:", "-r", "-c"))
                    ]
                    (ctx / "reqs" / f"r{i}.txt").write_text("\n".join(lines) + "\n")
                    req_args.append(f"-r /pd_reqs/r{i}.txt")
            pkgs = " ".join(f"'{p}'" for p in spec.pip_packages)
            dockerfile = (
                f"FROM {spec.python_image}\n"
                "ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1\n"
                "COPY reqs/ /pd_reqs/\n"
                f"RUN pip install '{spec.pytest_spec}' {pkgs} {' '.join(req_args)}\n"
                "LABEL proofdriven.env=1\n"
            )
            (ctx / "Dockerfile").write_text(dockerfile)
            log.info("building environment image %s", tag)
            try:
                cp = self._docker(["build", "-q", "-t", tag, str(ctx)], timeout=self.settings.env_build_timeout_s)
            except subprocess.TimeoutExpired as e:
                raise EnvBuildError("environment build timed out") from e
            if cp.returncode != 0:
                raise EnvBuildError(f"environment build failed:\n{(cp.stderr or cp.stdout)[-3000:]}")
        return tag

    # ------------------------------------------------------------------ execution
    def run_pytest(
        self,
        *,
        image: str,
        repo_copy: Path,
        targets: list[str],
        label: str,
        tests_dir: Path | None = None,
        pythonpath: tuple[str, ...] = (".",),
        timeout: float | None = None,
        extra_args: list[str] | None = None,
    ) -> ExecutionResult:
        """Run pytest on `targets` inside a locked-down container. Never raises for test-level
        problems; infrastructure problems are reported in `infra_error`."""
        timeout = timeout or self.settings.test_timeout_s
        out_dir = Path(tempfile.mkdtemp(prefix="pd-out-", dir=self.settings.work_dir))
        out_dir.chmod(0o777)
        name = f"pd-{uuid.uuid4().hex[:12]}"
        py_path = ":".join([f"/work/{p}".rstrip("/.") or "/work" for p in pythonpath] + ["/pd_plugin"])
        argv = [
            "run", "--rm", "--name", name, "--label", "proofdriven=1",
            "--network", "none",
            "--memory", self.settings.container_memory,
            "--memory-swap", self.settings.container_memory,
            "--cpus", str(self.settings.container_cpus),
            "--pids-limit", str(self.settings.container_pids_limit),
            "--read-only", "--tmpfs", "/tmp:rw,exec,size=256m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONHASHSEED=0",
            "-e", f"PYTHONPATH={py_path}", "-e", "PD_REPORT=/pd_out/report.json",
            "-e", "TZ=UTC", "-e", "LC_ALL=C.UTF-8",
            "-v", f"{repo_copy.resolve()}:/work:rw",
            "-v", f"{self._staged_plugin_dir()}:/pd_plugin:ro",
            "-v", f"{out_dir}:/pd_out:rw",
        ]
        if tests_dir is not None:
            (repo_copy / GENERATED_TESTS_DIRNAME).mkdir(exist_ok=True)
            argv += ["-v", f"{tests_dir.resolve()}:/work/{GENERATED_TESTS_DIRNAME}:ro"]
        argv += [
            "-w", "/work", image,
            "python", "-m", "pytest", "-p", "pd_report_plugin", "-p", "no:cacheprovider",
            "-q", "-rN", "--rootdir=/work", "--color=no", "-o", "addopts=", *(extra_args or []), *targets,
        ]
        t0 = time.monotonic()
        timed_out = False
        try:
            cp = self._docker(argv, timeout=timeout)
            exit_code, stdout, stderr = cp.returncode, cp.stdout, cp.stderr
        except subprocess.TimeoutExpired as e:
            timed_out = True
            exit_code = None
            stdout = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            stderr = (e.stderr or b"").decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            self._docker(["rm", "-f", name], timeout=60)
        except FileNotFoundError as e:
            return ExecutionResult(label=label, exit_code=None, duration_s=0.0, infra_error=f"docker missing: {e}")
        duration = time.monotonic() - t0
        result = ExecutionResult(
            label=label, exit_code=exit_code, duration_s=round(duration, 3), timed_out=timed_out,
            stdout=stdout[-20000:], stderr=stderr[-8000:], image_id=self.image_id(image),
        )
        report_path = out_dir / "report.json"
        try:
            if report_path.is_file():
                data = json.loads(report_path.read_text())
                result.collected = int(data.get("collected") or 0)
                result.tests = [TestCaseResult(**_clean(t)) for t in data.get("tests", [])]
                result.collection_errors = [TestCaseResult(**_clean(t)) for t in data.get("collect_errors", [])]
                if not timed_out and data.get("exitstatus") is not None and exit_code is not None:
                    result.report_consistent = int(data["exitstatus"]) == exit_code
                    if not result.report_consistent:
                        result.infra_error = (
                            f"report/exit-code mismatch (report={data['exitstatus']}, exit={exit_code}); "
                            "possible tampering or crash"
                        )
            elif not timed_out:
                if exit_code in (125, 126, 127):
                    result.infra_error = f"container failed to start (exit {exit_code}): {stderr[-500:]}"
                elif exit_code == 137:
                    result.infra_error = "container killed (memory/pids limit)"
                else:
                    result.infra_error = f"no pytest report produced (exit {exit_code}): {stderr[-500:]}"
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)
        return result

    def run_command(self, image: str, cmd: list[str], timeout: float = 60) -> tuple[int | None, str]:
        """Run a trusted, fixed command (e.g. `pip list`) in the env image, offline."""
        name = f"pd-{uuid.uuid4().hex[:12]}"
        try:
            cp = self._docker(
                ["run", "--rm", "--name", name, "--label", "proofdriven=1", "--network", "none",
                 "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
                 "--read-only", "--tmpfs", "/tmp", "-e", "HOME=/tmp", image, *cmd],
                timeout=timeout,
            )
            return cp.returncode, cp.stdout + cp.stderr
        except subprocess.TimeoutExpired:
            self._docker(["rm", "-f", name], timeout=60)
            return None, "timeout"


def _clean(d: dict) -> dict:
    keys = TestCaseResult.model_fields.keys()
    out = {k: v for k, v in d.items() if k in keys}
    out.setdefault("nodeid", "<unknown>")
    out.setdefault("when", "call")
    out.setdefault("outcome", "error")
    return out
