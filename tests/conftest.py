import shutil
import subprocess
from pathlib import Path

import pytest

from app.verifier.docker_runner import DockerSandbox

ROOT = Path(__file__).resolve().parent.parent


def git_init(repo: Path, message: str = "initial") -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", message], cwd=repo, check=True)


@pytest.fixture
def demo_repo(tmp_path: Path) -> Path:
    dst = tmp_path / "demo_userstore"
    shutil.copytree(ROOT / "examples" / "demo_userstore", dst)
    git_init(dst)
    return dst


@pytest.fixture(scope="session")
def docker_ok() -> bool:
    ok, _ = DockerSandbox().available()
    return ok


@pytest.fixture
def require_docker(docker_ok):
    if not docker_ok:
        pytest.skip("Docker daemon not available")
