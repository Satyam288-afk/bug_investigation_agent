import json
import subprocess

import pytest

from app.tools.base import RepoContext, ToolError
from app.tools.git_history import git_history
from app.tools.read_file import read_file
from app.tools.search_code import list_files, search_code
from tests.conftest import git_init


def test_path_escape_rejected(demo_repo):
    ctx = RepoContext(demo_repo)
    for bad in ["../etc/passwd", "/etc/passwd", "userstore/../../x", ".git/config"]:
        with pytest.raises(ToolError):
            ctx.resolve(bad)


def test_read_file_records_ranges(demo_repo):
    ctx = RepoContext(demo_repo)
    out = read_file(ctx, {"path": "userstore/store.py", "start_line": 30, "end_line": 36})
    assert "30| " in out and "def update" in out
    assert ctx.was_read("userstore/store.py", 31, 32)
    assert not ctx.was_read("userstore/store.py", 1, 5)
    assert not ctx.was_read("userstore/cache.py")


def test_read_file_caps_lines(tmp_path):
    (tmp_path / "big.py").write_text("\n".join(f"x{i} = {i}" for i in range(1000)))
    ctx = RepoContext(tmp_path)
    out = read_file(ctx, {"path": "big.py"})
    assert "lines 1-400 of 1000" in out


def test_search_code_literal_and_regex(demo_repo):
    ctx = RepoContext(demo_repo)
    res = json.loads(search_code(ctx, {"pattern": "def update"}))
    assert res["total_matches"] == 1 and res["matches"][0]["file"] == "userstore/store.py"
    res = json.loads(search_code(ctx, {"pattern": r"def (get|put)\(", "regex": True, "path_glob": "*.py"}))
    assert res["total_matches"] >= 3
    with pytest.raises(ToolError):
        search_code(ctx, {"pattern": "(", "regex": True})


def test_list_files(demo_repo):
    res = json.loads(list_files(RepoContext(demo_repo), {}))
    assert "userstore/store.py" in res["files"]
    assert not any(f.startswith(".git/") for f in res["files"])


def test_git_history_actions(demo_repo):
    ctx = RepoContext(demo_repo)
    (demo_repo / "userstore" / "store.py").write_text((demo_repo / "userstore" / "store.py").read_text() + "\n# tweak\n")
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "Tweak store"], cwd=demo_repo, check=True)
    log = git_history(ctx, {"action": "log"})
    assert "Tweak store" in log and "initial" in log
    show = git_history(ctx, {"action": "show", "commit": "HEAD"})
    assert "+# tweak" in show
    blame = git_history(ctx, {"action": "blame", "path": "userstore/store.py", "line_start": 1, "line_end": 3})
    assert blame.strip()
    with pytest.raises(ToolError):
        git_history(ctx, {"action": "show", "commit": "--output=/tmp/x"})


def test_git_show_rejects_non_ancestor(demo_repo):
    ctx = RepoContext(demo_repo)
    subprocess.run(["git", "checkout", "-qb", "other"], cwd=demo_repo, check=True)
    (demo_repo / "f.txt").write_text("future fix")
    subprocess.run(["git", "add", "-A"], cwd=demo_repo, check=True)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "future"], cwd=demo_repo, check=True)
    future = subprocess.run(["git", "rev-parse", "HEAD"], cwd=demo_repo, capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "checkout", "-q", "-"], cwd=demo_repo, check=True)
    with pytest.raises(ToolError):
        git_history(ctx, {"action": "show", "commit": future})
