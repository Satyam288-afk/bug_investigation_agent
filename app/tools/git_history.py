"""git_history tool: log, show, blame and file history, restricted to HEAD's ancestry.

Arguments are validated and passed to git as a fixed argv (no shell, no option injection).
Only commits reachable from HEAD are visible; benchmark workspaces are cloned so that the
ground-truth fix commit is not reachable.
"""

from __future__ import annotations

import os
import re
import subprocess

from app.tools.base import RepoContext, Tool, ToolError, truncate

REF_RX = re.compile(r"^[0-9A-Za-z][0-9A-Za-z_./~^-]{0,80}$")

GIT_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["log", "show", "blame", "file_log"],
            "description": "log: recent commits; show: one commit's message+diff; "
            "blame: line authorship for a file range; file_log: commits touching a file (with diffs).",
        },
        "commit": {"type": "string", "description": "Commit SHA/ref for 'show'."},
        "path": {"type": "string", "description": "File for 'blame'/'file_log', optional for 'log'."},
        "line_start": {"type": "integer"},
        "line_end": {"type": "integer"},
        "max_count": {"type": "integer", "description": "Default 15, max 50."},
    },
    "required": ["action"],
}


def _git(ctx: RepoContext, argv: list[str], timeout: float = 30.0) -> str:
    try:
        cp = subprocess.run(
            ["git", "-C", str(ctx.root), "--no-pager", *argv],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={"GIT_CONFIG_NOSYSTEM": "1", "HOME": "/nonexistent", "PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        )
    except subprocess.TimeoutExpired as e:
        raise ToolError("git timed out") from e
    except FileNotFoundError as e:
        raise ToolError("git is not installed") from e
    if cp.returncode != 0:
        msg = cp.stderr.strip() or cp.stdout.strip()
        if "not a git repository" in msg:
            raise ToolError("repository has no git history")
        raise ToolError(f"git failed: {msg[:500]}")
    return cp.stdout


def git_history(ctx: RepoContext, args: dict) -> str:
    action = args.get("action")
    n = max(1, min(int(args.get("max_count") or 15), 50))
    path = args.get("path")
    rel = None
    if path:
        rel = ctx.rel(ctx.resolve(path))
    if action == "log":
        argv = ["log", f"-n{n}", "--date=short", "--pretty=format:%h %ad %an | %s", "HEAD"]
        if rel:
            argv += ["--", rel]
        out = _git(ctx, argv)
    elif action == "show":
        commit = args.get("commit") or "HEAD"
        if not REF_RX.match(commit):
            raise ToolError("invalid commit reference")
        # verify commit is an ancestor of HEAD (or HEAD itself)
        _git(ctx, ["merge-base", "--is-ancestor", commit, "HEAD"])
        out = _git(ctx, ["show", "--stat", "--patch", "--format=%H%n%an %ad%n%n%B", commit, "--"])
    elif action == "blame":
        if not rel:
            raise ToolError("blame requires path")
        s = int(args.get("line_start") or 1)
        e = int(args.get("line_end") or s + 40)
        if e < s:
            raise ToolError("line_end < line_start")
        e = min(e, s + 200)
        out = _git(ctx, ["blame", "--date=short", "-s", f"-L{s},{e}", "HEAD", "--", rel])
    elif action == "file_log":
        if not rel:
            raise ToolError("file_log requires path")
        out = _git(ctx, ["log", f"-n{min(n, 10)}", "-p", "--date=short", "--format=commit %h %ad %an%n%s%n", "HEAD", "--", rel])
    else:
        raise ToolError("action must be one of log, show, blame, file_log")
    return truncate(out or "(no output)")


def head_commit(root) -> str | None:
    try:
        cp = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return cp.stdout.strip() if cp.returncode == 0 else None
    except Exception:
        return None


def make_git_tool(ctx: RepoContext) -> Tool:
    return Tool(
        "git_history",
        "Inspect version history: recent commits, a commit's diff, blame for a line range, or the "
        "history of one file. Useful for finding recently introduced regressions.",
        GIT_SCHEMA,
        lambda a: git_history(ctx, a),
    )
