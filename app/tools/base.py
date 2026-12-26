"""Shared repository context and the tool registry used by the investigation agent.

All repository tools are read-only and run in-process on the host (they never execute repository
code). Anything that executes repository code goes through the Docker sandbox in app.verifier.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "env", "node_modules", ".tox", ".mypy_cache",
    ".pytest_cache", ".eggs", "build", "dist", ".idea", ".vscode", "site-packages",
}
TEXT_SUFFIXES = {
    ".py", ".pyi", ".txt", ".cfg", ".toml", ".ini", ".md", ".rst", ".yaml", ".yml", ".json",
    ".sh", ".in", "",
}
MAX_TEXT_FILE_BYTES = 1_000_000
MAX_TOOL_OUTPUT_CHARS = 14_000


class ToolError(Exception):
    """Raised for invalid tool input; reported to the model as an error tool_result."""


@dataclass
class RepoContext:
    root: Path
    # file -> list of [start, end] inclusive line ranges actually returned to the model
    files_read: dict[str, list[list[int]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.root = self.root.resolve()
        if not self.root.is_dir():
            raise ValueError(f"repository root does not exist: {self.root}")

    def resolve(self, rel: str) -> Path:
        """Resolve a repository-relative path, refusing anything outside the repository."""
        if rel is None or not isinstance(rel, str) or rel.strip() == "":
            raise ToolError("path must be a non-empty repository-relative string")
        rel = rel.strip()
        if rel.startswith("/") or rel.startswith("~"):
            # allow absolute paths only if they point inside the repository
            p = Path(rel).expanduser().resolve()
        else:
            p = (self.root / rel).resolve()
        try:
            p.relative_to(self.root)
        except ValueError as e:
            raise ToolError(f"path escapes repository: {rel}") from e
        if any(part == ".git" for part in p.relative_to(self.root).parts):
            raise ToolError("access to .git internals is not allowed; use git_history")
        return p

    def rel(self, p: Path) -> str:
        return p.resolve().relative_to(self.root).as_posix()

    def record_read(self, rel: str, start: int, end: int) -> None:
        self.files_read.setdefault(rel, []).append([start, end])

    def was_read(self, rel: str, start: int | None = None, end: int | None = None) -> bool:
        """True if the model has seen the file (and, if given, overlapping lines)."""
        rel = rel.removeprefix("./")
        ranges = self.files_read.get(rel)
        if not ranges:
            return False
        if start is None:
            return True
        end = end or start
        return any(not (e < start or s > end) for s, e in ranges)

    def iter_files(self, suffixes: set[str] | None = None):
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if suffixes is not None and p.suffix not in suffixes:
                    continue
                if p.is_symlink():
                    continue
                yield p


def truncate(s: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(s) <= limit:
        return s
    return s[:limit] + f"\n... [truncated {len(s) - limit} chars]"


def to_json(obj: Any) -> str:
    return truncate(json.dumps(obj, indent=1, default=str))


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[[dict], str]

    def definition(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {t.name: t for t in tools}

    def definitions(self) -> list[dict]:
        return [t.definition() for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def run(self, name: str, args: dict) -> tuple[bool, str]:
        tool = self._tools.get(name)
        if tool is None:
            return False, f"unknown tool: {name}"
        try:
            return True, tool.fn(args or {})
        except ToolError as e:
            return False, f"tool error: {e}"
        except Exception as e:  # tools must never crash the agent loop
            return False, f"tool raised {type(e).__name__}: {e}"
