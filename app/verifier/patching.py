"""Applying candidate patches (exact search/replace edits) to a clean copy and checking minimality."""

from __future__ import annotations

import ast
import difflib
import hashlib
import re
from pathlib import Path

from app.schemas.diagnosis import CandidatePatch, FileEdit, Hypothesis, PatchCheck

TEST_PATH_RX = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")


def _safe(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    p.relative_to(root.resolve())  # raises ValueError if escaping
    if ".git" in p.relative_to(root.resolve()).parts:
        raise ValueError("cannot edit .git")
    return p


def apply_edits(root: Path, edits: list[FileEdit]) -> tuple[bool, str | None, dict[str, tuple[str, str]]]:
    """Apply edits in order. Returns (ok, error, {rel_path: (before, after)}). On error the
    copy may be partially modified and must be discarded."""
    changed: dict[str, tuple[str, str]] = {}
    if not edits:
        return False, "patch contains no edits", changed
    for i, ed in enumerate(edits, start=1):
        rel = ed.path.strip().removeprefix("./")
        try:
            p = _safe(root, rel)
        except ValueError:
            return False, f"edit {i}: path escapes repository: {ed.path}", changed
        if not p.is_file():
            return False, f"edit {i}: file does not exist: {ed.path} (new files are not allowed)", changed
        text = changed[rel][1] if rel in changed else p.read_text(encoding="utf-8", errors="surrogateescape")
        before = changed[rel][0] if rel in changed else text
        if not ed.old:
            return False, f"edit {i}: empty 'old' text", changed
        count = text.count(ed.old)
        if count != 1:
            return False, f"edit {i}: 'old' text found {count} times in {rel} (must be exactly once)", changed
        new_text = text.replace(ed.old, ed.new, 1)
        p.write_text(new_text, encoding="utf-8", errors="surrogateescape")
        changed[rel] = (before, new_text)
    return True, None, changed


def unified_diff(changed: dict[str, tuple[str, str]]) -> tuple[str, int]:
    chunks: list[str] = []
    n = 0
    for rel in sorted(changed):
        before, after = changed[rel]
        d = list(difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                      fromfile=f"a/{rel}", tofile=f"b/{rel}", n=3))
        n += sum(1 for ln in d if (ln.startswith("+") or ln.startswith("-")) and not ln.startswith(("+++", "---")))
        chunks.append("".join(d))
    return "".join(chunks), n


def check_and_apply(root: Path, patch: CandidatePatch, hyp: Hypothesis, max_lines: int, max_files: int) -> PatchCheck:
    ok, err, changed = apply_edits(root, patch.edits)
    if not ok:
        return PatchCheck(applied=False, apply_error=err)
    diff, n = unified_diff(changed)
    if n == 0:
        return PatchCheck(applied=False, apply_error="patch makes no change")
    patch.diff = diff
    patch.sha256 = hashlib.sha256(diff.encode()).hexdigest()
    patch.changed_lines = n
    patch.files_touched = sorted(changed)
    syntax_ok = True
    for rel, (_, after) in changed.items():
        if rel.endswith(".py"):
            try:
                ast.parse(after)
            except SyntaxError:
                syntax_ok = False
    cited = {l.file for l in hyp.locations}
    return PatchCheck(
        applied=True,
        syntax_ok=syntax_ok,
        within_size_limit=n <= max_lines and len(changed) <= max_files,
        touches_tests=any(TEST_PATH_RX.search(r) for r in changed),
        relevant=bool(cited & set(changed)),
        changed_lines=n,
        files_touched=sorted(changed),
    )
