"""LLM-backed generation of discriminating regression tests and minimal candidate fixes.

Test immutability: a test is hashed and written to disk before it is executed. After the first
execution that yields a meaningful outcome (anything other than an invalid-collection result) the
test is frozen; a repair is permitted only for tests that are statically invalid or fail to
collect, i.e. BEFORE they produced evidence about the hypothesis. Every revision is recorded.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from app.agent.prompts import (
    FIX_GEN_SYSTEM,
    SUBMIT_FIX_TOOL,
    SUBMIT_TEST_TOOL,
    TEST_GEN_SYSTEM,
    TEST_REPAIR_MSG,
)
from app.llm.client import LLMClient, call_with_submit_tool
from app.schemas.diagnosis import (
    CandidatePatch,
    ExecutionResult,
    ExpectedFailure,
    FileEdit,
    GeneratedTest,
    Hypothesis,
    LLMUsage,
)
from app.tools.base import RepoContext, truncate

MAX_FILE_CONTEXT_CHARS = 24_000


def _hyp_json(h: Hypothesis) -> str:
    d = h.model_dump(exclude={"rank", "unread_locations"})
    return json.dumps(d, indent=1)


def file_context(ctx: RepoContext, h: Hypothesis, budget: int = MAX_FILE_CONTEXT_CHARS) -> str:
    """Full text of the files cited by the hypothesis (bounded), with line numbers."""
    parts: list[str] = []
    used = 0
    for f in dict.fromkeys(l.file for l in h.locations):
        p = ctx.resolve(f)
        if not p.is_file():
            continue
        lines = p.read_text(errors="replace").splitlines()
        body = "\n".join(f"{i:>5}| {ln}" for i, ln in enumerate(lines, start=1))
        if used + len(body) > budget:
            # keep a window around the cited lines
            locs = [l for l in h.locations if l.file == f]
            s = max(1, min(l.line_start for l in locs) - 60)
            e = min(len(lines), max(l.line_end for l in locs) + 60)
            body = "\n".join(f"{i:>5}| {lines[i - 1]}" for i in range(s, e + 1))
        used += len(body)
        parts.append(f'<file path="{f}">\n{body}\n</file>')
    return "\n".join(parts)


def example_test(ctx: RepoContext, max_lines: int = 40) -> str:
    """Head of one existing test file, to show the repository's import conventions."""
    for p in ctx.iter_files({".py"}):
        rel = ctx.rel(p)
        if p.name.startswith("test_") or "/tests/" in f"/{rel}":
            head = "\n".join(p.read_text(errors="replace").splitlines()[:max_lines])
            return f'<existing_test path="{rel}">\n{head}\n</existing_test>'
    return ""


@dataclass
class TestGenerator:
    __test__ = False  # not a pytest class
    client: LLMClient

    def generate(self, ctx: RepoContext, bug_report: str, h: Hypothesis, tests_dir: Path) -> tuple[GeneratedTest, LLMUsage, list[dict]]:
        user = (
            f"<bug_report>\n{bug_report.strip()}\n</bug_report>\n\n"
            f"<hypothesis>\n{_hyp_json(h)}\n</hypothesis>\n\n"
            f"{file_context(ctx, h)}\n\n{example_test(ctx)}\n\n"
            "Write the discriminating pytest file for this hypothesis and call `submit_test`."
        )
        out, usage, transcript = call_with_submit_tool(self.client, system=TEST_GEN_SYSTEM, user=user, tool=SUBMIT_TEST_TOOL)
        return self._freeze(h, out, tests_dir, revision=0, previous=None), usage, transcript

    def repair(self, ctx: RepoContext, bug_report: str, h: Hypothesis, prev: GeneratedTest, issues: list[str],
               tests_dir: Path) -> tuple[GeneratedTest, LLMUsage, list[dict]]:
        user = (
            f"<bug_report>\n{bug_report.strip()}\n</bug_report>\n\n"
            f"<hypothesis>\n{_hyp_json(h)}\n</hypothesis>\n\n"
            f"{file_context(ctx, h)}\n\n{example_test(ctx)}\n\n"
            f"<previous_test>\n{prev.code}\n</previous_test>\n\n"
            + TEST_REPAIR_MSG.format(issues="\n".join(f"- {truncate(i, 800)}" for i in issues))
        )
        out, usage, transcript = call_with_submit_tool(self.client, system=TEST_GEN_SYSTEM, user=user, tool=SUBMIT_TEST_TOOL)
        # the repaired test must keep the same prediction kind
        return self._freeze(h, out, tests_dir, revision=prev.revision + 1, previous=prev.sha256), usage, transcript

    @staticmethod
    def _freeze(h: Hypothesis, out: dict, tests_dir: Path, revision: int, previous: str | None) -> GeneratedTest:
        code = str(out.get("test_code", ""))
        kind = out.get("expected_failure_kind", "assertion")
        kind = kind if kind in ("assertion", "exception") else "assertion"
        exc = (out.get("expected_exception_type") or "").strip() or None
        sha = hashlib.sha256(code.encode()).hexdigest()
        filename = f"test_pd_{h.hypothesis_id.lower()}_r{revision}.py"
        tests_dir.mkdir(parents=True, exist_ok=True)
        (tests_dir / filename).write_text(code)
        return GeneratedTest(
            hypothesis_id=h.hypothesis_id, code=code, sha256=sha, filename=filename,
            expected_failure=ExpectedFailure(kind=kind, exception_type=exc if kind == "exception" else None),
            rationale=str(out.get("rationale", "")), revision=revision, previous_sha256=previous,
        )


@dataclass
class FixGenerator:
    client: LLMClient

    def propose(self, ctx: RepoContext, bug_report: str, h: Hypothesis, test: GeneratedTest,
                baseline: ExecutionResult) -> tuple[CandidatePatch, LLMUsage, list[dict]]:
        fails = baseline.failing()[:3]
        failure = "\n".join(
            f"- {t.nodeid}: {t.exc_type}: {(t.exc_message or '')[:400]}\n{truncate(t.longrepr or '', 1500)}" for t in fails
        )
        user = (
            f"<bug_report>\n{bug_report.strip()}\n</bug_report>\n\n"
            f"<hypothesis>\n{_hyp_json(h)}\n</hypothesis>\n\n"
            f"{file_context(ctx, h, budget=40_000)}\n\n"
            f"<frozen_regression_test>\n{test.code}\n</frozen_regression_test>\n\n"
            f"<failure_on_original_code>\n{failure}\n</failure_on_original_code>\n\n"
            "Propose the smallest fix for the hypothesised root cause and call `submit_fix`. "
            "Use exact text from the files above for `old` (without the line-number prefixes)."
        )
        out, usage, transcript = call_with_submit_tool(self.client, system=FIX_GEN_SYSTEM, user=user, tool=SUBMIT_FIX_TOOL)
        edits = [FileEdit(path=str(e.get("path", "")), old=str(e.get("old", "")), new=str(e.get("new", "")))
                 for e in out.get("edits", []) if isinstance(e, dict)]
        return CandidatePatch(hypothesis_id=h.hypothesis_id, edits=edits, rationale=str(out.get("rationale", ""))), usage, transcript
