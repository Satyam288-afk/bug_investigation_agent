"""Bounded tool-using investigation agent (manual Messages-API tool loop).

The loop is append-only (assistant content blocks are replayed verbatim, including thinking
blocks) and enforces step, tool-call, token and wall-clock budgets. When a budget is exhausted
the model is told to submit immediately; it is never allowed to keep exploring.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass

from app.agent.hypothesis import SubmissionError, parse_submission
from app.agent.prompts import (
    BUDGET_EXHAUSTED_MSG,
    INVESTIGATOR_SYSTEM,
    NO_TOOL_NUDGE,
    SUBMIT_HYPOTHESES_TOOL,
)
from app.config import Settings, get_settings
from app.llm.client import LLMClient, LLMError, LLMQuotaExhausted, _block_to_log
from app.schemas.diagnosis import InvestigationResult, LLMUsage, ToolCallRecord
from app.tools.base import RepoContext, ToolRegistry, truncate
from app.tools.git_history import make_git_tool
from app.tools.read_file import make_read_tool
from app.tools.run_tests import RepoEnvironment, make_test_tools
from app.tools.search_code import make_search_tools

log = logging.getLogger(__name__)


def build_registry(ctx: RepoContext, env: RepoEnvironment | None) -> ToolRegistry:
    return ToolRegistry([*make_search_tools(ctx), make_read_tool(ctx), make_git_tool(ctx), *make_test_tools(ctx, env)])


def repo_overview(ctx: RepoContext, max_files: int = 250) -> str:
    files = [ctx.rel(p) for p in ctx.iter_files()]
    shown = files[:max_files]
    more = f"\n... and {len(files) - max_files} more files" if len(files) > max_files else ""
    return f"Repository files ({len(files)} total):\n" + "\n".join(shown) + more


def initial_message(bug_report: str, overview: str, s: Settings) -> str:
    return (
        f"<bug_report>\n{bug_report.strip()}\n</bug_report>\n\n"
        f"<repository_overview>\n{overview}\n</repository_overview>\n\n"
        f"Budget: at most {s.max_steps} turns and {s.max_tool_calls} tool calls. "
        f"Submit {s.min_hypotheses}-{s.max_hypotheses} competing hypotheses with `submit_hypotheses`."
    )


@dataclass
class Investigator:
    client: LLMClient
    settings: Settings | None = None

    def __post_init__(self) -> None:
        self.settings = self.settings or get_settings()

    def run(self, ctx: RepoContext, bug_report: str, env: RepoEnvironment | None) -> InvestigationResult:
        s = self.settings
        assert s is not None
        registry = build_registry(ctx, env)
        tools = [*registry.definitions(), SUBMIT_HYPOTHESES_TOOL]
        messages: list[dict] = [{"role": "user", "content": initial_message(bug_report, repo_overview(ctx), s)}]
        usage = LLMUsage()
        trace: list[ToolCallRecord] = []
        t0 = time.monotonic()
        tool_calls = 0
        submissions = 0
        finalizing: str | None = None  # budget reason once exhausted
        final_attempts = 0
        stop_reason = "error"
        summary = ""
        hypotheses = []
        step = 0
        warnings: list[str] = []

        def budget_reason() -> str | None:
            if step >= s.max_steps:
                return "max_steps"
            if tool_calls >= s.max_tool_calls:
                return "max_tool_calls"
            if usage.input_tokens + usage.cache_read_input_tokens + usage.cache_creation_input_tokens >= s.max_input_tokens:
                return "max_input_tokens"
            if usage.output_tokens >= s.max_output_tokens:
                return "max_output_tokens"
            if time.monotonic() - t0 >= s.max_wall_seconds:
                return "max_wall_seconds"
            return None

        while True:
            if finalizing is None:
                reason = budget_reason()
                if reason:
                    finalizing = reason
                    self._append_user_text(messages, BUDGET_EXHAUSTED_MSG.format(reason=reason))
            if finalizing is not None:
                final_attempts += 1
                if final_attempts > 2:
                    stop_reason = f"budget_{finalizing}_no_submission"
                    break
            step += 1
            try:
                resp = self.client.create(system=INVESTIGATOR_SYSTEM, messages=messages, tools=tools)
            except LLMQuotaExhausted:
                raise
            except LLMError as e:
                log.error("LLM error during investigation: %s", e)
                stop_reason = f"llm_error: {e}"
                break
            usage = usage.add(resp.usage)
            messages.append({"role": "assistant", "content": resp.content})

            if not resp.tool_calls:
                if resp.stop_reason == "max_tokens":
                    self._append_user_text(messages, "Your response was cut off. Be concise. " + NO_TOOL_NUDGE)
                else:
                    self._append_user_text(messages, NO_TOOL_NUDGE)
                continue

            results: list[dict] = []
            submitted = False
            submit_calls = [tc for tc in resp.tool_calls if tc.name == SUBMIT_HYPOTHESES_TOOL["name"]]
            for tc in resp.tool_calls:
                if tc.name == SUBMIT_HYPOTHESES_TOOL["name"]:
                    continue
                if finalizing is not None or submit_calls:
                    results.append(self._result(tc.id, "Refused: budget exhausted or submission in progress.", True))
                    continue
                tool_calls += 1
                t1 = time.monotonic()
                ok, out = registry.run(tc.name, tc.input)
                trace.append(ToolCallRecord(step=step, tool=tc.name, arguments=tc.input, ok=ok,
                                            output_preview=truncate(out, 600), duration_s=round(time.monotonic() - t1, 3)))
                results.append(self._result(tc.id, out, not ok))
            for tc in submit_calls[:1]:
                submissions += 1
                try:
                    summary, hypotheses, warnings = parse_submission(
                        ctx, tc.input, min_h=s.min_hypotheses, max_h=s.max_hypotheses,
                        strict_count=(submissions == 1 and finalizing is None),
                    )
                    submitted = True
                    trace.append(ToolCallRecord(step=step, tool="submit_hypotheses", arguments={"n": len(hypotheses)},
                                                ok=True, output_preview="; ".join(warnings)[:600], duration_s=0.0))
                except SubmissionError as e:
                    trace.append(ToolCallRecord(step=step, tool="submit_hypotheses", arguments={}, ok=False,
                                                output_preview=str(e)[:600], duration_s=0.0))
                    results.append(self._result(tc.id, f"Submission rejected: {e}", True))
                    if submissions >= 3:
                        stop_reason = "invalid_submissions"
                        break
            for tc in submit_calls[1:]:
                results.append(self._result(tc.id, "Only one submission per turn is processed.", True))
            if submitted:
                stop_reason = "submitted" if finalizing is None else f"submitted_after_{finalizing}"
                break
            if stop_reason == "invalid_submissions":
                break
            messages.append({"role": "user", "content": results})

        return InvestigationResult(
            hypotheses=hypotheses,
            summary=summary + (("\n[harness warnings] " + "; ".join(warnings)) if warnings else ""),
            trace=trace,
            files_read=ctx.files_read,
            usage=usage,
            stop_reason=stop_reason,
            steps=step,
            wall_seconds=round(time.monotonic() - t0, 2),
            transcript=serialize_messages(messages),
        )

    @staticmethod
    def _result(tool_use_id: str, content: str, is_error: bool) -> dict:
        r = {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
        if is_error:
            r["is_error"] = True
        return r

    @staticmethod
    def _append_user_text(messages: list[dict], text: str) -> None:
        """Append text to the trailing user turn (keeps strict user/assistant alternation)."""
        if messages and messages[-1]["role"] == "user":
            content = messages[-1]["content"]
            if isinstance(content, str):
                messages[-1]["content"] = content + "\n\n" + text
            else:
                messages[-1]["content"] = [*content, {"type": "text", "text": text}]
        else:
            messages.append({"role": "user", "content": text})


def serialize_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        c = m["content"]
        out.append({"role": m["role"], "content": c if isinstance(c, str) else [_block_to_log(b) for b in c]})
    return json.loads(json.dumps(out, default=str))
