"""LLM access layer.

`LLMClient` is a minimal protocol used by every LLM-calling component (investigator, test
generator, fix generator, baselines). Two implementations:

* `AnthropicClient`  - real Claude Messages API with tool use, cost accounting and retries.
* `ScriptedClient`   - deterministic replay of pre-written responses. It is NOT a model; it exists
                       so the deterministic parts of the pipeline (tools, Docker verifier, evidence
                       evaluator, persistence) can be integration-tested without network access.
                       Results produced with it must never be reported as model results.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from app.config import Settings, get_settings
from app.schemas.diagnosis import LLMUsage

log = logging.getLogger(__name__)

# USD per million tokens (Anthropic first-party list prices, cached 2026-12-10).
# (input, output, cache_read). Cache writes are billed at 1.25x input (5-minute TTL).
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-fable-5-2": (8.0, 40.0, 0.20),
    "claude-opus-5-6": (4.0, 20.0, 0.20),
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-sonnet-5-6": (2.0, 10.0, 0.10),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}


def estimate_cost(model: str, usage: LLMUsage) -> float:
    p = PRICES.get(model)
    if p is None:
        return 0.0
    inp, out, cache_read = p
    return (
        usage.input_tokens * inp
        + usage.cache_creation_input_tokens * inp * 1.25
        + usage.cache_read_input_tokens * cache_read
        + usage.output_tokens * out
    ) / 1_000_000


class LLMError(RuntimeError):
    pass


class LLMRefusal(LLMError):
    pass


class LLMQuotaExhausted(LLMError):
    """Provider quota (e.g. a free-tier daily request cap) is used up. This says nothing about the
    system under test, so the harness must stop and must never record it as a result."""


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class LLMResponse:
    content: list[Any]  # assistant content blocks, appended verbatim to history (append-only)
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    usage: LLMUsage
    model: str
    raw_log: list[dict] = field(default_factory=list)


class LLMClient(Protocol):
    name: str

    def create(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse: ...


def _block_to_log(block: Any) -> dict:
    if isinstance(block, dict):
        return block
    try:
        return block.model_dump(mode="json", exclude_none=True)
    except Exception:  # pragma: no cover - defensive
        return {"type": getattr(block, "type", "unknown")}


class AnthropicClient:
    """Claude via the official `anthropic` SDK (manual tool loop is driven by the caller)."""

    def __init__(self, settings: Settings | None = None) -> None:
        import anthropic  # imported lazily so the rest of the system works without the SDK

        self.settings = settings or get_settings()
        self.name = f"anthropic:{self.settings.model}"
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(
            base_url=self.settings.anthropic_base_url,
            max_retries=self.settings.llm_max_retries,
            timeout=self.settings.llm_timeout_s,
        )

    def create(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        s = self.settings
        tool_defs = [dict(t) for t in (tools or [])]
        if tool_defs:
            # Cache breakpoint after the (stable) tool list + system prompt.
            tool_defs[-1] = {**tool_defs[-1], "cache_control": {"type": "ephemeral"}}
        params: dict[str, Any] = dict(
            model=s.model,
            max_tokens=max_tokens or s.max_tokens_per_call,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": s.effort},
        )
        if tool_defs:
            params["tools"] = tool_defs
            params["tool_choice"] = {"type": "auto"}

        last_err: Exception | None = None
        for attempt in range(2):  # one extra attempt for schema_enforcement_failed
            try:
                if s.enable_refusal_fallback:
                    resp = self._client.beta.messages.create(
                        betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params
                    )
                else:
                    resp = self._client.messages.create(**params)
            except self._anthropic.RateLimitError as e:  # SDK already retried
                raise LLMError(f"rate limited after retries: {e}") from e
            except self._anthropic.APIStatusError as e:
                raise LLMError(f"API status {e.status_code}: {e.message}") from e
            except self._anthropic.APIConnectionError as e:
                raise LLMError(f"API connection error: {e}") from e

            if resp.stop_reason == "schema_enforcement_failed":
                last_err = LLMError("schema_enforcement_failed")
                log.warning("schema_enforcement_failed; retrying once")
                continue
            if resp.stop_reason == "refusal":
                cat = getattr(getattr(resp, "stop_details", None), "category", None)
                raise LLMRefusal(f"model refused (category={cat})")

            u = resp.usage
            usage = LLMUsage(
                calls=1,
                input_tokens=u.input_tokens or 0,
                output_tokens=u.output_tokens or 0,
                cache_read_input_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
                cache_creation_input_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
                models_served=[resp.model],
            )
            usage.cost_usd = estimate_cost(s.model, usage)
            text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
            calls = [
                ToolCall(id=b.id, name=b.name, input=dict(b.input))
                for b in resp.content
                if getattr(b, "type", None) == "tool_use"
            ]
            return LLMResponse(
                content=list(resp.content),
                text=text,
                tool_calls=calls,
                stop_reason=resp.stop_reason or "",
                usage=usage,
                model=resp.model,
                raw_log=[_block_to_log(b) for b in resp.content],
            )
        raise last_err or LLMError("unknown LLM failure")


# ------------------------------------------------------------------------------------------------
# Deterministic scripted client (tests / offline demos only)
# ------------------------------------------------------------------------------------------------

ScriptStep = dict  # {"text": str, "tool_calls": [{"name":..., "input": {...}}]}


class ScriptedClient:
    """Replays a fixed script, or calls `responder(system, messages, tools) -> ScriptStep`.

    Token usage is approximated as len(chars)/4 so that budget logic can be exercised; cost is 0.
    """

    def __init__(
        self,
        script: list[ScriptStep] | None = None,
        responder: Callable[[str, list[dict], list[dict]], ScriptStep] | None = None,
    ) -> None:
        if (script is None) == (responder is None):
            raise ValueError("provide exactly one of script / responder")
        self.name = "scripted"
        self._script = list(script or [])
        self._responder = responder
        self.requests: list[dict] = []

    def create(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.requests.append({"system": system, "messages": list(messages), "tools": tools or []})
        if self._responder is not None:
            step = self._responder(system, messages, tools or [])
        else:
            if not self._script:
                raise LLMError("scripted client exhausted")
            step = self._script.pop(0)
        content: list[dict] = []
        if step.get("text"):
            content.append({"type": "text", "text": step["text"]})
        calls = []
        for tc in step.get("tool_calls", []):
            cid = f"toolu_{uuid.uuid4().hex[:12]}"
            content.append({"type": "tool_use", "id": cid, "name": tc["name"], "input": tc["input"]})
            calls.append(ToolCall(id=cid, name=tc["name"], input=tc["input"]))
        in_chars = len(system) + len(json.dumps(messages, default=str))
        usage = LLMUsage(
            calls=1,
            input_tokens=in_chars // 4,
            output_tokens=len(json.dumps(content)) // 4,
            models_served=["scripted"],
        )
        return LLMResponse(
            content=content,
            text=step.get("text", ""),
            tool_calls=calls,
            stop_reason="tool_use" if calls else "end_turn",
            usage=usage,
            model="scripted",
            raw_log=content,
        )


def make_client(settings: Settings | None = None) -> LLMClient:
    s = settings or get_settings()
    if s.provider == "gemini":
        from app.llm.gemini import GeminiClient

        return GeminiClient(s)
    if s.provider != "anthropic":
        raise ValueError(f"unknown provider: {s.provider!r} (expected 'anthropic' or 'gemini')")
    return AnthropicClient(s)


def call_with_submit_tool(
    client: LLMClient,
    *,
    system: str,
    user: str,
    tool: dict,
    max_attempts: int = 2,
) -> tuple[dict, LLMUsage, list[dict]]:
    """Single-shot structured call: the model must answer by calling `tool`.

    Forced tool_choice is not available on current Claude models, so we use tool_choice=auto
    with strict schemas plus an explicit instruction, and re-prompt once if the tool was not used.
    Returns (tool_input, usage, transcript).
    """
    messages: list[dict] = [{"role": "user", "content": user}]
    usage = LLMUsage()
    transcript: list[dict] = []
    started = time.monotonic()
    for attempt in range(max_attempts):
        resp = client.create(system=system, messages=messages, tools=[tool])
        usage = usage.add(resp.usage)
        transcript.append({"attempt": attempt, "content": resp.raw_log, "stop": resp.stop_reason})
        for tc in resp.tool_calls:
            if tc.name == tool["name"]:
                return tc.input, usage, transcript
        messages.append({"role": "assistant", "content": resp.content})
        if resp.tool_calls:
            # Must answer every tool_use block before the next user text.
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tc.id,
                            "content": f"Unknown tool. Call {tool['name']}.",
                            "is_error": True,
                        }
                        for tc in resp.tool_calls
                    ],
                }
            )
        else:
            messages.append(
                {"role": "user", "content": f"Please answer by calling the `{tool['name']}` tool."}
            )
    raise LLMError(
        f"model did not call {tool['name']} after {max_attempts} attempts "
        f"({time.monotonic() - started:.1f}s)"
    )
