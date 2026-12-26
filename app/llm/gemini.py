"""Gemini provider (Google `google-genai` SDK) implementing the `LLMClient` protocol.

The harness keeps conversations in one neutral, Anthropic-style shape (user/assistant turns;
`tool_use` / `tool_result` blocks). This module converts that shape to Gemini `Content`s and back:

* Assistant turns produced by Gemini are stored as a single `{"type": "gemini_parts", ...}` block
  holding the ORIGINAL `types.Part` objects, so thought signatures are replayed byte-for-byte
  (Gemini requires this for multi-turn function calling), plus the call ids we assigned.
* `tool_result` blocks become `function_response` parts. The function name is recovered from the
  preceding assistant turn via the assigned call id.
* Automatic function calling in the SDK is disabled: the harness executes tools itself.

Key resolution (never logged): GEMINI_API_KEY or GOOGLE_API_KEY environment variable, else the
dotenv file named by PROOFDRIVEN_GEMINI_ENV_FILE.
"""

from __future__ import annotations

import logging
import os
import random
import re
import time
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.llm.client import LLMError, LLMQuotaExhausted, LLMRefusal, LLMResponse, ToolCall
from app.schemas.diagnosis import LLMUsage

log = logging.getLogger(__name__)

KEY_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
REFUSAL_FINISH = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "IMAGE_SAFETY"}
RETRY_FINISH = {"MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL"}
RETRYABLE_CODES = {429, 500, 502, 503, 504}


class GeminiKeyMissing(LLMError):
    pass


def _is_daily_quota(e: Exception) -> bool:
    """True for per-day quota violations, which no amount of short backoff will clear."""
    text = f"{getattr(e, 'details', '')} {e}"
    return bool(re.search(r"PerDay|per day|requests per day|_per_day", text, re.I))


def _is_transport_error(e: Exception) -> bool:
    """Timeouts / connection failures from the HTTP stack (httpx2 or httpx) or the OS."""
    if isinstance(e, (TimeoutError, ConnectionError)):
        return True
    for mod in ("httpx2", "httpx"):
        try:
            m = __import__(mod)
        except ImportError:
            continue
        if isinstance(e, (m.TimeoutException, m.TransportError)):
            return True
    return False


def read_dotenv_value(path: Path, names: tuple[str, ...] = KEY_VARS) -> str | None:
    """Read a variable from a dotenv file, tolerating spaces around '=', quotes and `export`."""
    try:
        text = path.expanduser().read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ").strip()
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", line)
        if not m or m.group(1) not in names:
            continue
        val = m.group(2).strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()
        if val:
            return val
    return None


def resolve_api_key(settings: Settings) -> str:
    for name in KEY_VARS:
        if os.environ.get(name):
            return os.environ[name].strip()
    if settings.gemini_env_file:
        val = read_dotenv_value(Path(settings.gemini_env_file))
        if val:
            return val
    raise GeminiKeyMissing(
        "No Gemini API key: set GEMINI_API_KEY, or point PROOFDRIVEN_GEMINI_ENV_FILE at a dotenv file containing it."
    )


def tool_to_declaration(tool: dict, types_mod: Any) -> Any:
    """Our tool definition -> Gemini FunctionDeclaration (JSON-schema parameters)."""
    schema = dict(tool.get("input_schema") or {"type": "object", "properties": {}})
    return types_mod.FunctionDeclaration(
        name=tool["name"], description=tool.get("description", ""), parameters_json_schema=schema
    )


def _call_names(messages: list[dict]) -> dict[str, tuple[str, str | None]]:
    """Map our call ids -> (function name, Gemini's own call id) over all assistant turns."""
    out: dict[str, tuple[str, str | None]] = {}
    for m in messages:
        if m["role"] != "assistant" or isinstance(m["content"], str):
            continue
        for b in m["content"]:
            if isinstance(b, dict) and b.get("type") == "gemini_parts":
                for cid, name, gid in b.get("calls", []):
                    out[cid] = (name, gid)
            elif isinstance(b, dict) and b.get("type") == "tool_use":
                out[b["id"]] = (b["name"], None)
    return out


def _tool_result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
    return str(content)


def to_gemini_contents(messages: list[dict], types_mod: Any) -> list[Any]:
    T = types_mod
    names = _call_names(messages)
    contents = []
    for m in messages:
        role = m["role"]
        c = m["content"]
        if role == "user":
            if isinstance(c, str):
                contents.append(T.Content(role="user", parts=[T.Part(text=c)]))
                continue
            parts = []
            for b in c:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "text":
                    parts.append(T.Part(text=b["text"]))
                elif b.get("type") == "tool_result":
                    name, gid = names.get(b["tool_use_id"], ("unknown_tool", None))
                    text = _tool_result_text(b.get("content"))
                    resp = {"error": text} if b.get("is_error") else {"output": text}
                    parts.append(T.Part(function_response=T.FunctionResponse(name=name, id=gid, response=resp)))
            if parts:
                contents.append(T.Content(role="user", parts=parts))
        elif role == "assistant":
            if isinstance(c, str):
                contents.append(T.Content(role="model", parts=[T.Part(text=c)]))
                continue
            parts = []
            for b in c:
                if isinstance(b, dict) and b.get("type") == "gemini_parts":
                    parts.extend(b["parts"])  # original Part objects, signatures intact
                elif isinstance(b, dict) and b.get("type") == "text" and b.get("text"):
                    parts.append(T.Part(text=b["text"]))
                elif isinstance(b, dict) and b.get("type") == "tool_use":
                    parts.append(T.Part(function_call=T.FunctionCall(name=b["name"], args=b.get("input") or {})))
            if parts:
                contents.append(T.Content(role="model", parts=parts))
        else:
            raise LLMError(f"unsupported role for Gemini: {role}")
    return contents


def _part_log(p: Any) -> dict:
    d: dict = {}
    if getattr(p, "text", None):
        d["thought" if getattr(p, "thought", False) else "text"] = p.text
    fc = getattr(p, "function_call", None)
    if fc is not None:
        d["function_call"] = {"name": fc.name, "args": dict(fc.args or {})}
    if getattr(p, "thought_signature", None):
        d["has_thought_signature"] = True
    return d


class GeminiClient:
    def __init__(self, settings: Settings | None = None, *, client: Any = None, sleep=time.sleep) -> None:
        from google import genai
        from google.genai import types

        self.settings = settings or get_settings()
        self.types = types
        self.name = f"gemini:{self.settings.gemini_model}"
        self._sleep = sleep
        self._errors = __import__("google.genai.errors", fromlist=["APIError"])
        if client is not None:  # injected (tests)
            self._client = client
        else:
            self._client = genai.Client(
                api_key=resolve_api_key(self.settings),
                http_options=types.HttpOptions(timeout=int(self.settings.llm_timeout_s * 1000)),
            )

    # ------------------------------------------------------------------------------------------
    def _config(self, system: str, tools: list[dict] | None, max_tokens: int | None) -> Any:
        T = self.types
        kw: dict[str, Any] = dict(
            system_instruction=system,
            max_output_tokens=max_tokens or self.settings.max_tokens_per_call,
            automatic_function_calling=T.AutomaticFunctionCallingConfig(disable=True),
        )
        if tools:
            kw["tools"] = [T.Tool(function_declarations=[tool_to_declaration(t, T) for t in tools])]
            kw["tool_config"] = T.ToolConfig(function_calling_config=T.FunctionCallingConfig(mode="AUTO"))
        return T.GenerateContentConfig(**kw)

    def _generate(self, contents: list[Any], config: Any) -> Any:
        """generate_content with exponential backoff on 429 / 5xx (honours server retry delay)."""
        attempt = 0
        while True:
            try:
                return self._client.models.generate_content(model=self.settings.gemini_model, contents=contents, config=config)
            except self._errors.APIError as e:
                code = getattr(e, "code", None)
                if code == 429 and _is_daily_quota(e):
                    raise LLMQuotaExhausted(f"Gemini daily quota exhausted: {str(e)[:400]}") from e
                if code not in RETRYABLE_CODES or attempt >= self.settings.gemini_max_retries:
                    raise LLMError(f"Gemini API error {code}: {str(e)[:500]}") from e
                delay = self._retry_delay(e) or min(60.0, 2.0 * 2 ** attempt) * (0.75 + 0.5 * random.random())
                log.warning("Gemini %s; retry %d/%d in %.1fs", code, attempt + 1, self.settings.gemini_max_retries, delay)
            except Exception as e:  # network-level: timeouts, resets, DNS (not API errors)
                if not _is_transport_error(e):
                    raise LLMError(f"Gemini client error {type(e).__name__}: {str(e)[:500]}") from e
                if attempt >= self.settings.gemini_max_retries:
                    raise LLMError(f"Gemini network error after retries: {type(e).__name__}: {e}") from e
                delay = min(60.0, 2.0 * 2 ** attempt) * (0.75 + 0.5 * random.random())
                log.warning("Gemini %s; retry %d/%d in %.1fs", type(e).__name__, attempt + 1, self.settings.gemini_max_retries, delay)
            self._sleep(delay)
            attempt += 1

    @staticmethod
    def _retry_delay(e: Exception) -> float | None:
        m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", str(getattr(e, "details", "")) + str(e))
        return min(120.0, float(m.group(1)) + 1.0) if m else None

    def create(self, *, system: str, messages: list[dict], tools: list[dict] | None = None,
               max_tokens: int | None = None) -> LLMResponse:
        contents = to_gemini_contents(messages, self.types)
        config = self._config(system, tools, max_tokens)
        last_reason = ""
        for _ in range(2):  # one extra attempt for malformed function calls
            resp = self._generate(contents, config)
            cand = (resp.candidates or [None])[0]
            fb = getattr(resp, "prompt_feedback", None)
            if cand is None:
                raise LLMRefusal(f"Gemini returned no candidate (block_reason={getattr(fb, 'block_reason', None)})")
            finish = str(getattr(cand.finish_reason, "name", cand.finish_reason) or "")
            if finish in REFUSAL_FINISH:
                raise LLMRefusal(f"Gemini blocked the response (finish_reason={finish})")
            if finish in RETRY_FINISH:
                last_reason = finish
                log.warning("Gemini finish_reason=%s; retrying once", finish)
                continue
            parts = list((cand.content.parts if cand.content else None) or [])
            calls: list[ToolCall] = []
            call_meta: list[tuple[str, str, str | None]] = []
            for i, p in enumerate(parts):
                fc = getattr(p, "function_call", None)
                if fc is not None and fc.name:
                    cid = f"gem_{i}_{fc.id or fc.name}_{len(messages)}"
                    calls.append(ToolCall(id=cid, name=fc.name, input=dict(fc.args or {})))
                    call_meta.append((cid, fc.name, fc.id))
            text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
            usage = self._usage(resp)
            stop = "tool_use" if calls else ("max_tokens" if finish == "MAX_TOKENS" else "end_turn")
            content = [{"type": "gemini_parts", "parts": parts, "calls": call_meta}] if parts else [{"type": "text", "text": ""}]
            return LLMResponse(content=content, text=text, tool_calls=calls, stop_reason=stop, usage=usage,
                               model=getattr(resp, "model_version", None) or self.settings.gemini_model,
                               raw_log=[_part_log(p) for p in parts])
        raise LLMError(f"Gemini kept returning finish_reason={last_reason}")

    def _usage(self, resp: Any) -> LLMUsage:
        um = getattr(resp, "usage_metadata", None)
        prompt = (getattr(um, "prompt_token_count", 0) or 0) + (getattr(um, "tool_use_prompt_token_count", 0) or 0)
        cached = getattr(um, "cached_content_token_count", 0) or 0
        out = (getattr(um, "candidates_token_count", 0) or 0) + (getattr(um, "thoughts_token_count", 0) or 0)
        s = self.settings
        u = LLMUsage(calls=1, input_tokens=max(0, prompt - cached), cache_read_input_tokens=cached, output_tokens=out,
                     models_served=[getattr(resp, "model_version", None) or s.gemini_model])
        u.cost_usd = (u.input_tokens + u.cache_read_input_tokens) * s.gemini_price_in_per_m / 1e6 + out * s.gemini_price_out_per_m / 1e6
        return u
