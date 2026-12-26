"""GeminiClient tests with an injected fake SDK client (no network)."""
import pytest
from google.genai import errors, types

from app.agent.investigator import Investigator
from app.config import Settings
from app.llm.client import LLMError, LLMRefusal, call_with_submit_tool, make_client
from app.llm.demo_script import H1, H2
from app.llm.gemini import (
    GeminiClient, GeminiKeyMissing, read_dotenv_value, resolve_api_key, to_gemini_contents, tool_to_declaration,
)
from app.tools.base import RepoContext


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


def resp(parts, finish="STOP", prompt=100, out=20, thoughts=5, cached=0):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts), finish_reason=finish)],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt, candidates_token_count=out, thoughts_token_count=thoughts,
            cached_content_token_count=cached),
        model_version="gemini-test-001",
    )


def call(name, args, sig=b"sig-" + b"x" * 8):
    return types.Part(function_call=types.FunctionCall(name=name, args=args), thought_signature=sig)


def settings(**kw):
    return Settings(provider="gemini", gemini_model="gemini-test", **kw)


def client(responses, **kw):
    slept = []
    c = GeminiClient(settings(**kw), client=FakeClient(responses), sleep=slept.append)
    return c, slept


# ------------------------------------------------------------------ key handling
def test_dotenv_tolerates_spaces_quotes_export(tmp_path):
    f = tmp_path / ".env"
    f.write_text("# comment\nOTHER=1\nGEMINI_API_KEY = abc123  \n")
    assert read_dotenv_value(f) == "abc123"
    f.write_text('export GEMINI_API_KEY="q u o t e d"\n')
    assert read_dotenv_value(f) == "q u o t e d"
    assert read_dotenv_value(tmp_path / "missing.env") is None


def test_key_resolution_order(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("GEMINI_API_KEY=from_file\n")
    for v in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    assert resolve_api_key(settings(gemini_env_file=f)) == "from_file"
    monkeypatch.setenv("GEMINI_API_KEY", "from_env")
    assert resolve_api_key(settings(gemini_env_file=f)) == "from_env"
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(GeminiKeyMissing):
        resolve_api_key(settings(gemini_env_file=tmp_path / "nope.env"))


def test_make_client_dispatch(tmp_path, monkeypatch):
    for v in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=dummy\n")
    c = make_client(settings(gemini_env_file=tmp_path / ".env"))
    assert isinstance(c, GeminiClient) and c.name == "gemini:gemini-test"
    with pytest.raises(ValueError):
        make_client(Settings(provider="nope"))


# ------------------------------------------------------------------ conversion
def test_tool_declaration_keeps_json_schema():
    tool = {"name": "read_file", "description": "d", "strict": True,
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False}}
    d = tool_to_declaration(tool, types)
    assert d.name == "read_file" and d.parameters_json_schema["required"] == ["path"]


def test_function_calls_and_signature_round_trip():
    c, _ = client([resp([types.Part(text="looking"), call("search_code", {"pattern": "def update"})])])
    r = c.create(system="sys", messages=[{"role": "user", "content": "bug"}], tools=[{"name": "search_code", "input_schema": {"type": "object"}}])
    assert r.stop_reason == "tool_use" and r.text == "looking"
    assert r.tool_calls[0].name == "search_code" and r.tool_calls[0].input == {"pattern": "def update"}
    assert r.usage.input_tokens == 100 and r.usage.output_tokens == 25 and r.model == "gemini-test-001"
    cfg = c._client.models.calls[0]["config"]
    assert cfg.automatic_function_calling.disable is True and cfg.system_instruction == "sys"
    # replay: assistant turn keeps the ORIGINAL part (thought signature), tool_result -> function_response
    history = [
        {"role": "user", "content": "bug"},
        {"role": "assistant", "content": r.content},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": r.tool_calls[0].id, "content": "3 matches"},
            {"type": "text", "text": "BUDGET EXHAUSTED"}]},
    ]
    contents = to_gemini_contents(history, types)
    assert [x.role for x in contents] == ["user", "model", "user"]
    assert contents[1].parts[1].thought_signature == b"sig-" + b"x" * 8
    fr = contents[2].parts[0].function_response
    assert fr.name == "search_code" and fr.response == {"output": "3 matches"}
    assert contents[2].parts[1].text == "BUDGET EXHAUSTED"


def test_tool_error_maps_to_error_response():
    history = [{"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {}}]},
               {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "boom", "is_error": True}]}]
    contents = to_gemini_contents(history, types)
    assert contents[1].parts[0].function_response.response == {"error": "boom"}


# ------------------------------------------------------------------ errors / retries
def test_rate_limit_retried_with_backoff():
    e429 = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota",
                                               "details": [{"retryDelay": "7s"}]}})
    c, slept = client([e429, resp([types.Part(text="ok")])])
    r = c.create(system="s", messages=[{"role": "user", "content": "hi"}])
    assert r.text == "ok" and r.stop_reason == "end_turn"
    assert slept == [8.0]  # server retryDelay + 1s


def test_non_retryable_error_raises():
    c, slept = client([errors.ClientError(400, {"error": {"code": 400, "message": "bad"}})])
    with pytest.raises(LLMError):
        c.create(system="s", messages=[{"role": "user", "content": "hi"}])
    assert slept == []


def test_retries_exhausted():
    e = errors.ServerError(503, {"error": {"code": 503, "message": "overloaded"}})
    c, slept = client([e, e, e], gemini_max_retries=2)
    with pytest.raises(LLMError):
        c.create(system="s", messages=[{"role": "user", "content": "hi"}])
    assert len(slept) == 2


def test_safety_block_is_refusal_and_malformed_call_retried():
    c, _ = client([resp([], finish="SAFETY")])
    with pytest.raises(LLMRefusal):
        c.create(system="s", messages=[{"role": "user", "content": "hi"}])
    c, _ = client([resp([], finish="MALFORMED_FUNCTION_CALL"), resp([types.Part(text="fine")])])
    assert c.create(system="s", messages=[{"role": "user", "content": "hi"}]).text == "fine"


# ------------------------------------------------------------------ integration with the harness
def test_investigator_runs_on_gemini_client(demo_repo):
    responses = [
        resp([call("read_file", {"path": "userstore/store.py"}), call("read_file", {"path": "userstore/cache.py"})]),
        resp([call("submit_hypotheses", {"summary": "s", "hypotheses": [H1, H2]})]),
    ]
    c, _ = client(responses)
    res = Investigator(c, settings(max_steps=5)).run(RepoContext(demo_repo), "bug", env=None)
    assert res.stop_reason == "submitted" and len(res.hypotheses) == 2
    assert res.hypotheses[0].unread_locations == []
    second_contents = c._client.models.calls[1]["contents"]
    assert second_contents[-1].parts[0].function_response.name == "read_file"
    assert "def update" in second_contents[-1].parts[0].function_response.response["output"]


def test_submit_tool_helper_on_gemini():
    c, _ = client([resp([types.Part(text="no tool")]), resp([call("submit_x", {"a": 1})])])
    out, usage, _ = call_with_submit_tool(c, system="s", user="u", tool={"name": "submit_x", "input_schema": {"type": "object"}})
    assert out == {"a": 1} and usage.calls == 2


def test_network_timeout_retried_then_wrapped():
    import httpx2
    to = httpx2.ReadTimeout("The read operation timed out")
    c, slept = client([to, resp([types.Part(text="ok")])])
    assert c.create(system="s", messages=[{"role": "user", "content": "hi"}]).text == "ok"
    assert len(slept) == 1
    c, slept = client([to, to, to], gemini_max_retries=2)
    with pytest.raises(LLMError):
        c.create(system="s", messages=[{"role": "user", "content": "hi"}])
    c, _ = client([ValueError("unexpected")])
    with pytest.raises(LLMError):
        c.create(system="s", messages=[{"role": "user", "content": "hi"}])


def test_daily_quota_fails_fast_without_retry():
    from app.llm.client import LLMQuotaExhausted
    e = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message":
        "Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
        "limit: 20, model: gemini-3.8-flash, description: Generate content requests per day limit"}})
    c, slept = client([e])
    with pytest.raises(LLMQuotaExhausted):
        c.create(system="s", messages=[{"role": "user", "content": "hi"}])
    assert slept == []
