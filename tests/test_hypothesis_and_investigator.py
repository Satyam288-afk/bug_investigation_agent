import pytest

from app.agent.hypothesis import SubmissionError, parse_submission
from app.agent.investigator import Investigator
from app.config import Settings
from app.llm.client import ScriptedClient, call_with_submit_tool, estimate_cost
from app.llm.demo_script import H1, H2
from app.schemas.diagnosis import LLMUsage
from app.tools.base import RepoContext
from app.tools.read_file import read_file


def test_unread_locations_flagged_and_demoted(demo_repo):
    ctx = RepoContext(demo_repo)
    read_file(ctx, {"path": "userstore/cache.py"})  # only cache.py was read
    _, hyps, warnings = parse_submission(ctx, {"summary": "", "hypotheses": [H1, H2]}, min_h=2, max_h=3, strict_count=True)
    by_id = {h.description[:20]: h for h in hyps}
    h1 = [h for h in hyps if "update" in h.description][0]
    assert h1.unread_locations and hyps[0] is not h1  # demoted despite higher confidence
    assert any("unread" in w for w in warnings)
    assert by_id


def test_min_hypotheses_enforced(demo_repo):
    with pytest.raises(SubmissionError):
        parse_submission(RepoContext(demo_repo), {"summary": "", "hypotheses": [H1]}, min_h=2, max_h=3, strict_count=True)
    _, hyps, _ = parse_submission(RepoContext(demo_repo), {"summary": "", "hypotheses": [H1]}, min_h=2, max_h=3, strict_count=False)
    assert len(hyps) == 1


def test_nonexistent_file_rejected(demo_repo):
    bad = dict(H1, locations=[{"file": "nope.py", "line_start": 1, "line_end": 2, "function": ""}])
    with pytest.raises(SubmissionError):
        parse_submission(RepoContext(demo_repo), {"summary": "", "hypotheses": [bad, dict(bad)]}, min_h=2, max_h=3, strict_count=True)


def test_confidence_clamped_and_function_inferred(demo_repo):
    h = dict(H1, llm_confidence=7.0, locations=[{"file": "userstore/store.py", "line_start": 31, "line_end": 32, "function": ""}])
    _, hyps, _ = parse_submission(RepoContext(demo_repo), {"summary": "", "hypotheses": [h, H2]}, min_h=2, max_h=3, strict_count=True)
    h1 = [x for x in hyps if "update" in x.description][0]
    assert h1.llm_confidence == 1.0 and h1.locations[0].function == "UserStore.update"


def _settings(**kw):
    return Settings(**{"max_steps": 4, "max_tool_calls": 10, **kw})


def test_budget_forces_submission(demo_repo):
    # model keeps searching forever; after max_steps it is told to submit, and does.
    calls = {"n": 0}

    def responder(system, messages, tools):
        calls["n"] += 1
        last = messages[-1]["content"]
        text = last if isinstance(last, str) else " ".join(b.get("text", "") for b in last if isinstance(b, dict))
        if "BUDGET EXHAUSTED" in text:
            return {"tool_calls": [{"name": "submit_hypotheses", "input": {"summary": "s", "hypotheses": [H1, H2]}}]}
        return {"tool_calls": [{"name": "search_code", "input": {"pattern": "cache"}}]}

    res = Investigator(ScriptedClient(responder=responder), _settings()).run(RepoContext(demo_repo), "bug", env=None)
    assert res.stop_reason == "submitted_after_max_steps"
    assert len(res.hypotheses) == 2
    assert all(h.unread_locations for h in res.hypotheses)  # it never read anything
    assert len([t for t in res.trace if t.tool == "search_code"]) == 4


def test_tool_errors_are_returned_not_raised(demo_repo):
    script = [
        {"tool_calls": [{"name": "read_file", "input": {"path": "../../etc/passwd"}}, {"name": "nope", "input": {}}]},
        {"tool_calls": [{"name": "read_file", "input": {"path": "userstore/store.py"}}, {"name": "read_file", "input": {"path": "userstore/cache.py"}}]},
        {"tool_calls": [{"name": "submit_hypotheses", "input": {"summary": "s", "hypotheses": [H1, H2]}}]},
    ]
    res = Investigator(ScriptedClient(script=script), _settings()).run(RepoContext(demo_repo), "bug", env=None)
    assert res.stop_reason == "submitted"
    assert [t.ok for t in res.trace[:2]] == [False, False]
    assert res.hypotheses[0].unread_locations == []


def test_single_competing_hypothesis_is_pushed_back(demo_repo):
    script = [
        {"tool_calls": [{"name": "submit_hypotheses", "input": {"summary": "s", "hypotheses": [H1]}}]},
        {"tool_calls": [{"name": "submit_hypotheses", "input": {"summary": "s", "hypotheses": [H1, H2]}}]},
    ]
    client = ScriptedClient(script=script)
    res = Investigator(client, _settings()).run(RepoContext(demo_repo), "bug", env=None)
    assert len(res.hypotheses) == 2
    assert "COMPETING" in str(client.requests[1]["messages"][-1]["content"])


def test_call_with_submit_tool_reprompts():
    tool = {"name": "submit_x", "input_schema": {"type": "object"}}
    client = ScriptedClient(script=[{"text": "thinking out loud"}, {"tool_calls": [{"name": "submit_x", "input": {"a": 1}}]}])
    out, usage, _ = call_with_submit_tool(client, system="s", user="u", tool=tool)
    assert out == {"a": 1} and usage.calls == 2


def test_cost_estimate():
    u = LLMUsage(input_tokens=1_000_000, output_tokens=100_000, cache_read_input_tokens=1_000_000)
    assert estimate_cost("claude-opus-5-6", u) == pytest.approx(4.0 + 2.0 + 0.2)
    assert estimate_cost("unknown-model", u) == 0.0
