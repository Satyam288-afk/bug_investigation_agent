"""Harness smoke-test responder for the benchmark: a trivial lexical heuristic, NOT a model.

It exists only to exercise the experiment runner, the Docker verifier and the evaluator
end-to-end without API access. Its numbers are written to experiments/smoke_* and must never be
reported as results. Its tests are deliberately uninformative (`assert 1 + 1 == 3`), which also
demonstrates that a test failing "as expected" is not enough: the patched run must pass.
"""
import json
import re

from app.evaluation.baselines import query_terms
from app.llm.client import ScriptedClient


def _hits(messages):
    for m in messages:
        if isinstance(m["content"], list):
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_result" and '"matches"' in str(b.get("content")):
                    try:
                        return json.loads(b["content"])["matches"]
                    except Exception:
                        pass
    return []


def smoke_responder(system, messages, tools):
    names = {t["name"] for t in tools}
    first = messages[0]["content"] if messages else ""
    first = first if isinstance(first, str) else json.dumps(first)
    if "submit_hypotheses" in names:
        n_assist = sum(1 for m in messages if m["role"] == "assistant")
        report = re.search(r"<bug_report>(.*?)</bug_report>", first, re.S)
        terms = [t for t in query_terms(report.group(1) if report else first) if "_" in t or t[0].islower()]
        if n_assist == 0:
            return {"tool_calls": [{"name": "search_code", "input": {"pattern": "def " + (terms[0] if terms else "main")}}]}
        hits = _hits(messages) or [{"file": "setup.py", "line": 1}]
        if n_assist == 1:
            h = hits[0]
            return {"tool_calls": [{"name": "read_file", "input": {"path": h["file"], "start_line": max(1, h["line"] - 5), "end_line": h["line"] + 30}}]}
        h = hits[0]
        hyp = lambda i, conf: {"hypothesis_id": f"H{i}", "description": f"heuristic guess {i}", "locations": [
            {"file": h["file"], "line_start": h["line"], "line_end": h["line"] + 10, "function": ""}],
            "expected_faulty_behavior": "?", "expected_correct_behavior": "?", "supporting_evidence": [],
            "contradictory_evidence": [], "prediction": "?", "test_strategy": "?", "llm_confidence": conf}
        return {"tool_calls": [{"name": "submit_hypotheses", "input": {"summary": "smoke", "hypotheses": [hyp(1, 0.5), hyp(2, 0.3)]}}]}
    if "submit_test" in names:
        return {"tool_calls": [{"name": "submit_test", "input": {"test_code": "def test_smoke():\n    assert 1 + 1 == 3\n",
                "expected_failure_kind": "assertion", "expected_exception_type": "", "rationale": "smoke"}}]}
    if "submit_fix" in names:
        m = re.search(r'<file path="([^"]+)">\n\s*1\| (.*)', first)
        path, line1 = (m.group(1), m.group(2)) if m else ("setup.py", "")
        return {"tool_calls": [{"name": "submit_fix", "input": {"edits": [{"path": path, "old": line1, "new": line1 + "  # smoke"}], "rationale": "smoke"}}]}
    if "submit_diagnosis" in names:
        m = re.search(r'<file path="([^"]+)">', first)
        return {"tool_calls": [{"name": "submit_diagnosis", "input": {"description": "smoke", "locations": [
            {"file": m.group(1) if m else "setup.py", "line_start": 1, "line_end": 5, "function": ""}], "llm_confidence": 0.9, "reasoning": "smoke"}}]}
    return {"text": "?"}


def smoke_client():
    return ScriptedClient(responder=smoke_responder)
