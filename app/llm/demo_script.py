"""A hand-written ScriptedClient responder for the bundled demo repository
(examples/demo_userstore). It plays the role of the LLM with fixed, pre-written outputs so the
deterministic machinery (tools, Docker sandbox, evidence evaluator, persistence, API) can be
exercised end-to-end offline.

THIS IS NOT A MODEL AND ITS OUTPUT IS NOT EVIDENCE OF AGENT CAPABILITY. It knows the answer.
It deliberately includes one wrong hypothesis (H2) so the verifier's rejection path is exercised,
and can be configured to emit a wrong fix or a broken test to exercise other failure paths.
"""

from __future__ import annotations

import json

from app.llm.client import ScriptedClient

H1 = {
    "hypothesis_id": "H1",
    "description": "UserStore.update writes the new record to the database but never invalidates "
    "(or refreshes) the cached copy, so subsequent get() calls return the stale cached record.",
    "locations": [{"file": "userstore/store.py", "line_start": 30, "line_end": 36, "function": "UserStore.update"}],
    "expected_faulty_behavior": "get() after update() returns the old field values.",
    "expected_correct_behavior": "get() after update() returns the updated values.",
    "supporting_evidence": ["update() has no call to self._cache.invalidate/put; delete() does invalidate."],
    "contradictory_evidence": [],
    "prediction": "Create user, get (populates cache), update name, get -> old name is returned.",
    "test_strategy": "Public API only: create, get, update, get; assert the new name.",
    "llm_confidence": 0.85,
}
H2 = {
    "hypothesis_id": "H2",
    "description": "LRUCache.put does not overwrite the value of an existing key, so re-putting a "
    "key keeps the old value.",
    "locations": [{"file": "userstore/cache.py", "line_start": 17, "line_end": 22, "function": "LRUCache.put"}],
    "expected_faulty_behavior": "put(k, v2) after put(k, v1) leaves v1 in the cache.",
    "expected_correct_behavior": "get(k) returns v2.",
    "supporting_evidence": ["put() has a special branch for existing keys."],
    "contradictory_evidence": ["The branch only reorders; the assignment below overwrites."],
    "prediction": "cache.put('k', 1); cache.put('k', 2); cache.get('k') == 1 on buggy code.",
    "test_strategy": "Put a key twice and assert the latest value is returned.",
    "llm_confidence": 0.10,
}

TEST_H1 = '''from userstore import UserStore


def test_update_is_visible_to_subsequent_reads():
    store = UserStore()
    store.create(7, name="old")
    assert store.get(7)["name"] == "old"
    store.update(7, name="new")
    assert store.get(7)["name"] == "new"
'''

TEST_H2 = '''from userstore import LRUCache


def test_put_overwrites_existing_key():
    cache = LRUCache(capacity=4)
    cache.put("k", 1)
    cache.put("k", 2)
    assert cache.get("k") == 2
'''

TEST_BROKEN = '''from userstore.nonexistent_module import Thing


def test_broken():
    assert Thing() is not None
'''

FIX_H1 = {
    "edits": [{
        "path": "userstore/store.py",
        "old": "        self._db[user_id] = record\n        return dict(record)",
        "new": "        self._db[user_id] = record\n        self._cache.invalidate(user_id)\n        return dict(record)",
    }],
    "rationale": "Invalidate the cached record on update, mirroring delete().",
}
FIX_WRONG = {
    "edits": [{
        "path": "userstore/store.py",
        "old": "        record.update(fields)",
        "new": "        record.update(fields)\n        record = dict(record)",
    }],
    "rationale": "(deliberately wrong fix for testing)",
}


def demo_responder(*, wrong_fix: bool = False, broken_test_for_h1: bool = False, repair_ok: bool = True):
    state = {"turn": 0, "h1_test_calls": 0}

    def respond(system: str, messages: list[dict], tools: list[dict]) -> dict:
        names = {t["name"] for t in tools}
        user = json.dumps(messages[0]["content"]) if messages else ""
        if "submit_hypotheses" in names:
            state["turn"] += 1
            t = state["turn"]
            if t == 1:
                return {"text": "Locating the store.", "tool_calls": [
                    {"name": "search_code", "input": {"pattern": "def update"}},
                    {"name": "list_files", "input": {}}]}
            if t == 2:
                return {"tool_calls": [{"name": "read_file", "input": {"path": "userstore/store.py"}}]}
            if t == 3:
                return {"tool_calls": [{"name": "read_file", "input": {"path": "userstore/cache.py"}}]}
            return {"tool_calls": [{"name": "submit_hypotheses", "input": {
                "summary": "update() never touches the cache; cache.put looks correct.",
                "hypotheses": [H1, H2]}}]}
        if "submit_test" in names:
            is_h1 = "never invalidates" in user
            if is_h1:
                state["h1_test_calls"] += 1
                if broken_test_for_h1 and (state["h1_test_calls"] == 1 or not repair_ok):
                    code = TEST_BROKEN
                else:
                    code = TEST_H1
            else:
                code = TEST_H2
            return {"tool_calls": [{"name": "submit_test", "input": {
                "test_code": code, "expected_failure_kind": "assertion", "expected_exception_type": "",
                "rationale": "public behaviour"}}]}
        if "submit_fix" in names:
            return {"tool_calls": [{"name": "submit_fix", "input": FIX_WRONG if wrong_fix else FIX_H1}]}
        if "submit_diagnosis" in names:
            return {"tool_calls": [{"name": "submit_diagnosis", "input": {
                "description": H1["description"], "locations": H1["locations"], "llm_confidence": 0.8,
                "reasoning": "scripted"}}]}
        return {"text": "unexpected request"}

    return respond


def demo_client(**kw) -> ScriptedClient:
    return ScriptedClient(responder=demo_responder(**kw))
