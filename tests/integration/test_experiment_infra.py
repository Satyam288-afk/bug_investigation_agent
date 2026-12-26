"""LLM outages and exhausted quotas must never be recorded as system results."""
import json

import pytest

from app.config import Settings
from app.evaluation.experiment import ExperimentRunner, select_cases
from app.llm.client import LLMError, LLMQuotaExhausted, ScriptedClient

pytestmark = pytest.mark.docker


def _runner(tmp_path, exc_for_agent, single_ok=True):
    def responder(system, messages, tools):
        names = {t["name"] for t in tools}
        if "submit_diagnosis" in names and single_ok:
            return {"tool_calls": [{"name": "submit_diagnosis", "input": {"description": "d", "locations": [
                {"file": "tinyconfig/interpolate.py", "line_start": 1, "line_end": 3, "function": ""}],
                "llm_confidence": 0.5, "reasoning": "r"}}]}
        raise exc_for_agent
    s = Settings(max_steps=3)
    return ExperimentRunner(tmp_path / "exp", lambda: ScriptedClient(responder=responder), s)


def _rows(r):
    return [json.loads(l) for l in r.rows_path.read_text().splitlines()] if r.rows_path.exists() else []


def test_quota_stops_run_and_records_nothing_for_affected_systems(require_docker, tmp_path):
    r = _runner(tmp_path, LLMQuotaExhausted("daily cap"))
    r.run(select_cases("all", ["tinyconfig-2", "tinyconfig-4"]))
    rows = _rows(r)
    assert {(x["case_id"], x["system"]) for x in rows} == {("tinyconfig-2", "single_llm")}
    assert (r.out / "STOPPED_QUOTA.txt").exists()  # stopped before tinyconfig-4


def test_transient_outage_skips_case_for_retry(require_docker, tmp_path):
    r = _runner(tmp_path, LLMError("503 after retries"))
    r.run(select_cases("all", ["tinyconfig-2"]))
    rows = _rows(r)
    assert [x["system"] for x in rows] == ["single_llm"]
    assert ("tinyconfig-2", "proofdriven") not in r.done()  # will be retried on resume
