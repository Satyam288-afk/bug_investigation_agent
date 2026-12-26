"""Persistence of runs, traces, tests, patches, evidence and usage."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.database.models import (
    Base,
    EvidenceRow,
    GeneratedTestRow,
    HypothesisRow,
    PatchRow,
    RunRow,
    ToolCallRow,
    UsageRow,
)


class RunStore:
    def __init__(self, database_url: str | None = None) -> None:
        url = database_url or get_settings().database_url
        if url.startswith("sqlite:///"):
            Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(url, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {})
        Base.metadata.create_all(self.engine)
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)
        self._lock = threading.Lock()  # SQLite: serialise writes from background threads

    def session(self) -> Session:
        return self._sessions()

    def healthy(self) -> bool:
        try:
            with self.session() as s:
                s.execute(select(1))
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------ writes
    def create_run(self, run_id: str, repo_path: str, bug_report: str, mode: str, model: str) -> None:
        with self._lock, self.session() as s:
            s.add(RunRow(id=run_id, repo_path=repo_path, bug_report=bug_report, mode=mode, model=model, state="queued"))
            s.commit()

    def update_stage(self, run_id: str, stage: str, state: str = "running") -> None:
        with self._lock, self.session() as s:
            row = s.get(RunRow, run_id)
            if row:
                row.stage, row.state = stage, state
                s.commit()

    def fail_run(self, run_id: str, error: str) -> None:
        with self._lock, self.session() as s:
            row = s.get(RunRow, run_id)
            if row:
                row.state, row.error = "failed", error
                s.commit()

    def save_result(self, result) -> None:  # result: app.agent.planner.PipelineResult
        rep = result.report
        inv = result.investigation
        with self._lock, self.session() as s:
            row = s.get(RunRow, rep.run_id)
            if row is None:
                raise KeyError(rep.run_id)
            row.state = "done" if not rep.error else "failed"
            row.stage = "finished"
            row.repo_commit = rep.repo_commit
            row.verification_status = rep.status.value
            row.report_json = rep.model_dump_json()
            row.error = rep.error
            row.cost_usd = rep.usage.cost_usd
            row.input_tokens = rep.usage.input_tokens + rep.usage.cache_read_input_tokens + rep.usage.cache_creation_input_tokens
            row.output_tokens = rep.usage.output_tokens
            row.wall_seconds = rep.wall_seconds
            row.run_dir = str(result.run_dir)
            if inv is not None:
                for tc in inv.trace:
                    s.add(ToolCallRow(run_id=rep.run_id, step=tc.step, tool=tc.tool,
                                      arguments_json=json.dumps(tc.arguments, default=str), ok=tc.ok,
                                      output_preview=tc.output_preview, duration_s=tc.duration_s, timestamp=tc.timestamp))
                s.add(self._usage_row(rep.run_id, "investigation", inv.usage))
            s.add(self._usage_row(rep.run_id, "total", rep.usage))
            for o in rep.hypotheses:
                h, ev = o.hypothesis, o.evidence
                s.add(HypothesisRow(run_id=rep.run_id, hypothesis_id=h.hypothesis_id, rank=h.rank, description=h.description,
                                    llm_confidence=h.llm_confidence, verification_status=ev.status.value,
                                    failure_category=ev.failure_category, data_json=h.model_dump_json()))
                if o.test is not None:
                    s.add(GeneratedTestRow(run_id=rep.run_id, hypothesis_id=h.hypothesis_id, sha256=o.test.sha256,
                                           filename=o.test.filename, revision=o.test.revision,
                                           expected_failure_json=o.test.expected_failure.model_dump_json(), code=o.test.code))
                if o.patch is not None:
                    s.add(PatchRow(run_id=rep.run_id, hypothesis_id=h.hypothesis_id, sha256=o.patch.sha256,
                                   changed_lines=o.patch.changed_lines, files_json=json.dumps(o.patch.files_touched),
                                   diff=o.patch.diff, edits_json=json.dumps([e.model_dump() for e in o.patch.edits])))
                s.add(EvidenceRow(run_id=rep.run_id, hypothesis_id=h.hypothesis_id, test_sha256=ev.test_sha256,
                                  repo_commit=ev.repo_commit, env_image_id=ev.env_image_id, patch_sha256=ev.patch_sha256,
                                  baseline_class=ev.baseline_class.value if ev.baseline_class else None,
                                  patched_class=ev.patched_class.value, regression_class=ev.regression_class.value,
                                  status=ev.status.value, failure_category=ev.failure_category, reason=ev.reason,
                                  data_json=ev.model_dump_json(), timestamp=ev.timestamp))
            s.commit()

    @staticmethod
    def _usage_row(run_id: str, component: str, u) -> UsageRow:
        return UsageRow(run_id=run_id, component=component, calls=u.calls, input_tokens=u.input_tokens,
                        output_tokens=u.output_tokens, cache_read_input_tokens=u.cache_read_input_tokens,
                        cache_creation_input_tokens=u.cache_creation_input_tokens, cost_usd=u.cost_usd,
                        models_served=",".join(u.models_served))

    # ------------------------------------------------------------------ reads
    def get_run(self, run_id: str) -> RunRow | None:
        with self.session() as s:
            return s.get(RunRow, run_id)

    def get_trace(self, run_id: str) -> list[ToolCallRow]:
        with self.session() as s:
            return list(s.scalars(select(ToolCallRow).where(ToolCallRow.run_id == run_id).order_by(ToolCallRow.id)))

    def get_evidence(self, run_id: str) -> list[EvidenceRow]:
        with self.session() as s:
            return list(s.scalars(select(EvidenceRow).where(EvidenceRow.run_id == run_id).order_by(EvidenceRow.id)))
