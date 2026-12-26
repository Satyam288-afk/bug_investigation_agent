"""End-to-end pipeline with REAL Docker verification and a scripted (non-model) LLM."""
import pytest
from fastapi.testclient import TestClient

from app.agent.planner import ProofDrivenPipeline
from app.llm.demo_script import demo_client
from app.schemas.diagnosis import BaselineClass, PatchedClass, VerificationStatus

pytestmark = pytest.mark.docker
BUG = "After UserStore.update, UserStore.get still returns the old name."


def _ev(rep, hid):
    return next(o for o in rep.hypotheses if o.hypothesis.hypothesis_id == hid)


def test_correct_hypothesis_proven_decoy_rejected(require_docker, demo_repo):
    rep = ProofDrivenPipeline(demo_client()).run(demo_repo, BUG).report
    assert rep.status == VerificationStatus.PROVEN and rep.proven_hypothesis_id == "H1"
    h1, h2 = _ev(rep, "H1"), _ev(rep, "H2")
    assert h1.evidence.baseline_class == BaselineClass.FAILED_AS_EXPECTED
    assert h1.evidence.patched_class == PatchedClass.PASSED
    assert len(h1.evidence.baseline_runs) == 2 and len(h1.evidence.patched_runs) == 2
    assert h2.evidence.status == VerificationStatus.NOT_PROVEN
    assert h2.evidence.failure_category == "test_passes_on_buggy"
    # the original repository is never modified
    assert "invalidate(user_id)\n        return dict(record)" not in (demo_repo / "userstore/store.py").read_text()


def test_wrong_fix_is_not_proven(require_docker, demo_repo):
    rep = ProofDrivenPipeline(demo_client(wrong_fix=True)).run(demo_repo, BUG).report
    assert rep.status == VerificationStatus.NOT_PROVEN
    assert _ev(rep, "H1").evidence.failure_category == "candidate_patch_incorrect"


def test_invalid_test_repaired_once_and_recorded(require_docker, demo_repo):
    rep = ProofDrivenPipeline(demo_client(broken_test_for_h1=True)).run(demo_repo, BUG).report
    h1 = _ev(rep, "H1")
    assert h1.test.revision == 1 and h1.test.previous_sha256
    assert rep.status == VerificationStatus.PROVEN


def test_unrepairable_test_is_never_evidence(require_docker, demo_repo):
    rep = ProofDrivenPipeline(demo_client(broken_test_for_h1=True, repair_ok=False)).run(demo_repo, BUG).report
    h1 = _ev(rep, "H1")
    assert h1.evidence.status == VerificationStatus.NOT_PROVEN
    assert h1.evidence.baseline_class == BaselineClass.INVALID_COLLECTION
    assert rep.status == VerificationStatus.NOT_PROVEN


def test_investigate_only_mode_is_unverified(require_docker, demo_repo):
    rep = ProofDrivenPipeline(demo_client()).run(demo_repo, BUG, mode="investigate_only").report
    assert rep.status == VerificationStatus.UNVERIFIED and rep.top_hypothesis_id == "H1"


def test_api_end_to_end(require_docker, tmp_path, monkeypatch):
    import shutil, time
    from app.api.routes import create_app
    from app.config import get_settings
    from app.database.repository import RunStore
    from tests.conftest import ROOT, git_init
    s = get_settings()
    dst = s.repos_dir / "api_demo"
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(ROOT / "examples" / "demo_userstore", dst)
    git_init(dst)
    app = create_app(client_factory=lambda: demo_client(), store=RunStore(f"sqlite:///{tmp_path}/t.db"))
    c = TestClient(app)
    assert c.get("/health").json()["database"] is True
    assert c.post("/investigate", json={"repo": "../etc", "bug_report": BUG}).status_code == 400
    assert c.post("/investigate", json={"repo": "missing_repo", "bug_report": BUG}).status_code == 404
    assert c.post("/investigate", json={"repo": "api_demo", "bug_report": BUG, "regression_targets": ["/etc"]}).status_code == 400
    r = c.post("/investigate", json={"repo": "api_demo", "bug_report": BUG})
    assert r.status_code == 202
    rid = r.json()["run_id"]
    for _ in range(120):
        run = c.get(f"/runs/{rid}").json()
        if run["state"] in ("done", "failed"):
            break
        time.sleep(0.5)
    assert run["state"] == "done" and run["verification_status"] == "PROVEN" and run["tool_calls"] >= 4
    rep = c.get(f"/runs/{rid}/report").json()
    assert rep["status"] == "PROVEN"
    assert c.get("/runs/nope").status_code == 404
