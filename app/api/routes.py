"""FastAPI endpoints.

Security: the API never accepts arbitrary host paths. `repo` must name a directory directly
inside PROOFDRIVEN_REPOS_DIR (a managed checkout area); anything else is rejected.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Literal

from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.agent.planner import ProofDrivenPipeline
from app.config import active_model, get_settings
from app.database.repository import RunStore
from app.llm.client import LLMClient, make_client
from app.verifier.docker_runner import DockerSandbox

log = logging.getLogger(__name__)
router = APIRouter()
REPO_NAME_RX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,100}$")


class InvestigateRequest(BaseModel):
    repo: str = Field(description="Name of a repository directory inside PROOFDRIVEN_REPOS_DIR.")
    bug_report: str = Field(min_length=10, max_length=20_000)
    mode: Literal["proofdriven", "investigate_only"] = "proofdriven"
    regression_targets: list[str] | None = Field(default=None, max_length=20)


class InvestigateResponse(BaseModel):
    run_id: str
    state: str


class RunResponse(BaseModel):
    run_id: str
    state: str
    stage: str
    mode: str
    repo: str
    repo_commit: str | None
    verification_status: str | None
    error: str | None
    cost_usd: float
    input_tokens: int
    output_tokens: int
    wall_seconds: float
    tool_calls: int


class HealthResponse(BaseModel):
    status: str
    database: bool
    docker: str
    llm_configured: bool
    model: str


def resolve_managed_repo(name: str) -> Path:
    if not REPO_NAME_RX.match(name) or ".." in name:
        raise HTTPException(status_code=400, detail="invalid repository name")
    base = get_settings().repos_dir.resolve()
    p = (base / name).resolve()
    if p.parent != base or not p.is_dir():
        raise HTTPException(status_code=404, detail=f"repository '{name}' not found in managed repos dir")
    return p


def _validate_targets(targets: list[str] | None) -> list[str] | None:
    if targets is None:
        return None
    for t in targets:
        if t.startswith(("-", "/")) or ".." in t:
            raise HTTPException(status_code=400, detail=f"invalid regression target: {t}")
    return targets


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    store: RunStore = request.app.state.store
    ok, msg = DockerSandbox().available()
    return HealthResponse(
        status="ok" if store.healthy() else "degraded",
        database=store.healthy(),
        docker=msg if ok else f"unavailable: {msg}",
        llm_configured=bool(os.environ.get("ANTHROPIC_API_KEY")) or request.app.state.client_factory is not make_client,
        model=active_model(get_settings()),
    )


@router.post("/investigate", response_model=InvestigateResponse, status_code=202)
def investigate(req: InvestigateRequest, request: Request) -> InvestigateResponse:
    repo = resolve_managed_repo(req.repo)
    targets = _validate_targets(req.regression_targets)
    store: RunStore = request.app.state.store
    run_id = uuid.uuid4().hex[:12]
    store.create_run(run_id, str(repo), req.bug_report, req.mode, active_model(get_settings()))
    factory: Callable[[], LLMClient] = request.app.state.client_factory

    def job() -> None:
        try:
            store.update_stage(run_id, "starting")
            pipeline = ProofDrivenPipeline(factory(), on_stage=lambda rid, st: store.update_stage(rid, st))
            result = pipeline.run(repo, req.bug_report, run_id=run_id, mode=req.mode, regression_targets=targets)
            store.save_result(result)
        except Exception as e:  # never leave a run stuck in 'running'
            log.exception("run %s failed", run_id)
            store.fail_run(run_id, f"{type(e).__name__}: {e}")

    request.app.state.executor.submit(job)
    return InvestigateResponse(run_id=run_id, state="queued")


@router.get("/runs/{run_id}", response_model=RunResponse)
def get_run(run_id: str, request: Request) -> RunResponse:
    store: RunStore = request.app.state.store
    row = store.get_run(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail="run not found")
    return RunResponse(
        run_id=row.id, state=row.state, stage=row.stage, mode=row.mode, repo=Path(row.repo_path).name,
        repo_commit=row.repo_commit, verification_status=row.verification_status, error=row.error,
        cost_usd=row.cost_usd, input_tokens=row.input_tokens, output_tokens=row.output_tokens,
        wall_seconds=row.wall_seconds, tool_calls=len(store.get_trace(run_id)),
    )


@router.get("/runs/{run_id}/report")
def get_report(run_id: str, request: Request) -> dict:
    store: RunStore = request.app.state.store
    row = store.get_run(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail="run not found")
    if not row.report_json:
        raise HTTPException(status_code=409, detail=f"report not ready (state={row.state}, stage={row.stage})")
    return json.loads(row.report_json)


def create_app(client_factory: Callable[[], LLMClient] | None = None, store: RunStore | None = None) -> FastAPI:
    app = FastAPI(title="ProofDriven", version="0.1.0",
                  description="Evidence-based autonomous bug investigation")
    app.state.store = store or RunStore()
    app.state.client_factory = client_factory or make_client
    app.state.executor = ThreadPoolExecutor(max_workers=2)
    app.include_router(router)
    return app
