"""ProofDriven CLI.

  python -m app.main investigate --repo ./target_repo --bug "User updates are not reflected"
  python -m app.main investigate --repo ./target_repo --bug-file bug.md --json
  python -m app.main demo            # offline end-to-end run with a SCRIPTED (non-model) LLM
  python -m app.main serve --port 8000
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from app.config import PROJECT_ROOT, get_settings
from app.schemas.diagnosis import DiagnosisReport, VerificationStatus


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
        stream=sys.stderr,
    )


def format_report(rep: DiagnosisReport, run_dir: Path | None = None) -> str:
    L: list[str] = []
    bar = "=" * 78
    L += [bar, f"ProofDriven diagnosis  run={rep.run_id}  mode={rep.mode}", bar]
    L.append(f"STATUS: {rep.status.value}")
    if rep.error:
        L.append(f"ERROR:  {rep.error}")
    L += ["", "1. Investigation summary", "   " + (rep.summary or "(none)").replace("\n", "\n   ")]
    L += ["", "2. Candidate hypotheses (ranked)"]
    for o in rep.hypotheses:
        h = o.hypothesis
        locs = ", ".join(f"{l.file}:{l.line_start}-{l.line_end}" for l in h.locations)
        L.append(f"   [{h.hypothesis_id}] conf={h.llm_confidence:.2f}  {h.description}")
        L.append(f"        at {locs}" + (f"   (cites UNREAD code: {h.unread_locations})" if h.unread_locations else ""))
    L += ["", "3. Generated tests"]
    for o in rep.hypotheses:
        if o.test:
            ef = o.test.expected_failure
            L.append(f"   {o.hypothesis.hypothesis_id}: {o.test.filename} sha256={o.test.sha256[:12]} "
                     f"predicts={ef.kind}{'(' + ef.exception_type + ')' if ef.exception_type else ''} rev={o.test.revision}")
    L += ["", "4. Verification results (deterministic, independent of the LLM)"]
    for o in rep.hypotheses:
        e = o.evidence
        L.append(f"   {o.hypothesis.hypothesis_id}: {e.status.value:<12} baseline={e.baseline_class.value if e.baseline_class else 'NOT_RUN'} "
                 f"patched={e.patched_class.value} regression={e.regression_class.value}")
        L.append(f"        reason: {e.reason}")
        if e.patch_check and e.patch_check.applied:
            L.append(f"        patch: {e.patch_check.changed_lines} changed lines in {e.patch_check.files_touched} sha256={(e.patch_sha256 or '')[:12]}")
    L += ["", "5. Root cause"]
    if rep.status == VerificationStatus.PROVEN:
        L.append(f"   PROVEN ({rep.proven_hypothesis_id}): {rep.root_cause}")
        L.append("   location: " + ", ".join(f"{l.file}:{l.line_start}-{l.line_end}" for l in rep.location))
        if rep.multiple_proven:
            L.append("   NOTE: more than one hypothesis met the proof criteria; treat with care.")
    else:
        L.append(f"   {rep.status.value}: no hypothesis met the proof criteria. The top hypothesis is a guess, not a diagnosis.")
    L += ["", "6. Rejected hypotheses: " + (", ".join(rep.rejected_hypotheses) or "none")]
    L += ["", f"7. Confidence: LLM confidence of top hypothesis = {rep.llm_confidence if rep.llm_confidence is not None else 'n/a'} "
              f"(this is the model's belief; verification status is separate)"]
    L += ["", "8. Evidence references"]
    if run_dir:
        L.append(f"   run directory: {run_dir}")
    for o in rep.hypotheses:
        e = o.evidence
        L.append(f"   {o.hypothesis.hypothesis_id}: test={e.test_sha256 and e.test_sha256[:12]} patch={e.patch_sha256 and e.patch_sha256[:12]} "
                 f"commit={(e.repo_commit or '')[:10]} image={(e.env_image_id or '')[:19]}")
    u = rep.usage
    L += ["", f"9. Cost & time: ${u.cost_usd:.4f} (list-price estimate), {u.calls} LLM calls, "
              f"in={u.input_tokens + u.cache_read_input_tokens + u.cache_creation_input_tokens} out={u.output_tokens} tokens, "
              f"{rep.wall_seconds:.1f}s wall"]
    L.append(bar)
    return "\n".join(L)


def _git_init_if_needed(repo: Path) -> None:
    if (repo / ".git").exists():
        return
    cmds = [["git", "init", "-q"], ["git", "add", "-A"],
            ["git", "-c", "user.email=proofdriven@localhost", "-c", "user.name=proofdriven", "commit", "-qm", "snapshot"]]
    for c in cmds:
        subprocess.run(c, cwd=repo, check=True, capture_output=True)


def cmd_investigate(args: argparse.Namespace) -> int:
    from app.agent.planner import ProofDrivenPipeline
    from app.database.repository import RunStore
    from app.verifier.docker_runner import EnvSpec

    repo = Path(args.repo).expanduser().resolve()
    if not repo.is_dir():
        print(f"repository not found: {repo}", file=sys.stderr)
        return 2
    bug = Path(args.bug_file).read_text() if args.bug_file else args.bug
    if not bug:
        print("provide --bug or --bug-file", file=sys.stderr)
        return 2
    if args.scripted_demo:
        from app.llm.demo_script import demo_client
        client = demo_client()
    else:
        from app.llm.client import make_client
        client = make_client()
    s = get_settings()
    spec = EnvSpec.detect(repo, args.python_image or s.default_python_image)
    run_id = uuid.uuid4().hex[:12]
    store = None if args.no_db else RunStore()
    if store:
        store.create_run(run_id, str(repo), bug, args.mode, getattr(client, "name", ""))
    pipeline = ProofDrivenPipeline(client, on_stage=(lambda r, st: store.update_stage(r, st)) if store else None)
    result = pipeline.run(repo, bug, run_id=run_id, mode=args.mode,
                          regression_targets=args.regression_tests, env_spec=spec)
    if store:
        store.save_result(result)
    if args.json:
        print(result.report.model_dump_json(indent=1, exclude={"hypotheses": {"__all__": {"evidence": {
            "baseline_runs": {"__all__": {"stdout"}}, "patched_runs": {"__all__": {"stdout"}}}}}}))
    else:
        print(format_report(result.report, result.run_dir))
    return 0 if result.report.error is None else 1


def cmd_demo(args: argparse.Namespace) -> int:
    print("NOTE: offline demo with a SCRIPTED responder (not a model). It exercises the real tools, "
          "Docker sandbox, evidence evaluator and persistence.\n", file=sys.stderr)
    src = PROJECT_ROOT / "examples" / "demo_userstore"
    dst = get_settings().repos_dir / "demo_userstore"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    _git_init_if_needed(dst)
    ns = argparse.Namespace(repo=str(dst), bug=None, bug_file=str(src / "BUG_REPORT.md"), json=args.json,
                            mode="proofdriven", regression_tests=None, python_image=None, no_db=False, scripted_demo=True)
    return cmd_investigate(ns)


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from app.api.routes import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="proofdriven", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("investigate", help="investigate a bug in a local repository")
    pi.add_argument("--repo", required=True)
    pi.add_argument("--bug")
    pi.add_argument("--bug-file")
    pi.add_argument("--json", action="store_true", help="print the JSON report")
    pi.add_argument("--mode", choices=["proofdriven", "investigate_only"], default="proofdriven")
    pi.add_argument("--regression-tests", nargs="*", default=None, help="existing test paths (default: auto-detect)")
    pi.add_argument("--python-image", default=None)
    pi.add_argument("--no-db", action="store_true")
    pi.add_argument("--scripted-demo", action="store_true", help=argparse.SUPPRESS)
    pi.set_defaults(fn=cmd_investigate)
    pd = sub.add_parser("demo", help="offline end-to-end demo (scripted LLM, real Docker verification)")
    pd.add_argument("--json", action="store_true")
    pd.set_defaults(fn=cmd_demo)
    ps = sub.add_parser("serve", help="run the FastAPI server")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8000)
    ps.set_defaults(fn=cmd_serve)
    args = p.parse_args(argv)
    _setup_logging(args.verbose)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
