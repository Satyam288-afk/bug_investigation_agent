"""Validate every benchmark case WITHOUT any LLM:

  1. build the agent workspace (buggy) and check nothing from the ground truth leaks into it;
  2. the hidden ground-truth test FAILS on the buggy revision;
  3. the hidden ground-truth test PASSES on the fixed revision;
  4. the regression targets collect and run on the buggy revision;
  5. the ground-truth fault region (file -> functions) is non-empty.

Writes benchmarks/validation.json. Usage: python scripts/validate_benchmark.py [case_id ...]
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.evaluation.benchmark import (  # noqa: E402
    BENCH_DIR, assert_no_leak, build_workspace, fault_region, load_cases, load_ground_truth,
)
from app.evaluation.gt_runner import run_gt_tests  # noqa: E402
from app.tools.run_tests import RepoEnvironment  # noqa: E402
from app.verifier.docker_runner import DockerSandbox  # noqa: E402


def main(selected: list[str]) -> int:
    cases = [c for c in load_cases() if not selected or c.case_id in selected]
    gts = load_ground_truth()
    sandbox = DockerSandbox()
    sandbox.require()
    root = get_settings().work_dir.parent / "bench_ws"
    out_path = BENCH_DIR / "validation.json"
    results = json.loads(out_path.read_text()) if out_path.exists() and selected else {}
    ok_all = True
    for case in cases:
        gt = gts[case.case_id]
        t0 = time.monotonic()
        rec: dict = {"case_id": case.case_id}
        try:
            buggy = build_workspace(case, gt, root / case.case_id / "buggy")
            fixed = build_workspace(case, gt, root / case.case_id / "fixed", fixed=True)
            assert_no_leak(case, gt, buggy)
            rec["no_leak"] = True
            rb = run_gt_tests(case, gt, buggy, sandbox, "gt_buggy")
            rf = run_gt_tests(case, gt, fixed, sandbox, "gt_fixed")
            ob, of = rb.outcomes_by_nodeid(), rf.outcomes_by_nodeid()
            rec["gt_buggy"] = {"exit": rb.exit_code, "outcomes": ob, "infra": rb.infra_error,
                               "collection_errors": [c.longrepr[-400:] for c in rb.collection_errors if c.longrepr],
                               "failure": [f"{t.exc_type}: {(t.exc_message or '')[:300]}" for t in rb.failing()]}
            rec["gt_fixed"] = {"exit": rf.exit_code, "outcomes": of, "infra": rf.infra_error,
                               "collection_errors": [c.longrepr[-400:] for c in rf.collection_errors if c.longrepr],
                               "failure": [f"{t.exc_type}: {(t.exc_message or '')[:300]}" for t in rf.failing()]}
            rec["fails_on_buggy"] = bool(ob) and any(o in ("failed", "error") for o in ob.values()) and not rb.collection_errors
            rec["passes_on_fixed"] = bool(of) and all(o == "passed" for o in of.values()) and not rf.collection_errors
            env = RepoEnvironment(buggy, case.env.spec(), sandbox)
            rr = env.run_tests(case.regression_targets, label="regression_buggy", timeout=600)
            counts: dict = {}
            for o in rr.outcomes_by_nodeid().values():
                counts[o] = counts.get(o, 0) + 1
            rec["regression_buggy"] = {"collected": rr.collected, "counts": counts, "infra": rr.infra_error,
                                       "collection_errors": len(rr.collection_errors)}
            region = fault_region(case, gt, buggy)
            rec["fault_region"] = {f: sorted(v) for f, v in region.items()}
            rec["valid"] = rec["fails_on_buggy"] and rec["passes_on_fixed"] and bool(region) and rr.collected > 0
        except Exception as e:  # record and continue
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["valid"] = False
        rec["seconds"] = round(time.monotonic() - t0, 1)
        ok_all &= rec["valid"]
        results[case.case_id] = rec
        print(f"{case.case_id:<16} valid={rec['valid']!s:<5} buggy_fails={rec.get('fails_on_buggy')} "
              f"fixed_passes={rec.get('passes_on_fixed')} regression_collected={rec.get('regression_buggy', {}).get('collected')} "
              f"region={rec.get('fault_region')} {rec.get('error', '')}", flush=True)
    out_path.write_text(json.dumps(dict(sorted(results.items())), indent=1))
    print(f"\n{sum(r['valid'] for r in results.values())}/{len(results)} cases valid -> {out_path}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
