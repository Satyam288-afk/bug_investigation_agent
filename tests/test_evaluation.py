import json
import subprocess

import pytest

from app.evaluation.benchmark import (
    AgentTask, assert_no_leak, build_workspace, changed_old_lines, fault_region, load_cases, load_ground_truth,
)
from app.evaluation.metrics import judge_locations, mcnemar_exact, paired_comparison, system_metrics, wilson
from app.schemas.diagnosis import CodeLocation


def test_wilson_and_mcnemar():
    lo, hi = wilson(0, 10)
    assert lo == 0 and 0.25 < hi < 0.35
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 64)


def test_changed_old_lines_ignores_whitespace_and_maps_insertions():
    diff = """diff --git a/m.py b/m.py
--- a/m.py
+++ b/m.py
@@ -3 +3 @@ def f():
-    return 1
+    return 2
@@ -10,0 +11,2 @@ def g():
+    x = 1
+    y = 2
@@ -20 +22 @@
-if a: # c
+if a:  # c
"""
    assert changed_old_lines(diff) == {"m.py": {3, 10}}


def test_benchmark_split_and_information_barrier():
    cases = load_cases()
    gts = load_ground_truth()
    assert len(cases) == 25
    assert sum(c.split == "dev" for c in cases) == 15 and sum(c.split == "heldout" for c in cases) == 10
    assert set(gts) == {c.case_id for c in cases}
    # the agent-visible fields never contain ground-truth identifiers
    for c in cases:
        g = gts[c.case_id]
        public = c.model_dump_json()
        for secret in filter(None, [g.fixed_commit, g.root_cause]):
            assert secret not in public
        for e in g.bug_edits:  # fixed code must not appear in the public case
            assert e["old"] not in c.bug_report or len(e["old"]) < 12
    assert set(AgentTask.model_fields) == {"case_id", "repo_path", "bug_report", "regression_targets", "env"}


def test_constructed_workspace_has_no_fix(tmp_path):
    cases = {c.case_id: c for c in load_cases()}
    gts = load_ground_truth()
    for cid in ("tinyconfig-3", "pyledger-1"):
        ws = build_workspace(cases[cid], gts[cid], tmp_path / cid)
        assert_no_leak(cases[cid], gts[cid], ws)
        log = subprocess.run(["git", "log", "--all", "-p"], cwd=ws, capture_output=True, text=True).stdout
        # no commit ever contains the fixed code
        fixed_snippets = [e["old"] for e in gts[cid].bug_edits if len(e["old"]) > 20]
        head_text = "".join(p.read_text() for p in ws.rglob("*.py"))
        for snip in fixed_snippets:
            assert snip not in head_text
        if gts[cid].introduce == "initial":
            for snip in fixed_snippets:
                assert ("+" + snip.splitlines()[0]) not in log
        assert not list(ws.rglob("test_gt_*"))


def test_fault_region_and_judging(tmp_path):
    cases = {c.case_id: c for c in load_cases()}
    gts = load_ground_truth()
    ws = build_workspace(cases["pyledger-3"], gts["pyledger-3"], tmp_path / "ws")
    region = fault_region(cases["pyledger-3"], gts["pyledger-3"], ws)
    assert region == {"pyledger/invoice.py": {"Invoice.tax"}}
    src = (ws / "pyledger/invoice.py").read_text().splitlines()
    tax_line = next(i for i, l in enumerate(src, 1) if "def tax" in l)
    total_line = next(i for i, l in enumerate(src, 1) if "def total(self):" in l and i > tax_line)
    ok = judge_locations([CodeLocation(file="pyledger/invoice.py", line_start=tax_line, line_end=tax_line + 2)], region, {}, ws)
    assert ok == (True, True)
    wrong_fn = judge_locations([CodeLocation(file="pyledger/invoice.py", line_start=total_line, line_end=total_line + 1)], region, {}, ws)
    assert wrong_fn == (False, True)
    whole_file = judge_locations([CodeLocation(file="pyledger/invoice.py", line_start=1, line_end=200)], region, {}, ws)
    assert whole_file == (False, True)  # citing everything does not count


def test_system_metrics_definitions():
    rows = [
        {"case_id": "a", "asserted": True, "correct": True, "confident": True, "status": "PROVEN"},
        {"case_id": "b", "asserted": True, "correct": False, "confident": True, "status": "PROVEN"},
        {"case_id": "c", "asserted": False, "correct": False, "confident": False, "status": "NOT_PROVEN"},
        {"case_id": "d", "asserted": True, "correct": False, "confident": False, "status": "UNVERIFIED"},
    ]
    m = system_metrics(rows, 0.8)
    assert m["root_cause_accuracy"]["k"] == 1
    assert m["confidently_wrong_rate"]["k"] == 1
    assert m["false_proof_rate"]["rate"] == 0.5
    assert m["proof_coverage"]["k"] == 2
    cmp = paired_comparison(rows, [dict(r, correct=True) for r in rows], "correct")
    assert cmp["b_only"] == 3 and cmp["a_only"] == 0
