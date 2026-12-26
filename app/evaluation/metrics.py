"""Correctness judgement against hidden ground truth, research metrics and uncertainty.

Pre-registered rules (docs/PREREGISTRATION.md):
  * A diagnosis is CORRECT iff one of its code locations maps to a function in the ground-truth
    fault region (functions of the buggy version changed by the real fix). Nested/parent functions
    match (e.g. `interpolate` vs `interpolate.repl`; class `tqdm` vs `tqdm.__len__`). When the fault
    region entry is module-level code, the cited lines must lie within 3 lines of a changed line.
    A location spanning more than 60 lines only counts at file level (prevents "cite everything").
  * "Confident" means llm_confidence >= 0.8 (fixed before evaluation). For ProofDriven, the system
    only asserts a diagnosis when it is PROVEN, and a proof claim is treated as confident.
  * Confidently-wrong rate = asserted, confident and incorrect diagnoses / all cases.
  * False-proof rate = PROVEN-but-incorrect / PROVEN.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from statistics import mean, median

from app.schemas.diagnosis import CodeLocation
from app.tools.code_index import functions_in_range

MAX_SPAN_FOR_FUNCTION_MATCH = 60
MODULE_LINE_TOLERANCE = 3


def _func_match(f: str, g: str) -> bool:
    return f == g or f.startswith(g + ".") or g.startswith(f + ".")


def judge_locations(locations: list[CodeLocation], region: dict[str, set[str]], region_lines: dict[str, set[int]],
                    buggy_ws: Path) -> tuple[bool, bool]:
    """Return (function_level_correct, file_level_correct)."""
    file_ok = func_ok = False
    for loc in locations:
        f = loc.file.removeprefix("./")
        if f not in region:
            continue
        file_ok = True
        if loc.line_end - loc.line_start + 1 > MAX_SPAN_FOR_FUNCTION_MATCH:
            continue
        p = buggy_ws / f
        if not p.is_file():
            continue
        src = p.read_text(errors="replace")
        cited = functions_in_range(src, loc.line_start, loc.line_end)
        for g in region[f]:
            if g == "<module>":
                lines = region_lines.get(f, set())
                if any(loc.line_start - MODULE_LINE_TOLERANCE <= ln <= loc.line_end + MODULE_LINE_TOLERANCE for ln in lines):
                    func_ok = True
            elif any(_func_match(c, g) for c in cited if c != "<module>"):
                func_ok = True
    return func_ok, file_ok


# ----------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired_bootstrap_diff(x: list[int], y: list[int], iters: int = 10000, seed: int = 1234) -> tuple[float, float, float]:
    """Mean difference (x - y) with a 95% percentile bootstrap CI over paired cases."""
    n = len(x)
    if n == 0:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(x[i] - y[i] for i in idx) / n)
    diffs.sort()
    return (sum(a - b for a, b in zip(x, y)) / n, diffs[int(0.025 * iters)], diffs[int(0.975 * iters) - 1])


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else None, "ci95": [lo, hi]}


def summarize_numbers(xs: list[float]) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"mean": None, "median": None, "min": None, "max": None}
    return {"mean": mean(xs), "median": median(xs), "min": min(xs), "max": max(xs)}


def system_metrics(rows: list[dict], threshold: float) -> dict:
    """Aggregate per-case result rows of ONE system."""
    n = len(rows)
    asserted = [r for r in rows if r["asserted"]]
    correct = [r for r in asserted if r["correct"]]
    cw = [r for r in asserted if not r["correct"] and r["confident"]]
    proven = [r for r in rows if r.get("status") == "PROVEN"]
    false_proofs = [r for r in proven if not r["correct"]]
    tests = sum(r.get("n_tests", 0) for r in rows)
    reproduced = sum(r.get("n_reproduced", 0) for r in rows)
    gt_consistent = sum(1 for r in rows for h in r.get("hypotheses", []) or [] if h.get("test_passes_on_gt_fix"))
    patches = sum(r.get("n_patches", 0) for r in rows)
    validated = sum(r.get("n_patches_validated", 0) for r in rows)
    return {
        "n_cases": n,
        "root_cause_accuracy": rate(len(correct), n),
        "file_level_accuracy": rate(sum(1 for r in asserted if r.get("file_correct")), n),
        "asserted_rate": rate(len(asserted), n),
        "precision_of_asserted": rate(len(correct), len(asserted)),
        "confidently_wrong_rate": rate(len(cw), n),
        "false_proof_rate": rate(len(false_proofs), len(proven)) if proven else {"k": 0, "n": 0, "rate": None, "ci95": [None, None]},
        "proof_coverage": rate(len(proven), n),
        "any_hypothesis_correct": rate(sum(1 for r in rows if r.get("any_hypothesis_correct")), n),
        "test_reproduction_rate": rate(reproduced, tests) if tests else None,
        "gt_consistent_reproduction_rate": rate(gt_consistent, tests) if tests else None,
        "fix_validation_rate": rate(validated, patches) if patches else None,
        "cost_usd": summarize_numbers([r.get("cost_usd") for r in rows]),
        "latency_s": summarize_numbers([r.get("latency_s") for r in rows]),
        "input_tokens": summarize_numbers([r.get("input_tokens") for r in rows]),
        "output_tokens": summarize_numbers([r.get("output_tokens") for r in rows]),
        "confidence_threshold": threshold,
    }


def paired_comparison(rows_a: list[dict], rows_b: list[dict], key: str) -> dict:
    """Compare a binary per-case outcome between two systems on the same cases."""
    by_a = {r["case_id"]: int(bool(r[key])) for r in rows_a}
    by_b = {r["case_id"]: int(bool(r[key])) for r in rows_b}
    ids = sorted(set(by_a) & set(by_b))
    x = [by_a[i] for i in ids]
    y = [by_b[i] for i in ids]
    b = sum(1 for i, j in zip(x, y) if i == 1 and j == 0)
    c = sum(1 for i, j in zip(x, y) if i == 0 and j == 1)
    d, lo, hi = paired_bootstrap_diff(x, y)
    return {"n": len(ids), "a_only": b, "b_only": c, "mean_diff_a_minus_b": d, "bootstrap_ci95": [lo, hi],
            "mcnemar_exact_p": mcnemar_exact(b, c)}
