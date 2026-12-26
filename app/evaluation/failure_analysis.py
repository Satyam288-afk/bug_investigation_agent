"""Deterministic failure categorisation from evidence records + hidden ground truth.

Categories that need human judgement ("misinterpreted bug report") are not auto-assigned; the
generated report lists the cases that need manual review.
"""

from __future__ import annotations

from collections import Counter

CATEGORIES = [
    "success",
    "false_proof",
    "incorrect_repository_localization",
    "incorrect_hypothesis",
    "missing_relevant_code_path",
    "weak_or_invalid_test",
    "test_passes_on_buggy",
    "test_fails_unrelated",
    "candidate_patch_incorrect",
    "candidate_patch_too_broad",
    "regression_introduced",
    "docker_environment_failure",
    "llm_error",
    "no_hypotheses",
    "llm_confident_hallucination",
]


def categorize_proofdriven(row: dict) -> str:
    """Primary failure category for one ProofDriven case row (see experiment.py for fields)."""
    if row.get("status") == "PROVEN":
        return "success" if row["correct"] else "false_proof"
    if row.get("error") and not row.get("hypotheses"):
        return "llm_error" if "LLM" in (row.get("error") or "") else "no_hypotheses"
    if not row.get("hypotheses"):
        return "no_hypotheses"
    correct_h = [h for h in row["hypotheses"] if h["correct"]]
    if correct_h:
        # localisation was right: why was it not proven?
        return correct_h[0].get("failure_category") or "weak_or_invalid_test"
    if not row.get("read_fault_file"):
        return "missing_relevant_code_path"
    if not any(h["file_correct"] for h in row["hypotheses"]):
        return "incorrect_repository_localization"
    return "incorrect_hypothesis"


def categorize_unverified(row: dict) -> str:
    if not row.get("asserted"):
        return "no_hypotheses"
    if row["correct"]:
        return "success"
    if row["confident"]:
        return "llm_confident_hallucination"
    if not row.get("file_correct"):
        return "incorrect_repository_localization"
    return "incorrect_hypothesis"


def failure_table(rows: list[dict], system: str) -> Counter:
    fn = categorize_proofdriven if system == "proofdriven" else categorize_unverified
    return Counter(fn(r) for r in rows)
