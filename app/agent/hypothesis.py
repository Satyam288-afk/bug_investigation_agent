"""Deterministic validation, normalisation and ranking of LLM-submitted hypotheses."""

from __future__ import annotations

from pydantic import ValidationError

from app.schemas.diagnosis import CodeLocation, Hypothesis
from app.tools.base import RepoContext, ToolError
from app.tools.code_index import functions_in_range


class SubmissionError(ValueError):
    pass


def parse_submission(
    ctx: RepoContext, payload: dict, *, min_h: int, max_h: int, strict_count: bool
) -> tuple[str, list[Hypothesis], list[str]]:
    """Validate a submit_hypotheses payload.

    Returns (summary, hypotheses, warnings). Raises SubmissionError with actionable messages if the
    submission must be corrected. `strict_count` enforces the minimum number of competing
    hypotheses (applied on the first submission only, to avoid infinite loops).
    """
    issues: list[str] = []
    warnings: list[str] = []
    raw = payload.get("hypotheses") or []
    if not isinstance(raw, list) or not raw:
        raise SubmissionError("No hypotheses submitted.")
    if strict_count and len(raw) < min_h:
        raise SubmissionError(
            f"Submit at least {min_h} COMPETING hypotheses (different mechanism or location). "
            "Consider what else could produce the same symptom."
        )
    if len(raw) > max_h:
        warnings.append(f"{len(raw)} hypotheses submitted; keeping the top {max_h} by confidence.")

    hyps: list[Hypothesis] = []
    for i, h in enumerate(raw, start=1):
        if not isinstance(h, dict):
            issues.append(f"hypothesis #{i} is not an object")
            continue
        h = dict(h)
        try:
            conf = float(h.get("llm_confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        h["llm_confidence"] = min(1.0, max(0.0, conf))
        h["hypothesis_id"] = f"H{i}"
        locs = []
        for loc in h.get("locations") or []:
            try:
                p = ctx.resolve(str(loc.get("file", "")))
            except ToolError as e:
                issues.append(f"H{i}: {e}")
                continue
            if not p.is_file():
                issues.append(f"H{i}: cited file does not exist: {loc.get('file')}")
                continue
            text = p.read_text(errors="replace")
            n = max(1, len(text.splitlines()))
            s = max(1, int(loc.get("line_start") or 1))
            e = max(s, int(loc.get("line_end") or s))
            if s > n:
                issues.append(f"H{i}: line {s} beyond end of {loc.get('file')} ({n} lines)")
                continue
            e = min(e, n)
            fn = (loc.get("function") or "").strip() or None
            if fn is None and p.suffix == ".py":
                fns = functions_in_range(text, s, e)
                fn = ",".join(sorted(fns)) if fns else None
            locs.append(CodeLocation(file=ctx.rel(p), line_start=s, line_end=e, function=fn))
        if not locs:
            issues.append(f"H{i}: needs at least one valid code location")
            continue
        h["locations"] = locs
        h["unread_locations"] = [
            f"{l.file}:{l.line_start}-{l.line_end}"
            for l in locs
            if not ctx.was_read(l.file, l.line_start, l.line_end)
        ]
        try:
            hyps.append(Hypothesis(**{k: v for k, v in h.items() if k in Hypothesis.model_fields}))
        except ValidationError as e:
            issues.append(f"H{i}: {e.errors()[0]['msg']}")
    if issues and len(hyps) < min(min_h, len(raw)):
        raise SubmissionError("Fix these problems and resubmit:\n- " + "\n- ".join(issues))
    warnings.extend(issues)
    for h in hyps:
        if h.unread_locations:
            warnings.append(f"{h.hypothesis_id} cites unread code: {h.unread_locations}")
    ranked = rank_hypotheses(hyps)[:max_h]
    return str(payload.get("summary", "")), ranked, warnings


def rank_hypotheses(hyps: list[Hypothesis]) -> list[Hypothesis]:
    """Rank by LLM confidence, demoting hypotheses that cite code the agent never read.

    This ranking only orders the work; it is never used as evidence of correctness.
    """
    ordered = sorted(hyps, key=lambda h: (bool(h.unread_locations), -h.llm_confidence, h.hypothesis_id))
    for r, h in enumerate(ordered, start=1):
        h.rank = r
    return ordered
