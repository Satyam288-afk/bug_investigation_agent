"""Baseline A: single LLM call with retrieved repository context (no tools, no execution).

Baseline B (investigation agent without the proof requirement) is the Investigator itself; the
experiment runner shares one investigation between B and ProofDriven (paired design), so that the
only difference between them is executable verification.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from app.agent.prompts import SINGLE_SHOT_SYSTEM, SUBMIT_DIAGNOSIS_TOOL
from app.llm.client import LLMClient, call_with_submit_tool
from app.schemas.diagnosis import CodeLocation, LLMUsage
from app.tools.base import RepoContext
from app.tools.code_index import functions_in_range

CONTEXT_CHAR_BUDGET = 160_000  # ~40k tokens of repository context
WINDOW = 60
STOP = {"the", "and", "for", "with", "that", "this", "should", "instead", "returns", "return", "when", "from",
        "but", "not", "are", "was", "has", "have", "into", "also", "like", "e.g", "expected", "value", "true", "false", "none"}


@dataclass
class SingleShotDiagnosis:
    description: str
    locations: list[CodeLocation]
    llm_confidence: float
    reasoning: str
    usage: LLMUsage
    latency_s: float
    context_files: list[str]


def query_terms(bug_report: str) -> list[str]:
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", bug_report)
    seen, out = set(), []
    for t in toks:
        tl = t.lower()
        if tl in STOP or tl in seen:
            continue
        seen.add(tl)
        out.append(t)
    return out


def retrieve_context(ctx: RepoContext, bug_report: str, budget: int = CONTEXT_CHAR_BUDGET) -> tuple[str, list[str]]:
    """Lexical retrieval: rank Python files by weighted term hits (identifiers weigh more), then
    include whole small files or windows around hits until the character budget is used."""
    terms = query_terms(bug_report)
    scored = []
    for p in ctx.iter_files({".py"}):
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        score = 0.0
        hits: list[int] = []
        lines = text.splitlines()
        for t in terms:
            w = 3.0 if ("_" in t or any(c.isupper() for c in t[1:])) else 1.0
            rx = re.compile(r"\b" + re.escape(t) + r"\b")
            for i, ln in enumerate(lines, start=1):
                if rx.search(ln):
                    score += w * (2.0 if re.match(r"\s*(def|class)\s+" + re.escape(t) + r"\b", ln) else 1.0)
                    hits.append(i)
        rel = ctx.rel(p)
        if "/test" in f"/{rel}" or rel.startswith("test"):
            score *= 0.5
        if score > 0:
            scored.append((score, rel, lines, sorted(set(hits))))
    scored.sort(key=lambda x: -x[0])
    parts, used, files = [], 0, []
    for _, rel, lines, hits in scored:
        if used >= budget:
            break
        if sum(len(l) + 8 for l in lines) <= min(30_000, budget - used):
            chunk = "\n".join(f"{i:>5}| {l}" for i, l in enumerate(lines, start=1))
        else:
            keep: set[int] = set()
            for h in hits[:40]:
                keep.update(range(max(1, h - WINDOW // 2), min(len(lines), h + WINDOW // 2) + 1))
            out, prev = [], 0
            for i in sorted(keep):
                if i != prev + 1:
                    out.append("  ...")
                out.append(f"{i:>5}| {lines[i - 1]}")
                prev = i
            chunk = "\n".join(out)
        chunk = chunk[: budget - used]
        used += len(chunk)
        files.append(rel)
        parts.append(f'<file path="{rel}">\n{chunk}\n</file>')
    return "\n".join(parts), files


def single_shot_diagnose(client: LLMClient, ctx: RepoContext, bug_report: str, overview: str) -> SingleShotDiagnosis:
    t0 = time.monotonic()
    context, files = retrieve_context(ctx, bug_report)
    user = (f"<bug_report>\n{bug_report.strip()}\n</bug_report>\n\n<repository_overview>\n{overview}\n</repository_overview>\n\n"
            f"<repository_excerpts>\n{context}\n</repository_excerpts>\n\nCall `submit_diagnosis`.")
    out, usage, _ = call_with_submit_tool(client, system=SINGLE_SHOT_SYSTEM, user=user, tool=SUBMIT_DIAGNOSIS_TOOL)
    locs: list[CodeLocation] = []
    for l in out.get("locations", []) or []:
        try:
            p = ctx.resolve(str(l.get("file", "")))
            if not p.is_file():
                continue
            s = max(1, int(l.get("line_start") or 1))
            e = max(s, int(l.get("line_end") or s))
            fn = (l.get("function") or "").strip() or ",".join(sorted(functions_in_range(p.read_text(errors="replace"), s, e)))
            locs.append(CodeLocation(file=ctx.rel(p), line_start=s, line_end=e, function=fn or None))
        except Exception:
            continue
    try:
        conf = min(1.0, max(0.0, float(out.get("llm_confidence", 0.0))))
    except (TypeError, ValueError):
        conf = 0.0
    return SingleShotDiagnosis(description=str(out.get("description", "")), locations=locs, llm_confidence=conf,
                               reasoning=str(out.get("reasoning", "")), usage=usage,
                               latency_s=round(time.monotonic() - t0, 2), context_files=files)
