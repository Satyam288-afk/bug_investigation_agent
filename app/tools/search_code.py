"""search_code and list_files tools."""

from __future__ import annotations

import re

from app.tools.base import MAX_TEXT_FILE_BYTES, TEXT_SUFFIXES, RepoContext, Tool, ToolError, to_json

SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "pattern": {"type": "string", "description": "Text or regular expression to search for."},
        "regex": {"type": "boolean", "description": "Interpret pattern as a Python regex."},
        "path_glob": {
            "type": "string",
            "description": "Optional glob restricting files, e.g. '*.py' or 'src/pkg/*.py'.",
        },
        "max_results": {"type": "integer", "description": "Default 50, max 200."},
    },
    "required": ["pattern"],
}

LIST_SCHEMA = {
    "type": "object",
    "properties": {
        "subdir": {"type": "string", "description": "Repository-relative directory, default '.'"},
        "max_entries": {"type": "integer", "description": "Default 300."},
    },
    "required": [],
}


def search_code(ctx: RepoContext, args: dict) -> str:
    pattern = args.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ToolError("pattern must be a non-empty string")
    use_regex = bool(args.get("regex", False))
    max_results = max(1, min(int(args.get("max_results") or 50), 200))
    glob = args.get("path_glob") or None
    try:
        rx = re.compile(pattern if use_regex else re.escape(pattern))
    except re.error as e:
        raise ToolError(f"invalid regex: {e}") from e

    from fnmatch import fnmatch

    matches: list[dict] = []
    files_with_hits = 0
    total = 0
    for p in ctx.iter_files(TEXT_SUFFIXES):
        rel = ctx.rel(p)
        if glob and not (fnmatch(rel, glob) or fnmatch(p.name, glob)):
            continue
        try:
            if p.stat().st_size > MAX_TEXT_FILE_BYTES:
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        hit = False
        for i, line in enumerate(text.splitlines(), start=1):
            if rx.search(line):
                total += 1
                hit = True
                if len(matches) < max_results:
                    matches.append({"file": rel, "line": i, "text": line.strip()[:240]})
        files_with_hits += int(hit)
    return to_json(
        {
            "pattern": pattern,
            "total_matches": total,
            "files_with_matches": files_with_hits,
            "returned": len(matches),
            "matches": matches,
        }
    )


def list_files(ctx: RepoContext, args: dict) -> str:
    sub = args.get("subdir") or "."
    base = ctx.resolve(sub) if sub != "." else ctx.root
    if not base.is_dir():
        raise ToolError(f"not a directory: {sub}")
    limit = max(1, min(int(args.get("max_entries") or 300), 1000))
    entries: list[str] = []
    total = 0
    sub_ctx = RepoContext(base)
    for p in sub_ctx.iter_files():
        total += 1
        if len(entries) < limit:
            entries.append(ctx.rel(p))
    return to_json({"subdir": sub, "total_files": total, "files": entries})


def make_search_tools(ctx: RepoContext) -> list[Tool]:
    return [
        Tool(
            "search_code",
            "Search repository text files for a symbol, string or regex. Returns file, line number "
            "and the matching line. Use it to locate definitions (e.g. 'def name', 'class Name'), "
            "call sites, imports and error messages.",
            SEARCH_SCHEMA,
            lambda a: search_code(ctx, a),
        ),
        Tool(
            "list_files",
            "List files in the repository (or a subdirectory) to map its structure.",
            LIST_SCHEMA,
            lambda a: list_files(ctx, a),
        ),
    ]
