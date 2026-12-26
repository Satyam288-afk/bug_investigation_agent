"""read_file tool. Every range returned to the model is recorded in RepoContext.files_read so the
harness can later check that hypotheses only cite code the agent actually saw."""

from __future__ import annotations

from app.tools.base import MAX_TEXT_FILE_BYTES, RepoContext, Tool, ToolError, truncate

MAX_LINES_PER_READ = 400

READ_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "Repository-relative file path."},
        "start_line": {"type": "integer", "description": "1-based, default 1."},
        "end_line": {
            "type": "integer",
            "description": f"Inclusive. At most {MAX_LINES_PER_READ} lines are returned per call.",
        },
    },
    "required": ["path"],
}


def read_file(ctx: RepoContext, args: dict) -> str:
    p = ctx.resolve(args.get("path", ""))
    if not p.is_file():
        raise ToolError(f"not a file: {args.get('path')}")
    if p.stat().st_size > MAX_TEXT_FILE_BYTES * 3:
        raise ToolError("file too large")
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    n = len(lines)
    start = max(1, int(args.get("start_line") or 1))
    end_req = args.get("end_line")
    end = int(end_req) if end_req else start + MAX_LINES_PER_READ - 1
    end = min(end, n, start + MAX_LINES_PER_READ - 1)
    if n == 0:
        return f"{ctx.rel(p)}: (empty file)"
    if start > n:
        raise ToolError(f"start_line {start} beyond end of file ({n} lines)")
    rel = ctx.rel(p)
    ctx.record_read(rel, start, end)
    width = len(str(end))
    body = "\n".join(f"{i:>{width}}| {lines[i - 1]}" for i in range(start, end + 1))
    more = f"\n[lines {start}-{end} of {n}; request further ranges if needed]" if end < n else ""
    return truncate(f"{rel} (lines {start}-{end} of {n})\n{body}{more}", 40_000)


def make_read_tool(ctx: RepoContext) -> Tool:
    return Tool(
        "read_file",
        "Read a repository file with line numbers. Cite only code you have read with this tool.",
        READ_SCHEMA,
        lambda a: read_file(ctx, a),
    )
