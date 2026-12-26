"""AST helpers: map source lines to their innermost enclosing function/class.

Used (a) by the harness to normalise hypothesis locations and (b) by the evaluator to compare a
diagnosis with the ground-truth fault region at function granularity.
"""

from __future__ import annotations

import ast
from functools import lru_cache


@lru_cache(maxsize=512)
def _spans(source: str) -> tuple[tuple[int, int, str], ...]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ()
    spans: list[tuple[int, int, str]] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}.{child.name}" if prefix else child.name
                start = min([child.lineno] + [d.lineno for d in getattr(child, "decorator_list", [])])
                end = getattr(child, "end_lineno", None) or child.lineno
                if not isinstance(child, ast.ClassDef):
                    spans.append((start, end, name))
                visit(child, name)
            else:
                visit(child, prefix)

    visit(tree, "")
    return tuple(spans)


def enclosing_function(source: str, line: int) -> str:
    """Qualified name of the innermost function containing `line`, else '<module>'."""
    best: tuple[int, int, str] | None = None
    for s, e, name in _spans(source):
        if s <= line <= e and (best is None or (e - s) < (best[1] - best[0])):
            best = (s, e, name)
    return best[2] if best else "<module>"


def functions_in_range(source: str, start: int, end: int) -> set[str]:
    """Functions overlapping [start, end] (innermost per line)."""
    names = {enclosing_function(source, ln) for ln in range(start, end + 1)}
    if len(names) > 1:
        names.discard("<module>")
    return names


def find_function(source: str, name: str) -> tuple[int, int] | None:
    """Line span of a function by (qualified or bare) name."""
    for s, e, qn in _spans(source):
        if qn == name or qn.split(".")[-1] == name.split(".")[-1]:
            return s, e
    return None
