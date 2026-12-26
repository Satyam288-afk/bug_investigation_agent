"""AST helpers: map source lines to their innermost enclosing function/class.

Used (a) by the harness to normalise hypothesis locations and (b) by the evaluator to compare a
diagnosis with the ground-truth fault region at function granularity.
"""

from __future__ import annotations

import ast
import warnings
from functools import lru_cache


@lru_cache(maxsize=512)
def _all_spans(source: str) -> tuple[tuple[int, int, str, bool], ...]:
    """(start, end, qualname, is_class) for every function and class."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(source)
    except SyntaxError:
        return ()
    spans: list[tuple[int, int, str, bool]] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}.{child.name}" if prefix else child.name
                start = min([child.lineno] + [d.lineno for d in getattr(child, "decorator_list", [])])
                end = getattr(child, "end_lineno", None) or child.lineno
                spans.append((start, end, name, isinstance(child, ast.ClassDef)))
                visit(child, name)
            else:
                visit(child, prefix)

    visit(tree, "")
    return tuple(spans)


def _spans(source: str) -> tuple[tuple[int, int, str], ...]:
    return tuple((s, e, n) for s, e, n, is_cls in _all_spans(source) if not is_cls)


def enclosing_function(source: str, line: int) -> str:
    """Qualified name of the innermost function containing `line`; if none, the innermost
    class (e.g. a new method inserted between methods); else '<module>'."""
    best: tuple[int, int, str] | None = None
    for s, e, name in _spans(source):
        if s <= line <= e and (best is None or (e - s) < (best[1] - best[0])):
            best = (s, e, name)
    if best:
        return best[2]
    for s, e, name, is_cls in _all_spans(source):
        if is_cls and s <= line <= e and (best is None or (e - s) < (best[1] - best[0])):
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
