"""Static validation of generated tests (before execution).

Dynamic validity (collects? executes? skipped? fails for the right reason?) is decided from the
sandbox report in app.verifier.evidence. A test that fails either check is never evidence.
"""

from __future__ import annotations

import ast

from app.schemas.diagnosis import ExpectedFailure, TestValidation

NETWORK_MODULES = {
    "socket", "requests", "httpx", "aiohttp", "urllib3", "http.client", "urllib.request",
    "smtplib", "ftplib", "paramiko", "websocket", "websockets", "boto3", "botocore",
}
FORBIDDEN_CALLS = {
    ("os", "system"), ("os", "_exit"), ("sys", "exit"), ("os", "kill"), ("subprocess", "Popen"),
    ("pytest", "skip"), ("pytest", "xfail"), ("pytest", "importorskip"), ("pytest", "exit"),
}
TAMPER_STRINGS = ("pd_report", "PD_REPORT", "/pd_out", "pd_report_plugin")
ASSERT_METHOD_PREFIXES = ("assert",)


def _is_constant_true(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and bool(node.value) is True


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def validate_test_code(code: str, expected: ExpectedFailure) -> TestValidation:
    issues: list[str] = []
    warnings: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return TestValidation(ok=False, issues=[f"syntax error: {e.msg} (line {e.lineno})"])

    test_funcs: list[ast.FunctionDef] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            test_funcs.append(node)  # type: ignore[arg-type]
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            test_funcs += [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")]  # type: ignore[misc]
    if not test_funcs:
        issues.append("no test functions (names must start with 'test')")

    n_asserts = 0
    for fn in test_funcs:
        fn_asserts = 0
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Assert):
                if _is_constant_true(sub.test):
                    warnings.append(f"{fn.name}: trivial 'assert True'")
                else:
                    fn_asserts += 1
            elif isinstance(sub, ast.Call):
                name = _dotted(sub.func)
                last = name.split(".")[-1]
                if last.startswith(ASSERT_METHOD_PREFIXES) or name in ("pytest.raises", "pytest.approx", "pytest.warns"):
                    fn_asserts += 1
        body_only_pass = all(isinstance(b, (ast.Pass, ast.Expr)) and (not isinstance(b, ast.Expr) or isinstance(b.value, ast.Constant)) for b in fn.body)
        if body_only_pass:
            issues.append(f"{fn.name}: empty test body")
        if fn_asserts == 0:
            issues.append(f"{fn.name}: no meaningful assertions")
        n_asserts += fn_asserts

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name in NETWORK_MODULES or a.name.split(".")[0] in {"requests", "httpx", "aiohttp", "boto3"}:
                    issues.append(f"imports network module '{a.name}' (tests must be offline)")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod in NETWORK_MODULES or mod.split(".")[0] in {"requests", "httpx", "aiohttp", "boto3"}:
                issues.append(f"imports network module '{mod}' (tests must be offline)")
        elif isinstance(node, ast.Call):
            name = _dotted(node.func)
            parts = tuple(name.split(".")[-2:]) if "." in name else ()
            if parts in FORBIDDEN_CALLS:
                issues.append(f"forbidden call {name}()")
            if name.endswith("mark.skip") or name.endswith("mark.skipif") or name.endswith("mark.xfail"):
                issues.append(f"forbidden marker {name}")
            if expected.kind == "exception" and name == "pytest.raises" and node.args:
                exc = _dotted(node.args[0]).split(".")[-1]
                if exc and expected.exception_type and exc == expected.exception_type.split(".")[-1]:
                    issues.append(
                        f"pytest.raises({exc}) on the predicted exception would make the test PASS on "
                        "buggy code; call the code directly and assert the correct behaviour"
                    )
        elif isinstance(node, ast.Attribute) and _dotted(node).endswith(("mark.skip", "mark.xfail", "mark.skipif")):
            issues.append(f"forbidden marker {_dotted(node)}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("pytest_"):
                issues.append(f"defines pytest hook {node.name} (not allowed in generated tests)")
            if not node.name.startswith("test") and (getattr(node, "end_lineno", node.lineno) - node.lineno) > 15:
                warnings.append(f"helper '{node.name}' is long; check it does not reimplement the code under test")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if any(t in node.value for t in TAMPER_STRINGS):
                issues.append("references verifier internals")

    if expected.kind == "exception" and not (expected.exception_type or "").strip():
        issues.append("expected_failure kind 'exception' requires an exception type")
    if expected.kind == "exception" and (expected.exception_type or "").split(".")[-1] in {
        "ImportError", "ModuleNotFoundError", "SyntaxError", "NameError", "AssertionError"
    }:
        issues.append(f"predicted exception {expected.exception_type} cannot count as a reproduction")

    return TestValidation(
        ok=not issues, issues=sorted(set(issues)), warnings=sorted(set(warnings)),
        n_test_functions=len(test_funcs), n_assertions=n_asserts,
    )
