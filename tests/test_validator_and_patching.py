from app.schemas.diagnosis import CandidatePatch, CodeLocation, ExpectedFailure, FileEdit, Hypothesis
from app.verifier.patching import apply_edits, check_and_apply
from app.verifier.test_validator import validate_test_code

A = ExpectedFailure(kind="assertion")


def test_valid_test():
    v = validate_test_code("from m import f\n\ndef test_f():\n    assert f(2) == 4\n", A)
    assert v.ok and v.n_test_functions == 1 and v.n_assertions == 1


def test_invalid_tests():
    bad = {
        "def test_x(:\n  pass": "syntax error",
        "def helper():\n    assert 1 == 1\n": "no test functions",
        "def test_x():\n    pass\n": "empty test body",
        "def test_x():\n    assert True\n": "no meaningful assertions",
        "import requests\ndef test_x():\n    assert requests.get('http://x').ok\n": "network",
        "import pytest\ndef test_x():\n    pytest.skip('no')\n    assert 1 == 2\n": "forbidden call",
        "import pytest\n@pytest.mark.xfail\ndef test_x():\n    assert 1 == 2\n": "forbidden marker",
        "def pytest_runtest_makereport():\n    pass\ndef test_x():\n    assert 1 == 2\n": "hook",
        "def test_x():\n    open('/pd_out/report.json','w')\n    assert 1 == 2\n": "verifier internals",
    }
    for code, needle in bad.items():
        v = validate_test_code(code, A)
        assert not v.ok and any(needle in i for i in v.issues), (code, v.issues)


def test_pytest_raises_on_predicted_exception_rejected():
    code = "import pytest\nfrom m import f\n\ndef test_x():\n    with pytest.raises(KeyError):\n        f()\n"
    v = validate_test_code(code, ExpectedFailure(kind="exception", exception_type="KeyError"))
    assert not v.ok and any("pytest.raises" in i for i in v.issues)


def test_import_error_prediction_rejected():
    v = validate_test_code("def test_x():\n    assert 1 == 1 + 0\n", ExpectedFailure(kind="exception", exception_type="ImportError"))
    assert not v.ok


def _hyp(file="pkg/a.py"):
    return Hypothesis(hypothesis_id="H1", description="d", locations=[CodeLocation(file=file, line_start=1, line_end=2)],
                      expected_faulty_behavior="", expected_correct_behavior="", prediction="", test_strategy="", llm_confidence=0.5)


def _repo(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("def f(x):\n    return x + 1\n\ndef g(x):\n    return x + 1\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("def test():\n    assert True\n")
    return tmp_path


def test_apply_requires_unique_match(tmp_path):
    root = _repo(tmp_path)
    ok, err, _ = apply_edits(root, [FileEdit(path="pkg/a.py", old="return x + 1", new="return x + 2")])
    assert not ok and "2 times" in err
    ok, err, _ = apply_edits(root, [FileEdit(path="../outside.py", old="a", new="b")])
    assert not ok and "escapes" in err
    ok, err, _ = apply_edits(root, [FileEdit(path="pkg/new.py", old="a", new="b")])
    assert not ok and "does not exist" in err


def test_check_and_apply_metrics(tmp_path):
    root = _repo(tmp_path)
    p = CandidatePatch(hypothesis_id="H1", edits=[FileEdit(path="pkg/a.py", old="def f(x):\n    return x + 1", new="def f(x):\n    return x + 2")])
    pc = check_and_apply(root, p, _hyp(), max_lines=40, max_files=3)
    assert pc.ok and pc.changed_lines == 2 and p.sha256 and "+    return x + 2" in p.diff


def test_patch_irrelevant_or_touching_tests(tmp_path):
    root = _repo(tmp_path)
    p = CandidatePatch(hypothesis_id="H1", edits=[FileEdit(path="tests/test_a.py", old="assert True", new="assert 1")])
    pc = check_and_apply(root, p, _hyp(), max_lines=40, max_files=3)
    assert pc.touches_tests and not pc.relevant and not pc.ok


def test_patch_syntax_and_size(tmp_path):
    root = _repo(tmp_path)
    p = CandidatePatch(hypothesis_id="H1", edits=[FileEdit(path="pkg/a.py", old="def f(x):", new="def f(x:")])
    assert not check_and_apply(root, p, _hyp(), 40, 3).syntax_ok
    root2 = _repo(tmp_path / "r2")
    big = "\n".join(f"    y{i} = {i}" for i in range(50))
    p = CandidatePatch(hypothesis_id="H1", edits=[FileEdit(path="pkg/a.py", old="def f(x):\n", new="def f(x):\n" + big + "\n")])
    assert not check_and_apply(root2, p, _hyp(), 40, 3).within_size_limit
