"""pytest plugin loaded INSIDE the sandbox container (python>=3.8, pytest>=7).

Writes a structured JSON report of every test phase (outcome, exception type + MRO, message,
innermost traceback frame) so the verifier can classify results deterministically instead of
parsing human-oriented output. The host cross-checks this report against pytest's exit code.
"""
import json
import os
import re

import pytest

_OUT = os.environ.get("PD_REPORT", "/pd_out/report.json")
_R = {"tests": [], "collect_errors": [], "collected": 0, "exitstatus": None}
_EXC_RX = re.compile(r"^E\s+([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning))\b", re.M)


def _exc(excinfo):
    if excinfo is None:
        return {}
    tp = excinfo.type
    paths = []
    crash_path = crash_line = None
    try:
        for entry in excinfo.traceback:
            p = str(getattr(entry, "path", "") or "")
            paths.append(p)
            crash_path, crash_line = p, entry.lineno + 1
    except Exception:
        pass
    try:
        msg = str(excinfo.value)
    except Exception:
        msg = "<unprintable>"
    return {
        "exc_type": tp.__name__,
        "exc_mro": [c.__name__ for c in tp.__mro__],
        "exc_message": msg[:2000],
        "crash_path": crash_path,
        "crash_lineno": crash_line,
        "traceback_paths": paths[-30:],
    }


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.when != "call" and rep.passed:
        return
    status = rep.outcome
    if rep.failed and rep.when != "call":
        status = "error"
    if hasattr(rep, "wasxfail"):
        status = "skipped" if rep.skipped else "failed"
    info = {"nodeid": rep.nodeid, "when": rep.when, "outcome": status}
    if call.excinfo is not None and status != "passed":
        info.update(_exc(call.excinfo))
    if rep.longrepr is not None and status != "passed":
        info["longrepr"] = str(rep.longrepr)[-6000:]
    _R["tests"].append(info)


def pytest_collectreport(report):
    if report.failed:
        text = str(report.longrepr)[-6000:]
        m = _EXC_RX.search(text)
        _R["collect_errors"].append(
            {"nodeid": report.nodeid or "<collect>", "when": "collect", "outcome": "error",
             "exc_type": m.group(1).split(".")[-1] if m else None, "longrepr": text}
        )


def pytest_collection_finish(session):
    _R["collected"] = len(session.items)


def pytest_sessionfinish(session, exitstatus):
    _R["exitstatus"] = int(exitstatus)
    try:
        with open(_OUT, "w") as f:
            json.dump(_R, f)
    except Exception:
        pass
