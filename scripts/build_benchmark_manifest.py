"""Build benchmarks/cases.json (agent-visible) and benchmarks/ground_truth.json (evaluator-only).

Bug reports for BugsInPy cases were written by the benchmark author from the observable behaviour
in the ground-truth failing test, deliberately avoiding root-cause language. The dev/held-out split
is drawn once with a fixed seed, stratified by source, BEFORE any system is run.
"""
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIP = ROOT / "benchmarks" / ".cache" / "BugsInPy" / "projects"
SEED = 1234

YT_ENV = {"python_image": "python:3.8-slim", "pip_packages": [], "pythonpath": ["."]}
TQDM_ENV = {"python_image": "python:3.8-slim", "pip_packages": ["nose"], "pythonpath": ["."]}

# case -> (bug report, difficulty, category, fault_files or None, root cause summary)
BUGSINPY = {
    ("youtube-dl", 1): (
        "Filtering on boolean fields with match_str / --match-filter behaves wrongly. "
        "`match_str('is_live', {'is_live': False})` returns True, so non-live videos pass an 'is_live' filter, "
        "and `match_str('!is_live', {'is_live': False})` returns False. For boolean fields, a bare field name "
        "should only match True, and '!field' should match False, None or a missing field. For non-boolean "
        "fields like 'title', the bare form should still mean 'present' (even an empty string).",
        "medium", "logic", None, "Unary operators in _match_one test only `is not None`, ignoring boolean values."),
    ("youtube-dl", 3): (
        "unescapeHTML does not decode an entity that follows a stray ampersand: "
        "`unescapeHTML('&a&quot;')` returns the input unchanged instead of `'&a\"'`.",
        "medium", "regex", None, "unescapeHTML's entity regex '&([^;]+;)' lets the match start at the stray '&' and swallow the next entity."),
    ("youtube-dl", 5): (
        "unified_timestamp ignores the PM marker for some date formats: "
        "`unified_timestamp('May 16, 2016 11:15 PM')` should be 1463440500 (23:15 UTC) but the result is wrong.",
        "medium", "logic", None, "In unified_timestamp the PM offset is not applied in the email.utils.parsedate_tz fallback path."),
    ("youtube-dl", 11): (
        "str_to_int crashes when it is given a value that is already an int: `str_to_int(523)` raises TypeError "
        "instead of returning 523. Some extractors pass numbers that are already integers.",
        "easy", "type_handling", None, "str_to_int only guards against None and calls re.sub on non-string input."),
    ("youtube-dl", 13): (
        "urljoin mangles absolute URLs with non-HTTP schemes. `urljoin('http://foo.de/a/b/c.txt', 'rtmp://foo.de')` "
        "should return 'rtmp://foo.de' unchanged (as it does for http:// and https:// URLs), and "
        "`urljoin(None, 'rtmp://foo.de')` should also return 'rtmp://foo.de'.",
        "easy", "regex", None, "urljoin only recognises http(s) or protocol-relative URLs as absolute."),
    ("youtube-dl", 17): (
        "cli_bool_option fails when the option is not present in params: "
        "`cli_bool_option({}, '--check-certificate', 'nocheckcertificate', 'false', 'true', '=')` raises "
        "AssertionError. When the parameter is unset it should return an empty list (no CLI argument).",
        "easy", "missing_guard", None, "cli_bool_option asserts the parameter is a bool without handling None (missing)."),
    ("youtube-dl", 19): (
        "Output filenames expand environment variables that appear in video metadata. With outtmpl "
        "'Hello %(title1)s' and a title of '$PATH', YoutubeDL.prepare_filename produces 'Hello ' followed by the "
        "contents of $PATH instead of the literal 'Hello $PATH' (similarly '%PATH%'). Also, outtmpl '%%' should "
        "produce '%' and '%%%%' should produce '%%'.",
        "hard", "logic", ["youtube_dl/YoutubeDL.py"], "prepare_filename calls expand_path after template substitution, so metadata values get env-expanded."),
    ("youtube-dl", 20): (
        "get_element_by_attribute misses elements that contain a value-less (boolean) attribute: "
        "for `<div itemprop=\"author\" itemscope>foo</div>`, `get_element_by_attribute('itemprop', 'author', html)` "
        "returns None instead of 'foo'.",
        "medium", "regex", None, "The attribute regex in get_elements_by_attribute requires every attribute to have a value."),
    ("youtube-dl", 28): (
        "unescapeHTML crashes on out-of-range numeric character references: `unescapeHTML('&#2013266066;')` raises "
        "ValueError instead of leaving the unknown entity as is ('&#2013266066;').",
        "easy", "error_handling", None, "_htmlentity_transform calls chr() on numeric entities without handling out-of-range values."),
    ("youtube-dl", 31): (
        "parse_duration fails on several human readable durations: `parse_duration('3 min')` should be 180, "
        "`parse_duration('2.5 hours')` should be 9000 and `parse_duration('5 s')` should be 5, but these do not "
        "return the expected values.",
        "medium", "regex", ["youtube_dl/utils.py"], "parse_duration's regex lacks forms for minutes-only, fractional hours and spaced units."),
    ("youtube-dl", 32): (
        "strip_jsonp cannot handle JSONP callbacks followed by blank lines and a trailing JavaScript comment: "
        "for 'parseMetadata({\"STATUS\":\"OK\"})\\n\\n\\n//epc' the result is not valid JSON "
        "(json.loads should give {'STATUS': 'OK'}).",
        "medium", "regex", ["youtube_dl/utils.py"], "strip_jsonp's regex does not allow trailing whitespace/newlines and // comments after the callback."),
    ("youtube-dl", 33): (
        "parse_iso8601 returns the wrong result for timestamps with fractional seconds: "
        "`parse_iso8601('2014-03-23T22:04:26.1234Z')` should be 1395612266.",
        "medium", "regex", ["youtube_dl/utils.py"], "parse_iso8601's timezone regex does not account for fractional seconds before 'Z'/offset."),
    ("youtube-dl", 43): (
        "url_basename returns an empty string for URLs with several path components: "
        "`url_basename('http://media.w3.org/2010/05/sintel/trailer.mp4')` should return 'trailer.mp4'.",
        "easy", "regex", None, "url_basename's regex allows at most one intermediate path segment."),
    ("tqdm", 3): (
        "Calling bool() on a tqdm progress bar that wraps a generator raises "
        "\"TypeError: object of type 'generator' has no len()\", e.g. `bool(tqdm(x for x in [1, 2, 3]))`. "
        "Truthiness should not require len(): tqdm(total=10) should be truthy, tqdm(total=0) and tqdm([]) falsy, "
        "and a generator-backed bar truthy.",
        "medium", "missing_method", None, "tqdm defines __len__ but no __bool__, so truth testing falls back to len() of the iterable."),
    ("tqdm", 9): (
        "Two problems with tqdm: (1) with unit_scale=True the SI-formatted numbers are rendered with the wrong "
        "precision at unit boundaries, e.g. format_meter(1, 9999, 1, unit_scale=True) should contain '10.0K ' and "
        "format_meter(1, 99999, 1, unit_scale=True) should contain '100K '; (2) len() of a tqdm created with a "
        "total but without an iterable fails instead of returning the total.",
        "hard", "numeric", ["tqdm/_tqdm.py"], "format_sizeof compares against 1000/100/10 before rounding; __len__ ignores total when iterable is None."),
}

def info(project, n):
    d = BIP / project / "bugs" / str(n)
    meta = dict(re.findall(r'(\w+)\s*=\s*"([^"]*)"', (d / "bug.info").read_text()))
    cmd = (d / "run_test.sh").read_text()
    targets = []
    for tok in re.findall(r"(?:unittest -q|pytest)\s+([^\s]+)", cmd):
        if "::" in tok:
            targets.append(tok)
        else:  # dotted unittest id -> pytest node id
            parts = tok.split(".")
            mod_end = next(i for i, p in enumerate(parts) if p[:1].isupper())
            targets.append("/".join(parts[:mod_end]) + ".py::" + "::".join(parts[mod_end:]))
    return meta, targets


def main():
    cases, gts = [], []
    for (project, n), (report, diff, cat, fault_files, rc) in BUGSINPY.items():
        meta, targets = info(project, n)
        cid = f"{project}-{n}"
        test_files = meta["test_file"].split(";")
        reg = test_files[:1]
        cases.append(dict(case_id=cid, source="bugsinpy", project=project, bug_report=report,
                          regression_targets=reg, env=TQDM_ENV if project == "tqdm" else YT_ENV,
                          split="dev", difficulty=diff, category=cat))
        gts.append(dict(case_id=cid, buggy_commit=meta["buggy_commit_id"], fixed_commit=meta["fixed_commit_id"],
                        gt_test_files=test_files, gt_targets=targets, root_cause=rc, fault_files=fault_files))
    for proj_dir in sorted((ROOT / "benchmarks" / "constructed").iterdir()):
        bugs = json.loads((proj_dir / "bugs" / "bugs.json").read_text())
        for cid, b in bugs.items():
            gt_file = f"benchmarks/constructed/{proj_dir.name}/gt_tests/test_gt_{cid.replace('-', '_')}.py"
            cases.append(dict(case_id=cid, source="constructed", project=proj_dir.name, bug_report=b["bug_report"],
                              regression_targets=["tests"], env={"python_image": "python:3.12-slim", "pip_packages": [], "pythonpath": ["."]},
                              split="dev", difficulty=b["difficulty"], category=b["category"]))
            gts.append(dict(case_id=cid, bug_edits=b["edits"], introduce=b["introduce"], commit_message=b.get("commit_message"),
                            gt_test_files=[gt_file], gt_targets=[f"_gt/{Path(gt_file).name}"], root_cause=b["root_cause"]))
    # stratified split: 15 dev / 10 held-out
    rng = random.Random(SEED)
    for source, n_heldout in (("bugsinpy", 6), ("constructed", 4)):
        ids = sorted(c["case_id"] for c in cases if c["source"] == source)
        held = set(rng.sample(ids, n_heldout))
        for c in cases:
            if c["case_id"] in held:
                c["split"] = "heldout"
    cases.sort(key=lambda c: c["case_id"])
    gts.sort(key=lambda g: g["case_id"])
    (ROOT / "benchmarks" / "cases.json").write_text(json.dumps(cases, indent=1))
    (ROOT / "benchmarks" / "ground_truth.json").write_text(json.dumps(gts, indent=1))
    print(f"{len(cases)} cases: dev={sum(c['split']=='dev' for c in cases)} heldout={sum(c['split']=='heldout' for c in cases)}")
    for c in cases:
        print(f"  {c['case_id']:<16} {c['split']:<8} {c['source']:<12} {c['difficulty']:<7} {c['category']}")


if __name__ == "__main__":
    main()
