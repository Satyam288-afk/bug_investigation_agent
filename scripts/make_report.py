"""Aggregate an experiment: metrics.json, results.csv/json, comparison.md, failure analysis, figures.

  python scripts/make_report.py experiments/dev_v1
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.evaluation.failure_analysis import failure_table  # noqa: E402
from app.evaluation.metrics import paired_comparison, system_metrics  # noqa: E402

LABEL = {"single_llm": "A: Single LLM", "investigation_agent": "B: Investigation agent", "proofdriven": "ProofDriven"}
CSV_COLS = ["case_id", "split", "source", "difficulty", "system", "status", "asserted", "correct", "file_correct",
            "llm_confidence", "confident", "any_hypothesis_correct", "n_tests", "n_reproduced", "n_patches",
            "n_patches_validated", "cost_usd", "latency_s", "input_tokens", "output_tokens", "failure_category", "error"]


def fmt_rate(m) -> str:
    if not m or m.get("rate") is None:
        return "n/a"
    lo, hi = m["ci95"]
    return f"{m['rate']:.0%} ({m['k']}/{m['n']}; 95% CI {lo:.0%}-{hi:.0%})"


def main(exp_dir: Path) -> int:
    rows = [json.loads(l) for l in (exp_dir / "rows.jsonl").read_text().splitlines() if l.strip()]
    smoke = exp_dir.name.startswith("smoke")
    thr = get_settings().confident_threshold
    systems = [s for s in LABEL if any(r["system"] == s for r in rows)]
    by_sys = {s: sorted([r for r in rows if r["system"] == s], key=lambda r: r["case_id"]) for s in systems}
    metrics = {s: system_metrics(by_sys[s], thr) for s in systems}
    for s in systems:
        metrics[s]["failure_categories"] = dict(failure_table(by_sys[s], s))
    comparisons = {}
    if "proofdriven" in by_sys:
        for other in ("investigation_agent", "single_llm"):
            if other in by_sys:
                cw = lambda rs: [{**r, "cw": r["asserted"] and r["confident"] and not r["correct"]} for r in rs]
                comparisons[f"proofdriven_vs_{other}"] = {
                    "confidently_wrong": paired_comparison(cw(by_sys["proofdriven"]), cw(by_sys[other]), "cw"),
                    "correct": paired_comparison(by_sys["proofdriven"], by_sys[other], "correct"),
                }
    (exp_dir / "metrics.json").write_text(json.dumps({"smoke_test": smoke, "metrics": metrics, "paired": comparisons}, indent=1))
    (exp_dir / "results.json").write_text(json.dumps(rows, indent=1, default=str))
    with (exp_dir / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # ---------------- markdown
    L = [f"# Experiment `{exp_dir.name}`", ""]
    if smoke:
        L += ["> **HARNESS SMOKE TEST — NOT MODEL RESULTS.** Produced by a non-LLM heuristic responder to check the "
              "pipeline end-to-end. Do not cite these numbers.", ""]
    cfg = exp_dir / "config.json"
    if cfg.exists():
        c = json.loads(cfg.read_text())
        L += [f"Model: `{c.get('model')}` (effort {c.get('effort')}); confident threshold {c.get('confident_threshold')}; "
              f"budgets {c.get('budgets')}", ""]
    splits = Counter(r["split"] for r in by_sys[systems[0]]) if systems else {}
    L += [f"Cases: {dict(splits)}", "", "## Main results", "",
          "| Metric | " + " | ".join(LABEL[s] for s in systems) + " |", "|---|" + "---|" * len(systems)]
    for key, name in [("root_cause_accuracy", "Root-cause accuracy (asserted & correct / N)"),
                      ("confidently_wrong_rate", f"Confidently wrong rate (conf ≥ {thr} or PROVEN, wrong / N)"),
                      ("precision_of_asserted", "Precision of asserted diagnoses"),
                      ("asserted_rate", "Asserted a diagnosis"),
                      ("false_proof_rate", "False-proof rate (PROVEN & wrong / PROVEN)"),
                      ("proof_coverage", "Proof coverage (PROVEN / N)"),
                      ("any_hypothesis_correct", "Any hypothesis correct (localisation recall)"),
                      ("test_reproduction_rate", "Test reproduction rate (per generated test)"),
                      ("gt_consistent_reproduction_rate", "Reproducing tests that also pass on the hidden real fix (per generated test)"),
                      ("fix_validation_rate", "Fix validation rate (per candidate patch)"),
                      ("file_level_accuracy", "File-level accuracy")]:
        L.append(f"| {name} | " + " | ".join(fmt_rate(metrics[s].get(key)) for s in systems) + " |")
    for key, name, f in [("cost_usd", "Cost per bug (USD, mean / median)", "{:.3f}"), ("latency_s", "Latency (s, mean / median)", "{:.0f}"),
                         ("input_tokens", "Input tokens (mean)", "{:.0f}"), ("output_tokens", "Output tokens (mean)", "{:.0f}")]:
        cells = []
        for s in systems:
            m = metrics[s][key]
            cells.append("n/a" if m["mean"] is None else (f.format(m["mean"]) + (" / " + f.format(m["median"]) if "mean /" in name else "")))
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    if comparisons:
        L += ["", "## Paired comparisons (same cases)", "",
              "| Comparison | Outcome | ProofDriven-only | Other-only | Mean diff (95% bootstrap CI) | Exact McNemar p |", "|---|---|---|---|---|---|"]
        for k, v in comparisons.items():
            for outcome, c in v.items():
                L.append(f"| {k} | {outcome} | {c['a_only']} | {c['b_only']} | {c['mean_diff_a_minus_b']:+.2f} "
                         f"({c['bootstrap_ci95'][0]:+.2f}, {c['bootstrap_ci95'][1]:+.2f}) | {c['mcnemar_exact_p']:.3f} |")
        L += ["", "With n ≤ 25 cases, only large effects can be distinguished from noise; p-values are reported for "
              "transparency, not as evidence of significance. Wilson intervals are shown for every proportion."]
    L += ["", "## Failure analysis", ""]
    cats = sorted({c for s in systems for c in metrics[s]["failure_categories"]})
    L += ["| Category | " + " | ".join(LABEL[s] for s in systems) + " |", "|---|" + "---|" * len(systems)]
    for c in cats:
        L.append(f"| {c} | " + " | ".join(str(metrics[s]["failure_categories"].get(c, 0)) for s in systems) + " |")
    L += ["", "## Per-case results", "", "| Case | Split | " + " | ".join(LABEL[s] for s in systems) + " |", "|---|---|" + "---|" * len(systems)]
    for cid in sorted({r["case_id"] for r in rows}):
        cells = []
        for s in systems:
            r = next((x for x in by_sys[s] if x["case_id"] == cid), None)
            if r is None:
                cells.append("—")
                continue
            mark = "✓" if r["correct"] else ("✗" if r["asserted"] else "∅")
            conf = f" c={r['llm_confidence']:.2f}" if r.get("llm_confidence") is not None and s != "proofdriven" else ""
            st = f" {r['status']}" if s == "proofdriven" else ""
            cells.append(f"{mark}{st}{conf} [{r['failure_category']}]")
        split = next(r["split"] for r in rows if r["case_id"] == cid)
        L.append(f"| {cid} | {split} | " + " | ".join(cells) + " |")
    L += ["", "Legend: ✓ asserted & correct, ✗ asserted & wrong, ∅ no diagnosis asserted (ProofDriven abstains unless PROVEN)."]
    (exp_dir / "comparison.md").write_text("\n".join(L) + "\n")

    # ---------------- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        keys = [("root_cause_accuracy", "Root-cause accuracy"), ("confidently_wrong_rate", "Confidently wrong"),
                ("false_proof_rate", "False-proof rate")]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        colors = {"single_llm": "#8c8c8c", "investigation_agent": "#5b7db1", "proofdriven": "#2a9d6f"}
        for ax, (k, title) in zip(axes, keys):
            xs, ys, err_lo, err_hi, cs = [], [], [], [], []
            for s in systems:
                m = metrics[s].get(k)
                if not m or m.get("rate") is None:
                    continue
                xs.append(LABEL[s].split(":")[0])
                ys.append(m["rate"])
                err_lo.append(m["rate"] - m["ci95"][0])
                err_hi.append(m["ci95"][1] - m["rate"])
                cs.append(colors[s])
            ax.bar(xs, ys, yerr=[err_lo, err_hi], color=cs, capsize=4)
            ax.set_ylim(0, 1)
            ax.set_title(title)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(("SMOKE TEST — NOT MODEL RESULTS   " if smoke else "") + f"{exp_dir.name}: proportions with Wilson 95% CIs")
        fig.tight_layout()
        fig.savefig(exp_dir / "accuracy_false_proof.png", dpi=150)
        plt.close(fig)
    except Exception as e:  # figures are optional
        print(f"figure generation failed: {e}", file=sys.stderr)
    print((exp_dir / "comparison.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
