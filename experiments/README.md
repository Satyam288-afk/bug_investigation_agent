# Experiments

Experiment outputs are written here by `scripts/run_experiment.py` and aggregated by
`scripts/make_report.py`. Each experiment produces `config.json`, `rows.jsonl`, `results.csv`,
`results.json`, `metrics.json`, `comparison.md` and `accuracy_false_proof.png`.

**Status: NOT RUN.** No LLM-backed experiment has been executed yet (no API credentials were
available while the system was built). Directories named `smoke_*` come from the non-LLM harness
check, are git-ignored and must not be cited as results.

Protocol: see [../docs/PREREGISTRATION.md](../docs/PREREGISTRATION.md). Run dev first, freeze
prompts, then run held-out once.
