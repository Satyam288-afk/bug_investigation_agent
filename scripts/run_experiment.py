"""Run the benchmark comparison.

  python scripts/run_experiment.py --split dev --name dev_v1
  python scripts/run_experiment.py --split heldout --name heldout_v1      # only after prompts are frozen
  python scripts/run_experiment.py --split dev --name smoke --smoke        # harness check, NO LLM

Requires Docker and (except --smoke) Anthropic API credentials.
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import PROJECT_ROOT, get_settings  # noqa: E402
from app.evaluation.experiment import SYSTEMS, ExperimentRunner, select_cases  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--name", required=True)
    ap.add_argument("--systems", nargs="*", default=list(SYSTEMS), choices=list(SYSTEMS))
    ap.add_argument("--smoke", action="store_true", help="use the non-LLM heuristic responder (harness check only)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    name = args.name
    if args.smoke:
        from app.evaluation.smoke import smoke_client
        factory = smoke_client
        name = name if name.startswith("smoke") else f"smoke_{name}"
    else:
        from app.llm.client import make_client
        factory = make_client
        if args.split == "heldout":
            print("Running the HELD-OUT split. Prompts/thresholds must be frozen (see docs/PREREGISTRATION.md).", file=sys.stderr)
    out = PROJECT_ROOT / "experiments" / name
    cases = select_cases(args.split, args.cases)
    print(f"{len(cases)} cases -> {out}", file=sys.stderr)
    ExperimentRunner(out, factory, get_settings(), tuple(args.systems)).run(cases)
    return 0


if __name__ == "__main__":
    sys.exit(main())
