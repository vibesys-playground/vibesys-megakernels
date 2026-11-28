"""Grade one baseline config on one case with the trusted Neuron evaluator; print one JSON line.

    python evaluate.py CASE CONFIG [--reps 20] [--trials 3] [--warmup 2]

Runs inside the MegaBench Neuron image with the harness on PYTHONPATH (as `megabench evaluate`
does when grading), on the cores in NEURON_RT_VISIBLE_CORES. Same trials, warm-up and reps as
the campaign's grading; the eager baseline's own timing is skipped (the campaign's grades
already have it) unless CONFIG is ``eager``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("config")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()

    sys.path.insert(0, str(HERE))
    from submission import CONFIGS  # noqa: E402

    if args.config not in CONFIGS:
        parser.error(f"unknown config {args.config}; one of {', '.join(CONFIGS)}")
    os.environ["MB_COMPILE_CONFIG"] = args.config

    from megabench.cases import select_cases
    from megabench.harness.runner import evaluate_case

    case = select_cases("all", [args.case])[0]
    start = time.time()
    result = evaluate_case(case, HERE / "submission.py", device="neuron", trials=args.trials,
                           warmup=args.warmup, reps=args.reps,
                           neuron_baseline=args.config == "eager")
    result["baseline_config"] = args.config
    result["neuron_cc_flags"] = (CONFIGS[args.config] or {}).get("flags")
    result["wall_seconds"] = round(time.time() - start, 1)
    print(json.dumps(result, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
