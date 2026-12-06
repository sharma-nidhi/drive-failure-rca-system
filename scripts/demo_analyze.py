#!/usr/bin/env python3
"""Demo wrapper for cross-model evaluation analysis.

    python scripts/demo_analyze.py

Reads eval/results/per_case_results.csv, prints the cross-model report
to stdout, and writes:
    eval/results/analysis.json
    eval/results/analysis_summary.csv   (flat per prompt x model x version rows)

The lower-level API remains eval/analyze.py.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.analyze import write_analysis


def run() -> int:
    results_dir = ROOT / "eval" / "results"
    try:
        output = write_analysis(results_dir)
    except ValueError as exc:
        print(exc)
        return 1
    print(output["report"])
    for name in ("analysis.json", "analysis_summary.csv"):
        print(f"Saved: {results_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
