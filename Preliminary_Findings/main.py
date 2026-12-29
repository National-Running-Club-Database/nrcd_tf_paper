"""CLI entrypoint for the preliminary_findings module.

Document-only early-stage snapshot; superseded by dedicated modules elsewhere.
No analysis scripts to run.

Usage:
  python main.py
  python main.py all
"""

from __future__ import annotations

import argparse
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parent

SUCCESSOR_MAP = {
    "nirca_nationals_strategy/": "../relays_findings/rq1b_nationals/, ../new_steeplechase_data/rq1b_nationals/",
    "number_of_events/": "../number_of_events_question/, ../causal_analysis/",
    "pairwise_events/": "../non_relays_findings/*_Events_Counting/, ../indoor_analysis/rq1a_best_event/",
    "indoor_outdoor_interplay/": "../indoor_analysis/indoor_outdoor_interplay/",
    "time_models/": "../time_models/, ../indoor_analysis/feature_importance_point_band_time_models/",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="preliminary_findings is document-only (superseded snapshot)."
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="all",
        choices=("all",),
        help="Accepted for orchestrator compatibility (default: all).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    build_parser().parse_args(argv)
    print("preliminary_findings is a document-only, early-stage snapshot module.")
    print("Its subfolders have been superseded by dedicated modules:\n")
    for subfolder, successor in SUCCESSOR_MAP.items():
        marker = "found" if (MODULE_ROOT / subfolder).exists() else "missing"
        print(f"  - {subfolder} ({marker}) -> see {successor}")
    print("\nSee README.md and summaryFindings.md for details.")


if __name__ == "__main__":
    main()
