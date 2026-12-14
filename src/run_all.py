"""
Run the whole pipeline end to end.

Run:  python src/run_all.py
"""

from __future__ import annotations

import time

import build_database
import causal_analysis
import experiment_analysis
import generate_data
import risk_model
import sql_analysis

STEPS = [
    ("Generate synthetic data", generate_data.main),
    ("Build SQLite warehouse", build_database.main),
    ("SQL business questions", sql_analysis.main),
    ("Experiment analysis", experiment_analysis.main),
    ("Causal analysis", causal_analysis.main),
    ("Fraud risk model", risk_model.main),
]


def main() -> None:
    start = time.time()
    for i, (label, step) in enumerate(STEPS, start=1):
        print(f"\n{'=' * 70}\n[{i}/{len(STEPS)}] {label}\n{'=' * 70}")
        step()
    print(f"\nPipeline complete in {time.time() - start:.1f}s. See outputs/.")


if __name__ == "__main__":
    main()
