"""
Run the business questions in queries.sql and save the results.

Each statement is executed in order, printed as a labelled table, and written
to outputs/sql_results.txt so the findings survive as a portfolio artifact.

Run:  python src/sql_analysis.py   (after build_database.py)
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
DB_PATH = DATA_DIR / "platform.db"
SQL_PATH = Path(__file__).resolve().parent / "queries.sql"

TITLES = {
    1: "Q1: Acquisition quality by channel",
    2: "Q2: Signup cohorts by month",
    3: "Q3: Deposit concentration by province",
    4: "Q4: Experiment population sanity check",
    5: "Q5: Fraud rate and exposed dollars by transaction type",
    6: "Q6: Fraud concentration by account tenure",
    7: "Q7: Round-ups adoption and the naive deposit gap",
}


def split_statements(sql_text: str) -> list[str]:
    """Strip comment lines first, then split on ';'.

    Comments are removed before splitting because a '--' comment can contain a
    semicolon, which would otherwise cut a statement in half.
    """
    stripped = "\n".join(
        line for line in sql_text.splitlines() if not line.strip().startswith("--")
    )
    return [chunk.strip() for chunk in stripped.split(";") if chunk.strip()]


def main() -> None:
    if not DB_PATH.exists():
        raise SystemExit("data/platform.db not found. Run src/build_database.py first.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    statements = split_statements(SQL_PATH.read_text())

    lines: list[str] = ["SQL analysis results", "=" * 70, ""]
    with sqlite3.connect(DB_PATH) as conn:
        for i, statement in enumerate(statements, start=1):
            title = TITLES.get(i, f"Q{i}")
            frame = pd.read_sql_query(statement, conn)
            rendered = frame.to_string(index=False)
            print(f"\n{title}\n{'-' * len(title)}\n{rendered}")
            lines += [title, "-" * len(title), rendered, ""]

    (OUT_DIR / "sql_results.txt").write_text("\n".join(lines))
    print(f"\nSaved {len(statements)} query results to outputs/sql_results.txt")


if __name__ == "__main__":
    main()
