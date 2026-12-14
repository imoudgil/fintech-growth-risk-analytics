"""
Load the generated CSVs into a local SQLite database.

Production data science at a fintech is SQL-first: the analyst pulls from a
warehouse, not from files on disk. This script gives the rest of the project
a queryable warehouse-like surface so the business questions in queries.sql
are answered the same way they would be against Snowflake or Redshift.

Run:  python src/build_database.py   (after generate_data.py)
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "platform.db"

TABLES = ["clients", "experiment", "rollout", "transactions"]

INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_txn_client ON transactions(client_id)",
    "CREATE INDEX IF NOT EXISTS idx_txn_fraud ON transactions(is_fraud)",
    "CREATE INDEX IF NOT EXISTS idx_exp_variant ON experiment(variant)",
    "CREATE INDEX IF NOT EXISTS idx_clients_channel ON clients(acquisition_channel)",
]


def main() -> None:
    missing = [t for t in TABLES if not (DATA_DIR / f"{t}.csv").exists()]
    if missing:
        raise SystemExit(
            f"Missing input CSVs: {missing}. Run src/generate_data.py first."
        )

    DB_PATH.unlink(missing_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        for table in TABLES:
            frame = pd.read_csv(DATA_DIR / f"{table}.csv")
            frame.to_sql(table, conn, index=False, if_exists="replace")
            print(f"  loaded {table:<14} {len(frame):>7,} rows")
        for statement in INDEXES:
            conn.execute(statement)

    print(f"Database ready at {DB_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
