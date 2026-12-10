"""Builds the SQLite star schema from the cleaned frame and runs named SQL queries."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

from .config import PATHS, TARGET
from .data import BILL_COLS, EDUCATION_LABELS, MARRIAGE_LABELS, PAY_AMT_COLS, PAY_STATUS_COLS
from .logging_utils import get_logger

log = get_logger(__name__)

# Source columns run Sep -> Apr; month_key runs Apr (1) -> Sep (6).
_MONTHS = [(6, "2005-09-01", "Sep-2005"), (5, "2005-08-01", "Aug-2005"), (4, "2005-07-01", "Jul-2005"),
           (3, "2005-06-01", "Jun-2005"), (2, "2005-05-01", "May-2005"), (1, "2005-04-01", "Apr-2005")]


def _statement_long(df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for (key, _, _), status, bill, pay in zip(_MONTHS, PAY_STATUS_COLS, BILL_COLS, PAY_AMT_COLS):
        frames.append(pd.DataFrame({
            "client_id": df["client_id"],
            "month_key": key,
            "pay_status": df[status],
            "bill_amt": df[bill].astype(float),
            "pay_amt": df[pay].astype(float),
        }))
    return pd.concat(frames, ignore_index=True)


def build_database(df: pd.DataFrame, db_path: Path = PATHS.database, sql_dir: Path = PATHS.sql_dir) -> Path:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con:
        con.executescript((sql_dir / "01_schema.sql").read_text())
        con.executemany("INSERT INTO dim_education VALUES (?, ?)", EDUCATION_LABELS.items())
        con.executemany("INSERT INTO dim_marriage VALUES (?, ?)", MARRIAGE_LABELS.items())
        con.executemany("INSERT INTO dim_month VALUES (?, ?, ?)", _MONTHS)
        clients = df[["client_id", "sex_label", "education", "marriage", "age", "age_band"]]
        con.executemany("INSERT INTO dim_client VALUES (?, ?, ?, ?, ?, ?)", clients.itertuples(index=False))
        con.executemany(
            "INSERT INTO fact_account VALUES (?, ?, ?)",
            df[["client_id", "limit_bal", TARGET]].itertuples(index=False),
        )
        con.executemany("INSERT INTO fact_statement VALUES (?, ?, ?, ?, ?)",
                        _statement_long(df).itertuples(index=False))
        con.executescript((sql_dir / "02_views.sql").read_text())
        con.execute("ANALYZE")
    log.info("Built %s", db_path)
    return db_path


def load_named_queries(path: Path = PATHS.sql_dir / "03_analysis.sql") -> dict[str, str]:
    text = path.read_text()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.MULTILINE)
    return {name: body.strip().rstrip(";") for name, body in zip(parts[1::2], parts[2::2])}


def run_query(sql: str, db_path: Path = PATHS.database) -> pd.DataFrame:
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as con:
        return pd.read_sql_query(sql, con)
