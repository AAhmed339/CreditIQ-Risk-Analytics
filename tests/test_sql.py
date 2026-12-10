import sqlite3

import pytest

from creditiq import data as d
from creditiq.config import PATHS, TARGET
from creditiq.database import build_database, load_named_queries, run_query


@pytest.fixture
def db(tmp_path, raw_frame):
    clean = d.add_labels(d.clean(raw_frame))
    return build_database(clean, db_path=tmp_path / "test.db", sql_dir=PATHS.sql_dir), clean


def test_every_named_query_runs(db):
    path, _ = db
    queries = load_named_queries()
    assert len(queries) >= 9
    for name, sql in queries.items():
        result = run_query(sql, db_path=path)
        # segment_lift keeps segments with >= 100 clients; the fixture is too small for any.
        assert name == "segment_lift" or not result.empty, name


def test_integrity_checks_pass(db):
    path, _ = db
    result = run_query(load_named_queries()["integrity_checks"], db_path=path)
    assert result["failures"].sum() == 0


def test_kpis_match_pandas(db):
    path, clean = db
    kpi = run_query(load_named_queries()["portfolio_kpis"], db_path=path).iloc[0]
    assert kpi["clients"] == len(clean)
    assert kpi["defaults"] == clean[TARGET].sum()
    assert kpi["default_rate"] == pytest.approx(clean[TARGET].mean(), abs=1e-4)


def test_collection_ratio_uses_previous_month(db):
    path, clean = db
    monthly = run_query("SELECT * FROM v_monthly_portfolio ORDER BY month_key", db_path=path)
    assert monthly.loc[0, "collection_ratio"] is None or monthly["collection_ratio"].isna().iloc[0]
    expected = clean["pay_amt_sep"].sum() / clean.loc[clean["bill_amt_aug"] > 0, "bill_amt_aug"].sum()
    assert monthly.iloc[-1]["collection_ratio"] == pytest.approx(expected, abs=1e-4)


def test_constraints_reject_bad_rows(db):
    path, _ = db
    with sqlite3.connect(path) as con, pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO fact_statement VALUES (1, 1, 0, 100.0, -5.0)")
