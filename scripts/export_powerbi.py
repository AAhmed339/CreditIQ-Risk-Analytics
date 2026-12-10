"""Export the star schema and model scores as CSV files for Power BI.

    python scripts/export_powerbi.py

Writes dashboards/powerbi/data/*.csv. Requires scripts/run_pipeline.py to have run.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from creditiq.config import PATHS  # noqa: E402
from creditiq.features import engineer  # noqa: E402
from creditiq.modeling import assign_tier  # noqa: E402
from creditiq.scoring import load_model  # noqa: E402

OUT = ROOT / "dashboards" / "powerbi" / "data"
TABLES = ["dim_client", "dim_education", "dim_marriage", "dim_month", "fact_account", "fact_statement"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(f"file:{PATHS.database}?mode=ro", uri=True) as con:
        for table in TABLES:
            pd.read_sql_query(f"SELECT * FROM {table}", con).to_csv(OUT / f"{table}.csv", index=False)  # noqa: S608

    # Scores for every account. Note: most of these rows were in the training set,
    # so they are for portfolio monitoring visuals, not for measuring accuracy.
    artifact = load_model()
    frame = engineer(pd.read_csv(PATHS.clean_file))
    proba = artifact["pipeline"].predict_proba(frame)[:, 1]
    pd.DataFrame({
        "client_id": frame["client_id"],
        "predicted_pd": proba.round(5),
        "risk_tier": assign_tier(proba),
        "flagged": (proba >= artifact["threshold"]).astype(int),
    }).to_csv(OUT / "fact_score.csv", index=False)
    print(f"Wrote {len(TABLES) + 1} files to {OUT}")


if __name__ == "__main__":
    main()
