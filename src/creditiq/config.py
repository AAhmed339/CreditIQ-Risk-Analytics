"""Central configuration. Paths can be overridden with environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(os.getenv("CREDITIQ_ROOT", Path(__file__).resolve().parents[2]))


@dataclass(frozen=True)
class Paths:
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    models_dir: Path = PROJECT_ROOT / "models"
    reports_dir: Path = PROJECT_ROOT / "reports"
    figures_dir: Path = PROJECT_ROOT / "reports" / "figures"
    sql_dir: Path = PROJECT_ROOT / "sql"

    @property
    def raw_file(self) -> Path:
        return self.raw_dir / "default of credit card clients.xls"

    @property
    def clean_file(self) -> Path:
        return self.processed_dir / "credit_clean.csv.gz"

    @property
    def database(self) -> Path:
        return self.processed_dir / "creditiq.db"

    @property
    def model_file(self) -> Path:
        return self.models_dir / "pd_model.joblib"

    @property
    def metrics_file(self) -> Path:
        return self.reports_dir / "metrics.json"


PATHS = Paths()

DATASET_URL = os.getenv(
    "CREDITIQ_DATASET_URL",
    "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip",
)
RANDOM_STATE = 42
TARGET = "default_next_month"

# Probability-of-default bands used for the risk tiers. Upper bounds are exclusive.
RISK_TIERS: tuple[tuple[str, float], ...] = (
    ("Low", 0.10),
    ("Medium", 0.30),
    ("High", 0.50),
    ("Very High", 1.01),
)

# Attributes protected under most fair-lending rules. They are kept for auditing
# but excluded from the production model.
PROTECTED_ATTRIBUTES: tuple[str, ...] = ("sex", "marriage", "age")
