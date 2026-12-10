from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from creditiq.config import TARGET  # noqa: E402
from creditiq.data import BILL_COLS, PAY_AMT_COLS, PAY_STATUS_COLS  # noqa: E402


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    """Small synthetic frame in the renamed raw schema, including the quirks
    found in the real file (undocumented codes, negative bills, a duplicate)."""
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame({
        "client_id": np.arange(1, n + 1),
        "limit_bal": rng.choice([10_000, 50_000, 200_000], n).astype(float),
        "sex": rng.choice([1, 2], n),
        "education": rng.choice([0, 1, 2, 3, 4, 5, 6], n),
        "marriage": rng.choice([0, 1, 2, 3], n),
        "age": rng.integers(21, 75, n),
        **{c: rng.integers(-2, 4, n) for c in PAY_STATUS_COLS},
        **{c: rng.integers(-500, 60_000, n) for c in BILL_COLS},
        **{c: rng.integers(0, 10_000, n) for c in PAY_AMT_COLS},
        TARGET: rng.choice([0, 1], n, p=[0.78, 0.22]),
    })
    dup = df.iloc[[0]].copy()
    dup["client_id"] = n + 1
    return pd.concat([df, dup], ignore_index=True)
