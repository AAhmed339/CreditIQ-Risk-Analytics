"""Behavioural features derived from the six-month statement history.

All inputs describe April-September 2005; the target is October 2005, so none of
these features can leak the outcome.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PROTECTED_ATTRIBUTES
from .data import BILL_COLS, PAY_AMT_COLS, PAY_STATUS_COLS

BASE_NUMERIC = ["limit_bal", "age", *PAY_STATUS_COLS, *BILL_COLS, *PAY_AMT_COLS]
BASE_CATEGORICAL = ["sex", "education", "marriage"]
ENGINEERED = [
    "utilization_latest",
    "utilization_avg",
    "payment_ratio_avg",
    "months_delayed",
    "max_delay",
    "bill_trend",
    "zero_payment_months",
]


def _safe_ratio(num: pd.Series | np.ndarray, den: pd.Series | np.ndarray) -> np.ndarray:
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    bills = out[BILL_COLS].to_numpy(dtype=float)
    pays = out[PAY_AMT_COLS].to_numpy(dtype=float)
    status = out[PAY_STATUS_COLS].to_numpy(dtype=float)
    limit = out["limit_bal"].to_numpy(dtype=float)

    out["utilization_latest"] = np.clip(bills[:, 0] / limit, -1, 5)
    out["utilization_avg"] = np.clip(bills.mean(axis=1) / limit, -1, 5)
    # Payment in month t settles the bill of month t+1 in the UCI layout.
    ratios = _safe_ratio(pays[:, :5], bills[:, 1:])
    out["payment_ratio_avg"] = np.clip(ratios, 0, 2).mean(axis=1)
    out["months_delayed"] = (status > 0).sum(axis=1)
    out["max_delay"] = np.clip(status, 0, None).max(axis=1)
    # Positive slope = balance growing towards the latest month.
    x = np.arange(6)[::-1].astype(float)
    xc = x - x.mean()
    out["bill_trend"] = ((bills - bills.mean(axis=1, keepdims=True)) * xc).sum(axis=1) / (xc**2).sum() / limit
    out["zero_payment_months"] = (pays == 0).sum(axis=1)
    return out


def feature_sets(include_protected: bool) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) column lists for a model variant."""
    numeric = [c for c in BASE_NUMERIC + ENGINEERED if include_protected or c not in PROTECTED_ATTRIBUTES]
    categorical = [c for c in BASE_CATEGORICAL if include_protected or c not in PROTECTED_ATTRIBUTES]
    return numeric, categorical
