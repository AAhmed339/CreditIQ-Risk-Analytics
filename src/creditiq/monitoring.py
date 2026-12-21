"""Population stability monitoring for the PD model.

The Population Stability Index (PSI) compares the distribution of a variable in a
new batch of accounts with its distribution in the development (training) sample.
It is the standard first check before trusting a credit score on new data:

    PSI = sum_i (actual_i - expected_i) * ln(actual_i / expected_i)

Bins are taken from the quantiles of the reference sample, so each reference bin
holds about the same share of accounts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PSI_STABLE = 0.10
PSI_SIGNIFICANT = 0.25
_EPS = 1e-6


def _bin_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:  # constant reference: a single bin
        return np.array([-np.inf, np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def _shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(values, bins=edges)
    return np.clip(counts / max(len(values), 1), _EPS, None)


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index of ``current`` against ``reference``."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if ref.size == 0 or cur.size == 0:
        raise ValueError("Both samples must contain at least one non-missing value.")
    if bins < 2:
        raise ValueError("bins must be at least 2.")
    edges = _bin_edges(ref, bins)
    expected, actual = _shares(ref, edges), _shares(cur, edges)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def interpret(value: float) -> str:
    """Conventional reading of a PSI value."""
    if value < PSI_STABLE:
        return "stable"
    if value < PSI_SIGNIFICANT:
        return "moderate shift"
    return "significant shift"


def stability_table(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str],
                    bins: int = 10) -> pd.DataFrame:
    """PSI for each column (the characteristic stability index), sorted worst first."""
    missing = [c for c in columns if c not in reference or c not in current]
    if missing:
        raise KeyError(f"Columns missing from one of the samples: {missing}")
    rows = []
    for col in columns:
        value = psi(reference[col], current[col], bins=bins)
        rows.append({"feature": col, "psi": round(value, 4), "status": interpret(value)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)
