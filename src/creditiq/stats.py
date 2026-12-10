"""Hypothesis tests used in the analytical report."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .config import TARGET


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (centre - half, centre + half)


def default_rate_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    g = df.groupby(by, observed=True)[TARGET].agg(clients="size", defaults="sum").reset_index()
    g["default_rate"] = g["defaults"] / g["clients"]
    ci = [wilson_interval(d, n) for d, n in zip(g["defaults"], g["clients"])]
    g["ci_low"], g["ci_high"] = zip(*ci)
    return g


def chi_square_association(df: pd.DataFrame, column: str) -> dict:
    table = pd.crosstab(df[column], df[TARGET])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return {"test": "chi-square", "variable": column, "chi2": float(chi2), "dof": int(dof),
            "p_value": float(p), "cramers_v": float(cramers_v)}


def mann_whitney(df: pd.DataFrame, column: str) -> dict:
    """Defaulters vs. non-defaulters. Rank-biserial r is the effect size."""
    a = df.loc[df[TARGET] == 1, column]
    b = df.loc[df[TARGET] == 0, column]
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    r = 1 - 2 * u / (len(a) * len(b))
    return {"test": "mann-whitney", "variable": column, "u": float(u), "p_value": float(p),
            "rank_biserial": float(-r), "median_default": float(a.median()), "median_non_default": float(b.median())}


def two_proportion_ztest(df: pd.DataFrame, column: str, group_a, group_b) -> dict:
    sub = df[df[column].isin([group_a, group_b])]
    counts = sub.groupby(column)[TARGET].agg(["sum", "size"])
    x1, n1 = counts.loc[group_a]
    x2, n2 = counts.loc[group_b]
    p1, p2 = x1 / n1, x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se
    p = 2 * stats.norm.sf(abs(z))
    se_diff = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return {"test": "two-proportion z", "variable": column, "group_a": str(group_a), "group_b": str(group_b),
            "rate_a": float(p1), "rate_b": float(p2), "diff": float(p1 - p2), "z": float(z), "p_value": float(p),
            "diff_ci95": [float(p1 - p2 - 1.96 * se_diff), float(p1 - p2 + 1.96 * se_diff)]}


def spearman_with_target(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for c in columns:
        rho, p = stats.spearmanr(df[c], df[TARGET])
        rows.append({"feature": c, "spearman_rho": rho, "p_value": p})
    return pd.DataFrame(rows).sort_values("spearman_rho", key=np.abs, ascending=False)
