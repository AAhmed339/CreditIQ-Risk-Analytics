"""Group-level fairness diagnostics for a fitted classifier."""

from __future__ import annotations

import numpy as np
import pandas as pd


def group_metrics(groups: pd.Series, y_true: pd.Series, proba: np.ndarray, threshold: float) -> pd.DataFrame:
    pred = (proba >= threshold).astype(int)
    frame = pd.DataFrame({"group": np.asarray(groups), "y": np.asarray(y_true), "pred": pred, "pd": proba})
    rows = []
    for g, sub in frame.groupby("group", observed=True):
        pos, neg = sub[sub["y"] == 1], sub[sub["y"] == 0]
        rows.append({
            "group": g,
            "clients": len(sub),
            "observed_default_rate": sub["y"].mean(),
            "mean_predicted_pd": sub["pd"].mean(),
            "flag_rate": sub["pred"].mean(),
            "tpr": pos["pred"].mean() if len(pos) else np.nan,
            "fpr": neg["pred"].mean() if len(neg) else np.nan,
        })
    return pd.DataFrame(rows)


def disparity_summary(table: pd.DataFrame) -> dict:
    """Max-min gaps across groups. Ratio < 0.8 on flag rate is the usual
    'four-fifths' warning level."""
    return {
        "flag_rate_ratio": float(table["flag_rate"].min() / table["flag_rate"].max()),
        "tpr_gap": float(table["tpr"].max() - table["tpr"].min()),
        "fpr_gap": float(table["fpr"].max() - table["fpr"].min()),
        "calibration_gap": float((table["mean_predicted_pd"] - table["observed_default_rate"]).abs().max()),
    }
