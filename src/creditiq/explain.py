"""SHAP explanations for the tree-based production model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def transformed(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    prep = pipeline.named_steps["prep"]
    return pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out(), index=X.index)


def shap_values(pipeline: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame, float]:
    """Returns (values in log-odds, transformed features, base value)."""
    Xt = transformed(pipeline, X)
    explainer = shap.TreeExplainer(pipeline.named_steps["clf"])
    values = explainer.shap_values(Xt)
    if isinstance(values, list):  # older SHAP returns one array per class
        values = values[1]
    base = explainer.expected_value
    base = float(np.atleast_1d(base)[-1])
    return np.asarray(values), Xt, base


def top_drivers(values: np.ndarray, Xt: pd.DataFrame, k: int = 6) -> pd.DataFrame:
    row = values[0]
    order = np.argsort(-np.abs(row))[:k]
    return pd.DataFrame({
        "feature": Xt.columns[order],
        "value": Xt.iloc[0, order].to_numpy(),
        "shap_log_odds": row[order],
    })
