"""Model training, tuning, threshold selection and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import RANDOM_STATE, RISK_TIERS, TARGET
from .features import feature_sets
from .logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class Split:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def split_data(df: pd.DataFrame) -> Split:
    """60/20/20 stratified split. The dataset is a single cross-section (one
    outcome month), so a temporal split is not applicable."""
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=RANDOM_STATE
    )
    return Split(X_train, X_val, X_test, y_train, y_val, y_test)


def _preprocessor(numeric: list[str], categorical: list[str], scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    transformers = [("num", num, numeric)]
    if categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


@dataclass
class Candidate:
    name: str
    pipeline: Pipeline
    search_space: dict = field(default_factory=dict)
    n_iter: int = 0


def candidates(include_protected: bool) -> list[Candidate]:
    numeric, categorical = feature_sets(include_protected)
    return [
        Candidate("Baseline (prior)", Pipeline([
            ("prep", _preprocessor(numeric, categorical, scale=False)),
            ("clf", DummyClassifier(strategy="prior")),
        ])),
        Candidate("Logistic Regression", Pipeline([
            ("prep", _preprocessor(numeric, categorical, scale=True)),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]), {"clf__C": loguniform(1e-3, 10)}, 12),
        Candidate("Random Forest", Pipeline([
            ("prep", _preprocessor(numeric, categorical, scale=False)),
            ("clf", RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE)),
        ]), {
            "clf__n_estimators": randint(200, 500),
            "clf__max_depth": randint(4, 14),
            "clf__min_samples_leaf": randint(5, 60),
            "clf__max_features": uniform(0.2, 0.5),
        }, 12),
        Candidate("XGBoost", Pipeline([
            ("prep", _preprocessor(numeric, categorical, scale=False)),
            ("clf", XGBClassifier(
                tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE,
            )),
        ]), {
            "clf__n_estimators": randint(200, 700),
            "clf__learning_rate": loguniform(0.01, 0.15),
            "clf__max_depth": randint(2, 7),
            "clf__min_child_weight": randint(1, 20),
            "clf__subsample": uniform(0.6, 0.4),
            "clf__colsample_bytree": uniform(0.5, 0.5),
            "clf__reg_lambda": loguniform(0.1, 20),
        }, 25),
    ]


def tune(candidate: Candidate, X: pd.DataFrame, y: pd.Series) -> tuple[Pipeline, dict, float]:
    """Randomised search with 5-fold CV on the training set only, scored on PR-AUC
    because the positive class is the minority (~22%)."""
    if not candidate.search_space:
        fitted = candidate.pipeline.fit(X, y)
        return fitted, {}, float("nan")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        candidate.pipeline, candidate.search_space, n_iter=candidate.n_iter, scoring="average_precision",
        cv=cv, random_state=RANDOM_STATE, n_jobs=1, refit=True,
    )
    search.fit(X, y)
    log.info("%s best CV PR-AUC %.4f", candidate.name, search.best_score_)
    params = {k: v.item() if isinstance(v, np.generic) else v for k, v in search.best_params_.items()}
    return search.best_estimator_, params, float(search.best_score_)


def best_f1_threshold(y_true: pd.Series, proba: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y_true: pd.Series, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def ks_statistic(y_true: pd.Series, proba: np.ndarray) -> float:
    """Kolmogorov-Smirnov separation, a standard credit-scoring metric."""
    from scipy.stats import ks_2samp

    y = np.asarray(y_true)
    return float(ks_2samp(proba[y == 1], proba[y == 0]).statistic)


def assign_tier(pd_values: np.ndarray | float) -> np.ndarray:
    values = np.atleast_1d(np.asarray(pd_values, dtype=float))
    if np.any((values < 0) | (values > 1)):
        raise ValueError("probabilities must be within [0, 1]")
    bounds = [b for _, b in RISK_TIERS]
    labels = np.array([n for n, _ in RISK_TIERS])
    return labels[np.searchsorted(bounds, values, side="right")]


def tier_summary(y_true: pd.Series, proba: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"tier": assign_tier(proba), "default": np.asarray(y_true), "pd": proba})
    order = [n for n, _ in RISK_TIERS]
    out = frame.groupby("tier").agg(clients=("default", "size"), observed_default_rate=("default", "mean"),
                                    mean_predicted_pd=("pd", "mean")).reindex(order).dropna().reset_index()
    out["share_of_clients"] = out["clients"] / out["clients"].sum()
    return out
