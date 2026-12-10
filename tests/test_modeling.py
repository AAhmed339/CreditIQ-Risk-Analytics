import numpy as np
import pandas as pd
import pytest

from creditiq import fairness, stats
from creditiq.modeling import assign_tier, best_f1_threshold, evaluate, ks_statistic


@pytest.mark.parametrize("p, tier", [(0.0, "Low"), (0.0999, "Low"), (0.10, "Medium"), (0.29, "Medium"),
                                     (0.30, "High"), (0.5, "Very High"), (1.0, "Very High")])
def test_tier_boundaries(p, tier):
    assert assign_tier(p)[0] == tier


def test_tier_rejects_invalid_probability():
    with pytest.raises(ValueError):
        assign_tier([0.2, 1.2])


def test_evaluate_perfect_classifier():
    y = pd.Series([0, 0, 1, 1])
    m = evaluate(y, np.array([0.1, 0.2, 0.8, 0.9]), threshold=0.5)
    assert m["roc_auc"] == 1 and m["f1"] == 1
    assert m["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    assert ks_statistic(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1


def test_best_threshold_separates_classes():
    y = pd.Series([0, 0, 0, 1, 1])
    assert 0.3 < best_f1_threshold(y, np.array([0.1, 0.2, 0.3, 0.7, 0.8])) <= 0.7


def test_wilson_interval_reference_value():
    # Reference: 20/100 -> (0.1333, 0.2888) from standard tables.
    low, high = stats.wilson_interval(20, 100)
    assert low == pytest.approx(0.1333, abs=1e-3) and high == pytest.approx(0.2888, abs=1e-3)


def test_fairness_metrics():
    groups = pd.Series(["a", "a", "b", "b"])
    y = pd.Series([1, 0, 1, 0])
    table = fairness.group_metrics(groups, y, np.array([0.9, 0.6, 0.9, 0.1]), threshold=0.5)
    summary = fairness.disparity_summary(table)
    assert summary["fpr_gap"] == 1.0 and summary["tpr_gap"] == 0.0
    assert summary["flag_rate_ratio"] == 0.5
