import numpy as np
import pandas as pd
import pytest

from creditiq.data import BILL_COLS, PAY_AMT_COLS, PAY_STATUS_COLS
from creditiq.features import ENGINEERED, engineer, feature_sets


def _row(**over):
    row = {"limit_bal": 100_000.0, **{c: 0 for c in PAY_STATUS_COLS},
           **dict(zip(BILL_COLS, [60_000, 50_000, 40_000, 30_000, 20_000, 10_000])),
           **dict(zip(PAY_AMT_COLS, [5_000, 5_000, 0, 0, 1_000, 1_000]))}
    row.update(over)
    return pd.DataFrame([row])


def test_engineered_values():
    out = engineer(_row(pay_status_sep=2, pay_status_aug=1)).iloc[0]
    assert out["utilization_latest"] == pytest.approx(0.6)
    assert out["utilization_avg"] == pytest.approx(0.35)
    assert out["months_delayed"] == 2
    assert out["max_delay"] == 2
    assert out["zero_payment_months"] == 2
    # Balance grows by 10,000 per month toward the most recent month -> slope 0.1 of limit.
    assert out["bill_trend"] == pytest.approx(0.1)
    # pay_sep/bill_aug, pay_aug/bill_jul, ... averaged
    expected = np.mean([5_000 / 50_000, 5_000 / 40_000, 0, 0, 1_000 / 10_000])
    assert out["payment_ratio_avg"] == pytest.approx(expected)


def test_zero_bills_do_not_divide_by_zero():
    row = _row(**{c: 0 for c in BILL_COLS})
    out = engineer(row)
    assert np.isfinite(out[ENGINEERED].to_numpy(dtype=float)).all()
    assert out.loc[0, "payment_ratio_avg"] == 0


def test_fair_feature_set_excludes_protected():
    numeric, categorical = feature_sets(include_protected=False)
    assert not {"sex", "marriage", "age"} & set(numeric + categorical)
    numeric_full, categorical_full = feature_sets(include_protected=True)
    assert {"sex", "marriage"} <= set(categorical_full) and "age" in numeric_full
