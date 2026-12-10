import pandas as pd
import pytest

from creditiq import data as d
from creditiq.config import TARGET


def test_quality_report_detects_quirks(raw_frame):
    q = d.quality_report(raw_frame)
    assert q["rows"] == len(raw_frame)
    assert q["duplicate_feature_rows"] == 1
    assert q["undocumented_education_codes"] > 0
    assert q["undocumented_marriage_codes"] > 0


def test_clean_folds_codes_and_drops_duplicates(raw_frame):
    out = d.clean(raw_frame)
    assert len(out) == len(raw_frame) - 1
    assert set(out["education"]) <= {1, 2, 3, 4}
    assert set(out["marriage"]) <= {1, 2, 3}
    assert out["client_id"].is_unique


def test_clean_does_not_mutate_input(raw_frame):
    before = raw_frame.copy()
    d.clean(raw_frame)
    pd.testing.assert_frame_equal(before, raw_frame)


def test_clean_rejects_non_binary_target(raw_frame):
    raw_frame.loc[0, TARGET] = 2
    with pytest.raises(d.DataValidationError):
        d.clean(raw_frame)


def test_clean_rejects_non_positive_limit(raw_frame):
    raw_frame.loc[3, "limit_bal"] = 0
    with pytest.raises(d.DataValidationError):
        d.clean(raw_frame)


def test_labels_cover_every_row(raw_frame):
    out = d.add_labels(d.clean(raw_frame))
    assert out[["sex_label", "education_label", "marriage_label"]].notna().all().all()
    assert (out["age_band"] != "nan").all()
