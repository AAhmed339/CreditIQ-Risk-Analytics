import pandas as pd
import pytest

from creditiq.reasons import feature_label, format_value, reason_codes


def _drivers():
    return pd.DataFrame({
        "feature": ["pay_status_sep", "max_delay", "bill_amt_sep", "utilization_avg"],
        "value": [2.0, 2.0, 48_500.0, 0.71],
        "shap_log_odds": [0.93, 0.47, -0.09, 0.08],
    })


def test_labels_cover_every_model_feature_in_both_languages():
    from creditiq.features import feature_sets

    numeric, _ = feature_sets(include_protected=False)
    for lang in ("en", "ar"):
        for feature in numeric:
            assert feature_label(feature, lang) != feature, feature
    assert feature_label("pay_status_aug", "ar") == "حالة السداد، أغسطس"


@pytest.mark.parametrize("feature,value,expected", [
    ("pay_status_sep", -1, "paid in full"),
    ("pay_status_sep", 2, "2 month(s) late"),
    ("max_delay", 0, "no delay"),
    ("utilization_avg", 0.705, "70%"),
    ("months_delayed", 2, "2 of 6"),
    ("limit_bal", 150000, "NT$ 150,000"),
])
def test_value_formatting(feature, value, expected):
    assert format_value(feature, value, "en") == expected


def test_reasons_only_list_risk_raising_features_in_order():
    reasons = reason_codes(_drivers(), "en", k=3)
    assert reasons == [
        "Repayment status, September: 2 month(s) late",
        "Longest payment delay: 2 month(s) late",
        "Average credit utilization: 71%",
    ]
    assert all("Bill amount" not in r for r in reasons)


def test_no_reasons_for_low_risk_profile_and_bad_language():
    drivers = _drivers().assign(shap_log_odds=lambda d: -d["shap_log_odds"].abs())
    assert reason_codes(drivers, "ar") == []
    with pytest.raises(ValueError):
        reason_codes(_drivers(), "fr")
