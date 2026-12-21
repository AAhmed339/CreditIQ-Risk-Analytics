"""Plain-language reason codes built from per-applicant SHAP values.

Credit decisions usually have to state the main reasons behind a high-risk
estimate. This module turns the model's feature names and SHAP contributions
into short bilingual statements, with the applicant's own value in each one.
"""

from __future__ import annotations

import pandas as pd

MONTHS = {
    "sep": ("September", "سبتمبر"), "aug": ("August", "أغسطس"), "jul": ("July", "يوليو"),
    "jun": ("June", "يونيو"), "may": ("May", "مايو"), "apr": ("April", "أبريل"),
}
_LANG = {"en": 0, "ar": 1}

LABELS = {
    "limit_bal": ("Credit limit", "الحد الائتماني"),
    "utilization_latest": ("Credit utilization (latest)", "نسبة استخدام الحد (آخر شهر)"),
    "utilization_avg": ("Average credit utilization", "متوسط نسبة استخدام الحد"),
    "payment_ratio_avg": ("Average share of bill repaid", "متوسط نسبة سداد الفاتورة"),
    "months_delayed": ("Months with a delayed payment", "عدد الأشهر المتأخرة"),
    "max_delay": ("Longest payment delay", "أطول تأخير في السداد"),
    "bill_trend": ("Balance trend", "اتجاه الرصيد"),
    "zero_payment_months": ("Months with no payment", "أشهر دون أي سداد"),
}
_PREFIXES = {
    "pay_status_": ("Repayment status, {m}", "حالة السداد، {m}"),
    "bill_amt_": ("Bill amount, {m}", "مبلغ الفاتورة، {m}"),
    "pay_amt_": ("Amount paid, {m}", "المبلغ المسدد، {m}"),
}


def _check_lang(lang: str) -> int:
    if lang not in _LANG:
        raise ValueError(f"Unsupported language: {lang!r}")
    return _LANG[lang]


def feature_label(feature: str, lang: str = "en") -> str:
    """Readable name of a model feature; unknown names are returned unchanged."""
    i = _check_lang(lang)
    if feature in LABELS:
        return LABELS[feature][i]
    for prefix, templates in _PREFIXES.items():
        month = feature.removeprefix(prefix)
        if feature.startswith(prefix) and month in MONTHS:
            return templates[i].format(m=MONTHS[month][i])
    if feature.startswith("education"):
        return ("Education", "التعليم")[i]
    return feature


def _ar_months_late(n: int) -> str:
    if n == 1:
        return "متأخر شهرًا واحدًا"
    if n == 2:
        return "متأخر شهرين"
    return f"متأخر {n} أشهر" if n <= 10 else f"متأخر {n} شهرًا"


def format_value(feature: str, value: float, lang: str = "en") -> str:
    """Applicant's value in the unit a reader expects."""
    i = _check_lang(lang)
    if feature.startswith("pay_status_") or feature == "max_delay":
        status = int(round(value))
        fixed = {-2: ("no card use", "لا يوجد استخدام"), -1: ("paid in full", "سداد كامل"),
                 0: ("revolving credit, on time", "ائتمان متجدد دون تأخير")}
        if status in fixed:
            return fixed[status][i] if feature != "max_delay" else ("no delay", "لا يوجد تأخير")[i]
        return (f"{status} month(s) late", _ar_months_late(status))[i]
    if feature.startswith("utilization") or feature in {"payment_ratio_avg", "bill_trend"}:
        return f"{value:.0%}"
    if feature in {"months_delayed", "zero_payment_months"}:
        return (f"{int(round(value))} of 6", f"{int(round(value))} من 6")[i]
    if feature == "limit_bal" or feature.startswith(("bill_amt_", "pay_amt_")):
        return f"NT$ {value:,.0f}"
    return f"{value:g}"


def reason_codes(drivers: pd.DataFrame, lang: str = "en", k: int = 3) -> list[str]:
    """Up to ``k`` statements for the features that raised the estimate most.

    ``drivers`` needs the columns ``feature``, ``value`` and ``shap_log_odds``.
    Features that lowered the estimate are never listed as reasons.
    """
    _check_lang(lang)
    raising = drivers[drivers["shap_log_odds"] > 0].sort_values("shap_log_odds", ascending=False)
    return [f"{feature_label(r.feature, lang)}: {format_value(r.feature, r.value, lang)}"
            for r in raising.head(k).itertuples()]
