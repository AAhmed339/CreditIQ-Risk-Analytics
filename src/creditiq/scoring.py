"""Single-applicant scoring used by the Streamlit app. Educational use only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import PATHS
from .data import BILL_COLS, PAY_AMT_COLS, PAY_STATUS_COLS
from .explain import shap_values, top_drivers
from .features import engineer
from .modeling import assign_tier

MAX_AMOUNT = 5_000_000  # well above the dataset maximum (~1.7M NT$) to catch typos


class InvalidApplicantError(ValueError):
    pass


@dataclass(frozen=True)
class Applicant:
    limit_bal: float
    education: int
    pay_status: tuple[int, ...]  # Sep -> Apr
    bill_amt: tuple[float, ...]
    pay_amt: tuple[float, ...]

    def validate(self) -> None:
        if not 0 < self.limit_bal <= MAX_AMOUNT:
            raise InvalidApplicantError("limit_bal must be between 1 and 5,000,000")
        if self.education not in (1, 2, 3, 4):
            raise InvalidApplicantError("education must be 1-4")
        for name, seq in (("pay_status", self.pay_status), ("bill_amt", self.bill_amt), ("pay_amt", self.pay_amt)):
            if len(seq) != 6:
                raise InvalidApplicantError(f"{name} needs 6 monthly values")
            if any(pd.isna(v) for v in seq):
                raise InvalidApplicantError(f"{name} has missing values")
        if any(s < -2 or s > 9 for s in self.pay_status):
            raise InvalidApplicantError("pay_status values must be between -2 and 9")
        if any(p < 0 or p > MAX_AMOUNT for p in self.pay_amt):
            raise InvalidApplicantError("payments must be between 0 and 5,000,000")
        if any(abs(b) > MAX_AMOUNT for b in self.bill_amt):
            raise InvalidApplicantError("bill amounts must be within +/-5,000,000")

    def to_frame(self) -> pd.DataFrame:
        row = {"client_id": 0, "limit_bal": float(self.limit_bal), "education": self.education,
               # Protected attributes are not model inputs; placeholders keep the schema intact.
               "sex": 1, "marriage": 1, "age": 35}
        row.update(dict(zip(PAY_STATUS_COLS, self.pay_status)))
        row.update(dict(zip(BILL_COLS, map(float, self.bill_amt))))
        row.update(dict(zip(PAY_AMT_COLS, map(float, self.pay_amt))))
        return engineer(pd.DataFrame([row]))


def load_model(path: Path = PATHS.model_file) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run scripts/run_pipeline.py first.")
    return joblib.load(path)


def score(artifact: dict, applicant: Applicant) -> dict:
    applicant.validate()
    frame = applicant.to_frame()
    pipe = artifact["pipeline"]
    pd_value = float(pipe.predict_proba(frame)[:, 1][0])
    values, Xt, base = shap_values(pipe, frame)
    if values.ndim == 3:
        values = values[:, :, 1]
    return {
        "pd": pd_value,
        "tier": str(assign_tier(pd_value)[0]),
        "flagged": pd_value >= artifact["threshold"],
        "threshold": artifact["threshold"],
        "drivers": top_drivers(values, Xt),
        "base_log_odds": base,
        "features": frame.iloc[0],
    }


def logit(p: float) -> float:
    p = float(np.clip(p, 1e-9, 1 - 1e-9))
    return float(np.log(p / (1 - p)))
