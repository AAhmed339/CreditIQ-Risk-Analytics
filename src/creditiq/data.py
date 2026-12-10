"""Acquisition, validation and cleaning of the raw UCI file."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATASET_URL, PATHS, TARGET
from .logging_utils import get_logger

log = get_logger(__name__)

MONTHS = ("sep", "aug", "jul", "jun", "may", "apr")  # UCI column order: most recent first
PAY_STATUS_COLS = [f"pay_status_{m}" for m in MONTHS]
BILL_COLS = [f"bill_amt_{m}" for m in MONTHS]
PAY_AMT_COLS = [f"pay_amt_{m}" for m in MONTHS]

_RENAME = {
    "ID": "client_id",
    "LIMIT_BAL": "limit_bal",
    "SEX": "sex",
    "EDUCATION": "education",
    "MARRIAGE": "marriage",
    "AGE": "age",
    "default payment next month": TARGET,
    **{src: dst for src, dst in zip(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"], PAY_STATUS_COLS)},
    **{f"BILL_AMT{i}": c for i, c in enumerate(BILL_COLS, start=1)},
    **{f"PAY_AMT{i}": c for i, c in enumerate(PAY_AMT_COLS, start=1)},
}

SEX_LABELS = {1: "Male", 2: "Female"}
EDUCATION_LABELS = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
MARRIAGE_LABELS = {1: "Married", 2: "Single", 3: "Other"}


class DataValidationError(ValueError):
    """Raised when the raw file does not match the documented schema."""


def download_raw(dest: Path = PATHS.raw_file, url: str = DATASET_URL, timeout: int = 60) -> Path:
    if dest.exists():
        log.info("Raw file already present: %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s", url)
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - fixed https URL
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        member = next(n for n in zf.namelist() if n.endswith(".xls"))
        dest.write_bytes(zf.read(member))
    return dest


def load_raw(path: Path = PATHS.raw_file) -> pd.DataFrame:
    df = pd.read_excel(path, header=1)
    missing = set(_RENAME) - set(df.columns)
    if missing:
        raise DataValidationError(f"Raw file is missing columns: {sorted(missing)}")
    return df.rename(columns=_RENAME)[list(_RENAME.values())]


def quality_report(df: pd.DataFrame) -> dict:
    """Facts about the raw data that drive the cleaning rules below."""
    feature_cols = [c for c in df.columns if c not in ("client_id",)]
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_client_ids": int(df["client_id"].duplicated().sum()),
        "duplicate_feature_rows": int(df.duplicated(subset=feature_cols).sum()),
        "undocumented_education_codes": int((~df["education"].isin(EDUCATION_LABELS)).sum()),
        "undocumented_marriage_codes": int((~df["marriage"].isin(MARRIAGE_LABELS)).sum()),
        "negative_bill_amounts": int((df[BILL_COLS] < 0).any(axis=1).sum()),
        "default_rate": round(float(df[TARGET].mean()), 4),
    }


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply documented cleaning rules. Returns a new frame.

    - Education codes 0, 5, 6 and marriage code 0 are undocumented in the source
      paper; they are folded into the existing "Other" category rather than dropped.
    - Repayment status -2 (no consumption) and -1 (paid in full) both mean no
      delay; they are kept as-is for the model but a clipped "months delayed"
      view is derived in features.py.
    - Negative bills are credit balances (overpayment) and are legitimate.
    - Rows that are exact duplicates on every attribute except the ID are dropped:
      they cannot be distinguished and inflate test metrics if split across sets.
    """
    out = df.copy()
    out["education"] = out["education"].where(out["education"].isin([1, 2, 3, 4]), 4)
    out["marriage"] = out["marriage"].where(out["marriage"].isin([1, 2, 3]), 3)

    if out["client_id"].duplicated().any():
        raise DataValidationError("client_id is not unique")
    if not out[TARGET].isin([0, 1]).all():
        raise DataValidationError("target must be binary")
    if (out["limit_bal"] <= 0).any():
        raise DataValidationError("limit_bal must be positive")

    feature_cols = [c for c in out.columns if c != "client_id"]
    before = len(out)
    out = out.drop_duplicates(subset=feature_cols, keep="first").reset_index(drop=True)
    log.info("Dropped %d duplicate rows", before - len(out))

    int_cols = out.columns.difference(["limit_bal"])
    out[int_cols] = out[int_cols].astype(np.int64)
    out["limit_bal"] = out["limit_bal"].astype(float)
    return out


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sex_label"] = out["sex"].map(SEX_LABELS)
    out["education_label"] = out["education"].map(EDUCATION_LABELS)
    out["marriage_label"] = out["marriage"].map(MARRIAGE_LABELS)
    out["age_band"] = pd.cut(
        out["age"], bins=[20, 29, 39, 49, 59, 80], labels=["21-29", "30-39", "40-49", "50-59", "60+"]
    ).astype(str)
    return out
