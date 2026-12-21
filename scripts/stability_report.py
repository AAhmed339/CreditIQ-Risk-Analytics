"""Score and feature stability report (PSI) for the committed PD model.

    python scripts/stability_report.py                    # baseline: training vs test split
    python scripts/stability_report.py --current new.csv  # a new batch in the cleaned schema

The reference sample is always the training split (seed 42). Writes reports/stability.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creditiq.config import PATHS  # noqa: E402
from creditiq.features import ENGINEERED, engineer  # noqa: E402
from creditiq.modeling import split_data  # noqa: E402
from creditiq.monitoring import interpret, psi, stability_table  # noqa: E402
from creditiq.scoring import load_model  # noqa: E402

KEY_FEATURES = ["limit_bal", "pay_status_sep", *ENGINEERED]


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--current", type=Path, help="CSV in the cleaned schema (default: test split)")
    parser.add_argument("--out", type=Path, default=PATHS.reports_dir / "stability.json")
    args = parser.parse_args(argv)

    artifact = load_model()
    pipe = artifact["pipeline"]
    split = split_data(engineer(pd.read_csv(PATHS.clean_file)))
    reference = split.X_train
    if args.current:
        current, label = engineer(pd.read_csv(args.current)), args.current.name
    else:
        current, label = split.X_test, "test split"

    score_psi = psi(pipe.predict_proba(reference)[:, 1], pipe.predict_proba(current)[:, 1])
    features = [c for c in KEY_FEATURES if c in current.columns]
    table = stability_table(reference, current, features)
    report = {
        "reference": f"training split ({len(reference):,} accounts)",
        "current": f"{label} ({len(current):,} accounts)",
        "score_psi": round(score_psi, 4),
        "score_status": interpret(score_psi),
        "features": table.to_dict(orient="records"),
        "thresholds": {"stable": "< 0.10", "moderate shift": "0.10-0.25", "significant shift": ">= 0.25"},
    }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Score PSI {score_psi:.4f} ({report['score_status']}); worst feature "
          f"{table.iloc[0]['feature']} {table.iloc[0]['psi']:.4f}. Written to {args.out}")
    return report


if __name__ == "__main__":
    main()
