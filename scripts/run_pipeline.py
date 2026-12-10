"""End-to-end reproducible pipeline.

    python scripts/run_pipeline.py            # full run (download, build, train, report)
    python scripts/run_pipeline.py --fast     # smaller search, used in CI

Outputs: data/processed/, models/pd_model.joblib, reports/metrics.json, reports/figures/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import shap  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creditiq import (  # noqa: E402
    __version__,  # noqa: E402
    database,
    fairness,
    modeling,
    stats,
)
from creditiq import data as d  # noqa: E402
from creditiq.config import PATHS, RANDOM_STATE, TARGET  # noqa: E402
from creditiq.explain import shap_values  # noqa: E402
from creditiq.features import ENGINEERED, engineer, feature_sets  # noqa: E402
from creditiq.logging_utils import get_logger  # noqa: E402

log = get_logger("pipeline")
NAVY, GOLD, GREY, RED = "#0B1F3A", "#B8892B", "#8A94A6", "#A23B3B"
sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "#D0D5DD", "font.size": 10})


def _save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(PATHS.figures_dir / name, dpi=150)
    plt.close(fig)


def eda_figures(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    rate = df.groupby("pay_status_sep")[TARGET].agg(["mean", "size"]).reset_index()
    ax.bar(rate["pay_status_sep"].map(str).tolist(), rate["mean"], color=NAVY)
    for x, (m, n) in enumerate(zip(rate["mean"], rate["size"])):
        ax.text(x, m + 0.01, f"n={n:,}", ha="center", fontsize=7, color=GREY)
    ax.set(xlabel="Repayment status, Sep-2005 (-2 no use, -1 paid, 0 revolving, k = months late)",
           ylabel="Default rate (Oct-2005)", title="Default rate by latest repayment status")
    _save(fig, "eda_default_by_pay_status.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for flag, colour, label in [(0, NAVY, "No default"), (1, GOLD, "Default")]:
        sns.kdeplot(np.log10(df.loc[df[TARGET] == flag, "limit_bal"]), ax=ax, color=colour, label=label, fill=True,
                    alpha=0.25)
    ax.set(xlabel="log10(credit limit, NT$)", title="Credit limit distribution by outcome")
    ax.legend()
    _save(fig, "eda_limit_by_outcome.png")

    fig, ax = plt.subplots(figsize=(8, 6.5))
    cols = ["limit_bal", "age", "pay_status_sep", "bill_amt_sep", "pay_amt_sep", *ENGINEERED, TARGET]
    sns.heatmap(df[cols].corr(method="spearman"), cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax,
                cbar_kws={"shrink": 0.7}, linewidths=0.3)
    ax.set_title("Spearman correlation matrix")
    _save(fig, "eda_correlation.png")


def model_figures(curves: dict, y_test: pd.Series, final_proba: np.ndarray, tiers: pd.DataFrame,
                  fair_sex: pd.DataFrame) -> None:
    palette = [GREY, "#4C6A92", "#6B8F71", GOLD]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for (name, proba), colour in zip(curves.items(), palette):
        fpr, tpr, _ = roc_curve(y_test, proba)
        axes[0].plot(fpr, tpr, color=colour, label=name)
        if np.ptp(proba) == 0:  # a constant score has no PR curve; its PR-AUC equals prevalence
            axes[1].axhline(y_test.mean(), color=colour, ls="--", label=f"{name} = prevalence")
            continue
        p, r, _ = precision_recall_curve(y_test, proba)
        axes[1].plot(r, p, color=colour, label=name)
    axes[0].plot([0, 1], [0, 1], ls="--", color="#CCCCCC")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test set)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve (test set)")
    axes[1].legend(fontsize=8)
    _save(fig, "model_roc_pr.png")

    fig, ax = plt.subplots(figsize=(5, 4.4))
    frac_pos, mean_pred = calibration_curve(y_test, final_proba, n_bins=10, strategy="quantile")
    ax.plot([0, 1], [0, 1], ls="--", color="#CCCCCC")
    ax.plot(mean_pred, frac_pos, marker="o", color=NAVY)
    ax.set(xlabel="Mean predicted PD", ylabel="Observed default rate", title="Calibration (test set, deciles)")
    _save(fig, "model_calibration.png")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(tiers["tier"], tiers["observed_default_rate"], color=[NAVY, "#4C6A92", GOLD, RED][: len(tiers)])
    for x, (rate, share) in enumerate(zip(tiers["observed_default_rate"], tiers["share_of_clients"])):
        ax.text(x, rate + 0.01, f"{rate:.0%}\n({share:.0%} of clients)", ha="center", fontsize=8)
    ax.set(ylabel="Observed default rate", title="Risk tiers on the test set", ylim=(0, 1))
    _save(fig, "model_risk_tiers.png")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    m = fair_sex.melt(id_vars="group", value_vars=["flag_rate", "tpr", "fpr"])
    sns.barplot(m, x="variable", y="value", hue="group", palette=[NAVY, GOLD], ax=ax)
    ax.set(xlabel="", ylabel="Rate", title="Model outcomes by sex (attribute not used by the model)")
    _save(fig, "fairness_by_sex.png")


def main(fast: bool = False) -> dict:
    started = time.time()
    for p in (PATHS.processed_dir, PATHS.models_dir, PATHS.figures_dir):
        p.mkdir(parents=True, exist_ok=True)

    raw = d.load_raw(d.download_raw())
    quality = d.quality_report(raw)
    clean = d.add_labels(d.clean(raw))
    clean.to_csv(PATHS.clean_file, index=False, compression="gzip")
    quality["rows_after_cleaning"] = int(len(clean))
    log.info("Quality: %s", quality)

    database.build_database(clean)
    sql_results = {name: database.run_query(q).to_dict(orient="records")
                   for name, q in database.load_named_queries().items()}

    feat = engineer(clean)
    eda_figures(feat)

    hypothesis_tests = [
        stats.chi_square_association(feat, "education"),
        stats.chi_square_association(feat, "marriage"),
        stats.chi_square_association(feat, "age_band"),
        stats.two_proportion_ztest(feat, "sex_label", "Male", "Female"),
        stats.mann_whitney(feat, "limit_bal"),
        stats.mann_whitney(feat, "utilization_avg"),
        stats.mann_whitney(feat, "payment_ratio_avg"),
    ]
    correlations = stats.spearman_with_target(
        feat, ["limit_bal", "age", "pay_status_sep", *ENGINEERED]
    ).to_dict(orient="records")
    group_rates = {c: stats.default_rate_table(feat, c).to_dict(orient="records")
                   for c in ["education_label", "age_band", "sex_label"]}

    model_df = feat.drop(columns=["sex_label", "education_label", "marriage_label", "age_band"])
    split = modeling.split_data(model_df)

    results, fitted = {}, {}
    for include_protected, tag in [(False, "fair"), (True, "full")]:
        for cand in modeling.candidates(include_protected):
            if fast and cand.n_iter:
                cand.n_iter = 3
            if tag == "full" and cand.name != "XGBoost":
                continue  # the full-feature variant is only needed to price the fairness constraint
            key = f"{cand.name} [{tag}]"
            pipe, params, cv_score = modeling.tune(cand, split.X_train, split.y_train)
            val_proba = pipe.predict_proba(split.X_val)[:, 1]
            threshold = modeling.best_f1_threshold(split.y_val, val_proba) if cand.n_iter else 0.5
            test_proba = pipe.predict_proba(split.X_test)[:, 1]
            metrics = modeling.evaluate(split.y_test, test_proba, threshold)
            metrics.update(cv_pr_auc=cv_score, ks=modeling.ks_statistic(split.y_test, test_proba),
                           val_pr_auc=modeling.evaluate(split.y_val, val_proba, threshold)["pr_auc"],
                           best_params=params)
            results[key] = metrics
            fitted[key] = (pipe, threshold, test_proba)
            log.info("%s test ROC-AUC %.4f PR-AUC %.4f", key, metrics["roc_auc"], metrics["pr_auc"])

    # Selection uses validation PR-AUC only; the test set is reported, never used to choose.
    fair_keys = [k for k in results if k.endswith("[fair]") and not k.startswith("Baseline")]
    final_key = max(fair_keys, key=lambda k: results[k]["val_pr_auc"])
    final_pipe, final_threshold, final_proba = fitted[final_key]
    log.info("Selected %s", final_key)

    tiers = modeling.tier_summary(split.y_test, final_proba)
    test_meta = clean.set_index("client_id").loc[split.X_test["client_id"]]
    fair_tables = {
        "sex": fairness.group_metrics(test_meta["sex_label"], split.y_test, final_proba, final_threshold),
        "age_band": fairness.group_metrics(test_meta["age_band"], split.y_test, final_proba, final_threshold),
        "education": fairness.group_metrics(test_meta["education_label"], split.y_test, final_proba,
                                            final_threshold),
    }
    fairness_report = {k: {"groups": v.to_dict(orient="records"), "summary": fairness.disparity_summary(v)}
                       for k, v in fair_tables.items()}

    curves = {k.replace(" [fair]", ""): fitted[k][2] for k in results if k.endswith("[fair]")}
    model_figures(curves, split.y_test, final_proba, tiers, fair_tables["sex"])

    shap_summary = None
    if "XGBoost" in final_key or "Random Forest" in final_key:
        sample = split.X_test.sample(2000, random_state=RANDOM_STATE)
        values, Xt, _ = shap_values(final_pipe, sample)
        if values.ndim == 3:
            values = values[:, :, 1]
        shap.summary_plot(values, Xt, show=False, max_display=15, plot_size=(8, 6))
        plt.title("SHAP values, production model (test sample, n=2,000)")
        _save(plt.gcf(), "shap_beeswarm.png")
        mean_abs = pd.Series(np.abs(values).mean(axis=0), index=Xt.columns).sort_values(ascending=False)
        shap_summary = [{"feature": f, "mean_abs_shap": float(v)} for f, v in mean_abs.head(15).items()]

    numeric, categorical = feature_sets(include_protected=False)
    artifact = {
        "pipeline": final_pipe,
        "threshold": final_threshold,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "model_name": final_key,
        "version": __version__,
        "train_rows": int(len(split.X_train)),
    }
    joblib.dump(artifact, PATHS.model_file, compress=3)

    report = {
        "version": __version__,
        "random_state": RANDOM_STATE,
        "fast_mode": fast,
        "data_quality": quality,
        "split_sizes": {"train": len(split.X_train), "validation": len(split.X_val), "test": len(split.X_test)},
        "hypothesis_tests": hypothesis_tests,
        "spearman_correlations": correlations,
        "group_default_rates": group_rates,
        "sql_results": sql_results,
        "models": results,
        "final_model": final_key,
        "risk_tiers_test": tiers.to_dict(orient="records"),
        "fairness": fairness_report,
        "shap_top_features": shap_summary,
        "runtime_seconds": round(time.time() - started, 1),
    }
    PATHS.metrics_file.write_text(json.dumps(report, indent=2, default=float))
    log.info("Done in %.0fs", report["runtime_seconds"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="3 search iterations per model (CI smoke run)")
    main(fast=parser.parse_args().fast)
