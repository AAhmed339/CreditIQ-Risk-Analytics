"""CreditIQ dashboard and educational risk scorer.

Run locally:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from i18n import STRINGS, TIER_LABELS  # noqa: E402
from presets import PRESETS  # noqa: E402

from creditiq.config import PATHS, TARGET  # noqa: E402
from creditiq.features import engineer  # noqa: E402
from creditiq.reasons import feature_label, reason_codes  # noqa: E402
from creditiq.scoring import Applicant, InvalidApplicantError, load_model, score  # noqa: E402

NAVY, GOLD, SLATE, RED, SAND = "#0B1F3A", "#B8892B", "#5B6B82", "#A23B3B", "#F4F1EA"
TIER_COLOURS = {"Low": "#2F6B4F", "Medium": "#B8892B", "High": "#C0632B", "Very High": "#A23B3B"}
MONTHS = ["Sep", "Aug", "Jul", "Jun", "May", "Apr"]

st.set_page_config(page_title="CreditIQ · Credit Risk Analytics", page_icon="◆", layout="wide")


@st.cache_data(show_spinner=False)
def load_portfolio() -> pd.DataFrame:
    return engineer(pd.read_csv(PATHS.clean_file))


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return json.loads(PATHS.metrics_file.read_text())


@st.cache_resource(show_spinner=False)
def model_artifact() -> dict:
    return load_model()


def inject_css(rtl: bool) -> None:
    direction = "rtl" if rtl else "ltr"
    align = "right" if rtl else "left"
    st.markdown(
        f"""
        <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
        <style>
        html, body, [class*="css"], .stMarkdown, .stTabs, .stMetric {{
            font-family: 'IBM Plex Sans', 'IBM Plex Sans Arabic', system-ui, sans-serif;
        }}
        .block-container {{ padding-top: 1.6rem; max-width: 1280px; }}
        [data-testid="stMainBlockContainer"], section[data-testid="stSidebar"] > div {{ direction: {direction}; text-align: {align}; }}
        div[data-testid="stTabs"] [role="tablist"] {{ direction: {direction}; }}
        .ciq-header {{ border-bottom: 2px solid {GOLD}; padding-bottom: .6rem; margin-bottom: 1rem; }}
        .ciq-header h1 {{ color: {NAVY}; font-size: 1.9rem; margin: 0; letter-spacing: .5px; }}
        .ciq-header p {{ color: {SLATE}; margin: .2rem 0 0 0; font-size: .95rem; }}
        div[data-testid="stMetric"] {{
            background: {SAND}; border-inline-start: 4px solid {NAVY}; padding: .7rem .9rem; border-radius: 4px;
        }}
        div[data-testid="stMetricLabel"] p {{ color: {SLATE}; font-size: .82rem; }}
        .ciq-note {{ color: {SLATE}; font-size: .85rem; }}
        .ciq-reasons {{ margin: .25rem 0 1rem; padding-inline-start: 1.4rem; }}
        .ciq-reasons li {{ margin-bottom: .2rem; }}
        .ciq-warn {{ border-inline-start: 4px solid {GOLD}; background: #FBF6EA; padding: .6rem .9rem;
                    color: #4A3B12; font-size: .88rem; margin-bottom: 1rem; }}
        .ciq-tier {{ display: inline-block; padding: .3rem .8rem; border-radius: 3px; color: white; font-weight: 600; }}
        @media (prefers-color-scheme: dark) {{
            .ciq-header h1 {{ color: #E8EDF5; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), font=dict(size=12),
                      legend=dict(orientation="h", y=-0.2), title_font=dict(size=14))
    return fig


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def sidebar(t: dict, df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.subheader(t["filters"])
    filtered = df
    for col, key in [("education_label", "education"), ("age_band", "age_band"), ("sex_label", "sex")]:
        options = sorted(df[col].dropna().unique())
        chosen = st.sidebar.multiselect(t[key], options, default=[], placeholder=t["all"], key=f"f_{col}")
        if chosen:
            filtered = filtered[filtered[col].isin(chosen)]
    return filtered


def portfolio_tab(t: dict, df: pd.DataFrame, full: pd.DataFrame) -> None:
    if df.empty:
        st.info(t["no_rows"])
        return
    base_rate = full[TARGET].mean()
    rate = df[TARGET].mean()
    c = st.columns(5)
    c[0].metric(t["kpi_clients"], f"{len(df):,}")
    filtered = len(df) < len(full)
    c[1].metric(t["kpi_default"], pct(rate), f"{(rate - base_rate) * 100:+.1f} pp" if filtered else None,
                delta_color="inverse", help=t["vs_portfolio"])
    c[2].metric(t["kpi_limit"], f"{df['limit_bal'].sum() / 1e9:.2f}B")
    c[3].metric(t["kpi_at_risk"], pct(df.loc[df[TARGET] == 1, "limit_bal"].sum() / df["limit_bal"].sum()))
    c[4].metric(t["kpi_delinq"], pct((df["pay_status_sep"] > 0).mean()))

    left, right = st.columns([1.15, 1])
    # A payment in month m settles the statement of month m-1 (UCI layout), so the
    # collection ratio starts in May; delinquency is available for all six months.
    chrono = ["apr", "may", "jun", "jul", "aug", "sep"]
    collection = [None] + [
        df[f"pay_amt_{cur}"].sum() / df.loc[df[f"bill_amt_{prev}"] > 0, f"bill_amt_{prev}"].sum()
        for prev, cur in zip(chrono, chrono[1:])
    ]
    monthly = pd.DataFrame({
        "month": [m.capitalize() for m in chrono],
        "collection": collection,
        "delinquency": [(df[f"pay_status_{m}"] > 0).mean() for m in chrono],
    })
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=monthly["month"], y=monthly["delinquency"], name=t["delinquency_rate"],
                             line=dict(color=NAVY, width=3), mode="lines+markers"))
    fig.add_trace(go.Scatter(x=monthly["month"], y=monthly["collection"], name=t["collection_ratio"],
                             line=dict(color=GOLD, width=3, dash="dot"), mode="lines+markers", yaxis="y2"))
    fig.update_layout(title=t["monthly_trend"], yaxis=dict(tickformat=".0%"),
                      yaxis2=dict(overlaying="y", side="right", tickformat=".1%", showgrid=False))
    left.plotly_chart(style_fig(fig), use_container_width=True, theme="streamlit")
    left.caption(t["trend_note"])

    seg = df.groupby(["education_label", "age_band"])[TARGET].agg(["mean", "size"]).reset_index()
    seg = seg[seg["size"] >= 30]
    heat = seg.pivot(index="education_label", columns="age_band", values="mean")
    fig = px.imshow(heat, text_auto=".0%", color_continuous_scale=["#F4F1EA", GOLD, RED], aspect="auto",
                    title=t["segment_heatmap"], labels=dict(color=t["kpi_default"]))
    fig.update_xaxes(title=None)
    fig.update_yaxes(title=None)
    right.plotly_chart(style_fig(fig), use_container_width=True, theme="streamlit")
    right.caption(t["seg_note"])
    st.download_button(t["download"], df.to_csv(index=False).encode(), "creditiq_filtered.csv", "text/csv")


def drivers_tab(t: dict, df: pd.DataFrame, metrics: dict) -> None:
    if df.empty:
        st.info(t["no_rows"])
        return
    left, right = st.columns(2)
    by_status = df.groupby("pay_status_sep")[TARGET].agg(["mean", "size"]).reset_index()
    fig = px.bar(by_status, x="pay_status_sep", y="mean", hover_data={"size": True}, title=t["default_by_status"],
                 labels={"pay_status_sep": t["status_axis"], "mean": t["kpi_default"], "size": t["kpi_clients"]})
    fig.update_traces(marker_color=NAVY)
    fig.update_yaxes(tickformat=".0%")
    left.plotly_chart(style_fig(fig), use_container_width=True, theme="streamlit")

    bands = pd.cut(df["utilization_latest"], [-10, 0, 0.3, 0.6, 0.9, 10],
                   labels=["≤0", "<30%", "30-60%", "60-90%", "90%+"])
    by_util = df.groupby(bands, observed=True)[TARGET].agg(["mean", "size"]).reset_index()
    fig = px.bar(by_util, x="utilization_latest", y="mean", hover_data={"size": True}, title=t["default_by_util"],
                 labels={"utilization_latest": "", "mean": t["kpi_default"], "size": t["kpi_clients"]})
    fig.update_traces(marker_color=GOLD)
    fig.update_yaxes(tickformat=".0%")
    right.plotly_chart(style_fig(fig), use_container_width=True, theme="streamlit")

    by_delay = df.groupby("months_delayed")[TARGET].agg(["mean", "size"]).reset_index()
    fig = px.line(by_delay, x="months_delayed", y="mean", markers=True, title=t["default_by_delays"],
                  labels={"months_delayed": "", "mean": t["kpi_default"]})
    fig.update_traces(line_color=NAVY, line_width=3)
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(style_fig(fig, 320), use_container_width=True, theme="streamlit")

    st.subheader(t["tests_title"])
    st.markdown(f"<p class='ciq-note'>{t['tests_note']}</p>", unsafe_allow_html=True)
    rows = []
    for r in metrics["hypothesis_tests"]:
        effect = r.get("cramers_v", r.get("rank_biserial", r.get("diff")))
        effect_name = "Cramér's V" if "cramers_v" in r else "rank-biserial r" if "rank_biserial" in r else "Δ rate"
        rows.append({"Test": r["test"], "Variable": r["variable"], "Effect size": effect_name,
                     "Value": round(effect, 3), "p-value": f"{r['p_value']:.1e}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def model_tab(t: dict, metrics: dict) -> None:
    st.subheader(t["model_compare"])
    rows = []
    for name, m in metrics["models"].items():
        rows.append({"Model": name, "ROC-AUC": m["roc_auc"], "PR-AUC": m["pr_auc"], "KS": m["ks"],
                     "Brier": m["brier"], "Threshold": m["threshold"], "Precision": m["precision"],
                     "Recall": m["recall"], "F1": m["f1"]})
    table = pd.DataFrame(rows)
    st.dataframe(
        table.style.format({c: "{:.3f}" for c in table.columns if c != "Model"})
        .highlight_max(subset=["ROC-AUC", "PR-AUC", "KS", "F1"], color="#EFE3C4"),
        hide_index=True, use_container_width=True,
    )
    st.markdown(f"**{t['selected']}:** {metrics['final_model']}  \n"
                f"<span class='ciq-note'>{t['threshold_note']}</span>", unsafe_allow_html=True)

    left, right = st.columns(2)
    tiers = pd.DataFrame(metrics["risk_tiers_test"])
    fig = go.Figure()
    fig.add_bar(x=tiers["tier"], y=tiers["observed_default_rate"], name="Observed",
                marker_color=[TIER_COLOURS[x] for x in tiers["tier"]],
                text=[f"{s:.0%} of accounts" for s in tiers["share_of_clients"]], textposition="outside")
    fig.add_scatter(x=tiers["tier"], y=tiers["mean_predicted_pd"], name="Predicted", mode="markers",
                    marker=dict(color=NAVY, size=12, symbol="diamond"))
    fig.update_layout(title=t["tiers"], yaxis=dict(tickformat=".0%", range=[0, 1]))
    left.plotly_chart(style_fig(fig), use_container_width=True, theme="streamlit")

    shap_top = pd.DataFrame(metrics["shap_top_features"] or [])
    if not shap_top.empty:
        fig = px.bar(shap_top.iloc[::-1], x="mean_abs_shap", y="feature", orientation="h", title=t["shap_title"],
                     labels={"mean_abs_shap": "mean |SHAP| (log-odds)", "feature": ""})
        fig.update_traces(marker_color=NAVY)
        right.plotly_chart(style_fig(fig, 420), use_container_width=True, theme="streamlit")
    st.image(str(PATHS.figures_dir / "model_roc_pr.png"), use_container_width=True)


def fairness_tab(t: dict, metrics: dict) -> None:
    st.markdown(f"<p class='ciq-note'>{t['fair_note']}</p>", unsafe_allow_html=True)
    for attr, label in [("sex", t["sex"]), ("age_band", t["age_band"]), ("education", t["education"])]:
        block = metrics["fairness"][attr]
        st.markdown(f"**{label}**")
        tbl = pd.DataFrame(block["groups"])
        st.dataframe(tbl.style.format({c: "{:.3f}" for c in tbl.columns if c not in ("group", "clients")}),
                     hide_index=True, use_container_width=True)
        s = block["summary"]
        st.caption(f"Flag-rate ratio (min/max) {s['flag_rate_ratio']:.2f} · TPR gap {s['tpr_gap']:.3f} · "
                   f"FPR gap {s['fpr_gap']:.3f} · max calibration gap {s['calibration_gap']:.3f}")
    full = metrics["models"].get("XGBoost [full]")
    fair = metrics["models"].get("XGBoost [fair]")
    if full and fair:
        st.markdown(f"**{t['fair_cost']}:** ROC-AUC {full['roc_auc']:.4f} → {fair['roc_auc']:.4f}, "
                    f"PR-AUC {full['pr_auc']:.4f} → {fair['pr_auc']:.4f}")


def scorer_tab(t: dict, lang: str) -> None:
    st.markdown(f"<div class='ciq-warn'>{t['scorer_disclaimer']}</div>", unsafe_allow_html=True)
    preset_key = st.radio(t["preset"], list(PRESETS), format_func=lambda k: t[k], horizontal=True)
    preset = PRESETS[preset_key]
    edu_options = dict(enumerate(t["education_levels"].split("|"), start=1))
    with st.form("scorer"):
        c1, c2 = st.columns(2)
        limit = c1.number_input(t["limit"], min_value=0, max_value=5_000_000, value=preset["limit"], step=10_000,
                                key=f"limit_{preset_key}")
        education = c2.selectbox(t["education"], list(edu_options), index=preset["education"] - 1,
                                 format_func=edu_options.get, key=f"edu_{preset_key}")
        st.markdown(f"**{t['history']}**")
        history = pd.DataFrame({t["month"]: [f"{m}-2005" for m in MONTHS], t["status"]: preset["status"],
                                t["bill"]: preset["bill"], t["payment"]: preset["pay"]})
        edited = st.data_editor(
            history, hide_index=True, use_container_width=True, key=f"hist_{preset_key}",
            disabled=[t["month"]],
            column_config={
                t["status"]: st.column_config.NumberColumn(min_value=-2, max_value=9, step=1),
                t["bill"]: st.column_config.NumberColumn(min_value=-5_000_000, max_value=5_000_000, step=500),
                t["payment"]: st.column_config.NumberColumn(min_value=0, max_value=5_000_000, step=500),
            },
        )
        submitted = st.form_submit_button(t["score_btn"], type="primary")
    if not submitted:
        return
    try:
        applicant = Applicant(
            limit_bal=float(limit), education=int(education),
            pay_status=tuple(int(v) for v in edited[t["status"]].fillna(-99)),
            bill_amt=tuple(float(v) for v in edited[t["bill"]]),
            pay_amt=tuple(float(v) for v in edited[t["payment"]]),
        )
        result = score(model_artifact(), applicant)
    except (InvalidApplicantError, ValueError) as exc:
        st.error(f"{t['invalid']}: {exc}")
        return
    c = st.columns(3)
    c[0].metric(t["pd"], pct(result["pd"]))
    colour = TIER_COLOURS[result["tier"]]
    c[1].markdown(f"<p class='ciq-note'>{t['tier']}</p><span class='ciq-tier' style='background:{colour}'>"
                  f"{TIER_LABELS[lang][result['tier']]}</span>", unsafe_allow_html=True)
    c[2].metric(t["flag"], t["yes"] if result["flagged"] else t["no"], f"{t['threshold']} {result['threshold']:.0%}",
                delta_color="off")
    drivers = result["drivers"].assign(feature=lambda d: d["feature"].map(lambda f: feature_label(f, lang)))
    reasons = reason_codes(result["drivers"], lang)
    st.markdown(f"**{t['reasons_title']}**")
    if reasons:
        items = "".join(f"<li>{html.escape(r)}</li>" for r in reasons)
        st.markdown(f"<ol class='ciq-reasons'>{items}</ol>", unsafe_allow_html=True)
    else:
        st.success(t["reasons_none"])
    fig = px.bar(drivers.iloc[::-1], x="shap_log_odds", y="feature", orientation="h", title=t["drivers"],
                 labels={"shap_log_odds": "SHAP (log-odds)", "feature": ""},
                 color=drivers.iloc[::-1]["shap_log_odds"] > 0,
                 color_discrete_map={True: RED, False: "#2F6B4F"})
    fig.update_layout(showlegend=False)
    st.plotly_chart(style_fig(fig, 320), use_container_width=True, theme="streamlit")
    st.caption(t["drivers_note"])


def about_tab(t: dict, metrics: dict) -> None:
    q = metrics["data_quality"]
    st.markdown(
        f"""
**{t['source']}:** Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository,
https://doi.org/10.24432/C55S3H — licensed CC BY 4.0.

| | |
|---|---|
| Raw records | {q['rows']:,} |
| After removing exact duplicates | {q['rows_after_cleaning']:,} |
| Missing values | {q['missing_values']} |
| Undocumented education codes folded into "Other" | {q['undocumented_education_codes']} |
| Undocumented marriage codes folded into "Other" | {q['undocumented_marriage_codes']} |
| Default rate | {pct(q['default_rate'], 2)} |
| Split (train / validation / test) | {metrics['split_sizes']['train']:,} / {metrics['split_sizes']['validation']:,} / {metrics['split_sizes']['test']:,} |

Code and full methodology: https://github.com/AAhmed339/CreditIQ-Risk-Analytics
"""
    )


def main() -> None:
    lang = st.sidebar.radio("Language / اللغة", ["ar", "en"], format_func={"ar": "العربية", "en": "English"}.get,
                            horizontal=True)
    t = STRINGS[lang]
    inject_css(rtl=lang == "ar")
    st.markdown(f"<div class='ciq-header'><h1>{t['title']}</h1><p>{t['subtitle']}</p></div>",
                unsafe_allow_html=True)
    full = load_portfolio()
    metrics = load_metrics()
    filtered = sidebar(t, full)
    tabs = st.tabs([t["tab_portfolio"], t["tab_drivers"], t["tab_model"], t["tab_fairness"], t["tab_scorer"],
                    t["tab_about"]])
    with tabs[0]:
        portfolio_tab(t, filtered, full)
    with tabs[1]:
        drivers_tab(t, filtered, metrics)
    with tabs[2]:
        model_tab(t, metrics)
    with tabs[3]:
        fairness_tab(t, metrics)
    with tabs[4]:
        scorer_tab(t, lang)
    with tabs[5]:
        about_tab(t, metrics)


main()
