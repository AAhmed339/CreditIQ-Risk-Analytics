# CreditIQ: Credit Risk Analytics

[![CI](https://github.com/AAhmed339/CreditIQ-Risk-Analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/AAhmed339/CreditIQ-Risk-Analytics/actions/workflows/ci.yml)
· [العربية](README.ar.md)

Probability-of-default modelling and portfolio analytics for 30,000 credit card accounts (UCI, Taiwan 2005).
The project covers the full path from raw file to decision support: data validation, a SQL star schema,
statistical testing, a comparison of four models, SHAP explanations with plain-language reason codes, a fairness
review, population stability monitoring (PSI), and a bilingual Streamlit dashboard with an educational risk scorer.

<!-- media:start -->
**Documentation:** English · [العربية](README.ar.md)

![Demo of the app](assets/demo/creditiq-demo.gif)

Full 1080p walkthrough (MP4): [assets/demo/creditiq-demo.mp4](assets/demo/creditiq-demo.mp4)

**Live app:** [creditiq-risk-analytics.streamlit.app](https://creditiq-risk-analytics.streamlit.app) (Streamlit Community Cloud, no sign-in needed). The free tier sleeps after a period without visits; the first load then takes up to a minute.
<!-- media:end -->

## Business problem

A card issuer needs to know, one month ahead, which accounts are likely to miss their next payment so that
collections and credit-line decisions can be prioritised. Two constraints shape the solution:

- **Ranking is not enough.** Provisioning and pricing need *calibrated* probabilities, not only scores.
- **Decisions must be explainable and fair.** Sex, marital status and age should not drive the outcome.

### Analytical questions

1. How much of next-month default is explained by repayment behaviour versus demographics?
2. Which model ranks risk best on unseen accounts, and is it calibrated?
3. What does excluding protected attributes cost in accuracy, and do outcomes still differ by group?
4. Which accounts does the model miss, and why?

## Results at a glance

All figures come from `reports/metrics.json`, produced by `scripts/run_pipeline.py` (seed 42).
Test set: 5,993 accounts never used for training, tuning or model selection.

| Model (protected attributes excluded) | ROC-AUC | PR-AUC | KS | Brier | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Baseline (predict prior) | 0.500 | 0.221 | 0.000 | 0.172 | – | – | – |
| Logistic Regression | 0.752 | 0.517 | 0.397 | 0.141 | 0.526 | 0.517 | 0.521 |
| Random Forest | 0.776 | 0.559 | 0.425 | 0.136 | 0.512 | 0.559 | 0.534 |
| **XGBoost (selected)** | **0.779** | **0.564** | **0.429** | **0.135** | 0.506 | **0.583** | **0.542** |
| XGBoost *with* sex, marriage, age | 0.780 | 0.565 | 0.432 | 0.135 | 0.524 | 0.551 | 0.537 |

Precision, recall and F1 are at the threshold that maximises F1 on the validation set (0.266 for XGBoost).
Published results on this dataset are usually in the 0.77–0.79 ROC-AUC range, which matches these.

**Risk tiers (test set):**

| Tier | PD band | Share of accounts | Mean predicted PD | Observed default rate |
|---|---|---|---|---|
| Low | < 10% | 33.5% | 6.5% | 7.0% |
| Medium | 10–30% | 44.2% | 17.3% | 17.7% |
| High | 30–50% | 10.8% | 38.7% | 38.5% |
| Very High | ≥ 50% | 11.6% | 68.0% | 67.2% |

### Key findings

1. **Repayment history dominates.** September repayment status, maximum delay and number of delayed
   months are the top three SHAP features. Accounts two months late in September default at about 70%;
   accounts using revolving credit (status 0) at about 13%.
2. **Demographics are weak predictors.** All associations are statistically significant at n≈30,000, but
   Cramér's V is 0.073 for education, 0.039 for age band and 0.030 for marriage.
3. **Excluding protected attributes costs almost nothing:** ROC-AUC 0.7798 → 0.7791, PR-AUC 0.5654 → 0.5641.
4. **The model is well calibrated.** Predicted and observed default rates agree within about one point in every tier.
5. **Lower limits carry more risk.** Median limit is NT$90k for defaulters vs NT$150k for non-defaulters
   (Mann-Whitney, rank-biserial r = −0.24). This reflects the issuer's existing underwriting; it is not causal.
6. **Some defaulters are invisible in the data.** Many missed defaulters have clean recent histories, so
   statement data alone caps recall (see the error analysis in the notebook).
7. **The September delinquency spike is mostly a coding artefact.** Status 1 ("one month late") appears
   3,667 times in September and almost never in earlier months, so the apparent rise from 14.8% to 22.7%
   should not be read as a real deterioration. The model is unaffected (same coding in train and test), but a
   trend report built naively on this field would mislead.

### Recommendations

- Use the **Very High** tier (12% of accounts, 67% observed default) for early collections contact, and the
  **High** tier for payment-plan offers rather than line cuts.
- Freeze limit increases once an account has any delayed month. Default rate rises from 11.7% with no
  delayed months to 29.9% with one, 38.8% with two and 70.3% when all six months are late.
- Add income or bureau data before deploying: it is the only way to reach the defaulters whose
  statements look clean.
- Keep protected attributes out of the model and monitor the age and education gaps reported below.

## Data

UCI *Default of Credit Card Clients* (Yeh, 2009), CC BY 4.0: 30,000 rows and 23 attributes, with six monthly
statements (Apr–Sep 2005) and a default flag for October 2005. See [data/README.md](data/README.md) for the
data dictionary and quality findings: 35 exact duplicates removed, 399 undocumented category codes mapped,
no missing values.

## Architecture

```mermaid
flowchart LR
    A[UCI archive] -->|download + schema check| B[data.py<br/>validate, clean]
    B --> C[(SQLite star schema<br/>sql/01_schema.sql)]
    C --> D[sql/02_views.sql<br/>sql/03_analysis.sql]
    B --> E[features.py<br/>7 behavioural features]
    E --> F[stats.py<br/>tests + CIs]
    E --> G[modeling.py<br/>pipelines, CV tuning,<br/>threshold, tiers]
    G --> H[explain.py SHAP<br/>fairness.py]
    G --> I[(models/pd_model.joblib)]
    I --> P[monitoring.py<br/>PSI stability report]
    D & F & H --> J[reports/metrics.json<br/>reports/figures]
    I & J --> K[Streamlit app]
    C --> L[export_powerbi.py] --> M[Power BI kit]
```

| Layer | Module | Responsibility |
|---|---|---|
| Ingestion | `src/creditiq/data.py` | Download, schema validation, quality report, cleaning rules |
| Storage | `sql/`, `database.py` | Star schema with constraints and indexes, reporting views, named analytical queries |
| Features | `features.py` | Utilisation, payment ratio, delay counts, balance trend; leakage-free by construction |
| Statistics | `stats.py` | Chi-square + Cramér's V, Mann-Whitney + rank-biserial, two-proportion z with CI, Wilson intervals |
| Modelling | `modeling.py` | Stratified 60/20/20 split, sklearn pipelines, randomised 5-fold CV search, threshold selection, risk tiers |
| Explainability | `explain.py`, `reasons.py`, `fairness.py` | TreeSHAP global and per-applicant, bilingual reason codes, group TPR/FPR/flag-rate/calibration gaps |
| Monitoring | `monitoring.py`, `scripts/stability_report.py` | Population Stability Index for the score and key features against the training sample |
| Serving | `scoring.py`, `app/` | Input validation, scoring, bilingual dashboard |

## Methodology

**Cleaning.** Undocumented `education` codes (0, 5, 6) and `marriage` code (0) are folded into "Other"
rather than dropped, keeping 399 rows. Rows identical on every column except the ID are removed, because they
could land in both train and test. Negative bills are credit balances and are kept.

**SQL.** A star schema with `fact_account` (one row per client) and `fact_statement` (one row per client-month)
around `dim_client`, `dim_month`, `dim_education` and `dim_marriage`. CHECK constraints, foreign keys and indexes
are included. `03_analysis.sql` uses CTEs, window functions (`NTILE`, `LAG`, `ROW_NUMBER`), subqueries and views,
and ends with integrity checks that the test suite asserts return zero.

**Features.** Seven behavioural ratios derived only from April–September data, so they cannot leak the
October outcome. `payment_ratio_avg` pairs each payment with the *previous* month's bill, following the UCI layout.

**Statistics.** Effect sizes are reported next to p-values, because at this sample size significance is
guaranteed. Default-rate confidence intervals use the Wilson method.

**Modelling.**
- Split: stratified 60/20/20 train/validation/test. The data is one cross-section with a single outcome
  month, so a temporal split is not possible; this is a known limitation.
- Candidates: prior-only baseline, logistic regression (scaled), random forest and XGBoost, each in a
  `Pipeline` with its preprocessing.
- Tuning: `RandomizedSearchCV` with 5-fold stratified CV on the training set, scored on PR-AUC because
  defaults are the 22% minority.
- Imbalance: handled at the decision threshold, not with class weights or resampling, so the output
  stays a calibrated probability. The threshold is chosen on validation to maximise F1.
- Selection: highest validation PR-AUC among the fair models. The test set is used only once, for reporting.
- Fairness: the production model excludes sex, marriage and age. A second XGBoost with them included
  measures the cost of the exclusion. Group metrics are computed on the test set.

## Fairness review

| Attribute | Flag-rate ratio (min/max) | TPR gap | FPR gap | Max calibration gap |
|---|---|---|---|---|
| Sex | 0.84 | 0.021 | 0.046 | 0.014 |
| Age band | 0.67 | 0.173 | 0.045 | 0.100 |
| Education | 0.22 | 0.421 | 0.140 | 0.056 |

Sex passes the four-fifths reference. The age and education gaps are larger. They partly reflect real
differences in repayment history, and partly small groups: the oldest age band and the "Other" education
group are small in the test set. `education` is still a model input, and in many jurisdictions its use
would need legal review. That decision is left explicit rather than hidden.

## Stability monitoring

Before a score is trusted on a new batch of accounts, `scripts/stability_report.py` compares the predicted PD and
the key behavioural features with the training sample using the Population Stability Index (PSI).

| PSI | Reading |
|---|---|
| < 0.10 | Stable |
| 0.10–0.25 | Moderate shift, review before use |
| ≥ 0.25 | Significant shift, revalidate the model |

Baseline (training vs test split): score PSI 0.0008, worst feature 0.0025, all stable, as expected from a random
split. The output is in [reports/stability.json](reports/stability.json).

```bash
python scripts/stability_report.py                    # baseline
python scripts/stability_report.py --current new.csv  # a new batch in the cleaned schema
```

## Dashboard

`app/streamlit_app.py` has six tabs, all with Arabic (RTL) and English (LTR) support:

| Tab | Content |
|---|---|
| Portfolio | KPIs vs portfolio, monthly delinquency and collection trend, education × age heatmap, CSV export |
| Risk drivers | Default rate by repayment status, utilisation and delay count; statistical test table |
| Model performance | Model comparison, risk tiers (predicted vs observed), SHAP importance, ROC/PR curves |
| Fairness | Group metrics and the accuracy cost of excluding protected attributes |
| Risk scorer | Editable six-month history, PD, tier, the main reasons for the estimate in plain language, and per-applicant SHAP drivers, with input validation |
| Method & data | Source, licence, quality summary |

Sidebar filters (education, age band, sex) apply to the Portfolio and Risk drivers tabs.

Power BI: see [dashboards/powerbi/README.md](dashboards/powerbi/README.md). It contains the data model,
DAX measures, Power Query and page designs. No `.pbix` is included, because Power BI Desktop was not
available to build and verify one.

<!-- gallery:start -->
## Screenshots

Real captures of the running app at 1920 px width, taken with Playwright.

### English interface

<table>
<tr><td width="50%"><img src="assets/screenshots/en/01_portfolio.png" alt="Portfolio overview: default rate, exposure and risk tiers"><br><sub>Portfolio overview: default rate, exposure and risk tiers</sub></td><td width="50%"><img src="assets/screenshots/en/01_portfolio_filtered.png" alt="Portfolio filtered from the sidebar"><br><sub>Portfolio filtered from the sidebar</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/en/02_risk_drivers.png" alt="Risk drivers: repayment history and SHAP importance"><br><sub>Risk drivers: repayment history and SHAP importance</sub></td><td width="50%"><img src="assets/screenshots/en/03_model_performance.png" alt="Model performance: ROC/PR, calibration, model comparison"><br><sub>Model performance: ROC/PR, calibration, model comparison</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/en/04_fairness.png" alt="Fairness review by sex, education and age"><br><sub>Fairness review by sex, education and age</sub></td><td width="50%"><img src="assets/screenshots/en/05_risk_scorer.png" alt="Applicant risk scorer"><br><sub>Applicant risk scorer</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/en/05_risk_scorer_late_payer.png" alt="Scoring the 'late payer' preset"><br><sub>Scoring the 'late payer' preset</sub></td><td width="50%"><img src="assets/screenshots/en/06_about.png" alt="About the data and method"><br><sub>About the data and method</sub></td></tr>
</table>

### Arabic interface (RTL)

<table>
<tr><td width="50%"><img src="assets/screenshots/ar/01_portfolio.png" alt="Portfolio overview: default rate, exposure and risk tiers"><br><sub>Portfolio overview: default rate, exposure and risk tiers</sub></td><td width="50%"><img src="assets/screenshots/ar/01_portfolio_filtered.png" alt="Portfolio filtered from the sidebar"><br><sub>Portfolio filtered from the sidebar</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/ar/02_risk_drivers.png" alt="Risk drivers: repayment history and SHAP importance"><br><sub>Risk drivers: repayment history and SHAP importance</sub></td><td width="50%"><img src="assets/screenshots/ar/03_model_performance.png" alt="Model performance: ROC/PR, calibration, model comparison"><br><sub>Model performance: ROC/PR, calibration, model comparison</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/ar/04_fairness.png" alt="Fairness review by sex, education and age"><br><sub>Fairness review by sex, education and age</sub></td><td width="50%"><img src="assets/screenshots/ar/05_risk_scorer.png" alt="Applicant risk scorer"><br><sub>Applicant risk scorer</sub></td></tr>
<tr><td width="50%"><img src="assets/screenshots/ar/05_risk_scorer_late_payer.png" alt="Scoring the 'late payer' preset"><br><sub>Scoring the 'late payer' preset</sub></td><td width="50%"><img src="assets/screenshots/ar/06_about.png" alt="About the data and method"><br><sub>About the data and method</sub></td></tr>
</table>

<p><img src="assets/screenshots/ar/mobile_home.png" width="260" alt="Mobile"><br><sub>Mobile view (Arabic)</sub></p>

<!-- gallery:end -->

## Installation and usage

Python 3.11–3.13.

```bash
git clone https://github.com/AAhmed339/CreditIQ-Risk-Analytics.git
cd CreditIQ-Risk-Analytics
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python scripts/run_pipeline.py          # ~6 min on 4 cores: download, SQL, stats, training, figures
streamlit run app/streamlit_app.py      # dashboard at http://localhost:8501
python scripts/stability_report.py      # optional: PSI stability report
python scripts/export_powerbi.py        # optional: CSVs for Power BI
sqlite3 data/processed/creditiq.db < sql/03_analysis.sql   # optional: run the SQL directly
```

The repository already includes the trained model, metrics and cleaned data, so the dashboard runs without
the pipeline.

## Testing

```bash
pytest                 # 54 tests
ruff check .
```

| Suite | Covers |
|---|---|
| `test_data.py` | Quality report, cleaning rules, validation errors, input immutability |
| `test_features.py` | Hand-computed feature values, zero-division safety, protected-attribute exclusion |
| `test_sql.py` | Every named query runs, integrity checks, SQL KPIs equal pandas, constraint enforcement |
| `test_modeling.py` | Tier boundaries, metric correctness, Wilson CI against reference, fairness metrics |
| `test_monitoring.py` | PSI against a hand calculation, edge cases, stability report on the committed model |
| `test_reasons.py` | Labels for every model feature in both languages, value formatting, reason ordering |
| `test_scoring_and_app.py` | Risk ordering of profiles, invalid-input rejection, end-to-end Streamlit run in both languages |

CI (GitHub Actions) lints, runs the unit tests, reproduces the pipeline with a reduced search, then runs
the integration tests.

## Deployment

The app runs on Streamlit Community Cloud (free tier) with entry point `app/streamlit_app.py`. The free tier
sleeps after inactivity, so the first load can take up to a minute. The `cloud-install` workflow checks that the
dependencies install on the Python versions the platform uses. The model (`models/pd_model.joblib`) and the cleaned data (`data/processed/credit_clean.csv.gz`) are committed, so the app starts without running the pipeline. No secrets are needed.

## Project structure

```
├── app/                 Streamlit app, UI strings (ar/en), example profiles
├── assets/screenshots/  Screenshots of the running app
├── dashboards/powerbi/  Power BI build kit (DAX, M, model, page design)
├── data/                README + cleaned data (raw is downloaded)
├── docs/                Arabic learning guide
├── models/              Trained pipeline + threshold (joblib)
├── notebooks/           Executed walkthrough with error analysis
├── reports/             metrics.json, stability.json, figures
├── scripts/             run_pipeline.py, stability_report.py, export_powerbi.py
├── sql/                 Schema, views, analytical queries
├── src/creditiq/        Package
└── tests/
```

## Limitations

- The data is from 2005 Taiwan. Behaviour, regulation and products differ from any current market.
- With one outcome month, out-of-time validation is impossible, and stability over time is untested.
- There is no income, employment or bureau data, which limits recall on first-time defaulters.
- "Default" here is the dataset's definition (payment default in October 2005), not a Basel 90-days-past-due default.
- SHAP values explain the model, not causal effects in the world.

## Future improvements

- Out-of-time validation on a dataset with several outcome periods, with the PSI report run on every batch
- Cost-sensitive threshold using loss-given-default and collection cost assumptions
- Monotonic constraints in XGBoost for regulatory explainability

## Disclaimer

The risk scorer is an educational demonstration. It must not be used for real credit decisions.

## License and author

Code: MIT. Data: CC BY 4.0, © the dataset authors (see [data/README.md](data/README.md)).

**Ahmed Aljabri**: Data Analytics | Business Intelligence | Artificial Intelligence
M.Sc. Artificial Intelligence · B.Sc. Computer Science · PMP®
[GitHub](https://github.com/AAhmed339) · [Portfolio](https://aahmed339.github.io)

