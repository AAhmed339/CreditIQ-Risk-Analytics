# Data

| | |
|---|---|
| Dataset | Default of Credit Card Clients |
| Publisher | UCI Machine Learning Repository |
| Citation | Yeh, I. (2009). Default of Credit Card Clients [Dataset]. https://doi.org/10.24432/C55S3H |
| Original study | Yeh, I. C., & Lien, C. H. (2009). *Expert Systems with Applications*, 36(2), 2473–2480 |
| License | Creative Commons Attribution 4.0 (CC BY 4.0) |
| Records | 30,000 clients (29,965 after removing 35 exact duplicates) |
| Period | Statements April–September 2005; outcome October 2005 |
| Currency | New Taiwan dollar (NT$) |

`data/raw/` is not committed. `scripts/run_pipeline.py` downloads the archive from UCI on first run.
`data/processed/credit_clean.csv.gz` is the cleaned file (redistributed under CC BY 4.0 with the
attribution above) so the dashboard can run without the pipeline. The SQLite database is rebuilt locally.

## Data dictionary (cleaned)

| Column | Type | Description |
|---|---|---|
| `client_id` | int | Row identifier from the source file |
| `limit_bal` | float | Credit limit (individual + supplementary), NT$ |
| `sex` | int | 1 male, 2 female. **Protected; audit only, not a model input** |
| `education` | int | 1 graduate school, 2 university, 3 high school, 4 other (codes 0/5/6 folded in) |
| `marriage` | int | 1 married, 2 single, 3 other (code 0 folded in). **Protected** |
| `age` | int | Years. **Protected** |
| `pay_status_{sep..apr}` | int | -2 no consumption, -1 paid in full, 0 revolving credit used, k = payment delayed k months (k ≤ 8; 9 = 9+) |
| `bill_amt_{sep..apr}` | int | Statement balance; negative = credit balance |
| `pay_amt_{sep..apr}` | int | Amount paid in that month (settles the previous month's statement) |
| `default_next_month` | int | 1 if the client defaulted in October 2005 (target) |
| `sex_label`, `education_label`, `marriage_label`, `age_band` | str | Display labels |

Engineered features (`src/creditiq/features.py`): `utilization_latest`, `utilization_avg`,
`payment_ratio_avg`, `months_delayed`, `max_delay`, `bill_trend`, `zero_payment_months`.

## Quality findings (raw file)

| Check | Result | Action |
|---|---|---|
| Missing values | 0 | none |
| Duplicate IDs | 0 | none |
| Rows identical except ID | 35 | dropped (would leak between train and test) |
| Undocumented education codes (0, 5, 6) | 345 rows | mapped to 4 = other |
| Undocumented marriage code (0) | 54 rows | mapped to 3 = other |
| Accounts with a negative bill in any month | 1,930 | kept: legitimate credit balances |
| `pay_status` = 1 (one month late) | 3,667 in Sep, 28 in Aug, ≤ 4 in Jul–Apr | kept; documented. Earlier months appear to code one-month delays differently, so the jump in Sep delinquency (14.8% → 22.7%) is largely a coding artefact, not a real deterioration |
| `pay_status` = 0 | common | not "on time": the source paper's codebook omits it; it means revolving credit was used |
