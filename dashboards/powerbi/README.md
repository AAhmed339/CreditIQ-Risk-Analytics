# Power BI report: build kit

**Status.** This repository does **not** contain a `.pbix`/`.pbip` file. Power BI Desktop runs only on
Windows and was not available in the environment where this project was built, and a report file that
has never been opened and checked would not be trustworthy. Everything needed to rebuild the report is
provided instead, and the same analysis is available now in the Streamlit dashboard (`app/`).

| Provided | File |
|---|---|
| Star-schema tables + model scores | `python scripts/export_powerbi.py` → `dashboards/powerbi/data/` |
| Power Query (M) per table | `power_query.m` |
| DAX measures | `measures.dax` |
| Model, relationships, page design | this file |

## Data model

```mermaid
erDiagram
    dim_client ||--|| fact_account : client_id
    dim_client ||--o{ fact_statement : client_id
    dim_client ||--|| fact_score : client_id
    dim_month ||--o{ fact_statement : month_key
    dim_education ||--o{ dim_client : education_key
    dim_marriage ||--o{ dim_client : marriage_key
```

Relationships (all single-direction, one-to-many from the dimension):

| From (one) | To (many) | Key |
|---|---|---|
| `dim_client` | `fact_account` | `client_id` (1:1, set to single direction dim → fact) |
| `dim_client` | `fact_statement` | `client_id` |
| `dim_client` | `fact_score` | `client_id` |
| `dim_month` | `fact_statement` | `month_key` |
| `dim_education` | `dim_client` | `education_key` (snowflaked; acceptable at 4 rows) |
| `dim_marriage` | `dim_client` | `marriage_key` |

Model hygiene: hide all key columns from report view, set `dim_month[month_label]` to sort by
`month_key`, `fact_score[risk_tier]` to sort by `tier_order`, and set `limit_bal`, `bill_amt`, `pay_amt`
to *Do not summarize*-free currency format `#,0`.

## Report pages

1. **Executive overview.** KPI cards: `Accounts`, `Default Rate` (conditional colour from
   `Default Rate Colour`), `Limit Held by Defaulters %`, `Delinquency Rate` for Sep-2005. Line + column
   combo of `Delinquency Rate` and `Collection Ratio` by `month_label`. Slicers: education, age band, sex.
2. **Segment analysis.** Matrix of `Default Rate` by `education_name` × `age_band` with background
   conditional formatting; drill-down hierarchy education → age band → sex. Bar chart of `Default Rate`
   by `status_group` (Sep-2005 filter on `dim_month`).
3. **Risk tiers.** Clustered column of `Tier Share` and `Default Rate` by `risk_tier`; card for
   `Observed / Expected`. Report tooltip page showing `Accounts`, `Avg Predicted PD`, `Avg Utilization`
   for the hovered tier.
4. **Client drill-through.** Drill-through on `client_id`: table of the six `fact_statement` rows,
   line chart of `bill_amt` vs `pay_amt` by month, card with `predicted_pd` and `risk_tier`.

Theme: navy `#0B1F3A`, gold `#B8892B`, background `#FFFFFF`, panel `#F4F1EA`, risk scale
`#2F6B4F` → `#B8892B` → `#C0632B` → `#A23B3B`.

## Rebuild steps

1. `python scripts/run_pipeline.py` then `python scripts/export_powerbi.py`.
2. Power BI Desktop → *Get data → Blank query* → paste each block from `power_query.m`; create the
   `DataFolder` parameter first.
3. Create relationships as in the table above (Model view).
4. *New table* `_Measures = {BLANK()}`; add each measure from `measures.dax`.
5. Build the four pages; save as `.pbip` to keep the report diff-able in Git.
