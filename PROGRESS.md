# Progress log: five-project portfolio

Last updated: 2026-12-10. Each project lives in its own repository; this file is copied into each one.

## Blockers needing the owner

| Blocker | Status | What is needed |
|---|---|---|
| Creating repositories on GitHub | Refused: `403 Resource not accessible by integration`; the session may only create **private** repos | Grant the Claude GitHub App **Administration: Read and write** on all repositories (claude.ai/connect-github) and start a new session, **or** create the five empty repos manually |
| Public visibility | The session can only create private repos | Switch each repo to Public in Settings → Danger Zone |
| Live demo | Needs the owner's Streamlit Community Cloud login | Deploy `app/streamlit_app.py` from share.streamlit.io (free), then add the URL to the README |
| Power BI `.pbix` | Power BI Desktop not available (Windows only) | Rebuild from `dashboards/powerbi/` (kit provided) |

## Status

| # | Project | Status | Pushed to GitHub |
|---|---|---|---|
| 1 | CreditIQ-Risk-Analytics | **Complete and tested locally** (pipeline, SQL, stats, 4 models, SHAP, fairness, app, notebook, docs, 36 tests passing) | No (blocked, see above) |
| 2 | GameScope-Analytics | Not started | – |
| 3 | ArabicDoc-AI | Not started | – |
| 4 | Saudi-Job-Insights | Not started | – |
| 5 | Smart-Maintenance-AI | Not started | – |

## Project 1: CreditIQ checklist

- [x] Data: UCI dataset downloaded (30,000 rows; 29,965 after cleaning), CC BY 4.0, data dictionary, quality report
- [x] SQL: star schema, views, 10 named analytical queries, integrity checks
- [x] Statistics: chi-square/Cramér's V, Mann-Whitney, two-proportion z with CI, Wilson CIs, Spearman
- [x] Models: baseline, LR, RF, XGBoost; 5-fold CV random search; threshold on validation; test reported once
- [x] SHAP global + per applicant; fairness audit; with/without protected attributes
- [x] Streamlit app (AR/EN, RTL, mobile-checked); screenshots in `assets/screenshots/`
- [x] Power BI kit (DAX, M, model, page design); no PBIX (stated)
- [x] Executed notebook with error analysis
- [x] README (EN/AR), Arabic learning guide + interview Q&A, career content
- [x] Tests: 36 passing; ruff clean; GitHub Actions workflow written (runs once pushed)
- [ ] Push to GitHub (blocked)
- [ ] Deploy to Streamlit Community Cloud (needs owner login)

## Resume point

Next action: once the repos exist, push `CreditIQ-Risk-Analytics` (local commit ready), then start project 2
(GameScope). Data hosts allowed in the environment: archive.ics.uci.edu, huggingface.co, open.data.gov.sa,
www.stats.gov.sa.
