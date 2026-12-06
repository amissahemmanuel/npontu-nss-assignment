# Assumptions, limitations and planned improvements

## Assumptions

- One workspace per signup is enough for the prototype.
- Uploaded files are mapped to the selected use case before they become the active dataset.
- All generated data is synthetic. Nothing here claims real-world ISP performance.
- The two implemented workflows are customer churn and monthly sales forecasting.
- A Snwolley test key is available when AI Insights are needed; the rest of the app runs without it.
- Streamlit + SQLite is an acceptable stack for a local demo, not a hosted multi-tenant service.

## Limitations

- Auth is basic (hashed passwords + Streamlit session). No SSO, MFA or hard RBAC.
- Dataset load and model training run inside the Streamlit process, so large jobs can block the UI.
- YAML drives field contracts and SQL wiring, but each model still has its own feature/train path in Python.
- Snwolley is capped at a low request rate; caching helps, but live exploration during a demo is constrained.
- Email/phone scrubbing is pattern-based. It is not a full PII filter.
- The monitoring note is documentation only. PSI/AUC checks are not automated.
- PDF exports are text and tables. Charts live in the app and HTML report.
- PDF export of the dashboard report fails in some environments. HTML export works and is the supported fallback.
- Signup does not validate email addresses or require email verification, so invalid or unreachable emails can be accepted.
- Forecast quality depends on having enough continuous billing history in the mapped data.
- Synthetic data generation covers the four supported industries only. Businesses that select "Other" at signup cannot generate synthetic data; they must upload their own dataset or use the closest industry's sample data. The upload path works for any industry.

## What I would improve with more time

- Finish a true config-first model path so a third use case needs less custom Python.
- Move training and heavy SQL offline (queue / scheduled job) and keep the UI for review only.
- Persist login sessions properly and add analyst vs executive views.
- Wire the monitoring plan: weekly PSI/KS, score-distribution checks, and simple retrain triggers.
- Put charts into the PDF export, or switch to a richer HTML→PDF path.
- Swap SQLite for PostgreSQL (or a warehouse) once volumes leave the laptop.
- Harden AI review: better PII detection, stricter groundedness checks, and an explicit approve-before-export step.
- Fix PDF export (root-cause the rendering error, document any required dependency, and fall back to HTML with a clear message).
- Add server-side email validation, case-insensitive uniqueness, and a single-use expiring verification link, plus signup and login rate limiting.
- Pre-generate the executive summary at the end of training so demos are not stuck on the 5 req/min limit.
- Support "Other" with a custom profile: let users define their own fields (name, type, range, categories) so the generator can build matching synthetic data from configuration, with optional AI-suggested profiles that the user confirms.
