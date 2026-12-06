# Intelligence Platform

Streamlit app for the Npontu assignment. You sign up, get a workspace, upload data (or generate a sample), run SQL checks, train a model, then use Snwolley to explain the results.

Two workflows are configured: customer churn and monthly sales forecasting. Field contracts and SQL live in YAML / `sql/`; the Python training paths are still task-specific.

## Run it

Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run streamlit_app.py
```

On macOS/Linux use `source .venv/bin/activate`. Put your Snwolley key in `.env` if you want AI Insights; everything else works without it.

## Flow

1. Sign up / log in (creates an empty workspace)
2. Pick churn or sales forecasting
3. On Dataset, upload CSV/ZIP/XLSX or generate a sample for the selected industry
4. Confirm field mappings, then run quality + SQL
5. Train from Machine Learning
6. Open AI Insights / Dashboard once you have results

## Settings

| Variable | Default | Notes |
|---|---:|---|
| `SNWOLLEY_API_KEY` | empty | Needed for AI Insights |
| `SNWOLLEY_API_URL` | assignment endpoint | |
| `APP_SECRET_KEY` | dev placeholder | Change outside local use |
| `DATABASE_PATH` | `data/platform.db` | Accounts / workspace metadata |
| `MODEL_DIR` | `artifacts` | Models + reports |
| `CACHE_DIR` | `artifacts/ai_cache` | AI cache folder setting |
| `STORAGE_DIR` | `storage` | Uploads + per-dataset DBs |
| `DATA_SEED` | `42` | Synthetic seed |
| `N_CUSTOMERS` | `5000` | Default sample size |
| `MAX_SYNTHETIC_ROWS` | `250000` | UI cap |
| `MAX_UPLOAD_MB` | `512` | Per file |
| `MAX_ROWS` | unset | Optional row cap |
| `ALLOWED_EXTENSIONS` | `zip,csv,xlsx` | |
| `SQL_QUERY_TIMEOUT_SECONDS` | `10` | Read-only query limit |
| `MAX_ANALYSIS_ROWS` | `10000` | Analysis row cap |
| `LOG_LEVEL` | `INFO` | |

Keep real keys in `.env`. Don't commit them.

## Layout

- `streamlit_app.py` — UI
- `app/` — auth, datasets, SQL, ML, AI, reporting
- `config/use_cases/` — contracts + workflow settings
- `config/industries.yaml` — synthetic profiles
- `sql/` — analysis / feature / quality queries
- `prompts/` — Snwolley templates
- `tests/` — unit tests
- `docs/` — design notes
- `notebooks/sql_ml_walkthrough.ipynb` — walkthrough on a ready dataset

Uploads and dataset DBs go under `STORAGE_DIR/{workspace_id}/datasets/{dataset_id}/`.

## Checks

```powershell
python -m unittest discover -s tests -v
python scripts/smoke_test.py
```

`smoke_test.py` uses temp storage and doesn't create a normal account.

## Assumptions, limitations and improvements

Short version: this is a local prototype (SQLite + Streamlit session state). YAML covers contracts and SQL wiring, but churn/sales still have their own training code. Monitoring is a written plan, not a live job.

Full write-up (assumptions, limits, and what I'd do with more time):
[docs/assumptions_limitations.md](docs/assumptions_limitations.md)

Other notes: [architecture](docs/architecture.md), [dataset upload](docs/dataset_upload.md), [AI controls](docs/ai_controls.md), [ER overview](docs/er_diagram.md), [monitoring notes](app/ml/monitoring_plan.md).
