# Architecture

Local Streamlit app. Account/workspace metadata sits in one SQLite file (`DATABASE_PATH`). Each uploaded or generated dataset gets its own SQLite file under `STORAGE_DIR`.

## Run path

1. Sign up → empty workspace
2. Pick a use case
3. Upload files or generate a sample
4. Profile → map fields → validate → load into the dataset DB
5. Quality + SQL against that DB
6. Train from the ML page (explicit click)
7. AI Insights gets aggregates + model summaries; reports reuse the same numbers

## Config

Use cases live in `config/use_cases/`. YAML covers fields, synonyms, validation, and which SQL/prompts to use. SQL is under `sql/`, prompts under `prompts/`.

The upload/mapping UI follows the YAML contract. The churn and sales trainers are still separate code paths, so a new contract alone is not a full new model.

## Isolation

Dataset reads always go through workspace id + dataset id. Queries bind `workspace_id`. Model artefacts and AI cache keys include the dataset id so switching datasets doesn't silently reuse the wrong results.

Snwolley calls stay server-side. We send aggregates, not customer-level feature rows. Email/phone-ish strings get redacted before prompts/logs — it's a basic scrub, not a full PII product.

## Scale later

If this left the laptop: managed auth, a real server DB, background jobs for heavy training, a secrets manager, and proper monitoring. None of that is in this build.
