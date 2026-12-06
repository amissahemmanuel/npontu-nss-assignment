# Dataset upload

New workspaces start empty. Pick a use case, then upload files or generate a sample. After profiling you confirm mappings, validate, and load. Only a ready dataset can feed quality checks, SQL, training, AI and reports.

## Files and caps

ZIP of CSVs, single CSVs, or XLSX (one table per sheet). CSV encoding tries UTF-8 / UTF-8 BOM / Latin-1. Empty files and blank/duplicate headers are rejected. Extensions come from `ALLOWED_EXTENSIONS`; ZIP/XLSX also need a sane archive signature. ZIP paths are checked for traversal.

| Setting | Default | Meaning |
|---|---:|---|
| `MAX_UPLOAD_MB` | `512` | Per-file size |
| `MAX_ROWS` | unset | Optional rows per table |
| `ALLOWED_EXTENSIONS` | `zip,csv,xlsx` | |
| `STORAGE_DIR` | `storage` | Raw files + dataset DBs |
| `MAX_SYNTHETIC_ROWS` | `250000` | Sample size cap |
| `SQL_QUERY_TIMEOUT_SECONDS` | `10` | Read-only SQL limit |
| `MAX_ANALYSIS_ROWS` | `10000` | Rows returned by one analysis query |

Raw files land under `STORAGE_DIR/{workspace_id}/datasets/{dataset_id}/raw/`.

## Mapping

Profile shows columns, inferred types, null %, uniques, ranges and masked samples. Suggestions use names, YAML synonyms and types. Confirm fields, date formats and category maps before loading.

Contracts are in `config/use_cases/*.yaml`. To tweak synonyms or allowed labels, edit the field there. New model task types still need feature + training code.

## Validation / load

Validation returns blockers and warnings with a suggested fix. Optional cleaning actions come from the contract. Load writes canonical tables into the dataset SQLite file; a failed write rolls back and marks the dataset failed.

Deleting a dataset removes its files, DB, artefacts and cached AI answers. Signup never auto-attaches demo data — samples are opt-in from the Dataset page.
