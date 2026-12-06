# Storage overview

Platform DB: accounts, workspaces, dataset metadata, pipeline runs, AI cache.

Each ready dataset has its own SQLite file with the business tables.

```mermaid
erDiagram
    WORKSPACES ||--o{ USERS : owns
    WORKSPACES ||--|| WORKSPACE_SETTINGS : configures
    WORKSPACES ||--o{ DATASETS : contains
    WORKSPACES ||--o{ PIPELINE_RUNS : records
    WORKSPACES ||--o{ AI_CACHE : stores
    CUSTOMERS ||--o{ SUBSCRIPTIONS : has
    CUSTOMERS ||--o{ BILLING_TRANSACTIONS : pays
    CUSTOMERS ||--o{ USAGE_EVENTS : generates
    CUSTOMERS ||--o{ SUPPORT_TICKETS : opens
    PLANS ||--o{ SUBSCRIPTIONS : covers
```

Canonical tables in a dataset file: `customers`, `plans`, `subscriptions`, `billing_transactions`, `usage_events`, `support_tickets`. Field details live in the use-case YAML.

`datasets.mapping_json` / `schema_json` / `quality_json` keep the mapping, profile and validation notes. Active dataset is stored in workspace settings and checked against the signed-in workspace before use.
