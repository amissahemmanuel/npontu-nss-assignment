from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.config import get_settings

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS workspaces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    industry TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id INTEGER NOT NULL,
    email TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'owner',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (workspace_id) REFERENCES workspaces(id)
);

CREATE TABLE IF NOT EXISTS workspace_settings (
    workspace_id INTEGER PRIMARY KEY,
    use_case_id TEXT,
    active_dataset_id TEXT,
    prediction_window_days INTEGER DEFAULT 30,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (workspace_id) REFERENCES workspaces(id)
);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    workspace_id INTEGER NOT NULL,
    use_case_id TEXT NOT NULL,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    row_counts_json TEXT,
    schema_json TEXT,
    mapping_json TEXT,
    quality_json TEXT,
    created_by INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (workspace_id) REFERENCES workspaces(id)
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id INTEGER NOT NULL,
    use_case_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    metrics_json TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (workspace_id) REFERENCES workspaces(id)
);

CREATE TABLE IF NOT EXISTS ai_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id INTEGER NOT NULL,
    cache_key TEXT NOT NULL,
    workflow TEXT NOT NULL,
    dataset_id TEXT,
    response_text TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(workspace_id, cache_key),
    FOREIGN KEY (workspace_id) REFERENCES workspaces(id)
);

CREATE TABLE IF NOT EXISTS plans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id INTEGER NOT NULL,
    plan_code TEXT NOT NULL,
    plan_name TEXT NOT NULL,
    monthly_price REAL NOT NULL,
    data_gb INTEGER NOT NULL,
    contract_months INTEGER NOT NULL,
    UNIQUE(workspace_id, plan_code),
    FOREIGN KEY (workspace_id) REFERENCES workspaces(id)
);

CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id INTEGER NOT NULL,
    customer_id TEXT NOT NULL,
    full_name TEXT NOT NULL,
    email TEXT,
    phone TEXT,
    region TEXT NOT NULL,
    signup_date TEXT NOT NULL,
    age_band TEXT,
    gender TEXT,
    UNIQUE(workspace_id, customer_id),
    FOREIGN KEY (workspace_id) REFERENCES workspaces(id)
);

CREATE TABLE IF NOT EXISTS subscriptions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id INTEGER NOT NULL,
    subscription_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    plan_code TEXT NOT NULL,
    start_date TEXT NOT NULL,
    end_date TEXT,
    status TEXT NOT NULL,
    auto_renew INTEGER NOT NULL DEFAULT 1,
    UNIQUE(workspace_id, subscription_id),
    FOREIGN KEY (workspace_id) REFERENCES workspaces(id)
);

CREATE TABLE IF NOT EXISTS billing_transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id INTEGER NOT NULL,
    txn_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    txn_date TEXT NOT NULL,
    amount REAL NOT NULL,
    status TEXT NOT NULL,
    days_late INTEGER DEFAULT 0,
    UNIQUE(workspace_id, txn_id),
    FOREIGN KEY (workspace_id) REFERENCES workspaces(id)
);

CREATE TABLE IF NOT EXISTS usage_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id INTEGER NOT NULL,
    event_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    event_date TEXT NOT NULL,
    data_gb REAL NOT NULL,
    voice_minutes REAL NOT NULL,
    UNIQUE(workspace_id, event_id),
    FOREIGN KEY (workspace_id) REFERENCES workspaces(id)
);

CREATE TABLE IF NOT EXISTS support_tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id INTEGER NOT NULL,
    ticket_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    opened_at TEXT NOT NULL,
    closed_at TEXT,
    category TEXT NOT NULL,
    severity TEXT NOT NULL,
    status TEXT NOT NULL,
    UNIQUE(workspace_id, ticket_id),
    FOREIGN KEY (workspace_id) REFERENCES workspaces(id)
);

CREATE INDEX IF NOT EXISTS idx_customers_ws ON customers(workspace_id);
CREATE INDEX IF NOT EXISTS idx_subs_ws_cust ON subscriptions(workspace_id, customer_id);
CREATE INDEX IF NOT EXISTS idx_billing_ws_cust ON billing_transactions(workspace_id, customer_id);
CREATE INDEX IF NOT EXISTS idx_usage_ws_cust ON usage_events(workspace_id, customer_id);
CREATE INDEX IF NOT EXISTS idx_tickets_ws_cust ON support_tickets(workspace_id, customer_id);
"""


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    settings = get_settings()
    path = db_path or settings.db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    with db_session(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(workspace_settings)")}
        if "active_dataset_id" not in columns:
            conn.execute("ALTER TABLE workspace_settings ADD COLUMN active_dataset_id TEXT")
        cache_columns = {row[1] for row in conn.execute("PRAGMA table_info(ai_cache)")}
        if "dataset_id" not in cache_columns:
            conn.execute("ALTER TABLE ai_cache ADD COLUMN dataset_id TEXT")
