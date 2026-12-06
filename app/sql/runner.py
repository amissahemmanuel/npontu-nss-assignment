from __future__ import annotations

import re
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Environment, StrictUndefined

from app.config import ROOT_DIR, get_settings
from app.db.connection import db_session, init_db
from app.data.mapping import mapping_template_context
from app.logging_setup import get_logger

logger = get_logger(__name__)


def _render_sql_template(
    sql_text: str, contract: dict[str, Any] | None, mapping: dict[str, Any] | None = None
) -> str:
    if contract is None:
        raise ValueError("A use-case data contract is required to render SQL templates.")
    context = mapping_template_context(contract, mapping)
    return Environment(undefined=StrictUndefined, autoescape=False).from_string(sql_text).render(**context)

def _split_sql_statements(sql_text: str) -> list[str]:
    parts = []
    buf: list[str] = []
    for line in sql_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("--"):
            continue
        buf.append(line)
        if stripped.endswith(";"):
            stmt = "\n".join(buf).strip().rstrip(";").strip()
            if stmt:
                parts.append(stmt)
            buf = []
    trailing = "\n".join(buf).strip()
    if trailing:
        parts.append(trailing)
    return parts


def _bind_params(sql: str, params: dict[str, Any]) -> tuple[str, tuple[Any, ...]]:
    names = re.findall(r":([a-zA-Z_][a-zA-Z0-9_]*)", sql)
    values = []
    for name in names:
        if name not in params:
            raise KeyError(f"Missing SQL parameter: {name}")
        values.append(params[name])
    qsql = re.sub(r":[a-zA-Z_][a-zA-Z0-9_]*", "?", sql)
    return qsql, tuple(values)


def run_sql_file(path: Path, params: dict[str, Any], db_path: Path | None = None,
                 contract: dict[str, Any] | None = None,
                 mapping: dict[str, Any] | None = None) -> list[pd.DataFrame]:
    init_db(db_path)
    text = _render_sql_template(path.read_text(encoding="utf-8"), contract, mapping)
    statements = _split_sql_statements(text)
    frames: list[pd.DataFrame] = []
    settings = get_settings()
    deadline = time.monotonic() + max(1, settings.sql_query_timeout_seconds)
    with db_session(db_path) as conn:
        conn.execute("PRAGMA query_only = ON")
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 1000)
        for stmt in statements:
            qsql, values = _bind_params(stmt, params)
            cursor = conn.execute(qsql, values)
            rows = cursor.fetchmany(max(1, settings.max_analysis_rows) + 1)
            columns = [description[0] for description in cursor.description or []]
            df = pd.DataFrame(rows[: max(1, settings.max_analysis_rows)], columns=columns)
            frames.append(df)
    return frames


def run_data_quality(
    workspace_id: int,
    prediction_date: str = "2025-11-01",
    quality_sql_dir: str | Path | None = None,
    db_path: Path | None = None,
    contract: dict[str, Any] | None = None,
    mapping: dict[str, Any] | None = None,
) -> pd.DataFrame:
    if not contract:
        raise ValueError("A use-case data contract is required for quality checks.")
    init_db(db_path)
    identifier = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    results: list[dict[str, Any]] = []
    configured = {item.get("id"): item for item in contract.get("quality_checks", [])}
    mapped_fields = (mapping or {}).get("fields", mapping or {})
    has_upload_mapping = bool(mapping and mapped_fields)
    def record(check_id: str, check_name: str, logical: str, column: str | None, count: int, total: int, fix: str) -> None:
        definition = configured.get(check_id, {})
        threshold = definition.get("threshold", 0)
        results.append({
            "check_id": check_id, "check_name": check_name, "table": logical,
            "column": column, "issue_count": int(count),
            "issue_percentage": round(100 * count / max(total, 1), 2),
            "status": "fail" if count > threshold else "pass",
            "severity": definition.get("severity", "warning"),
            "examples": "[masked; sample values are not logged]" if count else "[]",
            "suggested_fix": definition.get("suggested_fix", fix),
        })
    with db_session(db_path) as conn:
        for logical_table, table_spec in contract.get("tables", {}).items():
            table = table_spec.get("table_name")
            if not isinstance(table, str) or not identifier.fullmatch(table):
                raise ValueError(f"Invalid table identifier in contract: {logical_table}")
            exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
            if not exists:
                if table_spec.get("required", False):
                    record("required_table", "Required table exists", logical_table, None, 1, 1, "Upload and map this required table.")
                continue
            table_count = int(conn.execute(f'SELECT COUNT(*) FROM "{table}" WHERE workspace_id=?', (workspace_id,)).fetchone()[0])
            for field, spec in table_spec.get("fields", {}).items():
                if has_upload_mapping and not mapped_fields.get(logical_table, {}).get(field, {}).get("source_column"):
                    continue
                if not identifier.fullmatch(field):
                    raise ValueError(f"Invalid field identifier in contract: {logical_table}.{field}")
                if spec.get("required"):
                    missing = conn.execute(f'SELECT COUNT(*) FROM "{table}" WHERE workspace_id=? AND "{field}" IS NULL', (workspace_id,)).fetchone()[0]
                    record("required_values", "Required values present", logical_table, field, int(missing), table_count, "Fill or remove rows with missing required values.")
                if spec.get("type") == "numeric" and (spec.get("min") is not None or spec.get("max") is not None):
                    predicates, params = [], [workspace_id]
                    if spec.get("min") is not None:
                        predicates.append(f'CAST("{field}" AS REAL) < ?')
                        params.append(spec["min"])
                    if spec.get("max") is not None:
                        predicates.append(f'CAST("{field}" AS REAL) > ?')
                        params.append(spec["max"])
                    invalid = conn.execute(f'SELECT COUNT(*) FROM "{table}" WHERE workspace_id=? AND "{field}" IS NOT NULL AND ({" OR ".join(predicates)})', params).fetchone()[0]
                    record("contract_range", "Values within contract range", logical_table, field, int(invalid), table_count, "Correct values outside the configured range.")
                allowed = spec.get("allowed_values")
                if allowed:
                    values = conn.execute(f'SELECT DISTINCT "{field}" FROM "{table}" WHERE workspace_id=? AND "{field}" IS NOT NULL', (workspace_id,)).fetchall()
                    invalid_values = [str(row[0]) for row in values if str(row[0]) not in allowed]
                    record("allowed_values", "Allowed categorical values", logical_table, field, len(invalid_values), max(len(values), 1), "Map source categories to configured allowed values.")
            primary_key = table_spec.get("primary_key")
            if has_upload_mapping and not mapped_fields.get(logical_table, {}).get(primary_key, {}).get("source_column"):
                primary_key = None
            if primary_key:
                if not identifier.fullmatch(primary_key):
                    raise ValueError(f"Invalid primary key in contract: {logical_table}")
                duplicates = conn.execute(f'SELECT COUNT(*) FROM (SELECT "{primary_key}" FROM "{table}" WHERE workspace_id=? GROUP BY "{primary_key}" HAVING COUNT(*)>1)', (workspace_id,)).fetchone()[0]
                record("primary_key_unique", "Primary key uniqueness", logical_table, primary_key, int(duplicates), table_count, "Make primary-key values unique.")
            minimum = int(table_spec.get("minimum_rows", 0))
            count = table_count
            if count < minimum:
                record("minimum_rows", "Minimum row requirement", logical_table, None, minimum-count, minimum, f"Provide at least {minimum} rows for this table.")
    return pd.DataFrame(results, columns=["check_id", "check_name", "table", "column", "issue_count", "issue_percentage", "status", "severity", "examples", "suggested_fix"])


def run_feature_extraction(
    workspace_id: int,
    prediction_date: str,
    sql_path: str | Path,
    db_path: Path | None = None,
    contract: dict[str, Any] | None = None,
    mapping: dict[str, Any] | None = None,
) -> pd.DataFrame:
    path = Path(sql_path)
    if not path.is_absolute():
        path = ROOT_DIR / path
    frames = run_sql_file(
        path,
        {"workspace_id": workspace_id, "prediction_date": prediction_date},
        db_path=db_path,
        contract=contract,
        mapping=mapping,
    )
    if not frames:
        return pd.DataFrame()
    return frames[0]


def latest_sales_prediction_date(workspace_id: int, fallback: str, db_path: Path | None = None, contract: dict[str, Any] | None = None) -> str:
    from datetime import date

    contract = contract or {}
    table = contract.get("tables", {}).get("billing_transactions", {}).get("table_name")
    billing_fields = contract.get("tables", {}).get("billing_transactions", {}).get("fields", {})
    column = next((name for name, spec in billing_fields.items() if spec.get("type") == "date"), None)
    if not isinstance(table, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table) or not column or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", column):
        raise ValueError("Sales contract must declare safe billing table and date field identifiers.")
    with db_session(db_path) as conn:
        row = conn.execute(
            f'SELECT MAX("{column}") AS latest FROM "{table}" WHERE workspace_id = ?',
            (workspace_id,),
        ).fetchone()
    latest = row["latest"] if row else None
    if not latest:
        return fallback
    month = date.fromisoformat(str(latest)[:10]).replace(day=1)
    if month.month == 12:
        return date(month.year + 1, 1, 1).isoformat()
    return date(month.year, month.month + 1, 1).isoformat()


def run_analysis_pack(
    workspace_id: int,
    prediction_date: str,
    analysis_dir: str | Path,
    db_path: Path | None = None,
    contract: dict[str, Any] | None = None,
    mapping: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    directory = Path(analysis_dir)
    if not directory.is_absolute():
        directory = ROOT_DIR / directory
    results: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.sql")):
        if path.name == "feature_extraction.sql":
            continue
        query_config = _analysis_config(contract, path.name)
        mapped_fields = (mapping or {}).get("fields", mapping or {})
        missing_fields = [
            field_path for field_path in query_config.get("required_fields", [])
            if mapping is not None and (
                len(field_path.split(".", 1)) != 2
                or not mapped_fields.get(field_path.split(".", 1)[0], {}).get(field_path.split(".", 1)[1], {}).get("source_column")
            )
        ]
        if missing_fields:
            results.append({
                "file": path.name,
                "title": query_config.get("title", path.stem.replace("_", " ").title()),
                "dataframe": pd.DataFrame(),
                "interpretation": "Skipped because the mapped dataset is missing required fields: " + ", ".join(missing_fields),
                "techniques": _detect_techniques(path.read_text(encoding="utf-8")),
                "status": "skipped",
            })
            continue
        frames = run_sql_file(
            path,
            {"workspace_id": workspace_id, "prediction_date": prediction_date},
            db_path=db_path,
            contract=contract,
            mapping=mapping,
        )
        df = frames[0] if frames else pd.DataFrame()
        results.append(
            {
                "file": path.name,
                "title": query_config.get("title", path.stem.replace("_", " ").title()),
                "dataframe": df,
                "interpretation": _interpret_result(query_config, df),
                "techniques": _detect_techniques(path.read_text(encoding="utf-8")),
                "status": "completed",
            }
        )
        logger.info("Ran analysis SQL %s rows=%s", path.name, len(df))
    return results


def _analysis_config(contract: dict[str, Any] | None, filename: str) -> dict[str, Any]:
    for query in (contract or {}).get("analysis_queries", []):
        if query.get("template") == filename:
            return query
    return {}


def _interpret_result(config: dict[str, Any], frame: pd.DataFrame) -> str:
    template = config.get("interpretation_template", "The query returned {{ row_count }} result groups for this dataset.")
    context: dict[str, Any] = {"row_count": len(frame)}
    if not frame.empty:
        context["result"] = json.dumps(
            {str(key): value.item() if hasattr(value, "item") else value for key, value in frame.iloc[0].to_dict().items() if pd.notna(value)},
            ensure_ascii=False,
            default=str,
        )
        context.update({str(key): value for key, value in frame.iloc[0].to_dict().items() if pd.notna(value) and isinstance(value, (str, int, float))})
    else:
        context["result"] = "No result rows were returned."
    return Environment(undefined=StrictUndefined, autoescape=False).from_string(template).render(**context)


def _detect_techniques(sql_text: str) -> list[str]:
    text = sql_text.lower()
    found = []
    if " join " in text or "\njoin " in text:
        found.append("joins")
    if " where " in text:
        found.append("filtering")
    if " group by " in text:
        found.append("grouping/aggregation")
    if "with " in text:
        found.append("CTE")
    if "over (" in text or "ntile(" in text or "lag(" in text:
        found.append("window functions")
    if "select (" in text or "exists (" in text or text.count("select") > 2:
        found.append("subqueries")
    if "case when" in text and "sum(" in text:
        found.append("conditional aggregation")
    return found
