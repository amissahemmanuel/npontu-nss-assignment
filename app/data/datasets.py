from __future__ import annotations

import csv
import hashlib
import json
import mimetypes
import re
import secrets
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

import pandas as pd

from app.config import ROOT_DIR, get_settings
from app.db.connection import db_session, init_db
from app.use_cases import load_use_case
from app.data.mapping import (
    classify_extra_columns,
    prepare_mapped_data,
    profile_tables,
    suggest_mapping,
    validate_data_contract,
)


def _contract(use_case_id: str) -> dict[str, Any]:
    contract = load_use_case(use_case_id).get("data_contract")
    if not contract or not contract.get("tables"):
        raise ValueError("This use case does not define a data contract.")
    return validate_data_contract(contract)


def _storage(workspace_id: int, dataset_id: str) -> Path:
    settings = get_settings()
    storage = Path(settings.storage_dir)
    if not storage.is_absolute():
        storage = ROOT_DIR / storage
    root = (storage / str(workspace_id) / "datasets" / dataset_id).resolve()
    if not root.is_relative_to(storage.resolve()):
        raise ValueError("Invalid dataset storage path.")
    return root


def dataset_db_path(workspace_id: int, dataset_id: str) -> Path:
    return _storage(workspace_id, dataset_id) / "workspace.db"


def _workspace_use_case_seed(seed: int | None, workspace_id: int, use_case_id: str) -> int | None:
    if seed is None:
        return None
    identity = f"{workspace_id}:{use_case_id}".encode("utf-8")
    offset = int.from_bytes(hashlib.sha256(identity).digest()[:4], "big")
    return (int(seed) + offset) % (2**32 - 1)


def list_datasets(workspace_id: int) -> list[dict[str, Any]]:
    init_db()
    with db_session() as conn:
        rows = conn.execute(
            "SELECT * FROM datasets WHERE workspace_id = ? ORDER BY created_at DESC",
            (workspace_id,),
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        for key in ("row_counts_json", "schema_json", "mapping_json", "quality_json"):
            item[key.removesuffix("_json")] = json.loads(item.pop(key) or "{}")
        result.append(item)
    return result


def active_dataset_id(workspace_id: int, use_case_id: str | None = None) -> str | None:
    init_db()
    with db_session() as conn:
        row = conn.execute("SELECT active_dataset_id FROM workspace_settings WHERE workspace_id = ?", (workspace_id,)).fetchone()
        selected = row["active_dataset_id"] if row else None
        if selected and use_case_id:
            valid = conn.execute("SELECT id FROM datasets WHERE id=? AND workspace_id=? AND use_case_id=? AND status='ready'", (selected, workspace_id, use_case_id)).fetchone()
            if not valid:
                selected = None
    return selected


def activate_dataset(workspace_id: int, dataset_id: str) -> None:
    init_db()
    with db_session() as conn:
        row = conn.execute(
            "SELECT id FROM datasets WHERE workspace_id = ? AND id = ? AND status = 'ready'",
            (workspace_id, dataset_id),
        ).fetchone()
        if not row:
            raise FileNotFoundError("Dataset not found or not ready in this workspace.")
        conn.execute(
            "UPDATE workspace_settings SET active_dataset_id = ?, updated_at = datetime('now') WHERE workspace_id = ?",
            (dataset_id, workspace_id),
        )


def delete_dataset(workspace_id: int, dataset_id: str) -> None:
    import shutil

    init_db()
    with db_session() as conn:
        row = conn.execute(
            "SELECT id FROM datasets WHERE id = ? AND workspace_id = ?",
            (dataset_id, workspace_id),
        ).fetchone()
        if not row:
            raise FileNotFoundError("Dataset not found in this workspace.")
        conn.execute("DELETE FROM datasets WHERE id = ? AND workspace_id = ?", (dataset_id, workspace_id))
        conn.execute("DELETE FROM ai_cache WHERE workspace_id = ? AND dataset_id = ?", (workspace_id, dataset_id))
        conn.execute(
            "UPDATE workspace_settings SET active_dataset_id = NULL WHERE workspace_id = ? AND active_dataset_id = ?",
            (workspace_id, dataset_id),
        )
    path = _storage(workspace_id, dataset_id)
    if path.exists():
        shutil.rmtree(path)
    for artifact_dir in (
        ROOT_DIR / "artifacts" / f"workspace_{workspace_id}" / dataset_id,
        ROOT_DIR / "artifacts" / "reports" / f"workspace_dataset_{dataset_id}",
    ):
        artifact_dir = artifact_dir.resolve()
        if artifact_dir.is_relative_to((ROOT_DIR / "artifacts").resolve()) and artifact_dir.exists():
            shutil.rmtree(artifact_dir)


def create_synthetic_dataset(
    workspace_id: int,
    use_case_id: str,
    industry: str,
    row_count: int,
    created_by: int,
    *,
    seed: int | None = None,
    prediction_date: str = "2025-11-01",
    name: str | None = None,
) -> dict[str, Any]:
    dataset_id = secrets.token_hex(12)
    path = dataset_db_path(workspace_id, dataset_id)
    try:
        from app.data.generator import generate_synthetic_data

        summary = generate_synthetic_data(
            workspace_id=workspace_id,
            n_customers=row_count,
            seed=_workspace_use_case_seed(seed, workspace_id, use_case_id),
            prediction_date=prediction_date,
            db_path=path,
            industry=industry,
        )
        row_counts = {
            "customers": summary["n_customers"],
            "subscriptions": summary["n_subscriptions"],
            "billing_transactions": summary["n_billing"],
            "usage_events": summary["n_usage_events"],
            "support_tickets": summary["n_tickets"],
        }
        with db_session() as conn:
            owner = conn.execute("SELECT 1 FROM users WHERE id=? AND workspace_id=?", (created_by, workspace_id)).fetchone()
            if not owner:
                raise PermissionError("You are not authorized to generate data for this workspace.")
            conn.execute(
                "INSERT INTO datasets (id, workspace_id, use_case_id, name, status, row_counts_json, schema_json, mapping_json, quality_json, created_by) VALUES (?, ?, ?, ?, 'ready', ?, ?, '{}', '{}', ?)",
                (dataset_id, workspace_id, use_case_id, name or f"{industry} synthetic sample", json.dumps(row_counts), json.dumps({"industry": industry, "generated": True}), created_by),
            )
            conn.execute("UPDATE workspace_settings SET active_dataset_id=? WHERE workspace_id=?", (dataset_id, workspace_id))
        return {"id": dataset_id, "industry": industry, "use_case_id": use_case_id, "row_count": row_count, "row_counts": row_counts, "summary": summary}
    except Exception:
        import shutil

        if path.parent.exists():
            shutil.rmtree(path.parent)
        raise


def _read_csv(payload: bytes) -> pd.DataFrame:
    error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            sample = payload[:65536].decode(encoding)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
                delimiter = dialect.delimiter
            except csv.Error:
                delimiter = ","
            return pd.read_csv(BytesIO(payload), encoding=encoding, sep=delimiter, on_bad_lines="error")
        except Exception as exc:
            error = exc
    raise ValueError(f"Could not safely parse CSV: {error}")


def read_uploads(uploads: list[tuple[str, bytes]]) -> dict[str, pd.DataFrame]:
    settings = get_settings()
    allowed = {ext.strip().lower().lstrip(".") for ext in settings.allowed_extensions.split(",") if ext.strip()}
    max_bytes = settings.max_upload_mb * 1024 * 1024
    max_rows = settings.max_rows
    parsed: dict[str, pd.DataFrame] = {}
    sources: list[tuple[str, bytes]] = []
    expanded = 0
    for name, payload in uploads:
        suffix = Path(name).suffix.lower().lstrip(".")
        if suffix not in allowed:
            raise ValueError(f"Unsupported file type for {Path(name).name}.")
        if not payload:
            raise ValueError(f"{Path(name).name} is empty. Choose a non-empty CSV, XLSX, or ZIP file.")
        if len(payload) > max_bytes:
            size_mb = len(payload) / (1024 * 1024)
            raise ValueError(f"{Path(name).name} is {size_mb:.1f} MB; the configured upload limit is {settings.max_upload_mb} MB. Increase MAX_UPLOAD_MB to allow this file.")
        mime = mimetypes.guess_type(name)[0]
        if suffix == "zip" and not payload.startswith(b"PK"):
            raise ValueError("The file extension and MIME signature do not match a ZIP archive.")
        if suffix == "xlsx" and not payload.startswith(b"PK"):
            raise ValueError("The file extension and MIME signature do not match an XLSX workbook.")
        if suffix == "zip":
            try:
                with ZipFile(BytesIO(payload)) as archive:
                    for member in archive.infolist():
                        if member.is_dir():
                            continue
                        member_path = Path(member.filename.replace("\\", "/"))
                        if member_path.is_absolute() or ".." in member_path.parts:
                            raise ValueError("The ZIP contains a path-traversal entry.")
                        expanded += member.file_size
                        if expanded > max_bytes * 5:
                            raise ValueError("The ZIP expanded size exceeds the configured safety limit.")
                        if member_path.suffix.lower() == ".csv":
                            sources.append((member_path.name, archive.read(member)))
            except BadZipFile as exc:
                raise ValueError("The uploaded file is not a valid ZIP archive.") from exc
        else:
            sources.append((Path(name).name, payload))
    if not sources:
        raise ValueError("Upload at least one CSV, XLSX, or ZIP containing CSV files.")
    deadline = time.monotonic() + 30
    for name, payload in sources:
        if time.monotonic() > deadline:
            raise ValueError("Upload parsing exceeded the 30-second time limit.")
        stem = Path(name).stem.strip().casefold()
        if Path(name).suffix.casefold() == ".xlsx":
            sheets = pd.read_excel(BytesIO(payload), sheet_name=None, engine="openpyxl")
            for sheet, frame in sheets.items():
                parsed[re.sub(r"[^a-z0-9]+", "_", sheet.casefold()).strip("_")] = frame
        else:
            frame = _read_csv(payload)
            parsed[re.sub(r"[^a-z0-9]+", "_", stem).strip("_")] = frame
        if max_rows is not None and any(len(frame) > max_rows for frame in parsed.values()):
            raise ValueError(f"A table exceeds the configured {max_rows:,}-row limit.")
    for frame in parsed.values():
        frame.columns = [str(col).strip() for col in frame.columns]
        if frame.empty or not len(frame.columns) or frame.columns.duplicated().any() or any(not col for col in frame.columns):
            raise ValueError("Every uploaded table needs rows and unique, non-empty headers.")
    return parsed


def _reuse_previous_mapping(workspace_id: int, use_case_id: str, tables: dict[str, pd.DataFrame],
                             suggestions: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    init_db()
    with db_session() as conn:
        previous = conn.execute(
            "SELECT mapping_json FROM datasets WHERE workspace_id=? AND use_case_id=? AND status='ready' ORDER BY created_at DESC LIMIT 1",
            (workspace_id, use_case_id),
        ).fetchone()
    if not previous:
        return suggestions, None
    try:
        document = json.loads(previous["mapping_json"] or "{}")
    except (TypeError, json.JSONDecodeError):
        return suggestions, None
    prior_fields = document.get("fields", document)
    reused = 0
    for logical, fields in suggestions.items():
        for field, suggestion in fields.items():
            prior = prior_fields.get(logical, {}).get(field, {})
            source_table, source_column = prior.get("source_table"), prior.get("source_column")
            if source_table in tables and source_column in tables[source_table].columns:
                suggestion.update(source_table=source_table, source_column=source_column,
                                  confidence=max(float(suggestion.get("confidence", 0)), float(prior.get("confidence", 0))),
                                  why="Reused from the previous dataset; please confirm this assignment.",
                                  reused=True, confirmed=False)
                reused += 1
            elif source_table or source_column:
                suggestion["previous_mapping_changed"] = True
    return suggestions, document.get("contract_version") if reused else None


def create_dataset(workspace_id: int, use_case_id: str, name: str, uploads: list[tuple[str, bytes]], created_by: int | None = None) -> dict[str, Any]:
    init_db()
    with db_session() as conn:
        owner = conn.execute("SELECT 1 FROM users WHERE id = ? AND workspace_id = ?", (created_by, workspace_id)).fetchone() if created_by is not None else None
        if not owner:
            raise PermissionError("You are not authorized to upload data to this workspace.")
        recent = conn.execute("SELECT COUNT(*) FROM datasets WHERE workspace_id = ? AND created_at >= datetime('now', '-1 minute')", (workspace_id,)).fetchone()[0]
        if recent >= 5:
            raise ValueError("Upload rate limit reached. Try again in a minute.")
    tables = read_uploads(uploads)
    contract = _contract(use_case_id)
    mapping = suggest_mapping(tables, contract)
    mapping, reused_contract_version = _reuse_previous_mapping(workspace_id, use_case_id, tables, mapping)
    profile = profile_tables(tables, contract)
    extra_features = classify_extra_columns(tables, profile, contract, mapping)
    dataset_id = secrets.token_hex(12)
    path = _storage(workspace_id, dataset_id)
    raw_dir = path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=False)
    for index, (filename, payload) in enumerate(uploads):
        (raw_dir / f"upload_{index}.{Path(filename).suffix.lower().lstrip('.')}").write_bytes(payload)
    join_keys = {}
    for logical, table_spec in contract["tables"].items():
        for foreign_key in table_spec.get("foreign_keys", []):
            child_mapping = mapping.get(logical, {}).get(foreign_key["field"], {})
            parent_mapping = mapping.get(foreign_key["table"], {}).get(foreign_key["reference"], {})
            if not (child_mapping.get("source_column") and parent_mapping.get("source_column")):
                continue
            join_id = f"{logical}.{foreign_key['field']}->{foreign_key['table']}.{foreign_key['reference']}"
            join_keys[join_id] = {"child_table": logical, "child_field": foreign_key["field"],
                                  "parent_table": foreign_key["table"], "parent_field": foreign_key["reference"],
                                  "confirmed": False}
    mapping_document = {
        "version": 2,
        "contract_version": contract.get("version", 1),
        "reused_contract_version": reused_contract_version,
        "fields": mapping,
        "join_keys": join_keys,
        "feature_config": {feature["source_table"] + "." + feature["source_column"]: feature["include"] for feature in extra_features},
    }
    metadata = {"profiles": profile, "source_tables": list(tables), "extra_features": extra_features}
    with db_session() as conn:
        conn.execute("INSERT INTO datasets (id, workspace_id, use_case_id, name, status, row_counts_json, schema_json, mapping_json, created_by) VALUES (?, ?, ?, ?, 'uploaded', ?, ?, ?, ?)",
                     (dataset_id, workspace_id, use_case_id, name[:120], json.dumps({k: len(v) for k, v in tables.items()}), json.dumps(metadata), json.dumps(mapping_document), created_by))
    return {"id": dataset_id, "tables": tables, "profile": profile, "mapping": mapping_document,
            "extra_features": extra_features, "contract": contract, "path": path}


def validate_and_load(
    workspace_id: int,
    dataset_id: str,
    tables: dict[str, pd.DataFrame],
    contract: dict[str, Any],
    mapping: dict[str, Any],
    *,
    value_maps: dict[str, dict[str, str]] | None = None,
    date_formats: dict[str, str] | None = None,
    cleaning: dict[str, bool] | None = None,
    join_keys: dict[str, dict[str, Any]] | None = None,
    feature_config: dict[str, bool] | None = None,
    derived_parameters: dict[str, Any] | None = None,
    confirm_warnings: bool = False,
) -> dict[str, Any]:
    contract = validate_data_contract(contract)
    init_db()
    with db_session() as conn:
        dataset = conn.execute(
            "SELECT use_case_id, status FROM datasets WHERE id=? AND workspace_id=?",
            (dataset_id, workspace_id),
        ).fetchone()
    if not dataset:
        raise PermissionError("Dataset is not accessible in this workspace.")

    fields = mapping.get("fields", mapping)
    join_keys = join_keys or mapping.get("join_keys", {})
    feature_config = feature_config or mapping.get("feature_config", {})
    derived_parameters = derived_parameters or mapping.get("derived_parameters", {})
    value_maps = value_maps or {}
    date_formats = date_formats or {}
    cleaning = cleaning or {}
    errors = []
    warnings = []

    for logical, table_spec in contract["tables"].items():
        for foreign_key in table_spec.get("foreign_keys", []):
            child_mapping = fields.get(logical, {}).get(foreign_key["field"], {})
            parent_mapping = fields.get(foreign_key["table"], {}).get(foreign_key["reference"], {})
            if not (child_mapping.get("source_column") and parent_mapping.get("source_column")):
                continue
            join_id = f"{logical}.{foreign_key['field']}->{foreign_key['table']}.{foreign_key['reference']}"
            join = join_keys.get(join_id, {})
            if not join.get("confirmed"):
                errors.append({
                    "table": logical, "column": foreign_key["field"], "count": 1,
                    "message": "The configured table relationship has not been confirmed.",
                    "suggested_fix": f"Confirm the link to {foreign_key['table']}.{foreign_key['reference']}.",
                })

    allowed_cleaning = {item.get("id") for item in contract.get("cleaning_options", [])}
    unknown_cleaning = sorted(set(cleaning) - allowed_cleaning)
    if unknown_cleaning:
        errors.append({"table": None, "column": None, "count": len(unknown_cleaning),
                       "message": "Cleaning selection contains an option not defined by the contract.",
                       "suggested_fix": "Select only the cleaning options provided for this use case."})
    for option, enabled in cleaning.items():
        if not isinstance(enabled, bool):
            errors.append({"table": None, "column": option, "count": 1,
                           "message": "Cleaning selections must be boolean values.",
                           "suggested_fix": "Choose or clear the cleaning option in the form."})

    known_features = {
        f"{table}.{column}"
        for table, frame in tables.items()
        for column in frame.columns
    }
    invalid_features = [key for key, enabled in feature_config.items()
                        if key not in known_features or not isinstance(enabled, bool)]
    if invalid_features:
        errors.append({"table": None, "column": None, "count": len(invalid_features),
                       "message": "Feature selection references an unknown source field or invalid value.",
                       "suggested_fix": "Refresh the profile and choose from the listed extra columns."})

    for derived_name, params in derived_parameters.items():
        rule = contract.get("derived_fields", {}).get(derived_name)
        if not rule or not isinstance(params, dict):
            errors.append({"table": None, "column": derived_name, "count": 1,
                           "message": "Derived-field parameters do not match the configured contract.",
                           "suggested_fix": "Choose a derivation declared by the use case."})
            continue
        for parameter, limits in rule.get("parameter_ranges", {}).items():
            value = params.get(parameter, rule.get(parameter))
            if value is not None and (value < limits.get("min", value) or value > limits.get("max", value)):
                errors.append({"table": rule.get("table"), "column": derived_name, "count": 1,
                               "message": "A derived-field parameter is outside its configured range.",
                               "suggested_fix": f"Set {parameter} within {limits.get('min')} and {limits.get('max')}."})

    prepared = prepare_mapped_data(
        tables, contract, fields,
        value_maps=value_maps,
        date_formats=date_formats,
        cleaning=cleaning,
        feature_config=feature_config,
        derived_parameters=derived_parameters,
    )
    errors.extend(prepared["errors"])
    warnings.extend(prepared["warnings"])
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}
    if warnings and not confirm_warnings:
        return {"ok": False, "errors": [], "warnings": warnings, "requires_confirmation": True}

    mapping_document = {
        "version": 2,
        "contract_version": contract.get("version", 1),
        "fields": fields,
        "join_keys": join_keys,
        "value_maps": value_maps,
        "date_formats": date_formats,
        "derived_parameters": derived_parameters,
        "feature_config": feature_config,
        "cleaning": cleaning,
        "cleaning_applied": prepared["cleaning_applied"],
    }
    path = dataset_db_path(workspace_id, dataset_id)
    with db_session() as conn:
        conn.execute(
            "UPDATE datasets SET status='validated', mapping_json=? WHERE id=? AND workspace_id=?",
            (json.dumps(mapping_document), dataset_id, workspace_id),
        )
    from app.db.connection import init_db as init_dataset_db
    init_dataset_db(path)
    try:
        with db_session(path) as conn:
            for logical, frame in prepared["canonical"].items():
                output = frame.copy()
                for field in contract["tables"][logical]["fields"]:
                    if field not in output.columns:
                        output[field] = None
                output["workspace_id"] = workspace_id
                output["dataset_id"] = dataset_id
                physical_table = contract["tables"][logical]["table_name"]
                output.to_sql(physical_table, conn, if_exists="replace", index=False)
    except Exception as exc:
        path.unlink(missing_ok=True)
        with db_session() as conn:
            conn.execute(
                "UPDATE datasets SET status='failed' WHERE id=? AND workspace_id=?",
                (dataset_id, workspace_id),
            )
        raise RuntimeError(f"Dataset load failed and was rolled back: {exc}") from exc

    quality: dict[str, Any] = {
        "errors": [], "warnings": warnings, "cleaning": cleaning,
        "cleaning_applied": prepared["cleaning_applied"],
    }
    try:
        from app.sql.runner import run_data_quality
        quality_rows = run_data_quality(
            workspace_id, db_path=path, contract=contract, mapping=mapping_document
        ).to_dict(orient="records")
        quality["sql_checks"] = quality_rows
        quality["warnings"].extend(
            {"table": row.get("table"), "column": row.get("column"),
             "count": row.get("issue_count", 0), "message": row.get("check_name", "Quality issue"),
             "severity": row.get("severity"), "suggested_fix": row.get("suggested_fix")}
            for row in quality_rows if row.get("issue_count", 0)
        )
    except Exception as exc:
        quality["sql_quality_error"] = str(exc)

    with db_session() as conn:
        conn.execute(
            "UPDATE datasets SET status='ready', mapping_json=?, quality_json=?, row_counts_json=? WHERE id=? AND workspace_id=?",
            (json.dumps(mapping_document), json.dumps(quality),
             json.dumps({key: len(value) for key, value in prepared["canonical"].items()}),
             dataset_id, workspace_id),
        )
        conn.execute(
            "DELETE FROM ai_cache WHERE workspace_id=? AND dataset_id=?",
            (workspace_id, dataset_id),
        )
        conn.execute(
            "UPDATE workspace_settings SET active_dataset_id=?, updated_at=datetime('now') WHERE workspace_id=?",
            (dataset_id, workspace_id),
        )
    return {
        "ok": True, "errors": [], "warnings": quality["warnings"], "quality": quality,
        "row_counts": {key: len(value) for key, value in prepared["canonical"].items()},
        "db_path": str(path), "mapping": mapping_document,
    }
