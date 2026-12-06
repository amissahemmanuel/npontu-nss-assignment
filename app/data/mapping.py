from __future__ import annotations

import difflib
import re
from collections import Counter
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from scipy.optimize import linear_sum_assignment


FieldType = Literal["id", "date", "numeric", "categorical", "boolean", "text"]


class FieldContract(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: FieldType
    required: bool = False
    synonyms: list[str] = Field(default_factory=list)
    allowed_values: list[str] | None = None
    min: float | None = None
    max: float | None = None
    date_formats: list[str] = Field(default_factory=list)
    sensitive: bool = False


class TableContract(BaseModel):
    model_config = ConfigDict(extra="allow")
    table_name: str
    fields: dict[str, FieldContract]
    required: bool = False
    primary_key: str | None = None
    foreign_keys: list[dict[str, str]] = Field(default_factory=list)
    minimum_rows: int = 0


class DataContract(BaseModel):
    model_config = ConfigDict(extra="allow")
    tables: dict[str, TableContract]


_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_EMAIL = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_DIGITS = re.compile(r"\d")


def validate_data_contract(contract: dict[str, Any]) -> dict[str, Any]:
    try:
        parsed = DataContract.model_validate(contract)
    except ValidationError as exc:
        raise ValueError(f"Invalid data contract: {exc}") from exc
    for logical, table in parsed.tables.items():
        if not _IDENTIFIER.fullmatch(logical) or not _IDENTIFIER.fullmatch(table.table_name):
            raise ValueError(f"Invalid identifier configured for logical table {logical!r}.")
        for field_name, field in table.fields.items():
            if not _IDENTIFIER.fullmatch(field_name):
                raise ValueError(f"Invalid field identifier configured for {logical!r}.")
            if field.min is not None and field.max is not None and field.min > field.max:
                raise ValueError(f"Invalid range configured for {logical}.{field_name}.")
        if table.primary_key and table.primary_key not in table.fields:
            raise ValueError(f"Configured primary key is not declared as a field: {logical}.{table.primary_key}.")
        for foreign_key in table.foreign_keys:
            parent = parsed.tables.get(foreign_key.get("table", ""))
            if (foreign_key.get("field") not in table.fields or parent is None
                    or foreign_key.get("reference") not in parent.fields):
                raise ValueError(f"Invalid foreign-key declaration for logical table {logical!r}.")
    return contract


def _normalize(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def _date_parse(values: pd.Series, formats: list[str] | None = None) -> tuple[pd.Series, float, list[str]]:
    cleaned = values.dropna()
    if cleaned.empty:
        return pd.Series(dtype="datetime64[ns]"), 0.0, []
    parsed_candidates: list[tuple[str, pd.Series]] = []
    for fmt in formats or []:
        parsed_candidates.append((fmt, pd.to_datetime(cleaned, errors="coerce", format=fmt)))
    parsed_candidates.append(("auto", pd.to_datetime(cleaned, errors="coerce", format="mixed")))
    valid = [(fmt, parsed) for fmt, parsed in parsed_candidates if parsed.notna().mean() >= 0.8]
    if not valid:
        return pd.Series(dtype="datetime64[ns]"), 0.0, []
    successes = max(float(parsed.notna().mean()) for _, parsed in parsed_candidates)
    interpretations = {tuple(parsed.dropna().astype("int64").tolist()) for _, parsed in valid}
    return valid[0][1], successes, [fmt for fmt, _ in valid] if len(interpretations) > 1 else []


def _configured_sensitive(columns: list[str], contract: dict[str, Any] | None) -> set[str]:
    names: set[str] = set()
    for table in (contract or {}).get("tables", {}).values():
        for field_name, spec in table.get("fields", {}).items():
            if spec.get("sensitive"):
                names.update(_normalize(x) for x in [field_name, *spec.get("synonyms", [])])
    return {column for column in columns if _normalize(column) in names}


def _infer_series(series: pd.Series, formats: list[str] | None = None) -> dict[str, Any]:
    nonnull = series.dropna()
    unique_count = int(nonnull.nunique())
    unique_ratio = float(unique_count / max(len(nonnull), 1))
    info: dict[str, Any] = {
        "inferred_type": "text", "null_percent": round(float(series.isna().mean() * 100), 2),
        "unique_count": unique_count, "unique_ratio": round(unique_ratio, 4),
        "mean": None, "min": None, "max": None, "date_parse_success": None,
        "date_min": None, "date_max": None, "date_formats": [], "date_ambiguous": False,
        "candidate_key": bool(len(nonnull) and nonnull.is_unique), "boolean_like": False,
        "id_like": False, "free_text": False, "top_values": [], "masked_samples": [],
    }
    if nonnull.empty:
        return info
    if pd.api.types.is_bool_dtype(series):
        info["inferred_type"] = "boolean"
        info["boolean_like"] = True
    elif pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(nonnull, errors="coerce").dropna()
        info.update(inferred_type="numeric", mean=float(numeric.mean()) if len(numeric) else None,
                    min=str(numeric.min()) if len(numeric) else None,
                    max=str(numeric.max()) if len(numeric) else None)
        if unique_ratio >= 0.98 and unique_count > 10:
            info.update(inferred_type="id", id_like=True)
        if unique_count <= 2 and set(numeric.unique()).issubset({0, 1}):
            info.update(inferred_type="boolean", boolean_like=True)
    else:
        if unique_count <= 2:
            info["boolean_like"] = True
        parsed, success, possible_formats = _date_parse(nonnull, formats)
        info["date_parse_success"] = round(success, 4)
        if success >= 0.8:
            info.update(inferred_type="date", date_formats=possible_formats,
                        date_ambiguous=len(possible_formats) > 1,
                        date_min=str(parsed.min().date()), date_max=str(parsed.max().date()))
        elif unique_ratio >= 0.98 and unique_count > 10:
            median_length = float(nonnull.astype("string").str.len().median())
            info.update(inferred_type="id" if median_length <= 64 else "text",
                        id_like=median_length <= 64, free_text=median_length > 64)
        elif float(nonnull.astype("string").str.len().median()) > 100:
            info.update(inferred_type="text", free_text=True)
        else:
            info["inferred_type"] = "categorical"
    counts = nonnull.astype("string").value_counts().head(5)
    info["top_values"] = [{"value": str(value)[:80], "count": int(count)} for value, count in counts.items()]
    return info


def profile_tables(tables: dict[str, pd.DataFrame], contract: dict[str, Any] | None = None) -> dict[str, Any]:
    profiles: dict[str, Any] = {}
    date_formats: dict[str, list[str]] = {}
    for logical in (contract or {}).get("tables", {}).values():
        for field_name, spec in logical.get("fields", {}).items():
            if spec.get("type") == "date":
                formats = spec.get("date_formats") or (contract or {}).get("normalization", {}).get("date_formats", [])
                for label in [field_name, *spec.get("synonyms", [])]:
                    date_formats[_normalize(label)] = formats
    for table_name, frame in tables.items():
        sensitive_columns = _configured_sensitive([str(c) for c in frame.columns], contract)
        columns = []
        for column in frame.columns:
            series = frame[column]
            info = _infer_series(series, date_formats.get(_normalize(column)))
            sensitive = str(column) in sensitive_columns or info["id_like"] or info["unique_ratio"] >= 0.8
            samples: list[str] = []
            for value in series.dropna().head(3):
                text = str(value)[:80]
                if sensitive or _EMAIL.match(text) or (len(re.sub(r"\D", "", text)) >= 9 and len(text) <= 24):
                    text = "••••"
                samples.append(text)
            if sensitive:
                info["top_values"] = [{"value": "••••", "count": row["count"]} for row in info["top_values"]]
            info.update(name=str(column), masked_samples=samples)
            columns.append(info)
        profiles[table_name] = {"rows": int(len(frame)), "columns": columns}
    return profiles


def _compatible(expected: str, inferred: str) -> bool:
    accepted = {
        "id": {"id", "numeric", "categorical", "text"},
        "date": {"date"},
        "numeric": {"numeric"},
        "categorical": {"categorical", "boolean", "text", "id"},
        "boolean": {"boolean", "categorical"},
        "text": {"text", "categorical"},
    }
    return inferred in accepted.get(expected, set())


def _score_candidate(column: str, values: pd.Series, field_name: str, spec: dict[str, Any], profile: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any] | None:
    expected = spec["type"]
    inferred = profile["inferred_type"]
    if not _compatible(expected, inferred):
        return None
    aliases = [field_name, *spec.get("synonyms", [])]
    name_score = max((difflib.SequenceMatcher(None, _normalize(column), _normalize(alias)).ratio() for alias in aliases), default=0.0)
    exact = any(_normalize(column) == _normalize(alias) for alias in aliases)
    if name_score < float(spec.get("suggestion_min_similarity", policy.get("minimum_similarity", 0.0))):
        return None
    allowed = spec.get("allowed_values") or []
    value_score = 0.0
    if allowed:
        accepted = {_normalize(value) for value in allowed}
        sample = values.dropna().astype("string").head(200)
        value_score = float(sample.map(lambda value: _normalize(value) in accepted).mean()) if len(sample) else 0.0
    pattern_score = 1.0 if ((expected == "id" and profile["candidate_key"])
                            or (expected == "date" and inferred == "date")
                            or (expected == "boolean" and profile["boolean_like"])) else 0.0
    score = (float(policy.get("name_weight", 0.7)) * name_score
             + float(policy.get("pattern_weight", 0.15)) * pattern_score
             + float(policy.get("value_weight", 0.15)) * value_score)
    if exact:
        score = max(score, 1.0 if not allowed or value_score > 0 else 0.85)
    why = "Exact configured synonym and compatible inferred type." if exact else f"Name similarity {name_score:.0%}; inferred type {inferred} is compatible."
    if allowed and value_score:
        why += f" {value_score:.0%} of sampled values match configured values."
    return {"source_column": column, "inferred_type": inferred, "confidence": round(score, 3), "why": why}


def suggest_mapping(tables: dict[str, pd.DataFrame], contract: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    profile = profile_tables(tables, contract)
    policy = contract.get("mapping_policy", {})
    minimum_similarity = float(policy.get("minimum_similarity", 0.0))
    suggestions: dict[str, dict[str, dict[str, Any]]] = {}
    for logical_table, table_spec in contract["tables"].items():
        source_tables = [logical_table] if logical_table in tables else list(tables)
        candidates = [(source_table, column) for source_table in source_tables for column in tables[source_table].columns]
        fields = list(table_spec["fields"].items())
        if not fields:
            suggestions[logical_table] = {}
            continue
        scores: list[list[float]] = []
        details: dict[tuple[int, int], dict[str, Any]] = {}
        for field_index, (field_name, spec) in enumerate(fields):
            row_scores = []
            for candidate_index, (source_table, column) in enumerate(candidates):
                info = next(item for item in profile[source_table]["columns"] if item["name"] == column)
                scored = _score_candidate(str(column), tables[source_table][column], field_name, spec, info, policy)
                score = scored["confidence"] if scored else 0.0
                row_scores.append(score)
                if scored:
                    scored["source_table"] = source_table
                    details[(field_index, candidate_index)] = scored
            scores.append(row_scores)
        if logical_table not in tables and candidates and not table_spec.get("allow_multiple_sources", False):
            table_totals = {
                source_table: sum(
                    max((scores[field_index][candidate_index]
                         for candidate_index, candidate in enumerate(candidates)
                         if candidate[0] == source_table), default=0.0)
                    for field_index in range(len(fields))
                )
                for source_table in source_tables
            }
            best_source = max(table_totals, key=table_totals.get)
            keep_indices = [index for index, candidate in enumerate(candidates) if candidate[0] == best_source]
            candidates = [candidates[index] for index in keep_indices]
            scores = [[row[index] for index in keep_indices] for row in scores]
            details = {
                (row, new_index): details[(row, old_index)]
                for row in range(len(fields))
                for new_index, old_index in enumerate(keep_indices)
                if (row, old_index) in details
            }
        width = len(candidates) + len(fields)
        cost = np.ones((len(fields), width), dtype=float)
        cost[:, :len(candidates)] = np.where(np.asarray(scores) >= minimum_similarity, 1 - np.asarray(scores), 2.0)
        row_indices, column_indices = linear_sum_assignment(cost)
        assignments = dict(zip(row_indices.tolist(), column_indices.tolist()))
        table_result: dict[str, dict[str, Any]] = {}
        for field_index, (field_name, _) in enumerate(fields):
            candidate_index = assignments.get(field_index, width - 1)
            assigned = details.get((field_index, candidate_index)) if candidate_index < len(candidates) else None
            alternatives = sorted((value for (row, _), value in details.items() if row == field_index),
                                  key=lambda item: item["confidence"], reverse=True)[:3]
            table_result[field_name] = {
                "source_table": assigned["source_table"] if assigned else None,
                "source_column": assigned["source_column"] if assigned else None,
                "confidence": assigned["confidence"] if assigned else 0.0,
                "why": assigned["why"] if assigned else "No type-compatible source column matched configured names or synonyms.",
                "alternatives": alternatives,
                "confirmed": False,
            }
        if logical_table not in tables and not table_spec.get("required", False):
            required_fields = [name for name, spec in fields if spec.get("required")]
            minimum_evidence = int(table_spec.get("minimum_mapped_required_fields", len(required_fields)))
            mapped_required = sum(bool(table_result[name]["source_column"]) for name in required_fields)
            if mapped_required < minimum_evidence:
                table_result = {
                    name: {**item, "source_table": None, "source_column": None,
                           "confidence": 0.0,
                           "why": "Optional table was not suggested because the upload did not match enough required fields.",
                           "alternatives": item["alternatives"]}
                    for name, item in table_result.items()
                }
        suggestions[logical_table] = table_result
    return suggestions


def validate_mapping(
    tables: dict[str, pd.DataFrame], contract: dict[str, Any], mapping: dict[str, Any]
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    seen: dict[str, set[tuple[str, str]]] = {}
    for logical, fields in mapping.items():
        table_spec = contract.get("tables", {}).get(logical)
        if table_spec is None or not isinstance(fields, dict):
            errors.append({"table": logical, "column": None, "count": 1, "message": "Mapping contains an unknown contract table."})
            continue
        allowed_fields = table_spec.get("fields", {})
        seen[logical] = set()
        mapped_source_tables: set[str] = set()
        for field_name, item in fields.items():
            field_spec = allowed_fields.get(field_name)
            if field_spec is None or not isinstance(item, dict):
                errors.append({"table": logical, "column": field_name, "count": 1, "message": "Mapping contains an unknown contract field."})
                continue
            source_table, source_column = item.get("source_table"), item.get("source_column")
            if source_table is None and source_column is None:
                if field_spec.get("required"):
                    errors.append({"table": logical, "column": field_name, "count": 1, "message": "Required field is not mapped; select a compatible source column."})
                continue
            if source_table not in tables or source_column not in tables[source_table].columns:
                errors.append({"table": logical, "column": field_name, "count": 1, "message": "Mapped source table or column is not present in the profiled upload."})
                continue
            identity = (source_table, source_column)
            if identity in seen[logical]:
                errors.append({"table": logical, "column": field_name, "count": 1, "message": "A source column can map to only one field in this logical table."})
            seen[logical].add(identity)
            mapped_source_tables.add(source_table)
            info = _infer_series(tables[source_table][source_column], field_spec.get("date_formats"))
            if not _compatible(field_spec["type"], info["inferred_type"]):
                errors.append({"table": logical, "column": field_name, "count": 1, "message": f"Inferred type {info['inferred_type']} is incompatible with required type {field_spec['type']}."})
        if len(mapped_source_tables) > 1 and not table_spec.get("allow_multiple_sources", False):
            errors.append({"table": logical, "column": None, "count": len(mapped_source_tables),
                           "message": "Fields for this logical table must come from one uploaded source table unless the contract allows multiple sources."})
    return errors


def _coerce_column(values: pd.Series, field: dict[str, Any], value_map: dict[str, Any], date_format: str | None,
                   boolean_values: dict[str, list[str]]) -> tuple[pd.Series, int]:
    if value_map:
        original = values.astype("string")
        mapped = original.map(value_map)
        unknown = int((values.notna() & mapped.isna()).sum())
        values = mapped.where(values.notna(), values)
    else:
        unknown = 0
    kind = field["type"]
    if kind == "numeric":
        parsed = pd.to_numeric(values, errors="coerce")
        unknown += int((values.notna() & parsed.isna()).sum())
        values = parsed
    elif kind == "date":
        parsed = pd.to_datetime(values, errors="coerce", format=date_format or None)
        unknown += int((values.notna() & parsed.isna()).sum())
        values = parsed.dt.strftime("%Y-%m-%d")
    elif kind == "boolean":
        configured_true = {_normalize(v) for v in boolean_values.get("true_values", [])}
        configured_false = {_normalize(v) for v in boolean_values.get("false_values", [])}
        values_norm = values.astype("string").map(_normalize)
        normalized = values_norm.map(lambda v: 1 if v in configured_true else (0 if v in configured_false else np.nan))
        unknown += int((values.notna() & normalized.isna()).sum())
        values = normalized
    elif kind == "categorical":
        values = values.astype("string").str.strip()
    return values, unknown


def classify_extra_columns(
    tables: dict[str, pd.DataFrame], profiles: dict[str, Any], contract: dict[str, Any],
    mapping: dict[str, Any], feature_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    policy = contract.get("feature_policy", {})
    feature_config = feature_config or {}
    mapped = {(item.get("source_table"), item.get("source_column"))
              for fields in mapping.values() for item in fields.values()
              if item.get("source_table") and item.get("source_column")}
    leakage_terms = {_normalize(value) for value in policy.get("leakage_terms", [])}
    target_fields = {_normalize(value) for value in policy.get("target_fields", [])}
    result = []
    for table, info in profiles.items():
        for column in info["columns"]:
            identity = (table, column["name"])
            if identity in mapped:
                continue
            kind = column["inferred_type"]
            category_limit = int(policy.get("max_categorical_cardinality", 30))
            eligible = kind in policy.get("eligible_types", ["numeric", "categorical", "boolean", "date"])
            if kind == "categorical" and column["unique_count"] > category_limit:
                eligible = False
            is_leakage = any(term and term in _normalize(column["name"]) for term in leakage_terms | target_fields)
            key = f"{table}.{column['name']}"
            include = bool(feature_config.get(key, eligible and not column["id_like"] and not column["free_text"] and not is_leakage))
            result.append({**column, "source_table": table, "source_column": column["name"],
                           "eligible": eligible and not column["id_like"] and not column["free_text"],
                           "leakage_warning": is_leakage, "include": include and not is_leakage})
    return result


def preview_derived_fields(
    tables: dict[str, pd.DataFrame], contract: dict[str, Any], mapping: dict[str, Any],
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parameters = parameters or {}
    preview: dict[str, Any] = {}
    for name, rule in contract.get("derived_fields", {}).items():
        logical, source_field = rule.get("table"), rule.get("source_field")
        assignment = mapping.get(logical, {}).get(source_field, {})
        source_table, source_column = assignment.get("source_table"), assignment.get("source_column")
        if source_table not in tables or source_column not in tables[source_table].columns:
            preview[name] = {"available": False, "reason": "Map the configured source field to preview this derivation."}
            continue
        values = tables[source_table][source_column]
        if rule.get("method") == "date_window":
            setting = parameters.get(name, {})
            snapshot = setting.get("snapshot_date", rule.get("snapshot_date"))
            window = int(setting.get("window_days", rule.get("window_days", 0)))
            dates = pd.to_datetime(values, errors="coerce")
            days = (dates - pd.Timestamp(snapshot)).dt.days
            labels = days.between(1, window, inclusive="both").astype("Int64")
            labels[dates.isna()] = 0
            counts = labels.value_counts(dropna=True).to_dict()
            preview[name] = {"available": True, "row_count": int(len(labels)),
                             "class_counts": {str(key): int(value) for key, value in counts.items()},
                             "parameters": {"snapshot_date": str(snapshot), "window_days": window}}
        elif rule.get("method") == "multiply":
            other_field = rule.get("other_field")
            other_assignment = mapping.get(logical, {}).get(other_field, {})
            other_table, other_column = other_assignment.get("source_table"), other_assignment.get("source_column")
            if other_table in tables and other_column in tables[other_table].columns:
                left = pd.to_numeric(values, errors="coerce")
                right = pd.to_numeric(tables[other_table][other_column], errors="coerce")
                calculated = left * right
                preview[name] = {"available": True, "row_count": int(calculated.notna().sum()),
                                 "min": float(calculated.min()) if calculated.notna().any() else None,
                                 "max": float(calculated.max()) if calculated.notna().any() else None}
            else:
                preview[name] = {"available": False, "reason": "Map both configured source fields to preview this derivation."}
        else:
            preview[name] = {"available": False, "reason": "This derivation is computed downstream at the configured grain."}
    return preview


def prepare_mapped_data(
    tables: dict[str, pd.DataFrame], contract: dict[str, Any], mapping: dict[str, Any], *,
    value_maps: dict[str, dict[str, str]] | None = None, date_formats: dict[str, str] | None = None,
    cleaning: dict[str, bool] | None = None, feature_config: dict[str, bool] | None = None,
    derived_parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    value_maps, date_formats, cleaning = value_maps or {}, date_formats or {}, cleaning or {}
    feature_config, derived_parameters = feature_config or {}, derived_parameters or {}
    errors = validate_mapping(tables, contract, mapping)
    warnings: list[dict[str, Any]] = []
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings, "canonical": {}}
    canonical: dict[str, pd.DataFrame] = {}
    normalization = contract.get("normalization", {})
    for logical, table_spec in contract["tables"].items():
        fields = table_spec["fields"]
        table_mapping = mapping.get(logical, {})
        mapped = [item for item in table_mapping.values() if item.get("source_table") and item.get("source_column")]
        if not mapped and not table_spec.get("required"):
            canonical[logical] = pd.DataFrame(columns=list(fields))
            continue
        output = pd.DataFrame()
        for field_name, field_spec in fields.items():
            item = table_mapping.get(field_name, {})
            source_table, source_column = item.get("source_table"), item.get("source_column")
            if source_table in tables and source_column in tables[source_table].columns:
                values = tables[source_table][source_column].copy()
                value_key = f"{logical}.{field_name}"
                values, parse_failures = _coerce_column(values, field_spec, value_maps.get(value_key, {}),
                                                        date_formats.get(value_key), normalization.get("boolean", {}))
                output[field_name] = values
                if parse_failures:
                    issue = {"table": logical, "column": field_name, "count": parse_failures,
                             "message": "Values could not be normalized; correct the source or complete its value/format mapping.",
                             "suggested_fix": "Review the source values and the configured mapping."}
                    (errors if field_spec.get("required") else warnings).append(issue)
            elif field_spec.get("required"):
                errors.append({"table": logical, "column": field_name, "count": 1,
                               "message": "Required field is not mapped; select a compatible source column.",
                               "suggested_fix": "Map the required field or configure a derived-field rule."})
        for operation, enabled in cleaning.items():
            if not enabled:
                continue
            options = {item.get("id"): item for item in contract.get("cleaning_options", [])}
            option = options.get(operation, {})
            operation_type = option.get("operation", operation)
            if operation_type == "drop_duplicates":
                output = output.drop_duplicates()
            elif operation_type == "impute_numeric_median":
                for field_name, field_spec in fields.items():
                    if field_name in output and not field_spec.get("required") and field_spec["type"] == "numeric":
                        output[field_name] = output[field_name].fillna(output[field_name].median())
            elif operation_type == "standardize_labels":
                for field_name, field_spec in fields.items():
                    if field_name in output and field_spec["type"] == "categorical":
                        output[field_name] = output[field_name].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
            elif operation_type == "cap_outliers_iqr":
                multiplier = float(option.get("multiplier", 1.5))
                for field_name, field_spec in fields.items():
                    if field_name in output and field_spec["type"] == "numeric":
                        values = output[field_name].dropna()
                        if len(values):
                            q1, q3 = values.quantile([0.25, 0.75])
                            spread = q3 - q1
                            output[field_name] = output[field_name].clip(q1 - multiplier * spread, q3 + multiplier * spread)
        canonical[logical] = output
        row_minimum = int(table_spec.get("minimum_rows", 0))
        if row_minimum and len(output) < row_minimum:
            errors.append({"table": logical, "column": None, "count": len(output),
                           "message": f"The table has fewer than the configured minimum of {row_minimum} rows.",
                           "suggested_fix": "Provide more rows or adjust the configured minimum."})

    for logical, table_spec in contract["tables"].items():
        frame = canonical.get(logical, pd.DataFrame())
        primary_key = table_spec.get("primary_key")
        if primary_key and primary_key in frame:
            duplicate_count = int(frame[primary_key].duplicated(keep=False).sum())
            if duplicate_count:
                errors.append({"table": logical, "column": primary_key, "count": duplicate_count,
                               "message": "Primary key values must be unique.",
                               "suggested_fix": "Remove duplicate records or map the correct key field."})
        for field_name, field_spec in table_spec["fields"].items():
            if field_name not in frame:
                continue
            series = frame[field_name]
            if field_spec.get("required"):
                null_count = int(series.isna().sum())
                if null_count:
                    errors.append({"table": logical, "column": field_name, "count": null_count,
                                   "message": "Required values are missing.", "suggested_fix": "Fill or remove rows with missing values."})
            for bound in ("min", "max"):
                if field_spec.get(bound) is not None and field_spec["type"] == "numeric":
                    invalid = int((series.notna() & ((series < field_spec[bound]) if bound == "min" else (series > field_spec[bound]))).sum())
                    if invalid:
                        errors.append({"table": logical, "column": field_name, "count": invalid,
                                       "message": f"Values fall outside the configured {bound} range.",
                                       "suggested_fix": f"Correct values to satisfy {bound}={field_spec[bound]}."})
            allowed_values = field_spec.get("allowed_values")
            if allowed_values:
                invalid = int((series.notna() & ~series.astype(str).isin([str(v) for v in allowed_values])).sum())
                if invalid:
                    errors.append({"table": logical, "column": field_name, "count": invalid,
                                   "message": "Values do not match the configured allowed values.",
                                   "suggested_fix": "Map each source category to a configured allowed value."})

    for logical, table_spec in contract["tables"].items():
        child = canonical.get(logical, pd.DataFrame())
        for foreign_key in table_spec.get("foreign_keys", []):
            parent = canonical.get(foreign_key.get("table"), pd.DataFrame())
            field_name, parent_name = foreign_key.get("field"), foreign_key.get("reference")
            if child.empty or parent.empty or field_name not in child or parent_name not in parent:
                continue
            missing = int((child[field_name].notna() & ~child[field_name].isin(parent[parent_name])).sum())
            if missing:
                errors.append({"table": logical, "column": field_name, "count": missing,
                               "message": "Foreign-key values do not match the referenced table.",
                               "suggested_fix": "Confirm the linked key fields or correct unmatched references."})

    history = contract.get("history")
    if history:
        table_name, field_name = history.get("table"), history.get("field")
        dates = pd.to_datetime(canonical.get(table_name, pd.DataFrame()).get(field_name, pd.Series(dtype="object")), errors="coerce").dropna()
        span_days = int((dates.max() - dates.min()).days) if len(dates) else 0
        minimum_days = int(history.get("minimum_days", 0))
        if minimum_days and span_days < minimum_days:
            errors.append({"table": table_name, "column": field_name, "count": span_days,
                           "message": "Date history is shorter than the configured minimum.",
                           "suggested_fix": f"Provide at least {minimum_days} days of history."})
        grain = history.get("grain")
        minimum_periods = int(history.get("minimum_periods", 0))
        if grain == "month" and minimum_periods:
            periods = dates.dt.to_period("M")
            unique_periods = sorted(periods.unique())
            longest, current = (1, 1) if unique_periods else (0, 0)
            for previous, current_period in zip(unique_periods, unique_periods[1:]):
                current = current + 1 if current_period.ordinal - previous.ordinal == 1 else 1
                longest = max(longest, current)
            if len(unique_periods) < minimum_periods or longest < int(history.get("minimum_consecutive_periods", minimum_periods)):
                errors.append({"table": table_name, "column": field_name, "count": len(unique_periods),
                               "message": "History has too few configured periods or gaps between periods.",
                               "suggested_fix": f"Provide at least {minimum_periods} consecutive {grain} periods."})

    for derived_name, rule in contract.get("derived_fields", {}).items():
        if rule.get("required") and rule.get("table") in canonical:
            source_field = rule.get("source_field")
            if source_field not in canonical[rule["table"]]:
                errors.append({"table": rule["table"], "column": derived_name, "count": 1,
                               "message": "A required derived field has no mapped source field.",
                               "suggested_fix": "Map the configured source field or choose another derivation."})

    viability = contract.get("target_viability")
    if viability:
        rule = contract.get("derived_fields", {}).get(viability.get("target"), {})
        logical = rule.get("table") or viability.get("table")
        source_field = rule.get("source_field") or viability.get("field")
        frame = canonical.get(logical, pd.DataFrame())
        if source_field in frame:
            positive_values = rule.get("positive_values", viability.get("positive_values", [1]))
            negative_values = rule.get("negative_values", viability.get("negative_values", [0]))
            if rule.get("method") == "date_window":
                snapshot = derived_parameters.get(viability.get("target"), {}).get("snapshot_date", rule.get("snapshot_date"))
                window = int(derived_parameters.get(viability.get("target"), {}).get("window_days", rule.get("window_days", 0)))
                parsed = pd.to_datetime(frame[source_field], errors="coerce")
                days = (parsed - pd.Timestamp(snapshot)).dt.days
                labels = days.between(1, window, inclusive="both").astype("Int64")
                labels[parsed.isna()] = 0
                class_counts = labels.value_counts(dropna=True)
            else:
                class_counts = frame[source_field].value_counts(dropna=True)
            present_classes = int(sum(value in class_counts.index for value in [*positive_values, *negative_values]))
            if present_classes < int(viability.get("minimum_classes", 2)):
                errors.append({"table": logical, "column": viability.get("target"), "count": present_classes,
                               "message": "Target viability requires the configured number of classes.",
                               "suggested_fix": "Provide positive and negative examples or adjust the configured target derivation."})

    return {"ok": not errors, "errors": errors, "warnings": warnings, "canonical": canonical,
            "feature_config": feature_config, "derived_parameters": derived_parameters,
            "cleaning_applied": {key: value for key, value in cleaning.items() if value}}


def mapping_template_context(contract: dict[str, Any], mapping: dict[str, Any] | None = None) -> dict[str, Any]:
    tables = {}
    cols: dict[str, dict[str, str]] = {}
    for logical, spec in contract.get("tables", {}).items():
        table_name = spec.get("table_name")
        if not isinstance(table_name, str) or not _IDENTIFIER.fullmatch(table_name):
            raise ValueError(f"Invalid table identifier configured for logical table {logical}.")
        tables[logical] = f'"{table_name}"'
        cols[logical] = {}
        for field_name in spec.get("fields", {}):
            if not isinstance(field_name, str) or not _IDENTIFIER.fullmatch(field_name):
                raise ValueError(f"Invalid field identifier configured for logical table {logical}.")
            cols[logical][field_name] = f'"{field_name}"'
    return {"tables": tables, "cols": cols}
