"""Streamlit UI for the analytics workspace."""

from __future__ import annotations

import sys
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ai.snwolley import SnwolleyClient, build_context_block, generate_insight
from app.auth.service import (
    authenticate_user,
    create_user_with_workspace,
    get_workspace_settings,
    set_workspace_use_case,
)
from app.config import get_settings
from app.data.generator import workspace_has_data
from app.data.datasets import (
    activate_dataset, active_dataset_id, create_dataset, create_synthetic_dataset, dataset_db_path,
    delete_dataset, list_datasets, validate_and_load,
)
from app.data.mapping import preview_derived_fields
from app.db.connection import db_session, init_db
from app.logging_setup import setup_logging
from app.ml.pipeline import train_and_evaluate
from app.ml.forecasting import build_sales_kpi_summary, train_sales_forecast
from app.reporting.export import build_kpi_summary, export_html_report, export_pdf_report
from app.reporting.sales_export import export_sales_html_report, export_sales_pdf_report
from app.sql.runner import (
    latest_sales_prediction_date,
    run_analysis_pack,
    run_data_quality,
    run_feature_extraction,
)
from app.ui.charts import (
    churn_by_plan_chart,
    feature_importance_chart,
    risk_distribution_chart,
    roc_curve_chart,
    sales_forecast_chart,
)
from app.use_cases import list_use_cases, load_prompt_template, load_use_case

setup_logging()
init_db()
settings = get_settings()

st.set_page_config(
    page_title="Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

STEPS = [
    "Home",
    "Use Case",
    "Dataset",
    "Data Quality",
    "SQL Analysis",
    "Machine Learning",
    "AI Insights",
    "Dashboard & Report",
]


def _init_state() -> None:
    defaults = {
        "user": None,
        "use_case_id": None,
        "data_summary": None,
        "quality_df": None,
        "quality_result_key": None,
        "sql_results": None,
        "sql_result_key": None,
        "features": None,
        "ml_result": None,
        "result_use_case_id": None,
        "risk_table": None,
        "ai_outputs": {},
        "kpis": None,
        "dataset_id": None,
        "staged_dataset": None,
        "load_result": None,
        "generation_result": None,
        "training_attempt_key": None,
        "result_dataset_key": None,
        "training_error": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _require_login() -> bool:
    return st.session_state.user is not None


def _reset_analysis_state() -> None:
    st.session_state.quality_df = None
    st.session_state.quality_result_key = None
    st.session_state.sql_results = None
    st.session_state.sql_result_key = None
    st.session_state.features = None
    st.session_state.ml_result = None
    st.session_state.result_use_case_id = None
    st.session_state.risk_table = None
    st.session_state.ai_outputs = {}
    st.session_state.kpis = None


def _dataset_training_key(use_case_id: str, dataset_id: str) -> str:
    workspace_id = st.session_state.user["workspace_id"]
    return f"{workspace_id}:{dataset_id}:{use_case_id}"


def _train_active_dataset(cfg: dict, dataset_id: str, *, force: bool = False) -> None:
    ws_id = st.session_state.user["workspace_id"]
    key = _dataset_training_key(cfg["id"], dataset_id)
    if not force and st.session_state.training_attempt_key == key:
        return
    st.session_state.training_attempt_key = key
    st.session_state.training_error = None
    db_path = dataset_db_path(ws_id, dataset_id)
    active_record = next((item for item in list_datasets(ws_id) if item["id"] == dataset_id), {})
    dataset_mapping = active_record.get("mapping") or None
    is_sales = cfg.get("model_type") == "regression"
    try:
        quality = run_data_quality(ws_id, db_path=db_path, contract=cfg["data_contract"], mapping=dataset_mapping)
        blockers = quality[(quality.get("status") == "fail") & (quality.get("severity") == "blocker")]
        if not blockers.empty:
            details = "; ".join(
                f"{row.get('check_name')} ({row.get('table')}.{row.get('column') or 'table'}: {row.get('issue_count')})"
                for _, row in blockers.iterrows()
            )
            raise ValueError("Training is blocked by data-quality requirements: " + details)
        prediction_date = (
            latest_sales_prediction_date(ws_id, cfg.get("prediction_date", "2025-11-01"), db_path, cfg["data_contract"])
            if is_sales else cfg.get("prediction_date", "2025-11-01")
        )
        features = run_feature_extraction(
            workspace_id=ws_id,
            prediction_date=prediction_date,
            sql_path=cfg["feature_sql"],
            db_path=db_path,
            contract=cfg["data_contract"],
            mapping=dataset_mapping,
        )
        st.session_state.features = features
        if is_sales:
            result = train_sales_forecast(
                features, ws_id, seed=settings.data_seed, dataset_id=dataset_id
            )
            st.session_state.risk_table = result["forecast_table"]
            st.session_state.kpis = build_sales_kpi_summary(result["forecast_table"], result)
        else:
            threshold = float(cfg.get("business_threshold", 0.35))
            result = train_and_evaluate(
                features=features,
                workspace_id=ws_id,
                business_threshold=threshold,
                seed=settings.data_seed,
                dataset_id=dataset_id,
            )
            st.session_state.risk_table = result["risk_table"]
            st.session_state.kpis = build_kpi_summary(features, result["risk_table"], threshold)
        st.session_state.ml_result = result
        st.session_state.result_use_case_id = cfg["id"]
        st.session_state.result_dataset_key = key
        st.session_state.ai_outputs = {}
    except Exception as exc:
        st.session_state.ml_result = None
        st.session_state.result_dataset_key = key
        st.session_state.training_error = str(exc)


def _show_training_summary(cfg: dict, dataset_id: str) -> None:
    key = _dataset_training_key(cfg["id"], dataset_id)
    if st.session_state.result_dataset_key != key:
        return
    if st.session_state.training_error:
        st.warning("Training failed for this dataset. Check the data or retry from Machine Learning.")
        st.error(st.session_state.training_error)
        return
    result = st.session_state.ml_result
    if not result:
        return
    st.subheader("Latest training results")
    if cfg.get("model_type") == "regression":
        c1, c2, c3 = st.columns(3)
        c1.metric("Forecast month", result["forecast_month"])
        c2.metric("Forecast revenue", f"{st.session_state.kpis['forecast_revenue']:,.2f}")
        c3.metric("Holdout MAE", f"{result['primary']['mae']:,.2f}")
        st.dataframe(st.session_state.risk_table, alt="Forecast results for the active dataset")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Customers scored", st.session_state.kpis["customer_count"])
        c2.metric("Observed churn rate", f"{st.session_state.kpis['churn_rate_pct']:.2f}%")
        c3.metric("ROC-AUC", f"{result['primary']['roc_auc']:.3f}")
        columns = [column for column in ("customer_id", "churn_risk_score", "high_risk", "plan_code", "region") if column in st.session_state.risk_table.columns]
        st.dataframe(st.session_state.risk_table[columns].head(25), alt="Highest-risk customers in the active dataset")


def _active_db_path():
    ws_id = st.session_state.user["workspace_id"]
    last_load = st.session_state.get("load_result")
    if last_load:
        if last_load.get("warnings"):
            st.warning("Dataset loaded with quality warnings.")
            st.dataframe(pd.DataFrame(last_load["warnings"]), alt="Quality warnings and suggested fixes")
        if last_load.get("quality", {}).get("sql_quality_error"):
            st.error("Existing data-quality SQL could not run: " + last_load["quality"]["sql_quality_error"])
        st.session_state.load_result = None
    dataset_id = active_dataset_id(ws_id, st.session_state.get("use_case_id"))
    return dataset_db_path(ws_id, dataset_id) if dataset_id else None


def _has_active_data() -> bool:
    path = _active_db_path()
    return bool(path and workspace_has_data(st.session_state.user["workspace_id"], path))


def _show_generation_result() -> None:
    result = st.session_state.get("generation_result")
    if not result:
        return
    if result.get("ok"):
        st.success(f"Generated a {result['industry']} sample ({result['row_count']:,} base records).")
        st.info("Fake sample data only — fine for demos. Upload your own files for real decisions.")
        st.dataframe(pd.DataFrame([{"table": name, "rows": count} for name, count in result["row_counts"].items()]),
                     alt="Generated synthetic dataset row counts by table")
    else:
        st.error(f"Synthetic dataset generation failed: {result.get('message', 'Unknown error')}")
    st.session_state.generation_result = None


def _sidebar() -> str:
    st.sidebar.markdown("### Intelligence Platform")
    st.sidebar.caption("Npontu assignment prototype")
    if st.session_state.user:
        u = st.session_state.user
        st.sidebar.success(f"{u['full_name']}\n\nWorkspace: **{u['workspace_name']}**")
        step = st.sidebar.radio("Steps", STEPS, index=0)
        if st.sidebar.button("Log out"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
        return step
    return "Home"


def page_home() -> None:
    st.title("Intelligence Platform")
    st.subheader("Upload data, run SQL, train a model, then ask Snwolley about the results")
    st.markdown(
        "Sign up to get a workspace. Upload your files or generate a sample dataset, "
        "run the analysis steps from the sidebar, and export a report when you're done."
    )
    _show_generation_result()

    if st.session_state.user:
        st.info(
            f"Signed in as {st.session_state.user['email']}. "
            "Pick the next step from the sidebar."
        )
        return

    tab_login, tab_signup = st.tabs(["Log in", "Sign up"])
    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log in")
            if submitted:
                user = authenticate_user(email, password)
                if user:
                    st.session_state.user = user
                    ws = get_workspace_settings(user["workspace_id"])
                    if ws and ws.get("use_case_id"):
                        st.session_state.use_case_id = ws["use_case_id"]
                    st.success("Welcome back.")
                    st.rerun()
                else:
                    st.error("Invalid email or password.")

    with tab_signup:
        with st.form("signup_form"):
            full_name = st.text_input("Full name")
            email = st.text_input("Work email")
            password = st.text_input("Password (min 8 chars)", type="password")
            workspace_name = st.text_input("Workspace / company name", value="My business")
            industry = st.selectbox(
                "Industry",
                ["Telecom / ISP", "SaaS", "Fintech", "Retail", "Other"],
                index=4,
            )
            submitted = st.form_submit_button("Create workspace")
            if submitted:
                try:
                    user = create_user_with_workspace(
                        email=email,
                        password=password,
                        full_name=full_name,
                        workspace_name=workspace_name,
                        industry=industry,
                    )
                    st.session_state.user = user
                    st.success("Empty workspace created. Choose a use case, then upload your data or generate an optional sample in Dataset.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))


def page_use_case() -> None:
    st.header("Define the business objective")
    cases = list_use_cases(include_stubs=False)
    labels = {
        c["id"]: c["name"]
        for c in cases
    }
    choice = st.selectbox(
        "Select a use case",
        options=list(labels.keys()),
        format_func=lambda i: labels[i],
        index=0,
    )
    cfg = load_use_case(choice)
    st.markdown(f"**{cfg['name']}**")
    st.write(cfg["description"])
    st.markdown(f"*Narrative:* {cfg.get('narrative', '')}")
    st.json(
        {
            "entity_id": cfg["entity_id"],
            "target_column": cfg["target_column"],
            "model_type": cfg["model_type"],
            "metrics": cfg.get("evaluation_metrics"),
            "status": cfg.get("status", "implemented"),
        }
    )
    if st.button("Confirm use case", type="primary"):
        set_workspace_use_case(st.session_state.user["workspace_id"], choice)
        st.session_state.use_case_id = choice
        st.session_state.dataset_id = None
        _reset_analysis_state()
        st.success(f"Use case set to {cfg['name']}")


def page_dataset() -> None:
    st.header("Workspace datasets")
    _show_generation_result()
    if not st.session_state.use_case_id:
        st.warning("Select a use case first.")
        return
    ws_id = st.session_state.user["workspace_id"]
    cfg = load_use_case(st.session_state.use_case_id)
    st.subheader("Upload data")
    uploaded = st.file_uploader("Dataset files", type=["zip", "csv", "xlsx"], accept_multiple_files=True)
    dataset_name = st.text_input("Dataset name", value="Business dataset")
    if st.button("Profile and map upload", disabled=not uploaded):
        try:
            staged = create_dataset(ws_id, cfg["id"], dataset_name, [(f.name, f.getvalue()) for f in uploaded], st.session_state.user["id"])
            st.session_state.staged_dataset = staged
        except (ValueError, OSError) as exc:
            st.error(str(exc))

    staged = st.session_state.get("staged_dataset")
    if staged:
        st.subheader("Uploaded table profiles")
        for table_name, table_profile in staged["profile"].items():
            with st.expander(f"{table_name} · {table_profile['rows']:,} rows"):
                st.dataframe(pd.DataFrame(table_profile["columns"]), alt=f"Profile for {table_name}")

        mapping_document = staged["mapping"]
        suggested_fields = mapping_document.get("fields", {})
        if mapping_document.get("reused_contract_version"):
            st.info("A previous mapping was reused where source columns still match. Review and confirm every field before loading.")
        st.subheader("Map core and optional fields")
        updated = {}
        mapping_values = {}
        mapping_dates = {}
        all_sources = [(str(table), str(column)) for table, frame in staged["tables"].items() for column in frame.columns]
        date_defaults = staged["contract"].get("normalization", {}).get("date_formats", [])
        derived_parameters = {}

        for logical, table_spec in staged["contract"]["tables"].items():
            st.markdown(f"**{logical}** (" + ("required" if table_spec.get("required") else "optional") + ")")
            current = suggested_fields.get(logical, {})
            updated[logical] = {}
            for field, field_spec in table_spec["fields"].items():
                derived_dependency = any(
                    rule.get("table") == logical and rule.get("source_field") == field and rule.get("required")
                    for rule in staged["contract"].get("derived_fields", {}).values()
                )
                required_label = "required" if field_spec.get("required") else ("needed by a required derivation" if derived_dependency else "optional")
                label = f"{logical}.{field} · {field_spec['type']} · {required_label}"
                suggestion = current.get(field, {})
                default = (f"{suggestion['source_table']} · {suggestion['source_column']}"
                           if suggestion.get("source_table") else "Not available")
                options = ["Not available"] + [f"{table} · {column}" for table, column in all_sources]
                chosen = st.selectbox(
                    label, options, index=options.index(default) if default in options else 0,
                    key=f"map_{staged['id']}_{logical}_{field}",
                )
                if suggestion.get("why"):
                    confidence = float(suggestion.get("confidence", 0))
                    st.caption(f"Suggestion confidence: {confidence:.0%}. {suggestion['why']}")
                    alternatives = suggestion.get("alternatives", [])
                    if alternatives:
                        st.caption("Other suggestions: " + "; ".join(
                            f"{item['source_table']} · {item['source_column']} ({item['confidence']:.0%})"
                            for item in alternatives[:3]
                        ))
                if field_spec.get("description") or field_spec.get("unit"):
                    st.caption(" · ".join(str(value) for value in (field_spec.get("description"), field_spec.get("unit")) if value))
                if chosen != "Not available":
                    source_table, source_column = chosen.split(" · ", 1)
                    updated[logical][field] = {
                        "source_table": source_table, "source_column": source_column,
                        "confidence": suggestion.get("confidence", 0),
                        "confirmed": True, "reused": bool(suggestion.get("reused")),
                    }
                    if field_spec["type"] == "date":
                        formats = field_spec.get("date_formats") or date_defaults
                        fmt_options = ["Auto-detect", *formats]
                        fmt = st.selectbox(
                            f"Date format for {logical}.{field}", fmt_options,
                            index=0, key=f"date_{staged['id']}_{logical}_{field}",
                        )
                        if fmt != "Auto-detect":
                            mapping_dates[f"{logical}.{field}"] = fmt
                        profile = next(item for item in staged["profile"][source_table]["columns"] if item["name"] == source_column)
                        if profile.get("date_ambiguous"):
                            st.warning(f"Date values for {logical}.{field} are ambiguous; select the source format explicitly.")
                    if field_spec.get("allowed_values"):
                        distinct_values = staged["tables"][source_table][source_column].dropna().astype(str).unique()
                        value_map = {}
                        for index, raw_value in enumerate(distinct_values):
                            target_options = ["Not mapped", *field_spec["allowed_values"]]
                            target_index = target_options.index(raw_value) if raw_value in target_options else 0
                            target_value = st.selectbox(
                                f"Map {raw_value} for {logical}.{field}", target_options,
                                index=target_index, key=f"value_{staged['id']}_{logical}_{field}_{index}",
                            )
                            if target_value != "Not mapped":
                                value_map[raw_value] = target_value
                        mapping_values[f"{logical}.{field}"] = value_map
                else:
                    updated[logical][field] = {"source_table": None, "source_column": None}

        st.subheader("Link tables")
        join_keys = {}
        for logical, table_spec in staged["contract"]["tables"].items():
            for foreign_key in table_spec.get("foreign_keys", []):
                join_id = f"{logical}.{foreign_key['field']}->{foreign_key['table']}.{foreign_key['reference']}"
                prior = mapping_document.get("join_keys", {}).get(join_id, {})
                confirmed = st.checkbox(
                    f"Confirm link: {logical}.{foreign_key['field']} → {foreign_key['table']}.{foreign_key['reference']}",
                    value=bool(prior.get("confirmed", False)),
                    key=f"join_{staged['id']}_{join_id}",
                )
                join_keys[join_id] = {
                    "child_table": logical, "child_field": foreign_key["field"],
                    "parent_table": foreign_key["table"], "parent_field": foreign_key["reference"],
                    "confirmed": confirmed,
                }

        st.subheader("Derived fields")
        for derived_name, rule in staged["contract"].get("derived_fields", {}).items():
            st.caption(f"{derived_name} · {rule.get('method', 'configured derivation')} · {rule.get('output_type', 'configured type')}")
            parameter_values = {}
            for parameter, parameter_spec in rule.get("parameters", {}).items():
                default = rule.get(parameter)
                parameter_label = parameter_spec.get("label", f"{derived_name}.{parameter}")
                widget_key = f"derived_{staged['id']}_{derived_name}_{parameter}"
                if parameter_spec.get("type") == "date":
                    value = st.date_input(parameter_label, value=pd.Timestamp(default).date(), key=widget_key)
                    parameter_values[parameter] = value.isoformat()
                elif parameter_spec.get("type") == "integer":
                    bounds = rule.get("parameter_ranges", {}).get(parameter, {})
                    value = st.number_input(
                        parameter_label, min_value=int(bounds.get("min", 1)),
                        max_value=int(bounds.get("max", 100000)), value=int(default),
                        step=1, key=widget_key,
                    )
                    parameter_values[parameter] = int(value)
                else:
                    value = st.text_input(parameter_label, value=str(default or ""), key=widget_key)
                    parameter_values[parameter] = value
            if parameter_values:
                derived_parameters[derived_name] = parameter_values

        derived_preview = preview_derived_fields(staged["tables"], staged["contract"], updated, derived_parameters)
        for derived_name, result in derived_preview.items():
            if result.get("available"):
                st.caption(f"Preview · {derived_name}: {result}")
            elif result.get("reason"):
                st.caption(f"Preview · {derived_name}: {result['reason']}")

        st.subheader("Choose extra features")
        feature_config = {}
        for feature in staged.get("extra_features", []):
            feature_id = f"{feature['source_table']}.{feature['source_column']}"
            if feature.get("leakage_warning"):
                st.warning(f"{feature_id} may expose the target or outcome and is excluded by default.")
            feature_config[feature_id] = st.checkbox(
                f"{feature_id} · {feature['inferred_type']} · {feature['unique_count']:,} distinct values",
                value=bool(feature.get("include", False)),
                disabled=not feature.get("eligible") or feature.get("leakage_warning"),
                key=f"feature_{staged['id']}_{feature_id}",
            )

        st.subheader("Optional cleaning")
        cleaning = {}
        for option in staged["contract"].get("cleaning_options", []):
            cleaning[option["id"]] = st.checkbox(
                option.get("label", option["id"]), key=f"clean_{staged['id']}_{option['id']}"
            )
        confirm_warnings = st.checkbox(
            "Proceed if validation reports warnings", key=f"confirm_warnings_{staged['id']}"
        )
        if st.button("Validate and load dataset", key=f"load_{staged['id']}"):
            result = validate_and_load(
                ws_id, staged["id"], staged["tables"], staged["contract"], updated,
                value_maps=mapping_values, date_formats=mapping_dates, cleaning=cleaning,
                join_keys=join_keys, feature_config=feature_config,
                derived_parameters=derived_parameters, confirm_warnings=confirm_warnings,
            )
            if result["ok"]:
                st.session_state.dataset_id = staged["id"]
                st.session_state[f"active_dataset_{ws_id}_{cfg['id']}"] = staged["id"]
                st.session_state.staged_dataset = None
                st.session_state.load_result = result
                _reset_analysis_state()
                st.success("Dataset validated and loaded.")
                st.json(result["row_counts"])
                st.rerun()
            elif result.get("requires_confirmation"):
                st.warning("Review the warnings above, then confirm and validate again.")
                st.dataframe(pd.DataFrame(result["warnings"]), alt="Validation warnings requiring confirmation")
            else:
                st.error("Validation found blocking issues.")
                st.dataframe(pd.DataFrame(result["errors"]), alt="Dataset validation errors and suggested fixes")

    st.divider()
    st.subheader("Optional synthetic sample")
    industry = st.session_state.user.get("industry") or "Other"
    st.caption(f"Industry profile: {industry}")
    row_count = st.number_input(
        "Base customer rows to generate",
        min_value=100,
        max_value=settings.max_synthetic_rows,
        value=min(max(settings.n_customers, 100), settings.max_synthetic_rows),
        step=100,
        help="Additional subscriptions, billing, usage, and support rows are generated from this base count.",
        key=f"synthetic_rows_{ws_id}_{industry}",
    )
    if st.button("Generate synthetic dataset", key="generate_industry_sample"):
        try:
            generated = create_synthetic_dataset(
                ws_id, cfg["id"], industry, int(row_count), st.session_state.user["id"],
                seed=int(settings.data_seed), prediction_date=cfg.get("prediction_date", "2025-11-01"),
            )
            st.session_state.dataset_id = generated["id"]
            st.session_state[f"active_dataset_{ws_id}_{cfg['id']}"] = generated["id"]
            st.session_state.generation_result = {"ok": True, **generated}
            _reset_analysis_state()
        except Exception as exc:
            st.session_state.generation_result = {"ok": False, "message": str(exc)}
        st.rerun()

    st.divider()
    st.subheader(f"Workspace datasets · {cfg['name']}")
    datasets = list_datasets(ws_id)
    ready = [item for item in datasets if item["status"] == "ready" and item["use_case_id"] == cfg["id"]]
    if ready:
        current = active_dataset_id(ws_id, cfg["id"])
        ids = [item["id"] for item in ready]
        selected = st.selectbox(
            "Active dataset for this use case",
            ids,
            index=ids.index(current) if current in ids else 0,
            format_func=lambda item_id: next(d["name"] for d in ready if d["id"] == item_id),
            key=f"active_dataset_{ws_id}_{cfg['id']}",
        )
        if selected != current:
            activate_dataset(ws_id, selected)
            st.session_state.dataset_id = selected
            _reset_analysis_state()
        if st.button("Delete active dataset", key=f"delete_dataset_{ws_id}_{cfg['id']}"):
            delete_dataset(ws_id, selected)
            st.session_state.dataset_id = None
            _reset_analysis_state()
            st.rerun()
    else:
        st.info(f"No dataset is registered for {cfg['name']} yet. Upload or generate one above.")

    if ready:
        active_record = next((item for item in ready if item["id"] == selected), None)
        if active_record and active_record.get("schema", {}).get("generated"):
            st.subheader("Synthetic sample preview")
            st.info("Fictional example records generated for demonstration. They are not records from a real business.")
            logical_tables = cfg["data_contract"]["tables"]
            preview_options = [name for name in logical_tables if active_record["row_counts"].get(name, 0)]
            if preview_options:
                logical = st.selectbox(
                    "Preview example rows",
                    preview_options,
                    format_func=lambda name: f"{name} · {active_record['row_counts'].get(name, 0):,} rows",
                    key=f"synthetic_preview_{active_record['id']}",
                )
                table = logical_tables[logical]["table_name"]
                if not table.replace("_", "").isalnum() or not table[0].isalpha():
                    st.error("The configured preview table name is invalid.")
                else:
                    preview_path = dataset_db_path(ws_id, active_record["id"])
                    with db_session(preview_path) as conn:
                        preview = pd.read_sql_query(f'SELECT * FROM "{table}" WHERE workspace_id = ? LIMIT 8', conn, params=(ws_id,))
                    st.dataframe(preview, alt=f"Fictional example rows from the generated {logical} table")


def page_quality() -> None:
    st.header("Data-quality checks")
    st.markdown(
        "This page checks the **active dataset for this workspace and use case** against its configured data contract. "
        "It highlights data issues to review before analysis; it does not change or delete your uploaded data."
    )
    st.caption("Blocker = model training must wait until the issue is fixed. Warning = review the issue; analysis can continue with care. Issue counts are per check, so the same row may appear in more than one count.")
    ws_id = st.session_state.user["workspace_id"]
    if not st.session_state.use_case_id:
        st.info("Select a use case first, then choose or upload its dataset in the Dataset space.")
        return
    if not _has_active_data():
        st.info("There is no active dataset yet. Go to the Dataset space to upload or generate data.")
        return
    dataset_id = active_dataset_id(ws_id, st.session_state.use_case_id)
    quality_key = f"{ws_id}:{st.session_state.use_case_id}:{dataset_id}"
    active_record = next((item for item in list_datasets(ws_id) if item["id"] == dataset_id), {})
    dataset_mapping = active_record.get("mapping") or None
    if st.session_state.quality_result_key != quality_key:
        st.session_state.quality_df = None
        st.session_state.quality_result_key = None
    st.caption(f"Dataset checked: `{dataset_id}`. Results are isolated to this selected dataset.")
    button_label = "Run checks again" if st.session_state.quality_df is not None else "Run quality checks"
    run_requested = st.button(button_label, type="primary")
    if run_requested:
        st.session_state.quality_df = None
    if run_requested or st.session_state.quality_df is not None:
        if st.session_state.quality_df is None:
            cfg = load_use_case(st.session_state.use_case_id)
            st.session_state.quality_df = run_data_quality(
                ws_id,
                prediction_date=cfg.get("prediction_date", "2025-11-01"),
                quality_sql_dir=cfg.get("quality_sql_dir"),
                db_path=_active_db_path(),
                contract=cfg["data_contract"],
                mapping=dataset_mapping,
            )
            st.session_state.quality_result_key = quality_key
        df = st.session_state.quality_df
        total = int(df["issue_count"].sum()) if not df.empty else 0
        if df.empty:
            st.info("No contract checks were returned for this dataset.")
            return
        failed = df[df.get("status", pd.Series(index=df.index, dtype=object)).eq("fail")]
        blocker_rows = failed[failed.get("severity", pd.Series(index=df.index, dtype=object)).eq("blocker")]
        warning_rows = failed[failed.get("severity", pd.Series(index=df.index, dtype=object)).eq("warning")]
        blocker_issues = int(blocker_rows["issue_count"].sum()) if not blocker_rows.empty else 0
        warning_issues = int(warning_rows["issue_count"].sum()) if not warning_rows.empty else 0
        if blocker_issues:
            st.error(f"{blocker_issues} blocker issue(s) found. Fix these before training a model.")
        elif warning_issues:
            st.warning(f"No training blockers were found, but {warning_issues} warning issue(s) need review.")
        else:
            st.success("All configured checks passed. You can continue to SQL analysis or train a model.")
        st.caption(f"{total} issue occurrences across {len(df)} checks; counts may overlap and are not a count of unique affected rows.")
        preferred_columns = ["check_name", "table", "column", "issue_count", "issue_percentage", "severity", "status", "suggested_fix"]
        visible_columns = [column for column in preferred_columns if column in df.columns]
        st.dataframe(df[visible_columns], alt="Quality check results for the selected dataset, including status, severity, counts, and suggested fixes")


def page_sql() -> None:
    st.header("SQL analysis")
    if not st.session_state.use_case_id:
        st.warning("Select a use case first.")
        return
    cfg = load_use_case(st.session_state.use_case_id)
    ws_id = st.session_state.user["workspace_id"]
    if not _has_active_data():
        st.info("Upload your data to get started.")
        return
    dataset_id = active_dataset_id(ws_id, cfg["id"])
    if not dataset_id:
        st.info("Choose an active dataset first.")
        return
    active_record = next((item for item in list_datasets(ws_id) if item["id"] == dataset_id), {})
    analysis_mapping = active_record.get("mapping") or None
    analysis_db_path = dataset_db_path(ws_id, dataset_id)
    sql_key = f"{ws_id}:{cfg['id']}:{dataset_id}"
    if st.session_state.sql_result_key != sql_key:
        st.session_state.sql_results = None
        st.session_state.sql_result_key = None
    st.caption(f"Analysis source: {active_record.get('name', 'active dataset')} · active dataset `{dataset_id}` · {cfg['name']}")

    run_requested = st.button("Run SQL analysis pack", type="primary")
    if run_requested:
        st.session_state.sql_results = None
    if run_requested or st.session_state.sql_results is not None:
        if not st.session_state.sql_results:
            with st.spinner("Running SQL pack..."):
                st.session_state.sql_results = run_analysis_pack(
                    workspace_id=ws_id,
                    prediction_date=(
                        latest_sales_prediction_date(ws_id, cfg.get("prediction_date", "2025-11-01"), analysis_db_path, cfg["data_contract"])
                        if cfg.get("model_type") == "regression"
                        else cfg.get("prediction_date", "2025-11-01")
                    ),
                    analysis_dir=cfg["analysis_sql_dir"],
                    db_path=analysis_db_path,
                    contract=cfg["data_contract"],
                    mapping=analysis_mapping,
                )
                st.session_state.sql_result_key = sql_key
        for item in st.session_state.sql_results:
            with st.expander(item["title"], expanded=False):
                st.caption("Techniques: " + ", ".join(item["techniques"]))
                st.dataframe(
                    item["dataframe"],
                    alt=f"{item['title']} aggregated SQL findings",
                )
                st.markdown(f"**What this means:** {item['interpretation']}")
                if item.get("status") == "skipped":
                    st.info(item["interpretation"])
                if cfg["id"] == "churn_prediction" and item["file"] == "01_churn_rate_by_plan.sql" and not item["dataframe"].empty:
                    st.plotly_chart(
                        churn_by_plan_chart(item["dataframe"]),
                        alt="Churn rate and revenue lost by subscription plan",
                    )


def page_ml() -> None:
    st.header("Machine learning")
    if not st.session_state.use_case_id:
        st.warning("Select a use case first.")
        return
    cfg = load_use_case(st.session_state.use_case_id)
    ws_id = st.session_state.user["workspace_id"]
    if not _has_active_data():
        st.info("Upload your data to get started.")
        return
    dataset_id = active_dataset_id(ws_id, cfg["id"])
    if not dataset_id:
        st.info("Choose an active dataset in the Dataset space first.")
        return
    training_key = _dataset_training_key(cfg["id"], dataset_id)
    is_sales = cfg.get("model_type") == "regression"
    st.markdown(
        f"**Target:** `{cfg['target_column']}` · **Entity:** `{cfg['entity_id']}` · "
        f"**Prediction date:** {cfg.get('prediction_date')} · "
        f"**Evaluation:** {', '.join(cfg.get('evaluation_metrics', []))}"
    )
    label = "Train forecast model" if is_sales else "Train churn model"
    if st.button(label, type="primary"):
        with st.spinner("Retraining on the active dataset..."):
            _train_active_dataset(cfg, dataset_id, force=True)

    if st.session_state.training_error and st.session_state.result_dataset_key == training_key:
        st.error("Training could not complete for this dataset: " + st.session_state.training_error)
        return

    if st.session_state.ml_result and st.session_state.result_dataset_key == training_key:
        result = st.session_state.ml_result
        if is_sales:
            c1, c2, c3 = st.columns(3)
            c1.metric("Holdout MAE (GHS)", f"{result['primary']['mae']:,.2f}")
            c2.metric("Last-value baseline MAE", f"{result['baseline']['mae']:,.2f}")
            c3.metric("Beats baseline", "Yes" if result["beats_baseline"] else "No")
            st.write({"holdout_month": result["holdout_month"], "forecast_month": result["forecast_month"], "primary": result["primary"], "baseline": result["baseline"]})
            st.plotly_chart(sales_forecast_chart(st.session_state.risk_table), alt="Actual revenue and forecast by region and plan over holdout and next month")
            st.plotly_chart(feature_importance_chart(result["feature_importance"]), alt="Sales forecast model drivers ranked by importance")
            st.dataframe(st.session_state.risk_table, alt="Holdout actuals and next-month sales forecasts by region and plan")
            return
        c1, c2, c3 = st.columns(3)
        c1.metric("Primary ROC-AUC", f"{result['primary']['roc_auc']:.3f}")
        c2.metric("Baseline ROC-AUC", f"{result['baseline']['roc_auc']:.3f}")
        c3.metric(
            "Beats baseline",
            "Yes" if result["beats_baseline"] else "No",
        )
        st.write(
            {
                "precision": result["primary"]["precision"],
                "recall": result["primary"]["recall"],
                "f1": result["primary"]["f1"],
                "pr_auc": result["primary"]["pr_auc"],
                "confusion_matrix": result["primary"]["confusion_matrix"],
            }
        )
        st.plotly_chart(
            roc_curve_chart(result["primary"], result["baseline"]),
            alt="Random forest and logistic regression ROC curves compared with chance",
        )
        st.plotly_chart(
            feature_importance_chart(result["feature_importance"]),
            alt="Largest model drivers ranked by their effect on ROC-AUC",
        )
        st.subheader("Top at-risk customers")
        show_cols = [
            c
            for c in [
                "customer_id",
                "churn_risk_score",
                "high_risk",
                "plan_code",
                "region",
                "monthly_price",
                "tenure_days",
            ]
            if c in st.session_state.risk_table.columns
        ]
        st.dataframe(
            st.session_state.risk_table[show_cols].head(25),
            alt="Twenty-five highest-scored customers with synthetic identifiers",
        )
        with st.expander("Monitoring notes"):
            st.caption("Ideas for later — nothing here is running automatically yet.")
            monitoring_plan = ROOT / "app" / "ml" / "monitoring_plan.md"
            if monitoring_plan.is_file():
                st.markdown(monitoring_plan.read_text(encoding="utf-8"))
            else:
                st.info("Monitoring notes file is missing.")
    else:
        st.info("No model for this dataset yet. Hit Train model first.")


def page_ai() -> None:
    st.header("AI insights (Snwolley)")
    if not _has_active_data():
        st.info("Upload your data to get started.")
        return
    cfg = load_use_case(st.session_state.use_case_id)
    ws_id = st.session_state.user["workspace_id"]
    dataset_id = active_dataset_id(ws_id, cfg["id"])
    if not dataset_id:
        st.info("Choose an active dataset in the Dataset space first.")
        return
    training_key = _dataset_training_key(cfg["id"], dataset_id)
    if (not st.session_state.ml_result or not st.session_state.kpis
            or st.session_state.result_dataset_key != training_key):
        st.warning("Train the model on this dataset first so Snwolley has numbers to work with.")
        return

    active_record = next((item for item in list_datasets(ws_id) if item["id"] == dataset_id), {})
    st.caption(f"Insight source: {active_record.get('name', 'active dataset')} · active dataset `{dataset_id}`")

    sql_compact = []
    sql_key = f"{ws_id}:{cfg['id']}:{dataset_id}"
    if st.session_state.sql_results and st.session_state.sql_result_key == sql_key:
        for item in st.session_state.sql_results:
            sql_compact.append(
                {
                    "title": item["title"],
                    "interpretation": item["interpretation"],
                    "sample_rows": item["dataframe"].head(5).to_dict(orient="records"),
                }
            )

    risk = st.session_state.risk_table
    is_sales = cfg.get("model_type") == "regression"
    if is_sales:
        risk_summary = {key: st.session_state.kpis[key] for key in ("forecast_month", "forecast_revenue", "forecast_segments", "holdout_month", "holdout_mape_pct", "baseline_mae")}
        metric_names = cfg.get("evaluation_metrics", ["mae", "rmse", "mape"])
    else:
        risk_summary = {
        "high_risk_count": int(risk["high_risk"].sum()),
        "mean_risk_score": float(risk["churn_risk_score"].mean()),
        "p90_risk_score": float(risk["churn_risk_score"].quantile(0.9)),
        "top_regions": risk.groupby("region")["high_risk"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
        .to_dict()
        if "region" in risk.columns
        else {},
        }
        metric_names = ["roc_auc", "pr_auc", "precision", "recall", "f1"]

    context = build_context_block(
        kpis=st.session_state.kpis,
        sql_findings=sql_compact,
        model_metrics={
            "primary": {
                k: st.session_state.ml_result["primary"][k]
                for k in metric_names
            },
            "baseline": {
                k: st.session_state.ml_result["baseline"][k]
                for k in metric_names
            },
            "beats_baseline": st.session_state.ml_result["beats_baseline"],
        },
        feature_importance=st.session_state.ml_result["feature_importance"],
        risk_summary=risk_summary,
    )

    st.caption("We only send aggregates and model summaries, not raw customer rows.")
    with st.expander("Preview context block"):
        st.code(context, language="json")

    workflows = [key for key in cfg.get("agent_prompts", {}) if key != "qa"]
    cols = st.columns(2)
    for i, wf in enumerate(workflows):
        with cols[i % 2]:
            if st.button(
                f"Generate {wf.replace('_', ' ')}",
                key=f"ai_{wf}",
            ):
                with st.spinner(f"Calling Snwolley for {wf}..."):
                    result = generate_insight(
                        workspace_id=ws_id,
                        workflow=wf,
                        user_instruction=load_prompt_template(cfg, wf),
                        context_block=context,
                        use_cache=True,
                        dataset_id=dataset_id,
                    )
                    st.session_state.ai_outputs[wf] = result

    st.subheader("Ask a question")
    with st.form("ai_question", clear_on_submit=False):
        question = st.text_input(
            "Business question",
            placeholder="Which plan should retention prioritise?",
        )
        ask_question = st.form_submit_button("Ask Snwolley")
    if ask_question and question.strip():
        with st.spinner("Asking Snwolley..."):
            result = generate_insight(
                workspace_id=ws_id,
                workflow="qa",
                user_instruction=(
                    f"{load_prompt_template(cfg, 'qa')}\n\nQuestion: {question}"
                ),
                context_block=context,
                use_cache=True,
                dataset_id=dataset_id,
            )
            st.session_state.ai_outputs["qa"] = result
    elif ask_question:
        st.warning("Type a question first.")

    for wf, result in st.session_state.ai_outputs.items():
        st.markdown(f"#### {wf.replace('_', ' ').title()}")
        if not result.get("ok"):
            st.error(result.get("error", "AI call failed"))
            if result.get("status_code") == 429:
                st.info("Hit the rate limit. Wait a bit, or reuse a cached answer.")
            continue
        st.info(result.get("label", "AI-generated"))
        if result.get("provider_error"):
            st.caption(f"Provider issue: {result['provider_error']}")
        st.markdown(result["text"])
        check = result.get("guardrail_check", {})
        if check.get("passed"):
            st.success("Numbers in this answer also appear in the context.")
        else:
            st.warning(
                "Some numbers in the answer were not in the context: "
                + ", ".join(check.get("unsupported_numbers", [])[:20])
            )
        if result.get("cached"):
            st.caption("Loaded from cache.")


def page_dashboard() -> None:
    st.header("Dashboard & report export")
    if not _has_active_data():
        st.info("Upload your data to get started.")
        return
    cfg = load_use_case(st.session_state.use_case_id)
    ws_id = st.session_state.user["workspace_id"]
    dataset_id = active_dataset_id(ws_id, cfg["id"])
    if not dataset_id:
        st.info("Choose an active dataset in the Dataset space first.")
        return
    training_key = _dataset_training_key(cfg["id"], dataset_id)
    if (not st.session_state.kpis or not st.session_state.ml_result
            or st.session_state.result_use_case_id != st.session_state.use_case_id
            or st.session_state.result_dataset_key != training_key):
        st.warning("Train the model on the active dataset before opening the dashboard.")
        return

    kpis = st.session_state.kpis
    active_record = next((item for item in list_datasets(ws_id) if item["id"] == dataset_id), {})
    st.caption(f"Dashboard source: {active_record.get('name', 'active dataset')} · active dataset `{dataset_id}`")
    is_sales = cfg.get("model_type") == "regression"
    m1, m2, m3, m4 = st.columns(4)
    if is_sales:
        m1.metric("Forecast month", kpis["forecast_month"])
        m2.metric("Forecast revenue (GHS)", f"{kpis['forecast_revenue']:,.2f}")
        m3.metric("Forecast segments", kpis["forecast_segments"])
        m4.metric("Holdout MAPE", f"{kpis['holdout_mape_pct']:.2f}%")
    else:
        m1.metric("Active customers", kpis["customer_count"])
        m2.metric("30d churn rate", f"{kpis['churn_rate_pct']}%")
        m3.metric("High-risk customers", kpis["high_risk_count"])
        m4.metric("Revenue at risk (GHS)", f"{kpis['revenue_at_risk']:,.2f}")

    left, right = st.columns(2)
    with left:
        if is_sales:
            st.plotly_chart(sales_forecast_chart(st.session_state.risk_table), alt="Actual sales and next-month forecast by region and plan")
            st.plotly_chart(feature_importance_chart(st.session_state.ml_result["feature_importance"]), alt="Sales forecast feature importance")
        else:
            st.plotly_chart(
                risk_distribution_chart(st.session_state.risk_table),
                alt="Distribution of customer churn risk scores across the active population",
            )
            st.plotly_chart(
                feature_importance_chart(st.session_state.ml_result["feature_importance"]),
                alt="Largest model drivers ranked by their effect on ROC-AUC",
            )
    with right:
        if is_sales:
            st.dataframe(st.session_state.risk_table, alt="Monthly sales holdout results and next-month forecast")
        else:
            st.plotly_chart(
                roc_curve_chart(
                    st.session_state.ml_result["primary"],
                    st.session_state.ml_result["baseline"],
                ),
                alt="Random forest and logistic regression ROC curves compared with chance",
            )
        if not is_sales and st.session_state.sql_results:
            plan_df = next(
                (
                    i["dataframe"]
                    for i in st.session_state.sql_results
                    if i["file"] == "01_churn_rate_by_plan.sql"
                ),
                pd.DataFrame(),
            )
            if not plan_df.empty:
                st.plotly_chart(
                    churn_by_plan_chart(plan_df),
                    alt="Churn rate and revenue lost by subscription plan",
                )

    st.subheader("AI narrative")
    narratives = {
        k: v["text"]
        for k, v in st.session_state.ai_outputs.items()
        if v.get("ok") and v.get("text")
    }
    if not narratives:
        st.info("Generate a summary or recommendations on the AI Insights step first.")
    else:
        for title, text in narratives.items():
            st.markdown(f"**{title.replace('_', ' ').title()}** *(AI-generated)*")
            st.write(text)

    st.subheader("Export")
    st.caption("Glance over the report before you share it.")
    c1, c2 = st.columns(2)
    user = st.session_state.user
    with c1:
        if st.button("Export HTML report"):
            if is_sales:
                path = export_sales_html_report(
                    workspace_name=user["workspace_name"], use_case_name=cfg["name"], kpis=kpis,
                    forecast_table=st.session_state.risk_table,
                    model_metrics={"primary": st.session_state.ml_result["primary"], "baseline": st.session_state.ml_result["baseline"]},
                    feature_importance=st.session_state.ml_result["feature_importance"],
                    sql_findings=st.session_state.sql_results or [], ai_narratives=narratives,
                    dataset_id=dataset_id,
                    workspace_id=user["workspace_id"],
                )
            else:
                path = export_html_report(
                workspace_name=user["workspace_name"],
                use_case_name=cfg["name"],
                kpis=kpis,
                sql_findings=st.session_state.sql_results or [],
                model_metrics={
                    "primary": st.session_state.ml_result["primary"],
                    "baseline": st.session_state.ml_result["baseline"],
                },
                feature_importance=st.session_state.ml_result["feature_importance"],
                ai_narratives=narratives,
                top_risk=st.session_state.risk_table[
                    ["customer_id", "churn_risk_score", "high_risk", "plan_code", "region"]
                ],
                dataset_id=dataset_id,
                workspace_id=user["workspace_id"],
                )
            st.success(f"Wrote {path}")
            st.download_button(
                "Download HTML",
                data=path.read_text(encoding="utf-8"),
                file_name=path.name,
                mime="text/html",
            )
    with c2:
        if st.button("Export PDF report"):
            if is_sales:
                path = export_sales_pdf_report(
                    workspace_name=user["workspace_name"], use_case_name=cfg["name"], kpis=kpis,
                    model_metrics={"primary": st.session_state.ml_result["primary"], "baseline": st.session_state.ml_result["baseline"]},
                    ai_narratives=narratives,
                    dataset_id=dataset_id,
                    workspace_id=user["workspace_id"],
                )
            else:
                path = export_pdf_report(
                workspace_name=user["workspace_name"],
                use_case_name=cfg["name"],
                kpis=kpis,
                model_metrics={
                    "primary": st.session_state.ml_result["primary"],
                    "baseline": st.session_state.ml_result["baseline"],
                },
                ai_narratives=narratives,
                dataset_id=dataset_id,
                workspace_id=user["workspace_id"],
                )
            st.success(f"Wrote {path}")
            st.download_button(
                "Download PDF",
                data=path.read_bytes(),
                file_name=path.name,
                mime="application/pdf",
            )


def main() -> None:
    _init_state()
    step = _sidebar()
    if step != "Home" and not _require_login():
        st.warning("Please log in or sign up first.")
        page_home()
        return

    pages = {
        "Home": page_home,
        "Use Case": page_use_case,
        "Dataset": page_dataset,
        "Data Quality": page_quality,
        "SQL Analysis": page_sql,
        "Machine Learning": page_ml,
        "AI Insights": page_ai,
        "Dashboard & Report": page_dashboard,
    }
    pages[step]()


if __name__ == "__main__":
    main()
