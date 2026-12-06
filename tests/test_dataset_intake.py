from __future__ import annotations

import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd

from app.data.datasets import _workspace_use_case_seed, profile_tables, read_uploads, suggest_mapping
from app.data.mapping import validate_mapping, validate_data_contract
from app.sql.runner import _interpret_result, _render_sql_template, run_data_quality
from app.db.connection import init_db
from app.data.generator import generate_synthetic_data, _industry_profile
from app.use_cases import load_use_case
from app.auth.service import is_valid_email
from app.ml.pipeline import train_and_evaluate
from app.sql.runner import run_feature_extraction


class DatasetIntakeTests(unittest.TestCase):
    def test_email_validation_rejects_malformed_addresses(self) -> None:
        for address in ("plain-address", "a..b@example.com", ".a@example.com", "a@-example.com", "a@example", "a b@example.com"):
            with self.subTest(address=address):
                self.assertFalse(is_valid_email(address))
        for address in ("person@example.com", "first.last+tag@sub.example.co.uk"):
            with self.subTest(address=address):
                self.assertTrue(is_valid_email(address))

    def test_auto_mapping_uses_configured_synonyms(self) -> None:
        tables = {"customers": pd.DataFrame({"cust_id": ["c1"], "signup_dt": ["2026-01-01"]})}
        contract = {
            "tables": {
                "customers": {
                    "fields": {
                        "customer_id": {"required": True, "type": "id", "synonyms": ["cust_id"]},
                        "signup_date": {"required": True, "type": "date", "synonyms": ["signup_dt"]},
                    }
                }
            }
        }
        result = suggest_mapping(tables, contract)
        self.assertEqual(result["customers"]["customer_id"]["source_column"], "cust_id")
        self.assertEqual(result["customers"]["signup_date"]["source_column"], "signup_dt")
        self.assertEqual(result["customers"]["customer_id"]["confidence"], 1.0)

    def test_auto_mapping_keeps_a_logical_table_on_one_source_table(self) -> None:
        tables = {
            "north": pd.DataFrame({"cust_id": ["c1"], "territory": ["North"]}),
            "south": pd.DataFrame({"cust_id": ["c2"], "territory": ["South"]}),
        }
        contract = {"tables": {"accounts": {"fields": {
            "customer_id": {"required": True, "type": "id", "synonyms": ["cust_id"]},
            "region": {"required": True, "type": "categorical", "synonyms": ["territory"]},
        }}}}
        result = suggest_mapping(tables, contract)["accounts"]
        selected = {item["source_table"] for item in result.values() if item["source_table"]}
        self.assertEqual(len(selected), 1)

    def test_mapping_rejects_cross_source_table_assembly_without_contract_opt_in(self) -> None:
        tables = {
            "identifiers": pd.DataFrame({"cust_id": ["c1"]}),
            "profiles": pd.DataFrame({"territory": ["North"]}),
        }
        contract = {"tables": {"accounts": {"fields": {
            "customer_id": {"required": True, "type": "id", "synonyms": ["cust_id"]},
            "region": {"required": True, "type": "categorical", "synonyms": ["territory"]},
        }}}}
        mapping = {"accounts": {
            "customer_id": {"source_table": "identifiers", "source_column": "cust_id"},
            "region": {"source_table": "profiles", "source_column": "territory"},
        }}
        self.assertTrue(any("one uploaded source table" in issue["message"]
                            for issue in validate_mapping(tables, contract, mapping)))

    def test_unmatched_optional_table_needs_required_field_evidence(self) -> None:
        tables = {"accounts": pd.DataFrame({"account_id": ["a1"]})}
        contract = {"tables": {
            "accounts": {"required": True, "fields": {
                "account_id": {"required": True, "type": "id"},
            }},
            "events": {"required": False, "fields": {
                "event_id": {"required": True, "type": "id", "synonyms": ["record_id"]},
                "account_id": {"required": True, "type": "id", "synonyms": ["account_id"]},
                "event_date": {"required": True, "type": "date", "synonyms": ["event_dt"]},
            }},
        }}
        result = suggest_mapping(tables, contract)
        self.assertTrue(all(item["source_column"] is None for item in result["events"].values()))

    def test_contract_field_addition_is_consumed_without_mapper_changes(self) -> None:
        contract = {"version": 1, "tables": {"accounts": {"table_name": "accounts", "fields": {
            "customer_id": {"required": True, "type": "id", "synonyms": ["cust_id"]},
            "region": {"required": False, "type": "categorical", "synonyms": ["territory"]},
        }}}}
        validate_data_contract(contract)
        result = suggest_mapping({"source": pd.DataFrame({"cust_id": ["c1"], "territory": ["North"]})}, contract)
        self.assertEqual(result["accounts"]["region"]["source_column"], "territory")

    def test_profile_masks_identifying_samples_and_reports_stats(self) -> None:
        frame = pd.DataFrame({"email": ["a@example.test", None], "revenue": [2.0, 4.0]})
        result = profile_tables({"sales": frame})["sales"]
        self.assertEqual(result["rows"], 2)
        self.assertEqual(result["columns"][0]["masked_samples"], ["••••"])
        self.assertEqual(result["columns"][1]["min"], "2.0")

    def test_csv_parser_handles_bom_and_delimiter_sniffing(self) -> None:
        frame = read_uploads([("customers.csv", "cust_id;signup_dt\r\nc1;2026-01-01\r\n".encode("utf-8-sig"))])
        self.assertEqual(list(frame["customers"].columns), ["cust_id", "signup_dt"])
        self.assertEqual(len(frame["customers"]), 1)

    def test_zip_path_traversal_is_rejected(self) -> None:
        stream = BytesIO()
        with ZipFile(stream, "w") as archive:
            archive.writestr("../customers.csv", "cust_id\nc1\n")
        with self.assertRaisesRegex(ValueError, "path-traversal"):
            read_uploads([("tables.zip", stream.getvalue())])

    def test_nested_dataset_database_parent_is_created(self) -> None:
        with TemporaryDirectory() as directory:
            db_path = Path(directory) / "workspace" / "datasets" / "one" / "workspace.db"
            init_db(db_path)
            self.assertTrue(db_path.is_file())

    def test_row_count_has_no_default_ceiling(self) -> None:
        settings = SimpleNamespace(allowed_extensions="csv", max_upload_mb=60, max_rows=None)
        with patch("app.data.datasets.get_settings", return_value=settings):
            tables = read_uploads([("sample.csv", b"value\n1\n2\n3\n")])
        self.assertEqual(len(tables["sample"]), 3)

    def test_synthetic_generation_seeds_workspace_in_dataset_database(self) -> None:
        with TemporaryDirectory() as directory:
            db_path = Path(directory) / "nested" / "workspace.db"
            summary = generate_synthetic_data(2468, n_customers=1000, seed=7, db_path=db_path)
            self.assertEqual(summary["n_customers"], 1000)
            import sqlite3
            connection = sqlite3.connect(db_path)
            try:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM plans WHERE workspace_id = ?", (2468,)).fetchone()[0], 4)
                billing_rows = connection.execute("SELECT COUNT(*) FROM billing_transactions WHERE workspace_id = ?", (2468,)).fetchone()[0]
                negative_amounts = connection.execute("SELECT COUNT(*) FROM billing_transactions WHERE workspace_id = ? AND amount < 0", (2468,)).fetchone()[0]
                self.assertGreater(billing_rows, 1000)
                self.assertEqual(negative_amounts, 0)
            finally:
                connection.close()

    def test_synthetic_profiles_are_industry_specific(self) -> None:
        telecom = _industry_profile("Telecom / ISP")
        saas = _industry_profile("SaaS")
        self.assertNotEqual(telecom["plans"][0]["plan_name"], saas["plans"][0]["plan_name"])
        self.assertNotEqual(telecom["ticket_categories"], saas["ticket_categories"])
        self.assertAlmostEqual(sum(telecom["plan_weights"].values()), 1.0)
        self.assertGreater(saas["history_months"], 0)

    def test_synthetic_seed_is_reproducible_but_tenant_and_use_case_specific(self) -> None:
        first = _workspace_use_case_seed(42, 1, "churn_prediction")
        self.assertEqual(first, _workspace_use_case_seed(42, 1, "churn_prediction"))
        self.assertNotEqual(first, _workspace_use_case_seed(42, 2, "churn_prediction"))
        self.assertNotEqual(first, _workspace_use_case_seed(42, 1, "sales_forecasting"))

    def test_analysis_interpretation_uses_current_result_values(self) -> None:
        result = _interpret_result(
            {"interpretation_template": "{{ row_count }} groups; first result {{ result }}"},
            pd.DataFrame([{"segment": "North", "amount": 125.5}]),
        )
        self.assertIn("1 groups", result)
        self.assertIn("North", result)
        self.assertIn("125.5", result)

    def test_training_scores_with_the_model_saved_for_its_dataset(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cfg = load_use_case("churn_prediction")
        with TemporaryDirectory() as directory:
            dataset_db = Path(directory) / "workspace" / "dataset.db"
            artifacts = Path(directory) / "artifacts"
            generate_synthetic_data(2469, n_customers=1000, seed=9, db_path=dataset_db)
            quality = run_data_quality(2469, db_path=dataset_db, contract=cfg["data_contract"])
            self.assertIn("status", quality.columns)
            self.assertIn("severity", quality.columns)
            features = run_feature_extraction(
                2469,
                cfg["prediction_date"],
                root / cfg["feature_sql"],
                db_path=dataset_db,
                contract=cfg["data_contract"],
            )
            with patch("app.ml.pipeline.get_settings", return_value=SimpleNamespace(model_path=artifacts)):
                result = train_and_evaluate(
                    features,
                    workspace_id=2469,
                    dataset_id="dataset-test",
                    seed=9,
                )
            self.assertTrue(Path(result["model_path"]).is_file())
            self.assertFalse(result["risk_table"].empty)

    def test_existing_use_cases_declare_contracts(self) -> None:
        for use_case_id in ("churn_prediction", "sales_forecasting"):
            contract = load_use_case(use_case_id)["data_contract"]
            self.assertTrue(contract["tables"])
            for table in contract["tables"].values():
                self.assertTrue(table["fields"])
                self.assertTrue(all(field["type"] in {"id", "date", "numeric", "categorical", "boolean"} for field in table["fields"].values()))

    def test_sql_template_quotes_contract_table_identifiers(self) -> None:
        rendered = _render_sql_template("SELECT * FROM {{ tables.customers }}", {"tables": {"customers": {"table_name": "customer_records", "fields": {"customer_id": {}}}}})
        self.assertEqual(rendered, 'SELECT * FROM "customer_records"')

    def test_sql_template_rejects_untrusted_identifiers(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid table identifier"):
            _render_sql_template("SELECT * FROM {{ tables.customers }}", {"tables": {"customers": {"table_name": "customers; DROP TABLE users", "fields": {}}}})

    def test_all_analysis_sql_templates_render_from_use_case_contracts(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for use_case_id, directory in (("churn_prediction", "churn"), ("sales_forecasting", "sales")):
            contract = load_use_case(use_case_id)["data_contract"]
            for sql_path in (root / "sql" / directory).glob("*.sql"):
                rendered = _render_sql_template(sql_path.read_text(encoding="utf-8"), contract)
                self.assertNotIn("{{", rendered, sql_path.name)


if __name__ == "__main__":
    unittest.main()
