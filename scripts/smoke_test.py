from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.auth.service import create_user_with_workspace
from app.config import get_settings
from app.data.generator import generate_synthetic_data
from app.db.connection import init_db
from app.ml.pipeline import train_and_evaluate
from app.reporting.export import build_kpi_summary
from app.sql.runner import run_analysis_pack, run_data_quality, run_feature_extraction
from app.use_cases import load_use_case


def main() -> None:
    init_db()
    settings = get_settings()
    email = "smoke@example.com"
    try:
        user = create_user_with_workspace(
            email=email,
            password="password123",
            full_name="Smoke Tester",
            workspace_name="SmokeNet",
        )
    except ValueError:
        from app.auth.service import authenticate_user

        user = authenticate_user(email, "password123")
        assert user is not None

    ws_id = user["workspace_id"]
    cfg = load_use_case("churn_prediction")
    summary = generate_synthetic_data(
        workspace_id=ws_id,
        n_customers=min(2000, settings.n_customers),
        seed=settings.data_seed,
        prediction_date=cfg["prediction_date"],
    )
    print("DATA", summary)

    quality = run_data_quality(ws_id)
    print("QUALITY issues", int(quality["issue_count"].sum()))

    sql_results = run_analysis_pack(
        workspace_id=ws_id,
        prediction_date=cfg["prediction_date"],
        analysis_dir=cfg["analysis_sql_dir"],
    )
    print("SQL analyses", len(sql_results))

    features = run_feature_extraction(
        workspace_id=ws_id,
        prediction_date=cfg["prediction_date"],
        sql_path=cfg["feature_sql"],
    )
    print("FEATURES", features.shape, "churn_rate", float(features["churned_30d"].mean()))

    result = train_and_evaluate(
        features=features,
        workspace_id=ws_id,
        business_threshold=float(cfg["business_threshold"]),
        seed=settings.data_seed,
    )
    print(
        "ML primary_auc",
        round(result["primary"]["roc_auc"], 3),
        "baseline_auc",
        round(result["baseline"]["roc_auc"], 3),
        "beats",
        result["beats_baseline"],
    )
    kpis = build_kpi_summary(features, result["risk_table"], float(cfg["business_threshold"]))
    print("KPIS", kpis)
    print("SMOKE OK")


if __name__ == "__main__":
    main()