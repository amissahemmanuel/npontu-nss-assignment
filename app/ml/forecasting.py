from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.config import get_settings
from app.logging_setup import get_logger

logger = get_logger(__name__)

NUMERIC_FEATURES = [
    "month_of_year",
    "revenue_current",
    "revenue_lag_1",
    "revenue_lag_2",
    "revenue_lag_3",
]
CATEGORICAL_FEATURES = ["region", "plan_code"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "revenue_next_month"
SEGMENT_COLUMNS = ["region", "plan_code"]


def _artifact_dir(workspace_id: int, dataset_id: str | None = None) -> Path:
    path = get_settings().model_path / f"workspace_{workspace_id}" / (dataset_id or "legacy")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _build_model() -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=300,
                    max_depth=8,
                    min_samples_leaf=2,
                    random_state=get_settings().data_seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = actual - predicted
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mape": float(
            np.mean(np.abs(errors) / np.maximum(np.abs(actual), 1.0)) * 100.0
        ),
    }


def train_sales_forecast(
    features: pd.DataFrame,
    workspace_id: int,
    seed: int = 42,
    dataset_id: str | None = None,
) -> dict[str, Any]:
    required = set(FEATURE_COLUMNS + [TARGET, "feature_month", "target_month"])
    missing = sorted(required.difference(features.columns))
    if missing:
        raise ValueError(f"Sales feature data is missing columns: {', '.join(missing)}")
    if features.empty:
        raise ValueError("No monthly revenue features are available to forecast.")
    if features[SEGMENT_COLUMNS].isna().any().any():
        raise ValueError("Sales features must include region and plan_code for every row.")
    if features.duplicated(["feature_month", *SEGMENT_COLUMNS]).any():
        raise ValueError("Sales features must have one row per month, region and plan.")

    frame = features.copy()
    frame["feature_month"] = frame["feature_month"].astype(str)
    frame["target_month"] = frame["target_month"].astype(str)
    frame[SEGMENT_COLUMNS] = frame[SEGMENT_COLUMNS].astype(str)
    labelled = frame.loc[frame[TARGET].notna()].copy()
    target_months = sorted(labelled["target_month"].unique())
    if len(target_months) < 2:
        raise ValueError(
            "At least two consecutive labelled months are required for a chronological holdout."
        )

    holdout_month = target_months[-1]
    train_rows = labelled.loc[labelled["target_month"] < holdout_month]
    test_rows = labelled.loc[labelled["target_month"] == holdout_month]
    if len(train_rows) < 4 or test_rows.empty:
        raise ValueError("Not enough monthly history to train and evaluate a forecast model.")

    X_train = train_rows[FEATURE_COLUMNS]
    y_train = train_rows[TARGET].astype(float).to_numpy()
    X_test = test_rows[FEATURE_COLUMNS]
    y_test = test_rows[TARGET].astype(float).to_numpy()

    model = _build_model()
    model.set_params(model__random_state=seed)
    model.fit(X_train, y_train)
    test_prediction = np.maximum(model.predict(X_test), 0.0)
    baseline_prediction = np.maximum(test_rows["revenue_current"].astype(float).to_numpy(), 0.0)
    primary_metrics = _regression_metrics(y_test, test_prediction)
    baseline_metrics = _regression_metrics(y_test, baseline_prediction)

    importance = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=seed,
        n_jobs=-1,
    )
    feature_importance = [
        {
            "feature": feature,
            "importance": float(max(0.0, value)),
            "business_implication": _business_implication(feature),
        }
        for feature, value in zip(FEATURE_COLUMNS, importance.importances_mean)
    ]
    feature_importance.sort(key=lambda row: row["importance"], reverse=True)

    evaluation = test_rows[["target_month", *SEGMENT_COLUMNS]].copy()
    evaluation["actual_revenue"] = y_test
    evaluation["forecast_revenue"] = test_prediction
    evaluation["forecast_type"] = "Holdout evaluation"

    final_model = _build_model()
    final_model.set_params(model__random_state=seed)
    final_model.fit(labelled[FEATURE_COLUMNS], labelled[TARGET].astype(float))

    latest_feature_month = frame["feature_month"].max()
    future_rows = frame.loc[frame["feature_month"] == latest_feature_month].copy()
    if future_rows.empty:
        raise ValueError("No current-month segment rows are available for inference.")
    future_prediction = np.maximum(
        final_model.predict(future_rows[FEATURE_COLUMNS]), 0.0
    )
    future = future_rows[["target_month", *SEGMENT_COLUMNS]].copy()
    future["actual_revenue"] = np.nan
    future["forecast_revenue"] = future_prediction
    future["forecast_type"] = "Next-month forecast"

    forecast_table = pd.concat([evaluation, future], ignore_index=True)
    forecast_table["actual_revenue"] = forecast_table["actual_revenue"].round(2)
    forecast_table["forecast_revenue"] = forecast_table["forecast_revenue"].round(2)
    forecast_table = forecast_table.sort_values(
        ["target_month", "forecast_type", "region", "plan_code"]
    ).reset_index(drop=True)

    out_dir = _artifact_dir(workspace_id, dataset_id)
    model_path = out_dir / "sales_forecast_model.joblib"
    metrics_path = out_dir / "sales_forecast_metrics.json"
    forecast_path = out_dir / "sales_forecast_table.csv"
    joblib.dump(
        {
            "model": final_model,
            "feature_columns": FEATURE_COLUMNS,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "seed": seed,
        },
        model_path,
    )
    metrics = {
        "primary": primary_metrics,
        "baseline": baseline_metrics,
        "holdout_month": holdout_month,
        "forecast_month": str(future["target_month"].max()),
        "n_train": int(len(train_rows)),
        "n_test": int(len(test_rows)),
        "feature_importance": feature_importance,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    forecast_table.to_csv(forecast_path, index=False)

    result = {
        **metrics,
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "forecast_path": str(forecast_path),
        "beats_baseline": primary_metrics["mae"] < baseline_metrics["mae"],
        "forecast_table": forecast_table,
    }
    logger.info(
        "Trained sales forecast workspace=%s holdout=%s mae=%.2f baseline_mae=%.2f",
        workspace_id,
        holdout_month,
        primary_metrics["mae"],
        baseline_metrics["mae"],
    )
    return result


def predict_sales_revenue(features: pd.DataFrame, workspace_id: int, dataset_id: str | None = None) -> pd.DataFrame:
    if not dataset_id:
        raise FileNotFoundError("No sales forecast model found. Train the model first.")
    path = _artifact_dir(workspace_id, dataset_id) / "sales_forecast_model.joblib"
    if not path.exists():
        raise FileNotFoundError("No sales forecast model found. Train the model first.")
    bundle = joblib.load(path)
    required = set(bundle["feature_columns"] + ["feature_month", "target_month", *SEGMENT_COLUMNS])
    missing = sorted(required.difference(features.columns))
    if missing:
        raise ValueError(f"Sales feature data is missing columns: {', '.join(missing)}")
    latest = features.loc[features["feature_month"] == features["feature_month"].max()].copy()
    latest["forecast_revenue"] = np.maximum(
        bundle["model"].predict(latest[bundle["feature_columns"]]), 0.0
    ).round(2)
    return latest[["target_month", *SEGMENT_COLUMNS, "forecast_revenue"]].reset_index(drop=True)


def _business_implication(feature: str) -> str:
    return {
        "revenue_current": "Latest billed month usually matters most.",
        "revenue_lag_1": "Last month shows whether a segment is rising or cooling.",
        "revenue_lag_2": "Two-month lag stops us overreacting to one period.",
        "revenue_lag_3": "Longer history helps spot persistent shifts.",
        "month_of_year": "Seasonality can move planning numbers.",
        "region": "Some regions pull more revenue than others.",
        "plan_code": "Plan mix changes expected recurring revenue.",
    }.get(feature, "Worth a look with finance.")


def build_sales_kpi_summary(forecast_table: pd.DataFrame, result: dict[str, Any]) -> dict[str, Any]:
    future = forecast_table.loc[
        forecast_table["forecast_type"] == "Next-month forecast"
    ]
    return {
        "forecast_month": result["forecast_month"],
        "forecast_revenue": round(float(future["forecast_revenue"].sum()), 2),
        "forecast_segments": int(len(future)),
        "holdout_month": result["holdout_month"],
        "holdout_mae": round(float(result["primary"]["mae"]), 2),
        "holdout_mape_pct": round(float(result["primary"]["mape"]), 2),
        "baseline_mae": round(float(result["baseline"]["mae"]), 2),
    }
