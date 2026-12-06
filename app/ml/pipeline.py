from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.config import get_settings
from app.logging_setup import get_logger

logger = get_logger(__name__)

NUMERIC_FEATURES = [
    "auto_renew",
    "tenure_days",
    "monthly_price",
    "plan_data_gb",
    "contract_months",
    "usage_gb_30d",
    "usage_gb_90d",
    "avg_voice_30d",
    "usage_events_30d",
    "usage_ratio_30d",
    "late_txns_90d",
    "avg_days_late_90d",
    "billed_amount_90d",
    "failed_txns_90d",
    "tickets_90d",
    "severe_tickets_90d",
    "open_tickets",
]
CATEGORICAL_FEATURES = ["plan_code", "region", "age_band"]
TARGET = "churned_30d"
ENTITY_ID = "customer_id"


def _artifact_dir(workspace_id: int, dataset_id: str | None = None) -> Path:
    settings = get_settings()
    path = settings.model_path / f"workspace_{workspace_id}" / (dataset_id or "legacy")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    numeric_features = NUMERIC_FEATURES if numeric_features is None else numeric_features
    categorical_features = CATEGORICAL_FEATURES if categorical_features is None else categorical_features
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, numeric_features),
            ("cat", categorical, categorical_features),
        ]
    )


def _prepare_frame(features: pd.DataFrame) -> pd.DataFrame:
    df = features.copy()
    for col in NUMERIC_FEATURES:
        if col not in df.columns:
            df[col] = 0
    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].fillna("Unknown").astype(str)
    return df


def train_and_evaluate(
    features: pd.DataFrame,
    workspace_id: int,
    business_threshold: float = 0.35,
    seed: int = 42,
    dataset_id: str | None = None,
) -> dict[str, Any]:
    if not np.isfinite(business_threshold) or not 0.0 < business_threshold < 1.0:
        raise ValueError("business_threshold must be between 0 and 1 (exclusive).")
    if features.empty:
        raise ValueError("Cannot train on an empty feature frame.")
    if ENTITY_ID not in features.columns:
        raise ValueError(f"Feature frame missing entity identifier {ENTITY_ID}.")
    if features[ENTITY_ID].isna().any() or features[ENTITY_ID].duplicated().any():
        raise ValueError("Feature frame must contain one non-null row per customer_id.")

    df = _prepare_frame(features)
    if TARGET not in df.columns:
        raise ValueError("Feature frame missing target column churned_30d")

    # Features come from SQL limited to the pre-prediction window.
    labeled = df.loc[df[TARGET].notna()].copy()
    if len(labeled) < 4:
        raise ValueError("Training requires at least four rows with a churn target.")
    y = labeled[TARGET].astype(int)
    if y.nunique() != 2 or int(y.value_counts().min()) < 2:
        raise ValueError("Training requires at least two examples from each target class.")

    feature_columns = [
        column for column in df.columns if column not in {ENTITY_ID, TARGET}
    ]
    numeric_features = [
        column for column in feature_columns
        if column in NUMERIC_FEATURES or pd.api.types.is_numeric_dtype(df[column])
    ]
    categorical_features = [
        column for column in feature_columns if column not in numeric_features
    ]
    if not numeric_features and not categorical_features:
        raise ValueError("At least one model feature is required.")

    X_train, X_test, y_train, y_test = train_test_split(
        labeled[feature_columns],
        y,
        test_size=0.25,
        random_state=seed,
        stratify=y,
    )

    baseline = Pipeline(
        steps=[
            ("pre", _build_preprocessor(numeric_features, categorical_features)),
            (
                "clf",
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
            ),
        ]
    )
    primary = Pipeline(
        steps=[
            ("pre", _build_preprocessor(numeric_features, categorical_features)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=12,
                    min_samples_leaf=3,
                    class_weight="balanced_subsample",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    baseline.fit(X_train, y_train)
    primary.fit(X_train, y_train)

    def _metrics(model: Pipeline, name: str) -> dict[str, Any]:
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= business_threshold).astype(int)
        cm = confusion_matrix(y_test, pred).tolist()
        fpr, tpr, _ = roc_curve(y_test, proba)
        prec_c, rec_c, _ = precision_recall_curve(y_test, proba)
        return {
            "name": name,
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "pr_auc": float(average_precision_score(y_test, proba)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "confusion_matrix": cm,
            "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
            "pr_curve": {"precision": prec_c.tolist(), "recall": rec_c.tolist()},
            "proba": proba,
        }

    baseline_m = _metrics(baseline, "logistic_regression")
    primary_m = _metrics(primary, "random_forest")

    importances = _feature_importance(primary, X_test, y_test, seed=seed)

    bundle = {
        "model": primary,
        "baseline_model": baseline,
        "feature_columns": feature_columns,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "business_threshold": business_threshold,
        "seed": seed,
        "metrics": {
            "baseline": {k: v for k, v in baseline_m.items() if k != "proba"},
            "primary": {k: v for k, v in primary_m.items() if k != "proba"},
        },
        "feature_importance": importances,
    }

    out_dir = _artifact_dir(workspace_id, dataset_id)
    model_path = out_dir / "churn_model.joblib"
    metrics_path = out_dir / "metrics.json"
    joblib.dump(bundle, model_path)
    metrics_path.write_text(
        json.dumps(
            {
                "baseline": bundle["metrics"]["baseline"],
                "primary": bundle["metrics"]["primary"],
                "feature_importance": importances,
                "business_threshold": business_threshold,
                "n_train": int(len(X_train)),
                "n_test": int(len(X_test)),
                "positive_rate": float(y.mean()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    risk_table = predict(df, workspace_id=workspace_id, persist=True, dataset_id=dataset_id)

    result = {
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "baseline": bundle["metrics"]["baseline"],
        "primary": bundle["metrics"]["primary"],
        "feature_importance": importances,
        "business_threshold": business_threshold,
        "beats_baseline": primary_m["roc_auc"] >= baseline_m["roc_auc"],
        "risk_table": risk_table,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    logger.info(
        "Trained models workspace=%s primary_auc=%.3f baseline_auc=%.3f",
        workspace_id,
        primary_m["roc_auc"],
        baseline_m["roc_auc"],
    )
    return result


def _feature_importance(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    base_proba = model.predict_proba(X_test)[:, 1]
    base_auc = roc_auc_score(y_test, base_proba)
    rows = []
    for col in X_test.columns:
        X_perm = X_test.copy()
        X_perm[col] = rng.permutation(X_perm[col].values)
        perm_auc = roc_auc_score(y_test, model.predict_proba(X_perm)[:, 1])
        rows.append(
            {
                "feature": col,
                "importance": float(max(0.0, base_auc - perm_auc)),
                "business_implication": _implication(col),
            }
        )
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows


def _implication(feature: str) -> str:
    mapping = {
        "usage_gb_30d": "Low recent usage is a common early warning.",
        "usage_ratio_30d": "People using little of their plan may not see the value.",
        "late_txns_90d": "Repeated late payments often show up before churn.",
        "tickets_90d": "Lots of tickets usually means unresolved pain.",
        "severe_tickets_90d": "Critical tickets are worth escalating to retention.",
        "tenure_days": "Newer customers need a stronger start.",
        "plan_code": "Some plans churn more than others.",
        "monthly_price": "Price and perceived quality move together.",
        "avg_days_late_90d": "Longer delinquency is a collections/retention cue.",
        "open_tickets": "Open tickets left hanging are a bad sign.",
        "failed_txns_90d": "Failed payments need follow-up before discounts.",
        "region": "Check local network quality or competitor pressure.",
        "contract_months": "Short contracts churn more near renewal.",
        "auto_renew": "Turning off auto-renew is a clear intent signal.",
    }
    return mapping.get(feature, "Check how this shows up in day-to-day ops.")


def load_model_bundle(workspace_id: int, dataset_id: str | None = None) -> dict[str, Any] | None:
    if not dataset_id:
        return None
    path = _artifact_dir(workspace_id, dataset_id) / "churn_model.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def predict_risk(
    features: pd.DataFrame,
    workspace_id: int,
    persist: bool = True,
    dataset_id: str | None = None,
) -> pd.DataFrame:
    bundle = load_model_bundle(workspace_id, dataset_id)
    if bundle is None:
        raise FileNotFoundError("No trained model found. Train the model first.")
    if ENTITY_ID not in features.columns:
        raise ValueError(f"Feature frame missing entity identifier {ENTITY_ID}.")
    if features[ENTITY_ID].isna().any() or features[ENTITY_ID].duplicated().any():
        raise ValueError("Feature frame must contain one non-null row per customer_id.")

    df = _prepare_frame(features)
    model: Pipeline = bundle["model"]
    threshold = float(bundle["business_threshold"])
    proba = model.predict_proba(df[bundle["feature_columns"]])[:, 1]

    out = pd.DataFrame(
        {
            ENTITY_ID: df[ENTITY_ID].values if ENTITY_ID in df.columns else np.arange(len(df)),
            "churn_risk_score": np.round(proba, 4),
            "high_risk": (proba >= threshold).astype(int),
            "plan_code": df["plan_code"].values if "plan_code" in df.columns else None,
            "region": df["region"].values if "region" in df.columns else None,
            "monthly_price": df["monthly_price"].values if "monthly_price" in df.columns else None,
            "tenure_days": df["tenure_days"].values if "tenure_days" in df.columns else None,
        }
    )
    if TARGET in df.columns:
        out[TARGET] = df[TARGET].values
    out = out.sort_values("churn_risk_score", ascending=False).reset_index(drop=True)

    if persist:
        path = _artifact_dir(workspace_id, dataset_id) / "risk_table.csv"
        out.to_csv(path, index=False)
    return out


def predict(
    features: pd.DataFrame,
    workspace_id: int,
    persist: bool = True,
    dataset_id: str | None = None,
) -> pd.DataFrame:
    return predict_risk(features, workspace_id=workspace_id, persist=persist, dataset_id=dataset_id)


