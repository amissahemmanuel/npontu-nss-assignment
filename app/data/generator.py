from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import yaml

from app.config import ROOT_DIR, get_settings
from app.db.connection import db_session, init_db
from app.logging_setup import get_logger

logger = get_logger(__name__)

def _industry_profile(industry: str) -> dict[str, Any]:
    path = ROOT_DIR / "config" / "industries.yaml"
    with path.open(encoding="utf-8") as stream:
        profiles = yaml.safe_load(stream).get("industries", {})
    if industry not in profiles:
        raise ValueError(f"No synthetic-data profile is configured for industry: {industry}")
    return profiles[industry]


def workspace_has_data(workspace_id: int, db_path: Path | None = None) -> bool:
    init_db(db_path)
    with db_session(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS n FROM customers WHERE workspace_id = ?", (workspace_id,)).fetchone()
        return bool(row and row["n"] > 0)


def _clear_business_tables(workspace_id: int, db_path: Path | None = None) -> None:
    tables = [
        "support_tickets",
        "usage_events",
        "billing_transactions",
        "subscriptions",
        "customers",
        "plans",
    ]
    with db_session(db_path) as conn:
        for table in tables:
            conn.execute(f"DELETE FROM {table} WHERE workspace_id = ?", (workspace_id,))


def generate_synthetic_data(
    workspace_id: int,
    n_customers: int | None = None,
    seed: int | None = None,
    prediction_date: str = "2025-11-01",
    db_path: Path | None = None,
    industry: str = "Telecom / ISP",
) -> dict[str, Any]:
    settings = get_settings()
    n_customers = settings.n_customers if n_customers is None else n_customers
    seed = settings.data_seed if seed is None else seed
    if not isinstance(n_customers, int) or not 1 <= n_customers <= settings.max_synthetic_rows:
        raise ValueError(f"The base row count must be between 1 and {settings.max_synthetic_rows:,}.")
    profile = _industry_profile(industry)
    plans = profile["plans"]
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    rng = np.random.default_rng(seed)
    try:
        pred_dt = datetime.strptime(prediction_date, "%Y-%m-%d")
    except (TypeError, ValueError) as exc:
        raise ValueError("prediction_date must use YYYY-MM-DD format.") from exc

    init_db(db_path)
    # Dataset DBs keep the FK schema, so insert the workspace row locally.
    with db_session(db_path) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO workspaces (id, name) VALUES (?, ?)",
            (workspace_id, f"Workspace {workspace_id}"),
        )
    _clear_business_tables(workspace_id, db_path)

    plans_df = pd.DataFrame(plans)
    plans_df["workspace_id"] = workspace_id

    customer_ids = [f"C{str(i).zfill(6)}" for i in range(1, n_customers + 1)]
    regions = rng.choice(profile["regions"], size=n_customers)
    plan_codes = rng.choice(
        [p["plan_code"] for p in plans],
        size=n_customers,
        p=[profile.get("plan_weights", {}).get(p["plan_code"], 1 / len(plans)) for p in plans],
    )
    tenure_days = np.clip(
        rng.lognormal(profile.get("tenure_log_mean", 5.7), profile.get("tenure_log_sigma", 0.8), size=n_customers).astype(int),
        profile.get("minimum_tenure_days", 30), profile.get("maximum_tenure_days", 1500),
    )
    signup_dates = [pred_dt - timedelta(days=int(d)) for d in tenure_days]
    age_bands = rng.choice(["18-24", "25-34", "35-44", "45-54", "55+"], size=n_customers)
    genders = rng.choice(["F", "M", "Other", None], size=n_customers, p=[0.48, 0.48, 0.02, 0.02])

    first_names = [
        "Ama", "Kwame", "Abena", "Kofi", "Akosua", "Yaw", "Efua", "Kojo",
        "Adwoa", "Fiifi", "Esi", "Nana", "Serwaa", "Mensah", "Owusu",
    ]
    last_names = [
        "Mensah", "Owusu", "Boateng", "Asante", "Appiah", "Darko", "Osei",
        "Addo", "Agyeman", "Frimpong", "Quaye", "Tetteh", "Annan", "Sarpong",
    ]

    customers = []
    for i, cid in enumerate(customer_ids):
        fn = rng.choice(first_names)
        ln = rng.choice(last_names)
        customers.append(
            {
                "workspace_id": workspace_id,
                "customer_id": cid,
                "full_name": f"{fn} {ln}",
                "email": f"{fn.lower()}.{ln.lower()}{i}@example.com",
                "phone": f"+23320{rng.integers(1000000, 9999999)}",
                "region": regions[i],
                "signup_date": signup_dates[i].strftime("%Y-%m-%d"),
                "age_band": age_bands[i],
                "gender": genders[i],
            }
        )
    customers_df = pd.DataFrame(customers)

    # Shared latent risk keeps behaviour and the label aligned.
    latent_risk = rng.beta(2.2, 4.5, size=n_customers)
    low_usage_propensity = np.clip(0.15 * rng.beta(2, 5, size=n_customers) + 0.85 * latent_risk, 0, 1)
    ticket_propensity = np.clip(0.20 * rng.beta(2, 8, size=n_customers) + 0.80 * latent_risk, 0, 1)
    late_pay_propensity = np.clip(0.25 * rng.beta(2, 7, size=n_customers) + 0.75 * latent_risk, 0, 1)
    contract_risk = np.array([profile.get("plan_churn_risk", {}).get(str(pc), 0.08) for pc in plan_codes])
    auto_renew_flags = (rng.random(n_customers) > (0.12 + 0.55 * latent_risk)).astype(int)

    subscriptions = []
    for i, cid in enumerate(customer_ids):
        start = signup_dates[i]
        plan = plan_codes[i]
        contract_m = next(p["contract_months"] for p in plans if p["plan_code"] == plan)
        early_churn = rng.random() < 0.08
        if early_churn:
            end = start + timedelta(days=int(rng.integers(45, max(46, tenure_days[i] - 10))))
            status = "churned"
        else:
            end = None
            status = "active"
        subscriptions.append(
            {
                "workspace_id": workspace_id,
                "subscription_id": f"S{str(i + 1).zfill(6)}",
                "customer_id": cid,
                "plan_code": plan,
                "start_date": start.strftime("%Y-%m-%d"),
                "end_date": end.strftime("%Y-%m-%d") if end else None,
                "status": status,
                "auto_renew": int(auto_renew_flags[i]),
                "_contract_months": contract_m,
                "_early_churn": early_churn,
            }
        )
    subs_df = pd.DataFrame(subscriptions)

    billing_rows = []
    txn_counter = 1
    for i, cid in enumerate(customer_ids):
        if subs_df.loc[i, "_early_churn"]:
            continue
        price = next(p["monthly_price"] for p in plans if p["plan_code"] == plan_codes[i])
        for m in range(int(profile.get("history_months", 12))):
            txn_date = pred_dt - timedelta(days=30 * (m + 1) - int(rng.integers(0, 5)))
            late = rng.random() < (0.03 + 0.55 * late_pay_propensity[i])
            days_late = int(rng.integers(5, 28)) if late else 0
            status = "late" if late else "paid"
            if rng.random() < (0.01 + 0.12 * late_pay_propensity[i]):
                status = "failed"
                days_late = int(rng.integers(7, 35))
            amount = price
            if rng.random() < profile.get("negative_billing_rate", 0.0):
                amount = -abs(price)
            billing_rows.append(
                {
                    "workspace_id": workspace_id,
                    "txn_id": f"T{str(txn_counter).zfill(8)}",
                    "customer_id": cid,
                    "txn_date": txn_date.strftime("%Y-%m-%d"),
                    "amount": round(float(amount), 2),
                    "status": status,
                    "days_late": days_late,
                }
            )
            txn_counter += 1
    billing_df = pd.DataFrame(billing_rows)

    usage_rows = []
    event_counter = 1
    for i, cid in enumerate(customer_ids):
        if subs_df.loc[i, "_early_churn"]:
            continue
        plan_gb = next(p["data_gb"] for p in plans if p["plan_code"] == plan_codes[i])
        base_usage = plan_gb * (0.08 + 0.85 * (1 - low_usage_propensity[i]))
        for w in range(12):
            event_date = pred_dt - timedelta(days=7 * (w + 1))
            noise = rng.normal(1.0, 0.10)
            data_gb = max(0.0, base_usage / 4 * noise)
            if low_usage_propensity[i] > 0.45:
                data_gb *= max(0.08, 1 - 0.10 * w * low_usage_propensity[i])
            voice = max(0.0, rng.normal(45, 12) * (1 - 0.75 * low_usage_propensity[i]))
            if rng.random() < 0.003:
                data_gb *= 20
            usage_rows.append(
                {
                    "workspace_id": workspace_id,
                    "event_id": f"U{str(event_counter).zfill(8)}",
                    "customer_id": cid,
                    "event_date": event_date.strftime("%Y-%m-%d"),
                    "data_gb": round(float(data_gb), 3),
                    "voice_minutes": round(float(voice), 1),
                }
            )
            event_counter += 1
    usage_df = pd.DataFrame(usage_rows)

    ticket_rows = []
    ticket_counter = 1
    for i, cid in enumerate(customer_ids):
        if subs_df.loc[i, "_early_churn"]:
            continue
        n_tickets = int(rng.poisson(0.2 + 5.5 * ticket_propensity[i]))
        for _ in range(n_tickets):
            opened = pred_dt - timedelta(days=int(rng.integers(1, 90)))
            sev_p = [0.25, 0.30, 0.30, 0.15] if ticket_propensity[i] > 0.55 else [0.45, 0.35, 0.15, 0.05]
            severity = rng.choice(profile["severities"], p=sev_p)
            closed = None
            status = "open"
            close_p = 0.55 if ticket_propensity[i] > 0.6 else 0.82
            if rng.random() < close_p:
                closed = opened + timedelta(days=int(rng.integers(1, 14)))
                status = "closed"
            ticket_rows.append(
                {
                    "workspace_id": workspace_id,
                    "ticket_id": f"TK{str(ticket_counter).zfill(7)}",
                    "customer_id": cid,
                    "opened_at": opened.strftime("%Y-%m-%d"),
                    "closed_at": closed.strftime("%Y-%m-%d") if closed else None,
                    "category": rng.choice(profile["ticket_categories"]),
                    "severity": severity,
                    "status": status,
                }
            )
            ticket_counter += 1
    tickets_df = pd.DataFrame(ticket_rows)

    active_mask = ~subs_df["_early_churn"].astype(bool)
    churn_logit = (
        -4.2
        + 5.5 * latent_risk
        + 1.5 * contract_risk
        + 0.9 * (1 - auto_renew_flags)
        + rng.normal(0, 0.35, size=n_customers)
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    will_churn = (rng.random(n_customers) < churn_prob) & active_mask

    for i in np.where(will_churn)[0]:
        end = pred_dt + timedelta(days=int(rng.integers(3, 30)))
        subs_df.at[i, "end_date"] = end.strftime("%Y-%m-%d")
        subs_df.at[i, "status"] = "churned"

    if profile.get("inject_quality_issues", False):
        customers_df = _inject_imperfections(customers_df, rng)

    with db_session(db_path) as conn:
        plans_df.to_sql("plans", conn, if_exists="append", index=False)
        customers_df.to_sql("customers", conn, if_exists="append", index=False)
        subs_out = subs_df.drop(columns=["_contract_months", "_early_churn"])
        subs_out.to_sql("subscriptions", conn, if_exists="append", index=False)
        if not billing_df.empty:
            billing_df.to_sql("billing_transactions", conn, if_exists="append", index=False)
        if not usage_df.empty:
            usage_df.to_sql("usage_events", conn, if_exists="append", index=False)
        if not tickets_df.empty:
            tickets_df.to_sql("support_tickets", conn, if_exists="append", index=False)

    summary = {
        "workspace_id": workspace_id,
        "seed": seed,
        "prediction_date": prediction_date,
        "industry": industry,
        "n_customers": int(len(customers_df)),
        "n_subscriptions": int(len(subs_df)),
        "n_billing": int(len(billing_df)),
        "n_usage_events": int(len(usage_df)),
        "n_tickets": int(len(tickets_df)),
        "n_active_at_prediction": int(active_mask.sum()),
        "n_future_churn_30d": int(will_churn.sum()),
        "future_churn_rate": float(will_churn.sum() / max(active_mask.sum(), 1)),
    }
    logger.info("Generated synthetic data: %s", summary)
    return summary


def _inject_imperfections(
    customers_df: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    df = customers_df.copy()

    miss_idx = rng.choice(df.index, size=max(1, len(df) // 40), replace=False)
    df.loc[miss_idx, "email"] = None
    miss_phone = rng.choice(df.index, size=max(1, len(df) // 50), replace=False)
    df.loc[miss_phone, "phone"] = None

    inconsistent = rng.choice(df.index, size=max(5, len(df) // 200), replace=False)
    df.loc[inconsistent, "region"] = df.loc[inconsistent, "region"].map(
        lambda r: r.upper() if isinstance(r, str) else r
    )

    bad_gender = rng.choice(df.index, size=max(3, len(df) // 300), replace=False)
    df.loc[bad_gender, "gender"] = rng.choice(["female", "male", "MALE", ""], size=len(bad_gender))

    null_age = rng.choice(df.index, size=max(5, len(df) // 80), replace=False)
    df.loc[null_age, "age_band"] = None

    future_idx = rng.choice(df.index, size=max(2, len(df) // 1000), replace=False)
    df.loc[future_idx, "signup_date"] = "2027-01-15"

    if len(df) > 1:
        email_dups = df.sample(n=min(8, len(df) - 1), random_state=int(rng.integers(0, 10_000))).index
        df.loc[email_dups, "email"] = df.iloc[0]["email"]

    return df
