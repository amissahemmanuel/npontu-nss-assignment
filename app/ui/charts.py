from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def churn_by_plan_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        df,
        x="plan_code",
        y="churn_rate_pct",
        color="churn_rate_pct",
        text="churn_rate_pct",
        title="30-day churn rate by plan",
        labels={"churn_rate_pct": "Churn rate %", "plan_code": "Plan"},
        color_continuous_scale=["#0f3d2e", "#c45c26"],
    )
    fig.update_layout(template="plotly_white", coloraxis_showscale=False)
    return fig


def risk_distribution_chart(risk_table: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        risk_table,
        x="churn_risk_score",
        nbins=30,
        title="Churn risk score distribution",
        labels={"churn_risk_score": "Risk score"},
        color_discrete_sequence=["#0f3d2e"],
    )
    fig.update_layout(template="plotly_white")
    return fig


def roc_curve_chart(primary: dict[str, Any], baseline: dict[str, Any]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=primary["roc_curve"]["fpr"],
            y=primary["roc_curve"]["tpr"],
            mode="lines",
            name=f"Random Forest (AUC={primary['roc_auc']:.3f})",
            line=dict(color="#c45c26", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=baseline["roc_curve"]["fpr"],
            y=baseline["roc_curve"]["tpr"],
            mode="lines",
            name=f"Logistic Regression (AUC={baseline['roc_auc']:.3f})",
            line=dict(color="#0f3d2e", width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Chance",
            line=dict(color="#999", dash="dot"),
        )
    )
    fig.update_layout(
        title="ROC curves — primary vs baseline",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        template="plotly_white",
    )
    return fig


def feature_importance_chart(rows: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(rows).head(10).iloc[::-1]
    fig = px.bar(
        df,
        x="importance",
        y="feature",
        orientation="h",
        title="Top feature drivers (permutation importance)",
        labels={"importance": "AUC drop when shuffled", "feature": "Feature"},
        color_discrete_sequence=["#c45c26"],
    )
    fig.update_layout(template="plotly_white")
    return fig


def sales_forecast_chart(forecast_table: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if forecast_table.empty:
        fig.update_layout(title="Monthly revenue forecast", template="plotly_white")
        return fig

    summary = (
        forecast_table.groupby(["target_month", "forecast_type"], as_index=False)
        .agg(
            actual_revenue=("actual_revenue", lambda values: values.sum(min_count=1)),
            forecast_revenue=("forecast_revenue", "sum"),
        )
        .sort_values("target_month")
    )
    for series_name, column, color in [
        ("Actual revenue (holdout)", "actual_revenue", "#0f3d2e"),
        ("Model forecast", "forecast_revenue", "#c45c26"),
    ]:
        values = summary.loc[summary[column].notna()]
        if not values.empty:
            fig.add_trace(
                go.Scatter(
                    x=values["target_month"],
                    y=values[column],
                    mode="lines+markers",
                    name=series_name,
                    line={"color": color, "width": 3},
                )
            )
    fig.update_layout(
        title="Revenue forecast by target month",
        xaxis_title="Month",
        yaxis_title="Billed revenue (GHS)",
        template="plotly_white",
    )
    return fig
