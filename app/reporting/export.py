from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

from app.config import get_settings
from app.logging_setup import get_logger

logger = get_logger(__name__)


def build_kpi_summary(
    features: pd.DataFrame,
    risk_table: pd.DataFrame | None,
    business_threshold: float,
) -> dict[str, Any]:
    active = len(features)
    churned = int(features["churned_30d"].sum()) if "churned_30d" in features.columns else 0
    churn_rate = churned / active if active else 0.0
    high_risk = 0
    revenue_at_risk = 0.0
    if risk_table is not None and not risk_table.empty:
        high_risk = int(risk_table["high_risk"].sum())
        if "monthly_price" in risk_table.columns:
            revenue_at_risk = float(
                risk_table.loc[risk_table["high_risk"] == 1, "monthly_price"].fillna(0).sum()
            )
    return {
        "customer_count": active,
        "churn_rate": round(churn_rate, 4),
        "churn_rate_pct": round(100 * churn_rate, 2),
        "high_risk_count": high_risk,
        "revenue_at_risk": round(revenue_at_risk, 2),
        "business_threshold": business_threshold,
    }


def export_html_report(
    workspace_name: str,
    use_case_name: str,
    kpis: dict[str, Any],
    sql_findings: list[dict[str, Any]],
    model_metrics: dict[str, Any],
    feature_importance: list[dict[str, Any]],
    ai_narratives: dict[str, str],
    top_risk: pd.DataFrame | None = None,
    dataset_id: str | None = None,
    workspace_id: int | None = None,
) -> Path:
    settings = get_settings()
    out_dir = settings.model_path / f"workspace_{workspace_id or 0}" / (dataset_id or "legacy")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"report_{stamp}.html"

    sql_html = ""
    for item in sql_findings:
        preview = item["dataframe"].head(8).to_html(index=False)
        sql_html += f"<h3>{escape(item['title'])}</h3><p>{escape(item['interpretation'])}</p>{preview}"

    fi_rows = "".join(
        f"<tr><td>{escape(r['feature'])}</td><td>{r['importance']:.4f}</td>"
        f"<td>{escape(r['business_implication'])}</td></tr>"
        for r in feature_importance[:10]
    )
    ai_html = "".join(
        f"<h3>{escape(k.replace('_', ' ').title())}</h3>"
        f"<p><em>AI-generated. Check against the numbers before sharing.</em></p>"
        f"<pre>{escape(v)}</pre>"
        for k, v in ai_narratives.items()
    )
    risk_html = ""
    if top_risk is not None and not top_risk.empty:
        risk_html = top_risk.head(15).to_html(index=False)

    primary = model_metrics.get("primary", {})
    baseline = model_metrics.get("baseline", {})

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Analytics Report — {escape(workspace_name)}</title>
  <style>
    body {{ font-family: Georgia, serif; margin: 2rem; color: #1a1a1a; background: #f7f4ef; }}
    h1,h2,h3 {{ font-family: 'Trebuchet MS', sans-serif; color: #0f3d2e; }}
    .kpi {{ display: inline-block; margin: 0.5rem 1rem 0.5rem 0; padding: 0.75rem 1rem;
            background: #fff; border-left: 4px solid #c45c26; }}
    table {{ border-collapse: collapse; width: 100%; background: #fff; margin-bottom: 1rem; }}
    th, td {{ border: 1px solid #ddd; padding: 0.4rem 0.6rem; font-size: 0.9rem; }}
    pre {{ white-space: pre-wrap; background: #fff; padding: 1rem; border: 1px solid #ddd; }}
    .banner {{ background: #0f3d2e; color: #f7f4ef; padding: 1rem 1.25rem; }}
  </style>
</head>
<body>
  <div class="banner">
    <h1>{escape(workspace_name)}</h1>
    <p>{escape(use_case_name)} · Generated {stamp} UTC</p>
  </div>
  <h2>Key Performance Indicators</h2>
  <div class="kpi"><strong>Active customers</strong><br/>{kpis.get('customer_count')}</div>
  <div class="kpi"><strong>30d churn rate</strong><br/>{kpis.get('churn_rate_pct')}%</div>
  <div class="kpi"><strong>High-risk customers</strong><br/>{kpis.get('high_risk_count')}</div>
  <div class="kpi"><strong>Revenue at risk (GHS)</strong><br/>{kpis.get('revenue_at_risk')}</div>

  <h2>Model Evaluation</h2>
  <p>Primary ROC-AUC: {primary.get('roc_auc', 'n/a')} ·
     Baseline ROC-AUC: {baseline.get('roc_auc', 'n/a')} ·
     Threshold: {kpis.get('business_threshold')}</p>

  <h2>Top Feature Drivers</h2>
  <table><tr><th>Feature</th><th>Importance</th><th>Business implication</th></tr>{fi_rows}</table>

  <h2>SQL Findings</h2>
  {sql_html}

  <h2>Top At-Risk Customers (masked IDs only)</h2>
  {risk_html}

  <h2>AI Narratives</h2>
  {ai_html}

  <p><strong>Review before sharing.</strong></p>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")
    logger.info("Wrote HTML report %s", path)
    return path


def export_pdf_report(
    workspace_name: str,
    use_case_name: str,
    kpis: dict[str, Any],
    model_metrics: dict[str, Any],
    ai_narratives: dict[str, str],
    dataset_id: str | None = None,
    workspace_id: int | None = None,
) -> Path:
    from fpdf import FPDF

    settings = get_settings()
    out_dir = settings.model_path / f"workspace_{workspace_id or 0}" / (dataset_id or "legacy")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"report_{stamp}.pdf"

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 10, f"{workspace_name}")
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 8, f"{use_case_name}")
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "KPIs", ln=True)
    pdf.set_font("Helvetica", size=11)
    for label, key in [
        ("Active customers", "customer_count"),
        ("Churn rate %", "churn_rate_pct"),
        ("High-risk customers", "high_risk_count"),
        ("Revenue at risk (GHS)", "revenue_at_risk"),
    ]:
        pdf.cell(0, 7, f"{label}: {kpis.get(key)}", ln=True)

    primary = model_metrics.get("primary", {})
    baseline = model_metrics.get("baseline", {})
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Model", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(
        0,
        7,
        f"Primary ROC-AUC={primary.get('roc_auc', 'n/a')} | "
        f"Baseline ROC-AUC={baseline.get('roc_auc', 'n/a')}",
    )

    for title, text in ai_narratives.items():
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, title.replace("_", " ").title() + " (AI-generated)", ln=True)
        pdf.set_font("Helvetica", size=10)
        safe = text.encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, 5, safe[:3500])

    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 10)
    pdf.multi_cell(0, 5, "Review before sharing.")
    pdf.output(str(path))
    logger.info("Wrote PDF report %s", path)
    return path
