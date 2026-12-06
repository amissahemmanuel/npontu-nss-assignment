from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

from app.config import get_settings


def _report_dir(workspace_id: int | None = None, dataset_id: str | None = None) -> Path:
    path = get_settings().model_path / f"workspace_{workspace_id or 0}" / (dataset_id or "legacy")
    path.mkdir(parents=True, exist_ok=True)
    return path


def export_sales_html_report(
    workspace_name: str,
    use_case_name: str,
    kpis: dict[str, Any],
    forecast_table: pd.DataFrame,
    model_metrics: dict[str, Any],
    feature_importance: list[dict[str, Any]],
    sql_findings: list[dict[str, Any]],
    ai_narratives: dict[str, str],
    dataset_id: str | None = None,
    workspace_id: int | None = None,
) -> Path:
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = _report_dir(workspace_id, dataset_id) / f"sales_report_{stamp}.html"
    table = forecast_table.head(30).to_html(index=False, na_rep="—", escape=True)
    drivers = "".join(
        "<tr>"
        f"<td>{escape(row['feature'])}</td>"
        f"<td>{row['importance']:.4f}</td>"
        f"<td>{escape(row['business_implication'])}</td>"
        "</tr>"
        for row in feature_importance[:10]
    )
    sql_html = "".join(
        f"<h3>{escape(item['title'])}</h3>"
        f"<p>{escape(item['interpretation'])}</p>"
        f"{item['dataframe'].head(10).to_html(index=False, escape=True)}"
        for item in sql_findings
    )
    ai_html = "".join(
        f"<h3>{escape(name.replace('_', ' ').title())}</h3>"
        "<p><em>AI-generated. Check the numbers before sharing.</em></p>"
        f"<pre>{escape(text)}</pre>"
        for name, text in ai_narratives.items()
    )
    primary = model_metrics["primary"]
    baseline = model_metrics["baseline"]
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{escape(use_case_name)} report</title>
<style>body{{font-family:Arial,sans-serif;margin:2rem;color:#183329}} table{{border-collapse:collapse;width:100%;margin:1rem 0}}th,td{{border:1px solid #ccd5d1;padding:.4rem;text-align:left}} pre{{white-space:pre-wrap;background:#f5f7f6;padding:1rem}}</style>
</head><body><h1>{escape(workspace_name)} — {escape(use_case_name)}</h1>
<p>Generated {stamp} UTC. Forecast period: {escape(str(kpis['forecast_month']))}.</p>
<h2>Forecast KPIs</h2><ul>
<li>Forecast billed revenue: GHS {kpis['forecast_revenue']:,.2f}</li>
<li>Forecast segments: {kpis['forecast_segments']}</li>
<li>Holdout MAPE: {kpis['holdout_mape_pct']:.2f}%</li>
</ul>
<h2>Forecast by region and plan</h2>{table}
<h2>Chronological holdout evaluation</h2>
<p>Primary MAE {primary['mae']:.2f}, RMSE {primary['rmse']:.2f}, MAPE {primary['mape']:.2f}%.</p>
<p>Last-value baseline MAE {baseline['mae']:.2f}, RMSE {baseline['rmse']:.2f}, MAPE {baseline['mape']:.2f}%.</p>
<h2>Forecast drivers</h2><table><tr><th>Feature</th><th>Importance</th><th>Business meaning</th></tr>{drivers}</table>
<h2>SQL analysis</h2>{sql_html}<h2>AI narrative</h2>{ai_html}
<p><strong>Review before sharing.</strong> Forecasts are estimates.</p>
</body></html>"""
    path.write_text(html, encoding="utf-8")
    return path


def export_sales_pdf_report(
    workspace_name: str,
    use_case_name: str,
    kpis: dict[str, Any],
    model_metrics: dict[str, Any],
    ai_narratives: dict[str, str],
    dataset_id: str | None = None,
    workspace_id: int | None = None,
) -> Path:
    from fpdf import FPDF

    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = _report_dir(workspace_id, dataset_id) / f"sales_report_{stamp}.pdf"
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 10, f"{workspace_name} - {use_case_name}")
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7, f"Forecast month: {kpis['forecast_month']}")
    pdf.multi_cell(0, 7, f"Forecast billed revenue (GHS): {kpis['forecast_revenue']:,.2f}")
    pdf.multi_cell(0, 7, f"Forecast segments: {kpis['forecast_segments']}")
    pdf.multi_cell(0, 7, f"Holdout MAPE: {kpis['holdout_mape_pct']:.2f}%")
    for label, result in (
        ("Forecast model", model_metrics["primary"]),
        ("Last-value baseline", model_metrics["baseline"]),
    ):
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, label, ln=True)
        pdf.set_font("Helvetica", size=10)
        pdf.multi_cell(
            0,
            6,
            f"MAE={result['mae']:.2f}; RMSE={result['rmse']:.2f}; MAPE={result['mape']:.2f}%",
        )
    for name, text in ai_narratives.items():
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, name.replace("_", " ").title() + " (AI-generated)", ln=True)
        pdf.set_font("Helvetica", size=10)
        pdf.multi_cell(0, 5, text.encode("latin-1", "replace").decode("latin-1")[:3500])
    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 5, "Review before sharing. Forecasts are estimates.")
    pdf.output(str(path))
    return path
