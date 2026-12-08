"""ReportLab 16-section executive PDF diagnostic report generator."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from orchestration.workflow import AnalysisContext
from utils.helpers import format_currency, format_pct


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(text)), style)


def _styled_table(data: list[list[Any]], col_widths: list[float] | None = None) -> Table:
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _render_trend_chart_png(context: AnalysisContext) -> io.BytesIO | None:
    """Render a clean Matplotlib PNG of historical revenue & profit for PDF embedding."""
    monthly = (context.historical_results or {}).get("monthly_series", [])
    if not monthly or len(monthly) < 2:
        return None
    ts = pd.DataFrame(monthly)
    if "revenue" not in ts.columns:
        return None

    fig, ax = plt.subplots(figsize=(6.8, 2.8), dpi=150)
    ax.plot(ts["period"], ts["revenue"], marker="o", linewidth=2, color="#1D4ED8", label="Revenue")
    if "profit" in ts.columns:
        ax.plot(ts["period"], ts["profit"], marker="s", linewidth=1.8, color="#059669", label="Profit")

    onset = (context.historical_results or {}).get("decline_onset")
    if onset and onset.get("onset_period") in ts["period"].values:
        ax.axvline(onset["onset_period"], color="#DC2626", linestyle="--", linewidth=1.3, label="Decline Onset")

    ax.set_title("Historical Revenue & Profit Trend", fontsize=10, fontweight="bold", color="#0F172A")
    ax.tick_params(axis="x", rotation=35, labelsize=7)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()

    img_buf = io.BytesIO()
    fig.savefig(img_buf, format="png")
    plt.close(fig)
    img_buf.seek(0)
    return img_buf


def generate_pdf_report(context: AnalysisContext) -> bytes:
    """Build the complete 16-section B-DIAG PDF executive report using ReportLab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="B-DIAG Business Diagnostic Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "BDiagTitle", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#0F172A"), spaceAfter=6
    )
    h2_style = ParagraphStyle(
        "BDiagH2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#1E3A5F"), spaceBefore=10, spaceAfter=4
    )
    body_style = ParagraphStyle(
        "BDiagBody", parent=styles["BodyText"], fontSize=9.5, leading=13, textColor=colors.HexColor("#1E293B")
    )
    small_style = ParagraphStyle(
        "BDiagSmall", parent=styles["BodyText"], fontSize=8.5, leading=11, textColor=colors.HexColor("#475569")
    )

    story: list[Any] = []
    eda = context.eda_results or {}
    hist = context.historical_results or {}
    kpis = hist.get("kpis") or {}
    pc = hist.get("period_comparison") or {}
    ml = context.ml_results or {}
    ver = context.verification_results or {}
    clean_rep = context.cleaning_report

    # Title Banner
    story.append(_p("B-DIAG — Business Diagnostics & Intelligent Decision Report", title_style))
    demo_tag = " [SYNTHETIC DEMONSTRATION DATA]" if context.is_synthetic_demo else ""
    story.append(
        _p(
            f"Dataset: {context.dataset_name}{demo_tag} | Domain: {context.business_domain} | "
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            small_style,
        )
    )
    story.append(Spacer(1, 10))

    # 1. Business Overview
    story.append(_p("1. Business Overview", h2_style))
    story.append(
        _p(
            f"This diagnostic report evaluates '{context.dataset_name}' under the '{context.business_domain}' domain "
            f"using B-DIAG's seven-agent analytical pipeline. Verification Verdict: {ver.get('verdict', 'N/A')}.",
            body_style,
        )
    )

    # 2. Dataset Overview
    story.append(_p("2. Dataset Overview", h2_style))
    shape = eda.get("shape", {})
    span = eda.get("date_span") or {}
    span_txt = f"{span.get('start', 'N/A')} to {span.get('end', 'N/A')} ({span.get('days', 0)} days)" if span else "No date column mapped"
    story.append(
        _p(
            f"Records: {shape.get('rows', len(context.cleaned_df)):,} | Columns: {shape.get('cols', context.cleaned_df.shape[1])} | "
            f"Time Span: {span_txt}.",
            body_style,
        )
    )

    # 3. Data Quality Assessment
    story.append(_p("3. Data Quality Assessment", h2_style))
    qual = eda.get("quality", {})
    dup_removed = clean_rep.duplicates_removed if clean_rep else 0
    story.append(
        _p(
            f"Quality Score: {qual.get('quality_score', 'N/A')}/100 | Original Missing Cells: "
            f"{qual.get('missing_cells', 0)} ({qual.get('missing_pct', 0)}%) | Duplicates Removed on Working Copy: {dup_removed}.",
            body_style,
        )
    )

    # 4. Historical Performance Analysis
    story.append(_p("4. Historical Performance Analysis", h2_style))
    if pc:
        story.append(
            _p(
                f"Baseline ({pc.get('baseline_start')} to {pc.get('baseline_end')}) vs. Recent ({pc.get('recent_start')} to {pc.get('recent_end')}):",
                body_style,
            )
        )
        pc_rows = [["Metric", "Baseline Period Avg", "Recent Period Avg", "Change %"]]
        for m, vals in (pc.get("metrics") or {}).items():
            pc_rows.append([m, f"{vals['baseline_period_avg']:,.2f}", f"{vals['recent_period_avg']:,.2f}", f"{vals['change_pct']:+.2f}%"])
        story.append(_styled_table(pc_rows, [1.8 * inch, 1.7 * inch, 1.7 * inch, 1.3 * inch]))
    else:
        story.append(_p("Historical time-series comparison unavailable (insufficient periods or missing date column).", body_style))

    chart_img = _render_trend_chart_png(context)
    if chart_img is not None:
        story.append(Spacer(1, 6))
        story.append(Image(chart_img, width=6.5 * inch, height=2.65 * inch))

    # 5. Important KPIs
    story.append(_p("5. Important Business KPIs", h2_style))
    kpi_rows = [
        ["KPI", "Measured Value"],
        ["Total Revenue", format_currency(kpis.get("total_revenue"))],
        ["Total Profit", format_currency(kpis.get("total_profit"))],
        ["Profit Margin", format_pct(kpis.get("profit_margin_pct"))],
        ["Orders / Records", f"{kpis.get('order_count', 0):,}"],
        ["Average Order Value", format_currency(kpis.get("avg_order_value"))],
        ["Unique Customers", str(kpis.get("unique_customers") or "N/A")],
        ["Repeat Customer Rate", (format_pct(kpis.get("repeat_customer_rate_pct")) if (context.customer_needs_results or {}).get("customer_summary", {}).get("repeat_customers") is not None else "Not Available")],
    ]
    story.append(_styled_table(kpi_rows, [3.0 * inch, 3.5 * inch]))

        # 6. Customer Needs and Business Demand Analysis
    story.append(_p("6. Customer Needs and Business Demand Analysis", h2_style))

    needs = context.customer_needs_results or {}
    customer_summary = needs.get("customer_summary", {})

    if not needs.get("direct_feedback_available"):
        story.append(
            _p(
                "No direct customer feedback, reviews, complaints, or survey "
                "data was found. Purchasing patterns are indirect demand "
                "evidence and cannot confirm customer satisfaction or unmet needs.",
                body_style,
            )
        )

    if customer_summary:
        story.append(
            _p(
                f"Unique Customers: {customer_summary.get('unique_customers', 'N/A')} | "
                f"Repeat Customers: {(customer_summary.get('repeat_customers') if customer_summary.get('repeat_customers') is not None else 'Not Available')} | "
                f"One-Time Customers: {(customer_summary.get('one_time_customers') if customer_summary.get('one_time_customers') is not None else 'Not Available')}.",
                body_style,
            )
        )

    categories = needs.get("top_categories", [])
    if categories:
        story.append(_p("Most Purchased Categories", h2_style))
        category_rows = [["Category", "Quantity Sold"]]
        for item in categories:
            category_rows.append([
                item["category"],
                f"{item['quantity']:,.0f}",
            ])
        story.append(_styled_table(category_rows))

    products = needs.get("top_products", [])
    if products:
        story.append(_p("Most Purchased Products", h2_style))
        product_rows = [["Product", "Quantity Sold"]]
        for item in products:
            product_rows.append([
                item["product"],
                f"{item['quantity']:,.0f}",
            ])
        story.append(_styled_table(product_rows))

    for limitation in needs.get("limitations", []):
        story.append(_p(f"- {limitation}", small_style))

    # 7. Detected Business Problems
    story.append(_p("7. Detected Business Problems", h2_style))
    if context.detected_problems:
        prob_rows = [["Severity", "Problem Type", "Change", "Summary"]]
        for p in context.detected_problems:
            chg = f"{p['change_pct']:+.1f}%" if p.get("change_pct") is not None else "N/A"
            prob_rows.append(
                [p["severity"], _p(p["problem_type"], small_style), chg, _p(p["description"], small_style)]
            )
        story.append(_styled_table(prob_rows, [0.8 * inch, 1.7 * inch, 0.8 * inch, 3.2 * inch]))
    else:
        story.append(_p("No severe business problems detected above diagnostic thresholds.", body_style))

    # 7. Root Cause Investigation
    story.append(_p("8. Root Cause Investigation (Evidence vs. Correlation)", h2_style))
    for inv in (context.root_causes or {}).get("investigations", []):
        story.append(_p(f"• {inv['problem_id']}:", body_style))
        for v in inv.get("verified_evidence", []):
            story.append(_p(f"   - [Verified] {v}", small_style))
        for c in inv.get("correlated_factors", []):
            story.append(_p(f"   - [Correlated] {c}", small_style))

    # 9. Statistical Findings
    story.append(_p("9. Statistical Findings", h2_style))
    stat_tests = hist.get("statistical_tests", [])
    if stat_tests:
        for st in stat_tests[:4]:
            if st.get("sufficient_sample"):
                story.append(
                    _p(
                        f"• {st['metric']}: Mean change {st['mean_change_pct']:+.2f}% | Welch p = {st['welch_p_value']} | "
                        f"Significant = {st['statistically_significant']}.",
                        small_style,
                    )
                )
    else:
        story.append(_p("No two-period statistical hypothesis tests were applicable.", body_style))

    # 10. Machine Learning Results
    story.append(_p("10. Machine Learning Results", h2_style))
    ml_lines: list[str] = []
    reg = ml.get("regression") or {}
    if reg.get("available"):
        bm = reg["best_metrics"]
        ml_lines.append(f"Regression ({reg['target']}): Best={reg['best_model']} | R²={bm['r2']} | RMSE={bm['rmse']}")
    clf = ml.get("classification") or {}
    if clf.get("available"):
        bm = clf["best_metrics"]
        ml_lines.append(f"Classification ({clf['task_description']}): Best={clf['best_model']} | F1={bm['f1_score']} | Acc={bm['accuracy']}")
    clu = ml.get("clustering") or {}
    if clu.get("available"):
        ml_lines.append(f"Clustering ({clu['mode']}): Optimal k={clu['optimal_k']} | Silhouette={clu['silhouette_score']}")
    if not ml_lines:
        ml_lines.append("Dataset structure did not satisfy minimum requirements for supervised/unsupervised ML models.")
    for line in ml_lines:
        story.append(_p(f"• {line}", small_style))

    # 10. Future Predictions
    story.append(_p("11. Future Predictions (Forecasting)", h2_style))
    fc = ml.get("forecasting") or {}
    if fc.get("available"):
        story.append(
            _p(
                f"Model: {fc['best_model']} | Next Period Forecast: {format_currency(fc['next_period_forecast'])} | "
                f"Horizon Avg vs. Last Actual: {fc['projected_change_vs_last_pct']:+.2f}%.",
                body_style,
            )
        )
        fc_rows = [["Period", "Forecast", "Lower 95% CI", "Upper 95% CI"]]
        for r in fc.get("forecast_series", []):
            fc_rows.append([r["period"], f"{r['forecast']:,.2f}", f"{r['lower_95']:,.2f}", f"{r['upper_95']:,.2f}"])
        story.append(_styled_table(fc_rows, [1.6 * inch, 1.6 * inch, 1.65 * inch, 1.65 * inch]))
    else:
        story.append(_p(fc.get("reason", "Time-series forecasting unavailable."), body_style))

    # 12. Recommended Strategies & 13. Strategy Comparison
    story.append(_p("12. Recommended Strategies & 13. Strategy Comparison", h2_style))
    if context.evaluated_strategies:
        st_rows = [["Rank", "Strategy", "Score", "Cost", "Difficulty", "Expected Impact [ESTIMATE]"]]
        for s in context.evaluated_strategies:
            st_rows.append(
                [
                    f"#{s['rank']}" + (" ★" if s.get("is_recommended") else ""),
                    _p(s["title"], small_style),
                    f"{s['overall_score']}/10",
                    s.get("estimated_cost_level", "Medium"),
                    s.get("implementation_difficulty", "Medium"),
                    _p(s.get("estimated_impact_label", ""), small_style),
                ]
            )
        story.append(_styled_table(st_rows, [0.55 * inch, 2.0 * inch, 0.65 * inch, 0.65 * inch, 0.8 * inch, 1.85 * inch]))

    # 13. Verification Results
    story.append(_p("14. Verification Agent Audit Results", h2_style))
    story.append(
        _p(
            f"Overall Verdict: {ver.get('verdict', 'N/A')} ({ver.get('passed_count', 0)}/{ver.get('total_checks', 0)} checks passed).",
            body_style,
        )
    )
    for chk in ver.get("checks", []):
        story.append(_p(f"• [{chk['status']}] {chk['check']}: {chk['detail']}", small_style))

    # 15. Limitations and Risks
    story.append(_p("15. Limitations and Risks", h2_style))
    lims = [
        "Observational historical data identifies associations and trends, not controlled causal experiments.",
        "Strategy cost and impact figures are quantitative estimates rather than guaranteed financial returns.",
        "External factors (competitor pricing, macroeconomics, supply-chain delays) are outside dataset visibility unless explicitly provided.",
    ]
    for lim in lims:
        story.append(_p(f"• {lim}", small_style))

    # 16. Final Decision Summary
    story.append(_p("16. Final Decision Summary", h2_style))
    rec = context.recommended_strategy or {}
    summary_txt = (
        f"Primary Recommended Action: {rec.get('title', 'Monitor KPIs')} (Score {rec.get('overall_score', 'N/A')}/10). "
        f"Rationale: {rec.get('rationale', 'Aligned with verified diagnostic priorities.')}"
    )
    story.append(_p(summary_txt, body_style))

    doc.build(story)
    return buffer.getvalue()
