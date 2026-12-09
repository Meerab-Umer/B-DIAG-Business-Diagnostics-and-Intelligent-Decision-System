
"""Market trends and business growth intelligence using historical business data."""

from __future__ import annotations

from typing import Any

import numpy as np


def _number(value: Any) -> float | None:
    """Convert a value into a valid number."""
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _metric_change(comparison: dict, metric: str) -> float | None:
    """Get percentage change for a historical metric."""
    data = comparison.get("metrics", {}).get(metric, {})
    return _number(data.get("change_pct"))


def analyze_market_trends(
    historical_results: dict[str, Any],
) -> dict[str, Any]:
    """
    Identify internal business trends, growth opportunities,
    weaknesses, and improvement suggestions.
    """

    if not historical_results:
        return {
            "available": False,
            "reason": "Historical business analysis is not available.",
        }

    comparison = historical_results.get("period_comparison") or {}
    customers = historical_results.get("customer_analysis") or {}
    inventory = historical_results.get("inventory_analysis") or {}
    segments = historical_results.get("segment_breakdowns") or {}
    kpis = historical_results.get("kpis") or {}

    trend_summary = []
    opportunities = []
    weaknesses = []
    recommendations = []

    # 1. Revenue trend
    revenue_change = _metric_change(comparison, "revenue")

    if revenue_change is not None:
        if revenue_change > 5:
            status = "Growing"
            explanation = "Revenue increased compared with the baseline period."
        elif revenue_change < -5:
            status = "Declining"
            explanation = "Revenue decreased compared with the baseline period."
        else:
            status = "Stable"
            explanation = "Revenue has remained relatively stable."

        trend_summary.append({
            "area": "Revenue",
            "change_pct": revenue_change,
            "status": status,
            "explanation": explanation,
        })

        if revenue_change > 5:
            opportunities.append(
                "Revenue is growing. Study the products and customer groups "
                "contributing most to this increase."
            )
        elif revenue_change < -5:
            weaknesses.append(
                "Revenue is declining. Investigate low-performing products, "
                "customer demand, and sales channels."
            )
            recommendations.append(
                "Review declining sales areas and create targeted campaigns "
                "for products with weak performance."
            )

    # 2. Profit and cost trends
    profit_change = _metric_change(comparison, "profit")
    cost_change = _metric_change(comparison, "cost")
    expense_change = _metric_change(comparison, "expense")

    if profit_change is not None:
        trend_summary.append({
            "area": "Profit",
            "change_pct": profit_change,
            "status": "Growing" if profit_change > 5
            else "Declining" if profit_change < -5 else "Stable",
            "explanation": "Change in average profit between the compared periods.",
        })

        if profit_change < -5:
            weaknesses.append("Business profit is declining.")
            recommendations.append(
                "Review operating expenses, product costs, and profit margins "
                "to identify areas where spending can be controlled."
            )

    for label, change in (("Cost", cost_change), ("Expense", expense_change)):
        if change is not None:
            trend_summary.append({
                "area": label,
                "change_pct": change,
                "status": "Increasing" if change > 5
                else "Decreasing" if change < -5 else "Stable",
                "explanation": f"{label} change between the compared periods.",
            })

            if change > 10:
                weaknesses.append(f"{label} increased significantly.")
                recommendations.append(
                    f"Investigate the main sources of increasing {label.lower()} "
                    "and review opportunities to reduce unnecessary spending."
                )

    # 3. Product and segment performance
    for dimension, rows in segments.items():
        for item in rows:
            name = item.get("segment", "Unknown")
            change = _number(item.get("revenue_change_pct"))

            if change is None:
                continue

            if change > 10:
                opportunities.append(
                    f"{name} in {dimension} is showing revenue growth "
                    f"of {change:.1f}%."
                )
            elif change < -10:
                weaknesses.append(
                    f"{name} in {dimension} has declining revenue "
                    f"of {change:.1f}%."
                )
                recommendations.append(
                    f"Review demand, pricing, and customer interest for {name}."
                )

    # 4. Customer behaviour
    if customers.get("available"):
        retention = _number(customers.get("retention_rate_pct"))
        churn = _number(customers.get("churn_rate_pct"))

        if retention is not None:
            trend_summary.append({
                "area": "Customer Retention",
                "change_pct": None,
                "status": "Healthy" if retention >= 70 else "Needs Attention",
                "explanation": f"{retention:.1f}% of baseline customers returned "
                "in the recent period.",
            })

            if retention < 70:
                weaknesses.append("Customer retention needs improvement.")
                recommendations.append(
                    "Introduce customer follow-ups, loyalty offers, and "
                    "targeted win-back campaigns."
                )

        if churn is not None and churn > 30:
            weaknesses.append(
                f"Customer churn is high at {churn:.1f}%."
            )

    # 5. Inventory opportunities and risks
    if inventory.get("available"):
        stockout_items = inventory.get("stockout_risk_items", [])
        overstocked_items = inventory.get("overstocked_items", [])

        if stockout_items:
            weaknesses.append(
                f"{len(stockout_items)} items have been identified as "
                "potential stockout risks."
            )
            recommendations.append(
                "Review reorder levels and supplier lead times for "
                "items with low inventory."
            )

        if overstocked_items:
            weaknesses.append(
                f"{len(overstocked_items)} items may be overstocked."
            )
            recommendations.append(
                "Consider controlled discounts or bundles for slow-moving "
                "inventory, after checking product margins."
            )

    # 6. Simple historical outlook
    monthly_data = historical_results.get("monthly_series", [])
    outlook = {
        "available": False,
        "message": "More historical periods are needed for a trend estimate.",
    }

    revenue_values = [
        _number(row.get("revenue"))
        for row in monthly_data
        if _number(row.get("revenue")) is not None
    ]

    if len(revenue_values) >= 4:
        x_values = np.arange(len(revenue_values))
        slope = float(np.polyfit(x_values, revenue_values, 1)[0])
        average_revenue = float(np.mean(revenue_values))

        outlook = {
            "available": True,
            "direction": (
                "Upward" if slope > 0
                else "Downward" if slope < 0
                else "Stable"
            ),
            "revenue_trend_per_period": round(slope, 2),
            "average_revenue": round(average_revenue, 2),
            "message": (
                "Historical revenue shows an upward trend."
                if slope > 0
                else "Historical revenue shows a downward trend."
                if slope < 0
                else "Historical revenue shows a relatively stable trend."
            ),
            "limitation": (
                "This is a simple historical trend estimate, not a guaranteed "
                "future forecast."
            ),
        }

    # Remove duplicate suggestions while preserving their order.
    recommendations = list(dict.fromkeys(recommendations))
    opportunities = list(dict.fromkeys(opportunities))
    weaknesses = list(dict.fromkeys(weaknesses))

    return {
        "available": True,
        "trend_summary": trend_summary,
        "growth_opportunities": opportunities,
        "business_weaknesses": weaknesses,
        "improvement_suggestions": recommendations,
        "future_outlook": outlook,
        "data_scope": (
            "Findings are based on the uploaded business dataset. "
            "They describe internal business trends, not the entire external market."
        ),
    }
