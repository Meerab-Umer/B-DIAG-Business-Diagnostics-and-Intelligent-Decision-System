
"""Business decision scenario simulation using observed KPIs and explicit assumptions."""

from __future__ import annotations

from typing import Any


def _to_float(value: Any) -> float | None:
    """Convert a value to float safely."""
    try:
        result = float(value)
        return result if result == result and abs(result) != float("inf") else None
    except (TypeError, ValueError):
        return None


def _scenario_result(
    name: str,
    baseline_revenue: float,
    baseline_cost: float,
    revenue_change_pct: float,
    cost_change_pct: float,
) -> dict[str, Any]:
    """Calculate one scenario using user-provided percentage assumptions."""
    revenue = baseline_revenue * (1 + revenue_change_pct / 100)
    cost = baseline_cost * (1 + cost_change_pct / 100)
    profit = revenue - cost

    baseline_profit = baseline_revenue - baseline_cost
    profit_change = profit - baseline_profit

    return {
        "scenario": name,
        "revenue": round(revenue, 2),
        "cost": round(cost, 2),
        "profit": round(profit, 2),
        "revenue_change_pct": round(revenue_change_pct, 2),
        "cost_change_pct": round(cost_change_pct, 2),
        "profit_change": round(profit_change, 2),
        "profit_change_pct": round(
            (profit_change / abs(baseline_profit)) * 100, 2
        ) if baseline_profit != 0 else None,
        "profit_margin_pct": round((profit / revenue) * 100, 2)
        if revenue != 0 else None,
    }



def run_decision_simulation(
    historical_results: dict[str, Any],
    scenarios: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare user-defined scenarios against observed business KPIs."""
    kpis = historical_results.get("kpis", {})

    revenue = _to_float(kpis.get("total_revenue"))
    cost = _to_float(kpis.get("total_cost"))
    expense = _to_float(kpis.get("total_expense")) or 0.0
    actual_profit = _to_float(kpis.get("total_profit"))

    if revenue is None or cost is None:
        return {
            "available": False,
            "reason": "Actual revenue and cost data are required for simulation.",
        }

    if revenue < 0 or cost < 0 or expense < 0:
        return {
            "available": False,
            "reason": "Negative baseline financial values cannot be simulated reliably.",
        }

    total_cost = cost + expense
    baseline_profit = (
        actual_profit if actual_profit is not None
        else revenue - total_cost
    )

    baseline = _scenario_result(
        "Current Business", revenue, total_cost, 0.0, 0.0
    )
    baseline["profit"] = round(baseline_profit, 2)
    baseline["profit_margin_pct"] = round(
        baseline_profit / revenue * 100, 2
    ) if revenue else None

    results = []
    errors = []

    for index, scenario in enumerate(scenarios, start=1):
        name = str(scenario.get("name") or f"Scenario {index}").strip()
        revenue_change = _to_float(scenario.get("revenue_change_pct"))
        cost_change = _to_float(scenario.get("cost_change_pct"))

        if revenue_change is None or cost_change is None:
            errors.append(f"{name}: valid revenue and cost percentages are required.")
            continue

        if not -100 <= revenue_change <= 500:
            errors.append(f"{name}: revenue change must be between -100% and 500%.")
            continue

        if not -100 <= cost_change <= 500:
            errors.append(f"{name}: cost change must be between -100% and 500%.")
            continue

        result = _scenario_result(
            name, revenue, total_cost, revenue_change, cost_change
        )

        # Preserve observed baseline profit, including any accounting differences.
        result["profit"] = round(
            baseline_profit
            + (result["revenue"] - revenue)
            - (result["cost"] - total_cost),
            2,
        )
        result["profit_change"] = round(
            result["profit"] - baseline_profit, 2
        )
        result["profit_change_pct"] = round(
            result["profit_change"] / abs(baseline_profit) * 100, 2
        ) if baseline_profit != 0 else None
        result["profit_margin_pct"] = round(
            result["profit"] / result["revenue"] * 100, 2
        ) if result["revenue"] else None

        result["opportunity_or_risk"] = (
            "Opportunity" if result["profit_change"] > 0
            else "Risk" if result["profit_change"] < 0
            else "Neutral"
        )
        results.append(result)

    ranked = sorted(results, key=lambda item: item["profit"], reverse=True)

    return {
        "available": True,
        "baseline": baseline,
        "scenarios": results,
        "ranked_scenarios": ranked,
        "best_scenario": ranked[0] if ranked else None,
        "errors": errors,
        "calculation_basis": (
            "Baseline values come from observed dataset KPIs. "
            "Scenario percentages are user-provided assumptions, "
            "not guaranteed outcomes or ML forecasts."
        ),
    }
