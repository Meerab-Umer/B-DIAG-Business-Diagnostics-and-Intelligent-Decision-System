
"""Evidence-based explanations for simulated business decisions."""

from __future__ import annotations

from typing import Any


SCENARIO_KEYWORDS = {
    "marketing campaign": [
        "sales", "revenue", "segment", "customer", "churn", "demand"
    ],
    "cost reduction": [
        "cost", "expense", "margin", "profit", "inventory", "overstock"
    ],
    "business expansion": [
        "growth", "revenue", "demand", "inventory", "capacity", "sales"
    ],
}


def _to_text(value: Any) -> str:
    """Convert evidence into searchable text."""
    if isinstance(value, dict):
        return " ".join(str(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return " ".join(_to_text(item) for item in value)
    return str(value or "")


def build_decision_explanation(
    context: Any,
    scenario: dict[str, Any],
) -> dict[str, Any]:
    """Connect a simulated decision with existing agent findings."""

    scenario_name = str(scenario.get("scenario", ""))
    keywords = SCENARIO_KEYWORDS.get(
        scenario_name.lower(), []
    )

    problems = context.detected_problems or []
    root_causes = context.root_causes or {}
    strategies = context.evaluated_strategies or context.strategies or []
    verification = context.verification_results or {}

    relevant_problems = []
    for problem in problems:
        searchable = _to_text(problem).lower()
        if any(word in searchable for word in keywords):
            relevant_problems.append(problem)

    relevant_ids = {
        problem.get("id")
        for problem in relevant_problems
        if problem.get("id")
    }

    investigations = root_causes.get("investigations", [])
    relevant_investigations = [
        item for item in investigations
        if item.get("problem_id") in relevant_ids
    ]

    relevant_strategies = [
        strategy for strategy in strategies
        if relevant_ids.intersection(
            strategy.get("addresses_problems", [])
        )
    ]

    return {
        "scenario": scenario_name,
        "financial_result": {
            "revenue": scenario.get("revenue"),
            "cost": scenario.get("cost"),
            "profit": scenario.get("profit"),
            "profit_change": scenario.get("profit_change"),
            "opportunity_or_risk": scenario.get("opportunity_or_risk"),
        },
        "related_problems": relevant_problems,
        "root_cause_investigations": relevant_investigations,
        "related_strategies": relevant_strategies,
        "verification": {
            "verdict": verification.get("verdict", "UNAVAILABLE"),
            "warnings": verification.get("warnings", []),
            "rejected_findings": verification.get(
                "rejected_findings", []
            ),
        },
        "limitations": (
            "Scenario calculations use user-provided assumptions. "
            "Related diagnostic findings show business context, "
            "not proof that the simulated decision will cause the result."
        ),
    }
