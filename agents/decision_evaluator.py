"""Agent 6: Decision Evaluator Agent — Scores, compares, and ranks strategies while separating actuals from estimates."""

from __future__ import annotations

from typing import Any

from agents.base_agent import AgentResult, BaseAgent
from llm.provider_manager import BaseReasoningProvider

DEFAULT_CRITERIA_WEIGHTS = {
    "expected_impact_score": 0.35,
    "cost_efficiency_score": 0.20,
    "feasibility_score": 0.20,
    "risk_mitigation_score": 0.15,
    "speed_score": 0.10,
}


class DecisionEvaluatorAgent(BaseAgent):
    """Evaluates generated strategies on impact, cost, feasibility, risk, and difficulty."""

    agent_name = "DecisionEvaluatorAgent"
    role_title = "Agent 6 — Decision Evaluator"

    def _execute(self, context: Any, provider: BaseReasoningProvider) -> AgentResult:
        strategies = context.strategies or []
        hist = context.historical_results or {}
        kpis = hist.get("kpis") or {}

        if not strategies:
            return AgentResult(
                agent_name=self.agent_name,
                role_title=self.role_title,
                status="completed",
                summary="No strategies available to evaluate.",
                narrative="No corrective strategies were generated.",
                reasoning_mode=provider.mode_name,
                data={"evaluated_strategies": [], "recommended_strategy": None},
                confidence=0.7,
            )

        evaluated: list[dict[str, Any]] = []
        for s in strategies:
            weighted_score = sum(
                float(s.get(metric, 7.0)) * weight
                for metric, weight in DEFAULT_CRITERIA_WEIGHTS.items()
            )
            pros = [
                s["rationale"],
                f"Implementation difficulty: {s.get('implementation_difficulty', 'Medium')} ({s.get('timeline', '4-6 weeks')}).",
                f"Addresses {len(s.get('addresses_problems', []))} detected diagnostic problem(s).",
            ]
            cons = list(s.get("risks", [])) or ["Requires operational follow-through and KPI tracking."]
            if s.get("estimated_cost_level") == "High":
                cons.append("Higher upfront budget commitment required.")

            evaluated.append(
                {
                    **s,
                    "overall_score": round(weighted_score, 2),
                    "pros": pros,
                    "cons": cons,
                    "actual_baseline_measurements": {
                        "total_revenue_observed": kpis.get("total_revenue"),
                        "profit_margin_observed_pct": kpis.get("profit_margin_pct"),
                    },
                    "estimated_projections_note": "Cost and impact figures are model/heuristic estimates, not guaranteed outcomes.",
                }
            )

        evaluated.sort(key=lambda x: x["overall_score"], reverse=True)
        for idx, item in enumerate(evaluated, start=1):
            item["rank"] = idx
            item["is_recommended"] = idx == 1

        top = evaluated[0]
        
        # Evaluate and prioritize Market Trends improvement actions.
        market_trends = context.market_trends_results or {}
        market_suggestions = market_trends.get(
            "improvement_suggestions", []
        )
        detected_problems = context.detected_problems or []

        severity_scores = {
            "critical": 4,
            "high": 3,
            "medium": 2,
            "low": 1,
        }

        action_priorities = []

        keyword_groups = {
            "inventory": [
                "inventory", "stock", "reorder", "overstock", "supplier"
            ],
            "finance": [
                "cost", "expense", "profit", "margin", "spending"
            ],
            "sales": [
                "sales", "revenue", "campaign", "product", "demand"
            ],
            "customer": [
                "customer", "retention", "loyalty", "churn"
            ],
        }

        for suggestion in market_suggestions:
            suggestion_text = suggestion.lower()

            matched_categories = [
                category
                for category, keywords in keyword_groups.items()
                if any(word in suggestion_text for word in keywords)
            ]

            matched_problems = []

            for problem in detected_problems:
                problem_text = str(problem).lower()

                if any(
                    word in problem_text
                    for category in matched_categories
                    for word in keyword_groups[category]
                ):
                    matched_problems.append(problem)

            highest_severity = max(
                (
                    severity_scores.get(
                        str(problem.get("severity", "low")).lower(),
                        1,
                    )
                    for problem in matched_problems
                ),
                default=1,
            )

            priority = (
                "Critical" if highest_severity == 4
                else "High" if highest_severity == 3
                else "Medium" if highest_severity == 2
                else "Normal"
            )

            action_priorities.append({
                "suggestion": suggestion,
                "priority": priority,
                "priority_score": highest_severity,
                "related_problem_count": len(matched_problems),
                "evidence_status": (
                    "Linked to detected problem"
                    if matched_problems
                    else "No direct problem match found"
                ),
            })

        action_priorities.sort(
            key=lambda item: item["priority_score"],
            reverse=True,
        )

        for rank, action in enumerate(action_priorities, start=1):
            action["rank"] = rank
        evidence = [
            f"Ranked {len(evaluated)} strategies using weighted multi-criteria scoring (Impact 35%, Cost Efficiency 20%, Feasibility 20%, Risk Mitigation 15%, Speed 10%).",
            f"Top recommended strategy: '{top['title']}' (Score: {top['overall_score']}/10, Difficulty: {top.get('implementation_difficulty')}).",
        ]

        fallback_narrative = (
            f"Evaluated {len(evaluated)} strategic options. Top recommendation: '{top['title']}' "
            f"(Weighted Score {top['overall_score']}/10; Cost Level: {top.get('estimated_cost_level')}). "
            "Measured historical KPIs are strictly separated from forward impact estimates."
        )
        synth = provider.synthesize(
            self.role_title,
            {
                "criteria_weights": DEFAULT_CRITERIA_WEIGHTS,
                "ranked_strategies": [
                    {
                        "rank": e["rank"],
                        "title": e["title"],
                        "score": e["overall_score"],
                        "cost_level": e["estimated_cost_level"],
                        "difficulty": e["implementation_difficulty"],
                    }
                    for e in evaluated
                ],
            },
            fallback_narrative,
        )

        payload = {
            "criteria_weights": DEFAULT_CRITERIA_WEIGHTS,
            "evaluated_strategies": evaluated,
            "recommended_strategy": top,
            "market_action_priorities": action_priorities,
        }
        
        context.evaluated_strategies = evaluated
        context.recommended_strategy = top
        context.market_action_priorities = action_priorities

        return AgentResult(
            agent_name=self.agent_name,
            role_title=self.role_title,
            status="completed",
            summary=f"Recommended: '{top['title']}' (Score {top['overall_score']}/10).",
            narrative=synth["narrative"],
            reasoning_mode=synth["mode"],
            data=payload,
            evidence=evidence,
            confidence=0.89,
        )
