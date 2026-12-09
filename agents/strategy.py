"""Agent 5: Strategy Agent — Generates domain-specific, evidence-linked corrective strategies."""

from __future__ import annotations

from typing import Any

from agents.base_agent import AgentResult, BaseAgent
from llm.provider_manager import BaseReasoningProvider
from utils.helpers import format_currency


class StrategyAgent(BaseAgent):
    """Generates practical improvement strategies grounded in detected problems and root causes."""

    agent_name = "StrategyAgent"
    role_title = "Agent 5 — Strategy Generator"

    def _execute(self, context: Any, provider: BaseReasoningProvider) -> AgentResult:
        problems = context.detected_problems or []
        hist = context.historical_results or {}
        kpis = hist.get("kpis") or {}
        domain = context.business_domain
        total_rev = float(kpis.get("total_revenue") or 100000.0)
        seg = hist.get("segment_breakdowns") or {}
        inv = hist.get("inventory_analysis") or {}
        cust = hist.get("customer_analysis") or {}
        customer_needs = context.customer_needs_results or {}
        top_categories = customer_needs.get("top_categories", [])
        market_trends = context.market_trends_results or {}
        market_opportunities = market_trends.get("growth_opportunities", [])
        market_weaknesses = market_trends.get("business_weaknesses", [])
        market_suggestions = market_trends.get("improvement_suggestions", [])
        market_summary = market_trends.get("trend_summary", [])

        problem_ids = {p["id"] for p in problems}
        strategies: list[dict[str, Any]] = []

        # 1. Sales / Segment Recovery Strategy
        if "PROB_SALES_DECLINE" in problem_ids or "PROB_SEGMENT_UNDERPERFORMANCE" in problem_ids:
            declining_cats = [
                r["segment"]
                for r in seg.get("product_category", [])
                if r.get("revenue_change_pct", 0) <= -10.0
            ]
            declining_regs = [
                r["segment"]
                for r in seg.get("region", [])
                if r.get("revenue_change_pct", 0) <= -10.0
            ]
            target_scope = ", ".join(declining_cats[:3] or declining_regs[:3]) or "underperforming segments"
            customer_demand = ", ".join(
                 item["category"] for item in top_categories[:3]
            ) or "customer demand categories unavailable"
            est_uplift = round(total_rev * 0.08, 2)
            strategies.append(
                {
                    "strategy_id": "STRAT_SALES_RECOVERY",
                    "title": f"Targeted Demand Recovery & Bundling for {target_scope}",
                    "category": "Sales & Revenue Growth",
                    "addresses_problems": [
                        pid for pid in ("PROB_SALES_DECLINE", "PROB_SEGMENT_UNDERPERFORMANCE") if pid in problem_ids
                    ],
                    "domain_alignment": domain,
                    "rationale": (
                       f"Targets declining revenue segments ({target_scope}). "
                       f"Also considers top purchased categories ({customer_demand}) as indirect demand evidence, "
                       "not confirmed customer preferences."
                    ),
                    "actions": [
                        f"Launch targeted cross-sell bundles pairing high-velocity items with {target_scope}.",
                        "Deploy time-boxed promotional campaigns in worst-affected regions rather than blanket discounts.",
                        "Reallocate marketing budget toward highest-converting product lines.",
                    ],
                    "estimated_cost_level": "Medium",
                    "estimated_cost_usd": round(total_rev * 0.025, 2),
                    "estimated_impact_label": f"+6% to +12% segment revenue recovery (~{format_currency(est_uplift)} [ESTIMATE])",
                    "expected_impact_score": 8.8,
                    "cost_efficiency_score": 7.4,
                    "feasibility_score": 8.3,
                    "risk_mitigation_score": 7.6,
                    "speed_score": 8.0,
                    "implementation_difficulty": "Medium",
                    "timeline": "4-8 weeks",
                    "risks": ["Promotional cannibalization if discounts are not gated by minimum basket size."],
                }
            )

        # 2. Inventory Rebalancing (Stockouts & Overstock)
        if "PROB_INVENTORY_SHORTAGE" in problem_ids or "PROB_OVERSTOCKING" in problem_ids:
            stockout_names = ", ".join(x["item"] for x in inv.get("stockout_risk_items", [])[:3]) or "high-demand SKUs"
            overstock_names = ", ".join(x["item"] for x in inv.get("overstocked_items", [])[:3]) or "slow-moving SKUs"
            strategies.append(
                {
                    "strategy_id": "STRAT_INVENTORY_REBALANCE",
                    "title": "Dynamic Reorder Points & Overstock Clearance Rebalancing",
                    "category": "Inventory & Supply Chain",
                    "addresses_problems": [
                        pid for pid in ("PROB_INVENTORY_SHORTAGE", "PROB_OVERSTOCKING") if pid in problem_ids
                    ],
                    "domain_alignment": domain,
                    "rationale": (
                        f"Resolves lost sales from stockout-risk items ({stockout_names}) while freeing working capital "
                        f"locked in overstocked items ({overstock_names})."
                    ),
                    "actions": [
                        f"Set automated safety-stock reorder triggers based on 30-day rolling demand for {stockout_names}.",
                        f"Run staged clearance/bundle markdowns (15-25%) on {overstock_names} to recover cash.",
                        "Shift safety-stock capital from slow-moving lines to top-margin fast movers.",
                    ],
                    "estimated_cost_level": "Low",
                    "estimated_cost_usd": round(total_rev * 0.012, 2),
                    "estimated_impact_label": "+5% to +10% fulfilled demand recovery & reduced holding cost [ESTIMATE]",
                    "expected_impact_score": 8.6,
                    "cost_efficiency_score": 8.9,
                    "feasibility_score": 8.7,
                    "risk_mitigation_score": 8.5,
                    "speed_score": 8.4,
                    "implementation_difficulty": "Low-Medium",
                    "timeline": "2-6 weeks",
                    "risks": ["Supplier lead-time constraints may delay immediate replenishment."],
                }
            )

        # 3. Customer Retention & Win-Back
        if "PROB_CUSTOMER_CHURN" in problem_ids:
            churned_cnt = cust.get("churned_customers", 0)
            strategies.append(
                {
                    "strategy_id": "STRAT_CUSTOMER_RETENTION",
                    "title": "Segmented Customer Win-Back & Loyalty Retention Program",
                    "category": "Customer Retention",
                    "addresses_problems": ["PROB_CUSTOMER_CHURN"],
                    "domain_alignment": domain,
                    "rationale": (
                        f"Addresses {churned_cnt} churned baseline customer(s) ({cust.get('churn_rate_pct', 0):.1f}% churn) "
                        "and leverages RFM segmentation to prioritize high-value at-risk buyers."
                    ),
                    "actions": [
                        "Send personalized win-back offers to 'At-Risk High-Value' RFM segment.",
                        "Introduce repeat-purchase loyalty credits triggered after order #2.",
                        "Monitor 30-day inactivity alerts for early intervention before full churn.",
                    ],
                    "estimated_cost_level": "Low-Medium",
                    "estimated_cost_usd": round(total_rev * 0.018, 2),
                    "estimated_impact_label": "10% to 18% churned customer reactivation [ESTIMATE]",
                    "expected_impact_score": 8.2,
                    "cost_efficiency_score": 8.1,
                    "feasibility_score": 8.4,
                    "risk_mitigation_score": 8.2,
                    "speed_score": 7.6,
                    "implementation_difficulty": "Low-Medium",
                    "timeline": "3-6 weeks",
                    "risks": ["Low email/channel engagement among long-dormant customers."],
                }
            )

        # 4. Cost Control & Profit Margin Optimization
        if any(
            pid in problem_ids
            for pid in ("PROB_MARGIN_DROP", "PROB_PROFIT_DROP", "PROB_COST_INCREASE", "PROB_EXPENSE_INCREASE")
        ):
            strategies.append(
                {
                    "strategy_id": "STRAT_MARGIN_OPTIMIZATION",
                    "title": "Pricing Guardrails, Cost Renegotiation & Expense Governance",
                    "category": "Finance & Margin Protection",
                    "addresses_problems": [
                        pid
                        for pid in ("PROB_MARGIN_DROP", "PROB_PROFIT_DROP", "PROB_COST_INCREASE", "PROB_EXPENSE_INCREASE")
                        if pid in problem_ids
                    ],
                    "domain_alignment": domain,
                    "rationale": "Counteracts unit cost inflation, expense surges, and margin compression detected in recent periods.",
                    "actions": [
                        "Audit top cost-ratio SKUs and renegotiate volume tiers with suppliers.",
                        "Enforce minimum margin floor guardrails on discounts and promotions.",
                        "Eliminate low-ROI overhead expenses flagged in recent monthly spikes.",
                    ],
                    "estimated_cost_level": "Low",
                    "estimated_cost_usd": round(total_rev * 0.008, 2),
                    "estimated_impact_label": "+2.0 to +4.5 percentage points margin improvement [ESTIMATE]",
                    "expected_impact_score": 8.3,
                    "cost_efficiency_score": 9.0,
                    "feasibility_score": 7.8,
                    "risk_mitigation_score": 8.0,
                    "speed_score": 7.2,
                    "implementation_difficulty": "Medium",
                    "timeline": "4-10 weeks",
                    "risks": ["Price increases on elastic products could reduce unit volume if applied uniformly."],
                }
            )

        # 5. Financial Anomaly & Operational Audit
        if "PROB_ANOMALIES" in problem_ids or not strategies:
            strategies.append(
                {
                    "strategy_id": "STRAT_OPERATIONAL_AUDIT",
                    "title": "Automated Anomaly Monitoring & KPI Early-Warning Governance",
                    "category": "Operational Intelligence",
                    "addresses_problems": ["PROB_ANOMALIES"] if "PROB_ANOMALIES" in problem_ids else ["GENERAL_MONITORING"],
                    "domain_alignment": domain,
                    "rationale": "Addresses statistical/Isolation Forest outlier transactions and establishes continuous KPI guardrails.",
                    "actions": [
                        "Audit top anomalous transactions flagged by Isolation Forest for billing, refund, or cost errors.",
                        "Implement weekly automated variance alerts on revenue, margin, and inventory.",
                    ],
                    "estimated_cost_level": "Low",
                    "estimated_cost_usd": round(total_rev * 0.005, 2),
                    "estimated_impact_label": "Prevents leakage and improves forecast stability [ESTIMATE]",
                    "expected_impact_score": 7.1,
                    "cost_efficiency_score": 9.2,
                    "feasibility_score": 9.1,
                    "risk_mitigation_score": 8.8,
                    "speed_score": 8.9,
                    "implementation_difficulty": "Low",
                    "timeline": "1-3 weeks",
                    "risks": ["Requires team discipline to review weekly exception alerts."],
                }
            )

        evidence = [
            f"Generated {len(strategies)} strategy option(s): " + ", ".join(s["title"] for s in strategies)
        ]

        # 6. Market Trends & Business Growth Intelligence
        if market_trends.get("available"):

            market_context = {
                "trend_summary": market_summary,
                "growth_opportunities": market_opportunities,
                "business_weaknesses": market_weaknesses,
                "improvement_suggestions": market_suggestions,
            }

            strategy_keywords = {
                "Inventory & Supply Chain": [
                    "inventory", "stock", "reorder", "overstock",
                    "supplier", "product", "demand"
                ],
                "Finance & Margin Protection": [
                    "cost", "expense", "profit", "margin", "spending"
                ],
                "Sales & Revenue Growth": [
                    "sales", "revenue", "campaign", "category",
                    "region", "demand", "product"
                ],
                "Customer Retention": [
                    "customer", "retention", "loyalty", "churn",
                    "win-back"
                ],
                "Operational Intelligence": [
                    "anomaly", "monitoring", "operational", "audit"
                ],
            }

            for strategy in strategies:
                strategy["market_trend_context"] = market_context

                category = strategy.get("category", "")
                keywords = strategy_keywords.get(category, [])

                relevant_suggestions = [
                    suggestion
                    for suggestion in market_suggestions
                    if any(
                        keyword in suggestion.lower()
                        for keyword in keywords
                    )
                ]

                existing_actions = strategy.get("actions", [])

                for suggestion in relevant_suggestions:
                    if suggestion not in existing_actions:
                        existing_actions.append(suggestion)

                strategy["actions"] = existing_actions

            context.strategies = strategies

        fallback_narrative = (
            f"Formulated {len(strategies)} actionable strategies tailored to '{domain}', "
            "with every recommendation mapped directly to verified diagnostic problems. "
            "All projected revenue/margin uplifts are explicitly tagged as estimates."
        )
        synth = provider.synthesize(
            self.role_title,
            {"domain": domain, "strategy_count": len(strategies), "strategies": strategies},
            fallback_narrative,
        )

        context.strategies = strategies

        return AgentResult(
            agent_name=self.agent_name,
            role_title=self.role_title,
            status="completed",
            summary=f"Generated {len(strategies)} domain-aligned strategies.",
            narrative=synth["narrative"],
            reasoning_mode=synth["mode"],
            data={"strategies": strategies},
            evidence=evidence,
            confidence=0.87,
        )
