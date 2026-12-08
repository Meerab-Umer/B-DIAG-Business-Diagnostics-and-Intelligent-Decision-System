"""Agent 3: Root Cause Analysis Agent — Investigates problems and separates correlation from causation."""

from __future__ import annotations

from typing import Any

import pandas as pd

from agents.base_agent import AgentResult, BaseAgent
from llm.provider_manager import BaseReasoningProvider
from utils.helpers import pct_change


class RootCauseAgent(BaseAgent):
    """Investigates detected problems across products, pricing, demand, customers, and inventory."""

    agent_name = "RootCauseAgent"
    role_title = "Agent 3 — Root Cause Analyst"

    def _investigate_sales_decline(
        self, df: pd.DataFrame, mapping: dict[str, str | None], hist: dict[str, Any]
    ) -> dict[str, Any]:
        """Decompose sales decline into volume, pricing, customers, segments, and inventory factors."""
        pc = hist.get("period_comparison") or {}
        metrics = pc.get("metrics", {})
        seg = hist.get("segment_breakdowns") or {}
        cust = hist.get("customer_analysis") or {}
        inv = hist.get("inventory_analysis") or {}
        eda = {}

        verified: list[str] = []
        correlated: list[str] = []
        hypotheses: list[str] = [
            "External competitive pricing, macroeconomic shifts, or unrecorded marketing changes may also influence demand (not directly measurable in current dataset)."
        ]

        # Volume vs. AOV decomposition
        if "order_count" in metrics:
            ord_chg = metrics["order_count"]["change_pct"]
            verified.append(
                f"Order volume per period shifted by {ord_chg:+.1f}% "
                f"({metrics['order_count']['baseline_period_avg']:.1f} -> {metrics['order_count']['recent_period_avg']:.1f})."
            )
        if "aov" in metrics:
            aov_chg = metrics["aov"]["change_pct"]
            verified.append(
                f"Average Order Value (AOV) changed by {aov_chg:+.1f}% "
                f"({metrics['aov']['baseline_period_avg']:,.2f} -> {metrics['aov']['recent_period_avg']:,.2f})."
            )
        if "quantity" in metrics:
            qty_chg = metrics["quantity"]["change_pct"]
            verified.append(f"Total unit quantity per period changed by {qty_chg:+.1f}%.")

        # Unit price shift check
        price_col = mapping.get("unit_price")
        date_col = mapping.get("date")
        if price_col and date_col and pc.get("recent_start") and price_col in df.columns:
            split_dt = pd.Timestamp(pc["recent_start"])
            b_price = float(df.loc[df[date_col] < split_dt, price_col].mean())
            r_price = float(df.loc[df[date_col] >= split_dt, price_col].mean())
            p_chg = pct_change(r_price, b_price)
            if abs(p_chg) >= 3.0:
                verified.append(
                    f"Mean unit price shifted by {p_chg:+.1f}% ({b_price:.2f} -> {r_price:.2f})."
                )

        # Segment attribution
        for dim, label in [("product_category", "Product Category"), ("region", "Region")]:
            rows = seg.get(dim, [])
            declining = [r for r in rows if r.get("revenue_change_pct", 0) <= -10.0]
            if declining:
                top_names = ", ".join(
                    f"{r['segment']} ({r['revenue_change_pct']:+.1f}%)" for r in declining[:3]
                )
                verified.append(f"Primary {label} contributors to decline: {top_names}.")

        # Customer churn correlation
        if cust.get("available") and cust.get("churn_rate_pct", 0) >= 20.0:
            correlated.append(
                f"Active customer count changed by {cust.get('active_customer_change_pct', 0):+.1f}% "
                f"with {cust['churn_rate_pct']:.1f}% baseline churn (strong co-occurring factor; correlation != sole causation)."
            )

        # Stockout co-occurrence
        if inv.get("available") and inv.get("stockout_risk_items"):
            items_txt = ", ".join(x["item"] for x in inv["stockout_risk_items"][:4])
            correlated.append(
                f"Low inventory / stockout risk observed in [{items_txt}], which likely constrained fulfilled unit volume."
            )

        return {
            "problem_id": "PROB_SALES_DECLINE",
            "verified_evidence": verified,
            "correlated_factors": correlated,
            "unverified_hypotheses": hypotheses,
        }

    def _investigate_margin_or_expense(
        self, mapping: dict[str, str | None], hist: dict[str, Any], prob: dict[str, Any]
    ) -> dict[str, Any]:
        """Investigate cost increases or margin compression."""
        pc = hist.get("period_comparison") or {}
        metrics = pc.get("metrics", {})
        verified: list[str] = []
        correlated: list[str] = []
        hypotheses = [
            "Supplier price renegotiations, freight surcharges, or promotional discounting may explain unit cost shifts if invoice breakdowns are absent."
        ]

        if "revenue" in metrics and "cost" in metrics:
            rev_c = metrics["revenue"]["change_pct"]
            cost_c = metrics["cost"]["change_pct"]
            verified.append(
                f"Revenue shifted by {rev_c:+.1f}% while Cost shifted by {cost_c:+.1f}%, creating a margin squeeze."
            )
        if "expense" in metrics:
            verified.append(
                f"Operating expenses shifted by {metrics['expense']['change_pct']:+.1f}% between baseline and recent periods."
            )
        if "profit_margin_pct" in metrics:
            verified.append(
                f"Net margin fell from {metrics['profit_margin_pct']['baseline_period_avg']:.2f}% "
                f"to {metrics['profit_margin_pct']['recent_period_avg']:.2f}%."
            )

        seg = hist.get("segment_breakdowns") or {}
        for r in seg.get("product_category", [])[:3]:
            if r.get("profit_change_pct", 0) <= -15.0:
                correlated.append(
                    f"Category '{r['segment']}' profit dropped {r['profit_change_pct']:+.1f}%."
                )

        return {
            "problem_id": prob["id"],
            "verified_evidence": verified or [prob["description"]],
            "correlated_factors": correlated,
            "unverified_hypotheses": hypotheses,
        }

    def _execute(self, context: Any, provider: BaseReasoningProvider) -> AgentResult:
        df = context.featured_df if context.featured_df is not None else context.cleaned_df
        mapping = context.column_mapping
        hist = context.historical_results or {}
        eda = context.eda_results or {}
        problems = context.detected_problems or []

        investigations: list[dict[str, Any]] = []
        for prob in problems:
            pid = prob["id"]
            if pid == "PROB_SALES_DECLINE":
                inv_res = self._investigate_sales_decline(df, mapping, hist)
            elif pid in {"PROB_MARGIN_DROP", "PROB_PROFIT_DROP", "PROB_COST_INCREASE", "PROB_EXPENSE_INCREASE"}:
                inv_res = self._investigate_margin_or_expense(mapping, hist, prob)
            elif pid == "PROB_CUSTOMER_CHURN":
                cust = hist.get("customer_analysis") or {}
                inv_res = {
                    "problem_id": pid,
                    "verified_evidence": [
                        f"{cust.get('churned_customers', 0)} of {cust.get('baseline_active_customers', 0)} baseline customers did not return in the recent period.",
                        "Repeat customer rate is not reported because reliable order IDs are unavailable.",
                    ],
                    "correlated_factors": [
                        "Customer drop coincides with declining categories or stockout events where applicable (correlation != sole causation)."
                    ],
                    "unverified_hypotheses": [
                        "Customer service friction, competitor promotions, or post-purchase delivery delays cannot be verified without support/NPS data."
                    ],
                }
            elif pid in {"PROB_INVENTORY_SHORTAGE", "PROB_OVERSTOCKING"}:
                inv_data = hist.get("inventory_analysis") or {}
                key = "stockout_risk_items" if pid == "PROB_INVENTORY_SHORTAGE" else "overstocked_items"
                items = inv_data.get(key, [])
                item_summary = ", ".join(
                    f"{x['item']} (avg inv {x['avg_inventory']}, sold {x['total_qty_sold']})"
                    for x in items[:5]
                )
                inv_res = {
                    "problem_id": pid,
                    "verified_evidence": [
                        f"Affected items/categories: {item_summary or 'See inventory table'}."
                    ],
                    "correlated_factors": [
                        "Inventory-to-sales mismatch indicates static reorder points or misallocated safety stock."
                    ],
                    "unverified_hypotheses": [
                        "Supplier lead-time delays or warehouse shrinkage require ERP/supply-chain logs to confirm."
                    ],
                }
            else:
                inv_res = {
                    "problem_id": pid,
                    "verified_evidence": [prob["description"]],
                    "correlated_factors": [
                        p["description"] if isinstance(p, dict) else str(p)
                        for p in eda.get("discovered_patterns", [])[:2]
                    ],
                    "unverified_hypotheses": [
                        "Specific operational or accounting entry reasons require manual transaction audit."
                    ],
                }
            investigations.append(inv_res)

        # Pull significant statistical correlations from EDA as supporting context
        corr_pairs = (eda.get("correlations") or {}).get("significant_pairs", [])[:5]
        evidence: list[str] = []
        for item in investigations:
            for ev in item["verified_evidence"][:2]:
                evidence.append(f"[{item['problem_id']}] Verified: {ev}")
            for cf in item["correlated_factors"][:1]:
                evidence.append(f"[{item['problem_id']}] Correlated: {cf}")

        fallback_narrative = (
            f"Completed root cause investigation for {len(investigations)} detected problem(s), "
            "explicitly separating verified quantitative decompositions from statistical correlations and external hypotheses."
        )
        synth = provider.synthesize(
            self.role_title,
            {"investigations": investigations[:5], "top_correlations": corr_pairs[:3]},
            fallback_narrative,
        )

        context.root_causes = {
            "investigations": investigations,
            "supporting_correlations": corr_pairs,
        }

        return AgentResult(
            agent_name=self.agent_name,
            role_title=self.role_title,
            status="completed",
            summary=f"Investigated {len(investigations)} problem(s) with evidence vs. correlation separation.",
            narrative=synth["narrative"],
            reasoning_mode=synth["mode"],
            data=context.root_causes,
            evidence=evidence or ["No problems required root cause investigation."],
            confidence=0.88 if investigations else 0.85,
        )
