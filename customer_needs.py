
"""Customer Needs Intelligence Agent for B-DIAG."""

from __future__ import annotations

import pandas as pd

import re

from agents.base_agent import AgentResult, BaseAgent


class CustomerNeedsAgent(BaseAgent):
    agent_name = "CustomerNeedsAgent"
    role_title = "Agent 4 — Customer Needs Intelligence"

    def _execute(self, context, provider) -> AgentResult:
        df = context.cleaned_df.copy()
        mapping = context.column_mapping or {}

        def get_column(role, alternatives):
            mapped = mapping.get(role)
            if mapped in df.columns:
                return mapped

            normalized = {
                str(col).lower().replace("_", "").replace(" ", ""): col
                for col in df.columns
            }
            for name in alternatives:
                key = name.lower().replace("_", "").replace(" ", "")
                if key in normalized:
                    return normalized[key]
            return None

        customer_col = get_column(
            "customer_id", ["customer_id", "customer", "client_id"]
        )
        product_col = get_column(
            "product_id", ["product_id", "product", "item"]
        )
        category_col = get_column(
            "product_category", ["product_category", "category"]
        )
        quantity_col = get_column("quantity", ["quantity", "units_sold"])
        revenue_col = get_column("revenue", ["revenue", "sales", "amount"])
        date_col = get_column("date", ["date", "order_date"])

        order_col = get_column(
             "order_id", ["order_id", "order", "invoice_id", "transaction_id"]
        )

        feedback_terms = [
            "feedback", "review", "comment", "complaint",
            "survey", "response", "request", "message",
            "ticket", "rating", "satisfaction", "sentiment",
        ]

        feedback_cols = [
            col for col in df.columns
            if any(
                re.search(rf"\b{re.escape(term)}\b", str(col).lower())
                for term in feedback_terms
            )
        ]

        results = {
            "direct_feedback_available": bool(feedback_cols),
            "feedback_columns": feedback_cols,
            "evidence_type": (
                "Direct customer feedback"
                if feedback_cols else "Indirect transaction evidence"
            ),
            "top_products": [],
            "top_categories": [],
            "customer_summary": {},
            "demand_trend": {},
            "limitations": [],
        }

        if category_col:
            grouped = df.groupby(category_col, dropna=True)
            if quantity_col:
                top = grouped[quantity_col].sum().sort_values(
                    ascending=False
                ).head(10)
                results["top_categories"] = [
                    {"category": str(k), "quantity": float(v)}
                    for k, v in top.items()
                ]

        if product_col:
            grouped = df.groupby(product_col, dropna=True)
            if quantity_col:
                top = grouped[quantity_col].sum().sort_values(
                    ascending=False
                ).head(10)
                results["top_products"] = [
                    {"product": str(k), "quantity": float(v)}
                    for k, v in top.items()
                ]

        if customer_col:
            if order_col:
                customer_orders = df.groupby(customer_col)[order_col].nunique()
                results["customer_summary"] = {
                     "unique_customers": int(customer_orders.size),
                     "repeat_customers": int((customer_orders > 1).sum()),
                     "one_time_customers": int((customer_orders == 1).sum()),
                     "count_basis": "Unique order IDs",
                }
            else:
                results["customer_summary"] = {
                     "unique_customers": int(df[customer_col].nunique()),
                     "repeat_customers": None,
                     "one_time_customers": None,
                     "count_basis": "Unique customer IDs; order IDs unavailable",
                }
                results["limitations"].append(
                     "Repeat customer status cannot be confirmed because order IDs are unavailable."
                )
        else:
             results["limitations"].append(
                "Customer ID data is unavailable."
        )

        if date_col and revenue_col:
            dates = pd.to_datetime(df[date_col], errors="coerce")
            values = pd.DataFrame({
                "date": dates,
                "revenue": pd.to_numeric(
                    df[revenue_col], errors="coerce"
                ),
            }).dropna()

            if not values.empty:
                monthly = (
                    values.set_index("date")["revenue"]
                    .resample("ME").sum()
                )
                results["demand_trend"] = {
                    "monthly_revenue": {
                        str(k.date()): float(v)
                        for k, v in monthly.items()
                    }
                }

        if not feedback_cols:
            results["limitations"].append(
                "No direct feedback, reviews, complaints, or survey "
                "data was found. Actual customer satisfaction and "
                "unmet needs cannot be reliably identified."
            )

        summary = (
            "Customer purchasing patterns were analyzed using "
            "available transaction data. "
        )

        if not feedback_cols:
            summary += (
                "Direct customer feedback is unavailable, so "
                "identified demand patterns are indirect evidence "
                "and not confirmed customer needs."
            )
        else:
            summary += (
                "Potential customer feedback fields were identified "
                "for further analysis."
            )

        evidence = [
            f"Evidence type: {results['evidence_type']}",
            f"Feedback columns found: {len(feedback_cols)}",
            f"Product categories analyzed: {len(results['top_categories'])}",
            f"Products analyzed: {len(results['top_products'])}",
        ]

        context.customer_needs_results = results

        return AgentResult(
            agent_name=self.agent_name,
            role_title=self.role_title,
            status="completed",
            summary=summary,
            narrative=summary,
            reasoning_mode="Python data analysis",
            data=results,
            evidence=evidence,
            warnings=results["limitations"],
            confidence=0.85 if feedback_cols else 0.65,
        )
