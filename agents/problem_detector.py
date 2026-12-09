"""Agent 2: Problem Detector Agent — Detects sales drops, expense surges, churn, stockouts, overstock, and anomalies."""

from __future__ import annotations

from typing import Any

from agents.base_agent import AgentResult, BaseAgent
from llm.provider_manager import BaseReasoningProvider
from models.anomaly_detection import run_anomaly_detection


class ProblemDetectorAgent(BaseAgent):
    """Detects quantitative business problems using KPI deltas, stats tests, and ML anomaly detection."""

    agent_name = "ProblemDetectorAgent"
    role_title = "Agent 2 — Problem Detector"

    def _execute(self, context: Any, provider: BaseReasoningProvider) -> AgentResult:
        df = context.featured_df if context.featured_df is not None else context.cleaned_df
        mapping = context.column_mapping
        hist = context.historical_results or {}
        monthly_series = hist.get("monthly_series", [])

        anomaly_res = run_anomaly_detection(df, mapping, monthly_series=monthly_series)
        context.anomaly_results = anomaly_res

        problems: list[dict[str, Any]] = []
        pc = hist.get("period_comparison") or {}
        metrics = pc.get("metrics", {})
        stat_tests = {t.get("metric"): t for t in hist.get("statistical_tests", []) if isinstance(t, dict)}
        onset = hist.get("decline_onset")
        cust = hist.get("customer_analysis") or {}
        inv = hist.get("inventory_analysis") or {}
        seg_breakdowns = hist.get("segment_breakdowns") or {}

        # 1. Declining Sales / Revenue
        if "revenue" in metrics:
            rev_chg = float(metrics["revenue"]["change_pct"])
            rev_test = stat_tests.get("Period Revenue") or stat_tests.get("Transaction revenue") or {}
            if rev_chg <= -8.0 or onset is not None:
                eff_chg = onset["change_pct"] if onset else rev_chg
                severity = "Critical" if eff_chg <= -20.0 else ("High" if eff_chg <= -12.0 else "Medium")
                onset_txt = f" starting around {onset['onset_period']}" if onset else ""
                problems.append(
                    {
                        "id": "PROB_SALES_DECLINE",
                        "problem_type": "Declining Sales & Revenue",
                        "severity": severity,
                        "metric": "Period Revenue",
                        "change_pct": round(eff_chg, 2),
                        "description": (
                            f"Average period revenue declined by {abs(eff_chg):.1f}%{onset_txt} "
                            f"(from {metrics['revenue']['baseline_period_avg']:,.2f} to {metrics['revenue']['recent_period_avg']:,.2f})."
                        ),
                        "evidence": {
                            "baseline_avg": metrics["revenue"]["baseline_period_avg"],
                            "recent_avg": metrics["revenue"]["recent_period_avg"],
                            "onset_period": onset["onset_period"] if onset else None,
                            "p_value": rev_test.get("welch_p_value"),
                            "statistically_significant": rev_test.get("statistically_significant"),
                        },
                    }
                )

        # 2. Increasing Costs / Expenses
        for exp_metric, label in [("expense", "Operating Expense Surge"), ("cost", "Rising Cost of Goods / Unit Costs")]:
            if exp_metric in metrics:
                chg = float(metrics[exp_metric]["change_pct"])
                if chg >= 10.0:
                    problems.append(
                        {
                            "id": f"PROB_{exp_metric.upper()}_INCREASE",
                            "problem_type": label,
                            "severity": "High" if chg >= 20.0 else "Medium",
                            "metric": exp_metric.title(),
                            "change_pct": round(chg, 2),
                            "description": (
                                f"Average period {exp_metric} increased by {chg:+.1f}% "
                                f"(from {metrics[exp_metric]['baseline_period_avg']:,.2f} to {metrics[exp_metric]['recent_period_avg']:,.2f})."
                            ),
                            "evidence": metrics[exp_metric],
                        }
                    )

        # 3. Declining Profit & Profit Margin Compression
        if "profit_margin_pct" in metrics:
            b_m = float(metrics["profit_margin_pct"]["baseline_period_avg"])
            r_m = float(metrics["profit_margin_pct"]["recent_period_avg"])
            margin_pp_drop = r_m - b_m
            if margin_pp_drop <= -2.5:
                problems.append(
                    {
                        "id": "PROB_MARGIN_DROP",
                        "problem_type": "Profit Margin Compression",
                        "severity": "Critical" if margin_pp_drop <= -6.0 else "High",
                        "metric": "Profit Margin (%)",
                        "change_pct": round(margin_pp_drop, 2),
                        "description": (
                            f"Profit margin compressed by {abs(margin_pp_drop):.2f} percentage points "
                            f"(from {b_m:.2f}% to {r_m:.2f}%)."
                        ),
                        "evidence": {
                            "baseline_margin_pct": b_m,
                            "recent_margin_pct": r_m,
                            "pp_change": round(margin_pp_drop, 2),
                        },
                    }
                )
        elif "profit" in metrics and metrics["profit"]["change_pct"] <= -10.0:
            chg = float(metrics["profit"]["change_pct"])
            problems.append(
                {
                    "id": "PROB_PROFIT_DROP",
                    "problem_type": "Declining Profit",
                    "severity": "High" if chg <= -20.0 else "Medium",
                    "metric": "Period Profit",
                    "change_pct": round(chg, 2),
                    "description": f"Period profit declined by {abs(chg):.1f}%.",
                    "evidence": metrics["profit"],
                }
            )

        # 4. Customer Loss & Churn
        if cust.get("available") and cust.get("churn_rate_pct") is not None:
            churn = float(cust["churn_rate_pct"])
            cust_chg = float(cust.get("active_customer_change_pct", 0.0))
            if churn >= 25.0 or cust_chg <= -12.0:
                problems.append(
                    {
                        "id": "PROB_CUSTOMER_CHURN",
                        "problem_type": "Elevated Customer Churn & Loss",
                        "severity": "Critical" if churn >= 45.0 else ("High" if churn >= 30.0 else "Medium"),
                        "metric": "Customer Churn Rate (%)",
                        "change_pct": round(-churn, 2),
                        "description": (
                            f"{cust['churned_customers']} baseline customers ({churn:.1f}%) made no purchases "
                            f"in the recent period; active customer count shifted by {cust_chg:+.1f}%."
                        ),
                        "evidence": {
                            "churn_rate_pct": churn,
                            "churned_customers": cust["churned_customers"],
                            "retention_rate_pct": cust.get("retention_rate_pct"),
                            "active_customer_change_pct": cust_chg,
                        },
                    }
                )

        # 5. Inventory Shortages & Overstocking
        if inv.get("available"):
            stockout_items = inv.get("stockout_risk_items", [])
            overstock_items = inv.get("overstocked_items", [])
            if stockout_items or inv.get("low_stock_pct", 0) >= 8.0:
                problems.append(
                    {
                        "id": "PROB_INVENTORY_SHORTAGE",
                        "problem_type": "Inventory Shortages & Stockout Risk",
                        "severity": "High" if len(stockout_items) >= 2 or inv.get("zero_stock_records", 0) > 5 else "Medium",
                        "metric": "Low-Stock Records (%)",
                        "change_pct": round(-float(inv.get("low_stock_pct", 0.0)), 2),
                        "description": (
                            f"{len(stockout_items)} item/category group(s) face stockout risk "
                            f"({inv.get('zero_stock_records', 0)} zero-stock and {inv.get('low_stock_records', 0)} low-stock records)."
                        ),
                        "evidence": {
                            "stockout_risk_items": stockout_items[:8],
                            "zero_stock_records": inv.get("zero_stock_records", 0),
                            "low_stock_pct": inv.get("low_stock_pct", 0.0),
                        },
                    }
                )
            if overstock_items:
                problems.append(
                    {
                        "id": "PROB_OVERSTOCKING",
                        "problem_type": "Excess Inventory / Overstocking",
                        "severity": "Medium",
                        "metric": "Overstocked Items",
                        "change_pct": None,
                        "description": (
                            f"{len(overstock_items)} slow-moving item/category group(s) show excess inventory buildup "
                            f"relative to sales velocity."
                        ),
                        "evidence": {"overstocked_items": overstock_items[:8]},
                    }
                )

        # 6. Declining Product Category / Regional Segments
        underperforming_segments: list[dict[str, Any]] = []
        for dim in ("product_category", "region"):
            for row in seg_breakdowns.get(dim, []):
                if row.get("revenue_change_pct", 0.0) <= -15.0:
                    underperforming_segments.append(row)
        if underperforming_segments:
            worst = underperforming_segments[0]
            problems.append(
                {
                    "id": "PROB_SEGMENT_UNDERPERFORMANCE",
                    "problem_type": "Segment & Product Performance Drop",
                    "severity": "High" if worst["revenue_change_pct"] <= -25.0 else "Medium",
                    "metric": f"{worst['dimension']} ({worst['segment']})",
                    "change_pct": worst["revenue_change_pct"],
                    "description": (
                        f"{len(underperforming_segments)} segment(s) declined by >=15% monthly revenue; "
                        f"worst hit is '{worst['segment']}' ({worst['revenue_change_pct']:+.1f}%)."
                    ),
                    "evidence": {"affected_segments": underperforming_segments[:6]},
                }
            )

        # 7. Unusual Financial / Operational Anomalies
        ts_anoms = anomaly_res.get("time_series_anomalies", [])
        iso_info = anomaly_res.get("isolation_forest", {})
        if ts_anoms or iso_info.get("anomalies_detected", 0) > 0:
            problems.append(
                {
                    "id": "PROB_ANOMALIES",
                    "problem_type": "Unusual Financial & Operational Patterns",
                    "severity": "High" if any(a["severity"] == "High" for a in ts_anoms) else "Medium",
                    "metric": "Statistical & Isolation Forest Anomalies",
                    "change_pct": None,
                    "description": (
                        f"Detected {len(ts_anoms)} time-series Z-score anomaly period(s) and "
                        f"{iso_info.get('anomalies_detected', 0)} multivariate Isolation Forest outlier record(s)."
                    ),
                    "evidence": {
                        "time_series_anomalies": ts_anoms[:6],
                        "isolation_forest": iso_info,
                    },
                }
            )

        severity_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
        problems.sort(key=lambda p: severity_order.get(p["severity"], 4))

        evidence = [f"[{p['severity']}] {p['problem_type']}: {p['description']}" for p in problems]
        if not evidence:
            evidence = ["No critical negative anomalies or performance drops exceeded diagnostic thresholds."]

        fallback_narrative = (
            f"Identified {len(problems)} diagnostic issue(s). "
            + ("Top concern: " + problems[0]["description"] if problems else "Business metrics remain stable.")
        )
        synth = provider.synthesize(
            self.role_title,
            {"problem_count": len(problems), "problems": problems[:6]},
            fallback_narrative,
        )

        context.detected_problems = problems

        return AgentResult(
            agent_name=self.agent_name,
            role_title=self.role_title,
            status="completed",
            summary=f"Detected {len(problems)} business problem(s) across KPIs, segments, and anomalies.",
            narrative=synth["narrative"],
            reasoning_mode=synth["mode"],
            data={"problems": problems, "anomaly_details": anomaly_res},
            evidence=evidence,
            confidence=0.9 if problems else 0.85,
        )
