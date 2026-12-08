"""Agent 1: Data Analyst Agent — EDA, KPIs, Feature Engineering, and Historical Analysis."""

from __future__ import annotations

from typing import Any

from agents.base_agent import AgentResult, BaseAgent
from analysis.eda import run_eda
from analysis.feature_engineering import engineer_business_features
from analysis.historical_analysis import run_historical_analysis
from llm.provider_manager import BaseReasoningProvider
from utils.helpers import format_currency, format_pct


class DataAnalystAgent(BaseAgent):
    """Performs EDA, feature engineering, KPI calculation, and historical comparison."""

    agent_name = "DataAnalystAgent"
    role_title = "Agent 1 — Data Analyst"

    def _execute(self, context: Any, provider: BaseReasoningProvider) -> AgentResult:
        df = context.cleaned_df
        mapping = context.column_mapping

        eda_results = run_eda(df, mapping)
        feat_df, feat_info = engineer_business_features(df, mapping)
        context.featured_df = feat_df

        historical = run_historical_analysis(feat_df, mapping)
        kpis = historical.get("kpis", {})
        pc = historical.get("period_comparison") or {}
        onset = historical.get("decline_onset")

        evidence: list[str] = [
            f"Analyzed {eda_results['shape']['rows']:,} rows and {eda_results['shape']['cols']} columns "
            f"(Data Quality Score: {eda_results['quality']['quality_score']}/100).",
            f"Engineered {feat_info['feature_count']} domain features automatically.",
        ]
        if kpis.get("total_revenue") is not None:
            evidence.append(
                f"Total Revenue: {format_currency(kpis['total_revenue'])} | "
                f"Total Profit: {format_currency(kpis.get('total_profit'))} | "
                f"Profit Margin: {format_pct(kpis.get('profit_margin_pct'))}."
            )
        if pc and "revenue" in pc.get("metrics", {}):
            rev_chg = pc["metrics"]["revenue"]["change_pct"]
            evidence.append(
                f"Historical Period Comparison ({pc['baseline_start']}..{pc['baseline_end']} vs. "
                f"{pc['recent_start']}..{pc['recent_end']}): Average period revenue changed by {rev_chg:+.2f}%."
            )
        if onset:
            evidence.append(
                f"Sustained revenue decline onset detected around {onset['onset_period']} "
                f"({onset['change_pct']:+.2f}% post-onset vs. pre-onset average)."
            )

        fallback_narrative = " ".join(evidence)
        verified_facts = {
            "rows": eda_results["shape"]["rows"],
            "quality_score": eda_results["quality"]["quality_score"],
            "kpis": kpis,
            "period_comparison_metrics": pc.get("metrics", {}),
            "decline_onset": onset,
            "features_created": feat_info["feature_count"],
        }
        synth = provider.synthesize(self.role_title, verified_facts, fallback_narrative)

        warnings: list[str] = []
        if not historical.get("has_time_series"):
            warnings.append("No valid date column mapped; time-series trend and historical comparisons were skipped.")
        if eda_results["quality"]["missing_pct"] > 10:
            warnings.append(f"High original missingness ({eda_results['quality']['missing_pct']}%) detected.")

        confidence = 0.92 if (historical.get("has_time_series") and eda_results["shape"]["rows"] >= 50) else 0.72

        payload = {
            "eda": eda_results,
            "feature_engineering": feat_info,
            "historical": historical,
        }
        context.eda_results = eda_results
        context.feature_info = feat_info
        context.historical_results = historical

        return AgentResult(
            agent_name=self.agent_name,
            role_title=self.role_title,
            status="completed",
            summary=evidence[2] if len(evidence) > 2 else evidence[0],
            narrative=synth["narrative"],
            reasoning_mode=synth["mode"],
            data=payload,
            evidence=evidence,
            warnings=warnings,
            confidence=confidence,
        )
