"""CSV export helpers for B-DIAG datasets, KPIs, problems, and evaluated strategies."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd

from orchestration.workflow import AnalysisContext


def export_cleaned_dataset_csv(context: AnalysisContext) -> bytes:
    """Export the cleaned/featured working DataFrame as UTF-8 CSV bytes."""
    df = context.featured_df if context.featured_df is not None else context.cleaned_df
    return df.to_csv(index=False).encode("utf-8")


def export_kpis_csv(context: AnalysisContext) -> bytes:
    """Export business KPIs and period comparison metrics as CSV bytes."""
    kpis = (context.historical_results or {}).get("kpis", {})
    rows = [{"Metric": k, "Value": v} for k, v in kpis.items()]
    pc = (context.historical_results or {}).get("period_comparison") or {}
    for m_name, vals in pc.get("metrics", {}).items():
        rows.append(
            {
                "Metric": f"Period Comparison - {m_name} (Baseline Avg -> Recent Avg | Change %)",
                "Value": f"{vals.get('baseline_period_avg')} -> {vals.get('recent_period_avg')} ({vals.get('change_pct')}%)",
            }
        )
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def export_problems_csv(context: AnalysisContext) -> bytes:
    """Export detected business problems as CSV bytes."""
    problems = context.detected_problems or []
    if not problems:
        return pd.DataFrame([{"Status": "No problems detected"}]).to_csv(index=False).encode("utf-8")
    rows = [
        {
            "ID": p.get("id"),
            "Problem_Type": p.get("problem_type"),
            "Severity": p.get("severity"),
            "Metric": p.get("metric"),
            "Change_Pct": p.get("change_pct"),
            "Description": p.get("description"),
        }
        for p in problems
    ]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def export_strategies_csv(context: AnalysisContext) -> bytes:
    """Export evaluated and ranked strategies as CSV bytes."""
    strats = context.evaluated_strategies or context.strategies or []
    if not strats:
        return pd.DataFrame([{"Status": "No strategies generated"}]).to_csv(index=False).encode("utf-8")
    rows = [
        {
            "Rank": s.get("rank"),
            "Recommended": s.get("is_recommended"),
            "Title": s.get("title"),
            "Category": s.get("category"),
            "Overall_Score": s.get("overall_score"),
            "Estimated_Cost_Level": s.get("estimated_cost_level"),
            "Estimated_Cost_USD": s.get("estimated_cost_usd"),
            "Estimated_Impact": s.get("estimated_impact_label"),
            "Difficulty": s.get("implementation_difficulty"),
            "Timeline": s.get("timeline"),
            "Rationale": s.get("rationale"),
        }
        for s in strats
    ]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def export_executive_summary_csv(context: AnalysisContext) -> bytes:
    """Export a single consolidated diagnostic summary CSV combining KPIs, problems, strategies, and verification."""
    sections: list[dict[str, Any]] = []
    kpis = (context.historical_results or {}).get("kpis", {})
    for k, v in kpis.items():
        sections.append({"Section": "KPI", "Item": k, "Detail": str(v)})
    for p in context.detected_problems:
        sections.append(
            {
                "Section": "Detected Problem",
                "Item": f"[{p.get('severity')}] {p.get('problem_type')}",
                "Detail": p.get("description"),
            }
        )
    for s in context.evaluated_strategies:
        sections.append(
            {
                "Section": "Strategy",
                "Item": f"Rank #{s.get('rank')} {s.get('title')} (Score {s.get('overall_score')}/10)",
                "Detail": f"{s.get('estimated_impact_label')} | {s.get('rationale')}",
            }
        )
    ver = context.verification_results or {}
    sections.append(
        {
            "Section": "Verification",
            "Item": f"Verdict: {ver.get('verdict', 'N/A')}",
            "Detail": f"{ver.get('passed_count', 0)}/{ver.get('total_checks', 0)} checks passed",
        }
    )
    buf = io.StringIO()
    pd.DataFrame(sections).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")
