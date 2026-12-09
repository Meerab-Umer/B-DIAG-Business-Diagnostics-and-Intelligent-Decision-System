"""Interactive Plotly visualizations for the B-DIAG Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = {
    "navy": "#0F172A",
    "primary": "#2563EB",
    "teal": "#059669",
    "amber": "#D97706",
    "red": "#DC2626",
    "slate": "#64748B",
}


def plot_historical_trends(
    monthly_series: list[dict[str, Any]],
    decline_onset: dict[str, Any] | None = None,
) -> go.Figure:
    """Create interactive Revenue, Cost/Expense, and Profit time-series chart."""
    ts = pd.DataFrame(monthly_series)
    fig = go.Figure()

    if "revenue" in ts.columns:
        fig.add_trace(
            go.Scatter(
                x=ts["period"],
                y=ts["revenue"],
                mode="lines+markers",
                name="Revenue",
                line=dict(color=PALETTE["primary"], width=3),
                marker=dict(size=7),
            )
        )
    if "profit" in ts.columns:
        fig.add_trace(
            go.Scatter(
                x=ts["period"],
                y=ts["profit"],
                mode="lines+markers",
                name="Profit",
                line=dict(color=PALETTE["teal"], width=2.5),
                marker=dict(size=6),
            )
        )
    if "cost" in ts.columns:
        fig.add_trace(
            go.Scatter(
                x=ts["period"],
                y=ts["cost"],
                mode="lines",
                name="Cost",
                line=dict(color=PALETTE["amber"], width=2, dash="dot"),
            )
        )
    if "expense" in ts.columns:
        fig.add_trace(
            go.Scatter(
                x=ts["period"],
                y=ts["expense"],
                mode="lines",
                name="Operating Expense",
                line=dict(color=PALETTE["red"], width=2, dash="dash"),
            )
        )

    if decline_onset and decline_onset.get("onset_period") in ts.get("period", pd.Series(dtype=str)).values:
        onset_p = decline_onset["onset_period"]
        fig.add_vline(x=onset_p, line_width=2, line_dash="dash", line_color=PALETTE["red"])
        fig.add_annotation(
            x=onset_p,
            y=float(ts["revenue"].max()) if "revenue" in ts.columns else 0,
            text=f"Decline Onset ({onset_p})",
            showarrow=True,
            arrowhead=2,
            bgcolor="#FEF2F2",
            bordercolor=PALETTE["red"],
            font=dict(color=PALETTE["red"], size=11),
        )

    fig.update_layout(
        title="Historical Financial Performance Trend",
        xaxis_title="Period",
        yaxis_title="Amount",
        hovermode="x unified",
        template="plotly_white",
        height=390,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_segment_comparison(segment_rows: list[dict[str, Any]], title: str) -> go.Figure:
    """Plot baseline vs recent monthly revenue across categories or regions."""
    df_seg = pd.DataFrame(segment_rows)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Baseline Monthly Avg",
            x=df_seg["segment"],
            y=df_seg["baseline_monthly_revenue"],
            marker_color="#93C5FD",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Recent Monthly Avg",
            x=df_seg["segment"],
            y=df_seg["recent_monthly_revenue"],
            marker_color=PALETTE["primary"],
        )
    )
    fig.update_layout(
        title=title,
        barmode="group",
        xaxis_title="Segment",
        yaxis_title="Monthly Revenue Run-Rate",
        template="plotly_white",
        height=360,
    )
    return fig


def plot_correlation_heatmap(pearson_matrix: dict[str, dict[str, float]]) -> go.Figure:
    """Plot interactive Pearson correlation matrix heatmap."""
    corr_df = pd.DataFrame(pearson_matrix)
    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Numeric Feature Correlation Matrix (Pearson r)",
    )
    fig.update_layout(template="plotly_white", height=420)
    return fig


def plot_forecast_chart(
    monthly_series: list[dict[str, Any]],
    forecast_result: dict[str, Any],
) -> go.Figure:
    """Plot historical series alongside future forecast and 95% confidence band."""
    hist_df = pd.DataFrame(monthly_series)
    fc_df = pd.DataFrame(forecast_result["forecast_series"])
    metric = forecast_result["metric"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_df["period"],
            y=hist_df[metric],
            mode="lines+markers",
            name="Historical Actual",
            line=dict(color=PALETTE["primary"], width=2.5),
        )
    )

    # Connect last actual to forecast smoothly
    bridge_x = [hist_df["period"].iloc[-1]] + fc_df["period"].tolist()
    bridge_y = [float(hist_df[metric].iloc[-1])] + fc_df["forecast"].tolist()
    fig.add_trace(
        go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines+markers",
            name=f"Forecast ({forecast_result['best_model']})",
            line=dict(color=PALETTE["teal"], width=2.5, dash="dash"),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fc_df["period"].tolist() + fc_df["period"].tolist()[::-1],
            y=fc_df["upper_95"].tolist() + fc_df["lower_95"].tolist()[::-1],
            fill="toself",
            fillcolor="rgba(5, 150, 105, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="95% Prediction Interval",
        )
    )

    fig.update_layout(
        title=f"{metric.title()} Forecast ({forecast_result['frequency']})",
        xaxis_title="Period",
        yaxis_title=metric.title(),
        template="plotly_white",
        hovermode="x unified",
        height=390,
    )
    return fig


def plot_clusters(clustering_result: dict[str, Any]) -> go.Figure:
    """Plot 2D scatter of K-Means segments."""
    pts = pd.DataFrame(clustering_result["sample_points"])
    x_col, y_col = clustering_result["viz_columns"]
    label_map = {p["cluster_id"]: p["label"] for p in clustering_result["cluster_profiles"]}
    pts["Segment"] = pts["cluster_id"].map(label_map)

    fig = px.scatter(
        pts,
        x=x_col,
        y=y_col,
        color="Segment",
        title=f"K-Means Segmentation (k={clustering_result['optimal_k']}, Silhouette={clustering_result['silhouette_score']})",
        template="plotly_white",
        height=380,
    )
    return fig


def plot_strategy_comparison(evaluated_strategies: list[dict[str, Any]]) -> go.Figure:
    """Plot horizontal bar comparison of overall strategy scores."""
    df_s = pd.DataFrame(evaluated_strategies).sort_values("overall_score", ascending=True)
    colors_list = [PALETTE["teal"] if rec else PALETTE["primary"] for rec in df_s["is_recommended"]]
    fig = go.Figure(
        go.Bar(
            x=df_s["overall_score"],
            y=df_s["title"],
            orientation="h",
            marker_color=colors_list,
            text=[f"{s:.2f}/10" for s in df_s["overall_score"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Multi-Criteria Strategy Ranking (Score out of 10)",
        xaxis=dict(range=[0, 11], title="Weighted Score"),
        yaxis_title="",
        template="plotly_white",
        height=max(260, len(df_s) * 65),
    )
    return fig
