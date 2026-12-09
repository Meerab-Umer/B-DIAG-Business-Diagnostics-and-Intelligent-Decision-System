"""Modular Streamlit page renderers for all 10 B-DIAG dashboard views."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from analysis.data_loader import (
    LoadedDataset,
    inspect_multiple_datasets,
    load_dataset,
    merge_related_datasets,
)
from analysis.historical_analysis import run_historical_analysis
from analysis.preprocessing import clean_dataset
from database.db_manager import DatabaseManager
from models.regression import predict_regression_scenario
from orchestration.agent_manager import AgentManager
from orchestration.workflow import AnalysisContext
from analysis.market_trends import analyze_market_trends
from reports.csv_exporter import (
    export_cleaned_dataset_csv,
    export_executive_summary_csv,
    export_kpis_csv,
    export_problems_csv,
    export_strategies_csv,
)
from reports.pdf_generator import generate_pdf_report
from ui.charts import (
    plot_clusters,
    plot_correlation_heatmap,
    plot_forecast_chart,
    plot_historical_trends,
    plot_segment_comparison,
    plot_strategy_comparison,
)
from utils.helpers import format_currency, format_pct


ROLE_LABELS = {
    "date": "Date / Timestamp",
    "revenue": "Revenue / Sales Amount",
    "cost": "Cost / COGS",
    "expense": "Operating Expense",
    "profit": "Profit / Net Income",
    "quantity": "Quantity / Units Sold",
    "unit_price": "Unit Price",
    "product_id": "Product ID / SKU",
    "product_category": "Product Category",
    "customer_id": "Customer ID",
    "region": "Region / Location",
    "inventory": "Inventory / Stock Level",
    "order_id": "Order / Invoice ID",
}


def _require_context() -> AnalysisContext | None:
    ctx: AnalysisContext | None = st.session_state.get("analysis_context")
    if ctx is None:
        st.info(
            "No diagnostic analysis has been executed yet. Go to **Upload Business Data** or click "
            "**Load & Diagnose Synthetic Demo** on the **Home Dashboard**."
        )
    return ctx


def execute_diagnostics_pipeline(
    loaded: LoadedDataset,
    mapping: dict[str, str | None],
    remove_dups: bool = True,
    impute_missing: bool = True,
    cap_outliers: bool = False,
    is_demo: bool = False,
) -> AnalysisContext:
    """Clean working copy of dataset and run the full 6-agent diagnostic pipeline."""
    cleaned_df, cleaning_report = clean_dataset(
        loaded.raw_df,
        column_mapping=mapping,
        remove_duplicates=remove_dups,
        impute_missing=impute_missing,
        cap_outliers=cap_outliers,
    )
    db: DatabaseManager = st.session_state["db_manager"]
    manager = AgentManager(db_manager=db)

    status_box = st.status("Running B-DIAG 6-Agent Diagnostic Workflow...", expanded=True)

    def _progress(step: str, msg: str) -> None:
        status_box.write(f"**{step}:** {msg}")

    ctx = manager.run_full_diagnostics(
        dataset_name=loaded.name,
        raw_df=loaded.raw_df,
        cleaned_df=cleaned_df,
        column_mapping=mapping,
        business_domain=st.session_state.get("business_domain", "Retail Business"),
        cleaning_report=cleaning_report,
        is_synthetic_demo=is_demo,
        use_ollama=st.session_state.get("use_ollama", False),
        ollama_model=st.session_state.get("ollama_model"),
        progress_callback=_progress,
    )
    status_box.update(label="Diagnostics Complete!", state="complete", expanded=False)
    st.session_state["analysis_context"] = ctx
    return ctx


def load_and_run_demo() -> None:
    """Load synthetic ~25% sales decline retail dataset and execute full diagnostics."""
    sample_path = os.path.join("data", "sample_data.csv")
    if not os.path.exists(sample_path):
        from data.generate_sample_data import generate_synthetic_retail_dataset
        generate_synthetic_retail_dataset(sample_path)

    loaded = load_dataset(sample_path)
    st.session_state["uploaded_datasets"] = {loaded.name: loaded}
    st.session_state["active_dataset_name"] = loaded.name
    st.session_state["column_mapping"] = dict(loaded.suggested_mapping)
    st.session_state["is_synthetic_demo"] = True
    execute_diagnostics_pipeline(loaded, loaded.suggested_mapping, is_demo=True)


# ---------------------------------------------------------------------------
# 1. HOME DASHBOARD
# ---------------------------------------------------------------------------
def render_home_dashboard() -> None:
    st.title("B-DIAG — Business Diagnostics & Intelligent Decision System")
    st.caption(
        "Multi-Agent AI Business Diagnostics Platform | 100% Free & Open-Source | "
        "Python Analytical Ground Truth + Optional Local Ollama LLM"
    )

    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.markdown(
            """
            **B-DIAG** orchestrates **six specialized AI agents** alongside Scikit-learn & Statsmodels machine learning
            to automatically inspect historical business records, detect anomalies and performance declines,
            separate verified root causes from correlations, evaluate corrective strategies, and audit every claim.
            """
        )
    with col_b:
        if st.button("Load & Diagnose Synthetic Demo (~25% Sales Drop)", type="primary", width="stretch"):
            load_and_run_demo()
            st.rerun()

    ctx = st.session_state.get("analysis_context")
    if ctx is not None:
        if ctx.is_synthetic_demo:
            st.warning(
                "**[SYNTHETIC DEMONSTRATION DATA ACTIVE]** — Showing diagnostic results on the built-in 18-month "
                "synthetic retail scenario featuring an engineered ~25% sales decline."
            )
        kpis = (ctx.historical_results or {}).get("kpis", {})
        ver = ctx.verification_results or {}

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Revenue", format_currency(kpis.get("total_revenue")))
        m2.metric("Total Profit", format_currency(kpis.get("total_profit")))
        m3.metric("Profit Margin", format_pct(kpis.get("profit_margin_pct")))
        m4.metric("Problems Detected", str(len(ctx.detected_problems)))
        m5.metric("Verification Verdict", ver.get("verdict", "N/A"))

        monthly = (ctx.historical_results or {}).get("monthly_series", [])
        if monthly:
            st.plotly_chart(
                plot_historical_trends(monthly, (ctx.historical_results or {}).get("decline_onset")),
                width="stretch",
            )

        rec = ctx.recommended_strategy
        if rec:
            st.success(
                f"**Top Recommended Decision (#1, Score {rec['overall_score']}/10):** {rec['title']} — "
                f"{rec['estimated_impact_label']}"
            )

    st.subheader("Six-Agent Collaborative Architecture")
    arch_cols = st.columns(3)
    cards = [
        ("1. Data Analyst Agent", "EDA, schema quality scoring, KPIs, feature engineering, period comparisons."),
        ("2. Problem Detector Agent", "Detects sales drops, expense surges, churn, stockouts, overstock & anomalies."),
        ("3. Root Cause Agent", "Decomposes drops & separates verified evidence from correlations/hypotheses."),
        ("4. Strategy Agent", "Generates domain-aligned corrective strategies mapped to verified problems."),
        ("5. Decision Evaluator Agent", "Scores & ranks strategies on impact, cost, feasibility, risk, and speed."),
        ("6. Verification Agent", "Audits math, ML metrics, sample sizes & traceability; can reject weak claims."),
    ]
    for idx, (title, desc) in enumerate(cards):
        with arch_cols[idx % 3]:
            st.info(f"**{title}**\n\n{desc}")

    st.subheader("Recent Diagnostic Runs (Local SQLite History)")
    db: DatabaseManager = st.session_state["db_manager"]
    runs = db.get_recent_runs(limit=10)
    if runs:
        run_df = pd.DataFrame(
            [
                {
                    "Run ID": r["id"],
                    "Dataset": r["dataset_name"],
                    "Domain": r["business_domain"],
                    "Reasoning Mode": r["llm_provider"],
                    "Problems": r["summary"].get("problems_count", 0),
                    "Verification": r["verification_status"],
                    "Created (UTC)": r["created_at"][:19],
                }
                for r in runs
            ]
        )
        st.dataframe(run_df, width="stretch", hide_index=True)
    else:
        st.caption("No completed runs recorded yet in local SQLite history.")


# ---------------------------------------------------------------------------
# 2. UPLOAD BUSINESS DATA
# ---------------------------------------------------------------------------
def render_upload_data() -> None:
    st.title("Upload & Inspect Business Data")
    st.write(
        "Upload one or more historical business datasets (**CSV**, **Excel .xlsx/.xls**, or **JSON**). "
        "B-DIAG preserves your original uploaded data untouched and performs cleaning on a working copy."
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        uploaded_files = st.file_uploader(
            "Choose dataset file(s)",
            type=["csv", "xlsx", "xls", "json"],
            accept_multiple_files=True,
        )
    with c2:
        st.write("")
        st.write("")
        if st.button("Load Synthetic Retail Demo CSV", width="stretch"):
            sample_path = os.path.join("data", "sample_data.csv")
            if not os.path.exists(sample_path):
                from data.generate_sample_data import generate_synthetic_retail_dataset
                generate_synthetic_retail_dataset(sample_path)
            ds = load_dataset(sample_path)
            st.session_state["uploaded_datasets"] = {ds.name: ds}
            st.session_state["active_dataset_name"] = ds.name
            st.session_state["column_mapping"] = dict(ds.suggested_mapping)
            st.session_state["is_synthetic_demo"] = True
            st.success("Loaded synthetic retail dataset (data/sample_data.csv).")

    if uploaded_files:
        ds_map: dict[str, LoadedDataset] = {}
        for f in uploaded_files:
            try:
                loaded = load_dataset(f)
                ds_map[loaded.name] = loaded
            except Exception as exc:
                st.error(f"Failed to load '{f.name}': {exc}")
        if ds_map:
            st.session_state["uploaded_datasets"] = ds_map
            if st.session_state.get("active_dataset_name") not in ds_map:
                first_name = next(iter(ds_map))
                st.session_state["active_dataset_name"] = first_name
                st.session_state["column_mapping"] = dict(ds_map[first_name].suggested_mapping)
                st.session_state["is_synthetic_demo"] = False

    datasets: dict[str, LoadedDataset] = st.session_state.get("uploaded_datasets", {})
    if not datasets:
        st.info("Upload a file above or click **Load Synthetic Retail Demo CSV** to begin.")
        return

    # Multi-dataset relationship inspection
    if len(datasets) > 1:
        st.subheader("Multi-Dataset Structure & Relationship Inspector")
        multi_info = inspect_multiple_datasets(datasets)
        for pair in multi_info.get("pairs", []):
            status_fn = st.success if pair["is_related"] else st.warning
            status_fn(
                f"**{pair['left']}** ↔ **{pair['right']}**: {pair['recommendation']}"
            )
            if pair["is_related"] and pair["key_candidates"]:
                with st.expander(f"Merge '{pair['left']}' and '{pair['right']}' (Manual Confirmation Required)"):
                    key_options = [f"{k['left_column']} == {k['right_column']} ({k['overlap_ratio']:.0%})" for k in pair["key_candidates"]]
                    chosen_idx = st.selectbox("Select Join Key", range(len(key_options)), format_func=lambda i: key_options[i], key=f"join_{pair['left']}_{pair['right']}")
                    join_type = st.selectbox("Join Type", ["left", "inner", "outer"], key=f"how_{pair['left']}_{pair['right']}")
                    if st.button("Merge Related Datasets into Working Dataset", key=f"btn_{pair['left']}_{pair['right']}"):
                        kc = pair["key_candidates"][chosen_idx]
                        merged_df = merge_related_datasets(
                            datasets[pair["left"]].raw_df,
                            datasets[pair["right"]].raw_df,
                            kc["left_column"],
                            kc["right_column"],
                            how=join_type,
                        )
                        from analysis.data_loader import auto_detect_columns, detect_column_types
                        ctypes = detect_column_types(merged_df)
                        m_map, m_conf, m_cand = auto_detect_columns(merged_df, ctypes)
                        merged_name = f"{pair['left']}_merged_{pair['right']}"
                        datasets[merged_name] = LoadedDataset(
                            name=merged_name,
                            filename=f"{merged_name}.csv",
                            file_format="Merged",
                            raw_df=merged_df,
                            suggested_mapping=m_map,
                            mapping_confidence=m_conf,
                            mapping_candidates=m_cand,
                            column_types=ctypes,
                        )
                        st.session_state["active_dataset_name"] = merged_name
                        st.session_state["column_mapping"] = dict(m_map)
                        st.success(f"Created merged working dataset '{merged_name}' ({len(merged_df):,} rows).")

    ds_names = list(datasets.keys())
    active_name = st.selectbox(
        "Active Dataset for Diagnostics",
        ds_names,
        index=ds_names.index(st.session_state.get("active_dataset_name", ds_names[0])),
    )
    if active_name != st.session_state.get("active_dataset_name"):
        st.session_state["active_dataset_name"] = active_name
        st.session_state["column_mapping"] = dict(datasets[active_name].suggested_mapping)

    active_ds = datasets[active_name]
    for w in active_ds.warnings:
        st.warning(w)

    st.subheader(f"Dataset Preview — {active_ds.filename} ({len(active_ds.raw_df):,} rows × {active_ds.raw_df.shape[1]} cols)")
    st.dataframe(active_ds.raw_df.head(15), width="stretch")

    st.subheader("Automatic Column Role Mapping (Editable)")
    st.caption("B-DIAG never relies on fixed column names. Verify or override inferred roles below.")
    all_cols = ["(None)"] + list(active_ds.raw_df.columns.astype(str))
    current_mapping = st.session_state.get("column_mapping") or dict(active_ds.suggested_mapping)
    updated_mapping: dict[str, str | None] = {}

    map_cols = st.columns(3)
    for idx, (role, label) in enumerate(ROLE_LABELS.items()):
        cur_val = current_mapping.get(role)
        conf = active_ds.mapping_confidence.get(role, "none")
        badge = f" [{conf}]" if cur_val else ""
        default_idx = all_cols.index(cur_val) if (cur_val in all_cols) else 0
        with map_cols[idx % 3]:
            chosen = st.selectbox(f"{label}{badge}", all_cols, index=default_idx, key=f"map_{active_name}_{role}")
            updated_mapping[role] = None if chosen == "(None)" else chosen

    st.session_state["column_mapping"] = updated_mapping

    st.subheader("Working-Copy Cleaning Options & Run Diagnostics")
    opt1, opt2, opt3 = st.columns(3)
    remove_dups = opt1.checkbox("Remove exact duplicate rows", value=True)
    impute_missing = opt2.checkbox("Impute missing values (median/mode)", value=True)
    cap_outliers = opt3.checkbox("Cap extreme IQR outliers", value=False)

    if st.button("Run Complete 6-Agent Diagnostics", type="primary", width="stretch"):
        is_demo = st.session_state.get("is_synthetic_demo", False)
        execute_diagnostics_pipeline(
            active_ds,
            updated_mapping,
            remove_dups=remove_dups,
            impute_missing=impute_missing,
            cap_outliers=cap_outliers,
            is_demo=is_demo,
        )
        st.success("Full multi-agent diagnostic pipeline completed! Explore any section from the sidebar.")


# ---------------------------------------------------------------------------
# 3. HISTORICAL DATA ANALYSIS
# ---------------------------------------------------------------------------
def render_historical_analysis() -> None:
    st.title("Historical Business Data Analysis")
    ctx = _require_context()
    if ctx is None:
        return

    df = ctx.cleaned_df.copy()
    mapping = ctx.column_mapping
    date_col = mapping.get("date")
    cat_col = mapping.get("product_category")
    reg_col = mapping.get("region")

    # Interactive Date, Category, and Region Filters
    with st.expander("Interactive Slice Filters (Date Range, Category, Region)", expanded=True):
        f1, f2, f3 = st.columns(3)
        if date_col and date_col in df.columns and pd.api.types.is_datetime64_any_dtype(df[date_col]):
            min_d = df[date_col].min().date()
            max_d = df[date_col].max().date()
            date_range = f1.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
            if isinstance(date_range, tuple) and len(date_range) == 2:
                df = df[(df[date_col].dt.date >= date_range[0]) & (df[date_col].dt.date <= date_range[1])]
        else:
            f1.caption("No Date column mapped.")

        if cat_col and cat_col in df.columns:
            cats = sorted(df[cat_col].dropna().astype(str).unique().tolist())
            sel_cats = f2.multiselect("Product Categories", cats, default=cats)
            if sel_cats:
                df = df[df[cat_col].astype(str).isin(sel_cats)]
        else:
            f2.caption("No Category column mapped.")

        if reg_col and reg_col in df.columns:
            regs = sorted(df[reg_col].dropna().astype(str).unique().tolist())
            sel_regs = f3.multiselect("Regions", regs, default=regs)
            if sel_regs:
                df = df[df[reg_col].astype(str).isin(sel_regs)]
        else:
            f3.caption("No Region column mapped.")

    if df.empty:
        st.warning("No records match the current filter selection.")
        return

    hist = ctx.historical_results if len(df) == len(ctx.cleaned_df) else run_historical_analysis(df, mapping)
    kpis = hist.get("kpis", {})

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered Revenue", format_currency(kpis.get("total_revenue")))
    k2.metric("Filtered Profit", format_currency(kpis.get("total_profit")))
    k3.metric("Avg Order Value", format_currency(kpis.get("avg_order_value")))
    k4.metric("Repeat Customer Rate", format_pct(kpis.get("repeat_customer_rate_pct")))
           # Market Trends & Business Growth Intelligence
    st.divider()
    st.header("Market Trends & Business Growth Intelligence")
    st.caption(
        "Understand internal business trends, identify growth opportunities, "
        "and discover ways to improve your business."
    )

    market_trends = analyze_market_trends(hist)

    if market_trends.get("available"):

        # Trend Summary
        st.subheader("Business Trend Summary")
        trend_summary = market_trends.get("trend_summary", [])

        if trend_summary:
            st.dataframe(
                pd.DataFrame(trend_summary),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("Not enough historical information to identify business trends.")

        # Growth Opportunities
        st.subheader("Growth Opportunities")
        opportunities = market_trends.get("growth_opportunities", [])

        if opportunities:
            for item in opportunities:
                st.success(item)
        else:
            st.info("No clear growth opportunities identified from the available data.")

        # Business Weaknesses
        st.subheader("Business Weaknesses")
        weaknesses = market_trends.get("business_weaknesses", [])

        if weaknesses:
            for item in weaknesses:
                st.warning(item)
        else:
            st.success("No major weaknesses identified by this analysis.")

        # Improvement Suggestions
        st.subheader("Business Improvement Suggestions")
        suggestions = market_trends.get("improvement_suggestions", [])

        if suggestions:
            for index, suggestion in enumerate(suggestions, start=1):
                st.write(f"**{index}.** {suggestion}")
        else:
            st.info("No specific improvement suggestions are available.")

        # Future Outlook
        st.subheader("Historical Revenue Outlook")
        outlook = market_trends.get("future_outlook", {})

        if outlook.get("available"):
            st.metric(
                "Revenue Trend",
                outlook.get("direction", "Unknown"),
                help="Based on historical revenue patterns, not a guaranteed forecast.",
            )
            st.write(outlook.get("message", ""))
            st.caption(outlook.get("limitation", ""))
        else:
            st.info(outlook.get("message", "More historical data is required."))

        st.caption(market_trends.get("data_scope", ""))

    else:
        st.info(
            market_trends.get(
                "reason",
                "Market trends analysis is not available."
            )
        )

    if not hist.get("has_time_series"):
        st.warning("Time-series historical comparison requires a valid mapped Date column.")
        return

    monthly = hist.get("monthly_series", [])
    if monthly:
        st.plotly_chart(plot_historical_trends(monthly, hist.get("decline_onset")), width="stretch")

    pc = hist.get("period_comparison")
    if pc:
        st.subheader(
            f"Period-over-Period Comparison ({pc['baseline_start']}..{pc['baseline_end']} vs. {pc['recent_start']}..{pc['recent_end']})"
        )
        rows = [
            {
                "Metric": m,
                "Baseline Avg": vals["baseline_period_avg"],
                "Recent Avg": vals["recent_period_avg"],
                "Change (%)": vals["change_pct"],
            }
            for m, vals in pc.get("metrics", {}).items()
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    seg = hist.get("segment_breakdowns", {})
    c_left, c_right = st.columns(2)
    if seg.get("product_category"):
        with c_left:
            st.plotly_chart(
                plot_segment_comparison(seg["product_category"], "Category Monthly Revenue Comparison"),
                width="stretch",
            )
    if seg.get("region"):
        with c_right:
            st.plotly_chart(
                plot_segment_comparison(seg["region"], "Region Monthly Revenue Comparison"),
                width="stretch",
            )

    cust = hist.get("customer_analysis", {})
    inv = hist.get("inventory_analysis", {})
    col_c, col_i = st.columns(2)
    with col_c:
        st.subheader("Customer Retention & Churn")
        if cust.get("available"):
            st.json(cust)
        else:
            st.info(cust.get("reason", "Customer ID unavailable."))
    with col_i:
        st.subheader("Inventory Health & Stockouts")
        if inv.get("available"):
            if inv.get("stockout_risk_items"):
                st.write("**Stockout-Risk Items:**")
                st.dataframe(pd.DataFrame(inv["stockout_risk_items"]), width="stretch", hide_index=True)
            if inv.get("overstocked_items"):
                st.write("**Overstocked Items:**")
                st.dataframe(pd.DataFrame(inv["overstocked_items"]), width="stretch", hide_index=True)
        else:
            st.info(inv.get("reason", "Inventory column unavailable."))


# ---------------------------------------------------------------------------
# 4. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------
def render_eda_page() -> None:
    st.title("Exploratory Data Analysis & Feature Engineering")
    ctx = _require_context()
    if ctx is None:
        return

    eda = ctx.eda_results or {}
    qual = eda.get("quality", {})
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Data Quality Score", f"{qual.get('quality_score', 'N/A')}/100")
    q2.metric("Missing Cells (%)", f"{qual.get('missing_pct', 0)}%")
    q3.metric("Duplicate Rows", str(qual.get("duplicate_rows", 0)))
    q4.metric("Outlier Cells", str(qual.get("outlier_cells", 0)))

    st.subheader("Column Schema & Missingness Profile")
    st.dataframe(pd.DataFrame(eda.get("column_profile", [])), width="stretch", hide_index=True)

    st.subheader("Statistical Summary (Numeric Columns)")
    st.dataframe(pd.DataFrame(eda.get("numeric_summary", [])), width="stretch", hide_index=True)

    corr = eda.get("correlations", {})
    if corr.get("pearson_matrix"):
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.plotly_chart(plot_correlation_heatmap(corr["pearson_matrix"]), width="stretch")
        with c2:
            st.subheader("Significant Correlations (Pearson & Spearman)")
            st.dataframe(pd.DataFrame(corr.get("significant_pairs", [])), width="stretch", hide_index=True)

    # Distribution explorer
    num_cols = [c for c in ctx.cleaned_df.select_dtypes(include="number").columns]
    if num_cols:
        st.subheader("Interactive Numeric Distribution Explorer")
        sel_num = st.selectbox("Select Numeric Column", num_cols)
        fig = px.histogram(ctx.cleaned_df, x=sel_num, nbins=30, title=f"Distribution of {sel_num}", template="plotly_white")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Automated Feature Engineering")
    feat_info = ctx.feature_info or {}
    if feat_info.get("features"):
        f_col1, f_col2 = st.columns([1.3, 1])
        with f_col1:
            st.dataframe(pd.DataFrame(feat_info["features"]), width="stretch", hide_index=True)
        with f_col2:
            if feat_info.get("feature_importance"):
                st.write(f"**Mutual Information Importance (Target: {feat_info.get('importance_target')})**")
                st.dataframe(pd.DataFrame(feat_info["feature_importance"]), width="stretch", hide_index=True)
    else:
        st.info("No engineered features were generated for this schema.")


# ---------------------------------------------------------------------------
# 5. BUSINESS PROBLEM DETECTION
# ---------------------------------------------------------------------------
def render_problem_detection() -> None:
    st.title("Business Problem Detection (Agent 2)")
    ctx = _require_context()
    if ctx is None:
        return

    problems = ctx.detected_problems or []
    crit = sum(1 for p in problems if p["severity"] == "Critical")
    high = sum(1 for p in problems if p["severity"] == "High")
    med = sum(1 for p in problems if p["severity"] == "Medium")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Problems", str(len(problems)))
    s2.metric("Critical", str(crit))
    s3.metric("High", str(high))
    s4.metric("Medium", str(med))
        # Problem Severity Visualization
    st.subheader("Problem Severity Distribution")

    severity_df = pd.DataFrame({
        "Severity": ["Critical", "High", "Medium", "Low"],
        "Count": [
            crit,
            high,
            med,
            sum(1 for p in problems if p["severity"] == "Low"),
        ],
    })

    fig = px.bar(
        severity_df,
        x="Severity",
        y="Count",
        color="Severity",
        color_discrete_map={
            "Critical": "#DC2626",
            "High": "#D97706",
            "Medium": "#2563EB",
            "Low": "#059669",
        },
        text="Count",
        title="Detected Business Problems by Severity",
    )

    fig.update_layout(
        template="plotly_white",
        showlegend=False,
        yaxis_title="Number of Problems",
        xaxis_title="Severity Level",
    )

    st.plotly_chart(fig, width="stretch")

    if not problems:
        st.success("No major negative anomalies or performance declines exceeded diagnostic thresholds.")
    else:
        for p in problems:
            sev = p["severity"]
            fn = st.error if sev == "Critical" else (st.warning if sev == "High" else st.info)
            chg = f" | Change: {p['change_pct']:+.1f}%" if p.get("change_pct") is not None else ""
            fn(f"**[{sev}] {p['problem_type']}** ({p['metric']}{chg})\n\n{p['description']}")

    anom = ctx.anomaly_results or {}
    st.subheader("Anomaly Detection (Time-Series Z-Score & Isolation Forest)")
    if anom.get("time_series_anomalies"):
        st.write("**Time-Series Anomaly Periods:**")
        st.dataframe(pd.DataFrame(anom["time_series_anomalies"]), width="stretch", hide_index=True)
    if anom.get("anomalous_records"):
        st.write("**Top Multivariate Outlier Records (Isolation Forest):**")
        st.dataframe(pd.DataFrame(anom["anomalous_records"]), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# 6. ROOT CAUSE ANALYSIS
# ---------------------------------------------------------------------------
def render_root_cause() -> None:
    st.title("Root Cause Investigation (Agent 3)")
    ctx = _require_context()
    if ctx is None:
        return

    st.info(
        "**Analytical Discipline:** B-DIAG explicitly distinguishes **Verified Quantitative Evidence** "
        "from **Correlated Contributing Factors** (correlation does not imply causation) and **Unverified Hypotheses**."
    )

    investigations = (ctx.root_causes or {}).get("investigations", [])
    if not investigations:
        st.success("No problems required root cause investigation.")
        return

    for inv in investigations:
        with st.expander(f"Investigation: {inv['problem_id']}", expanded=True):
            st.markdown("**Verified Quantitative Evidence:**")
            for v in inv.get("verified_evidence", []):
                st.write(f"- {v}")
            if inv.get("correlated_factors"):
                st.markdown("**Correlated Contributing Factors (Correlation ≠ Causation):**")
                for c in inv["correlated_factors"]:
                    st.write(f"- {c}")
            if inv.get("unverified_hypotheses"):
                st.markdown("**Unverified Hypotheses / External Data Gaps:**")
                for h in inv["unverified_hypotheses"]:
                    st.write(f"- {h}")

    corrs = (ctx.root_causes or {}).get("supporting_correlations", [])
    if corrs:
        st.subheader("Supporting Statistical Correlations")
        st.dataframe(pd.DataFrame(corrs), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# 7. MACHINE LEARNING & PREDICTIONS
# ---------------------------------------------------------------------------
def render_ml_predictions() -> None:
    st.title("Machine Learning & Future Predictions")
    ctx = _require_context()
    if ctx is None:
        return

    ml = ctx.ml_results or {}
    tab_reg, tab_clf, tab_clu, tab_fc = st.tabs(
        ["Regression & Simulator", "Classification", "Clustering (K-Means)", "Time-Series Forecasting"]
    )

    with tab_reg:
        reg = ml.get("regression") or {}
        if reg.get("available"):
            st.write(
                f"**Target:** `{reg['target']}` | **Split:** {reg['split_method']} "
                f"(Train={reg['train_rows']}, Test={reg['test_rows']}) | **Best Model:** `{reg['best_model']}`"
            )
            st.caption(f"Leakage prevention excluded: {', '.join(reg.get('excluded_leakage_columns', [])) or 'None'}")
            st.dataframe(pd.DataFrame(reg["model_comparison"]), width="stretch", hide_index=True)

            if reg.get("top_feature_importances"):
                imp_df = pd.DataFrame(reg["top_feature_importances"])
                st.plotly_chart(
                    px.bar(imp_df, x="importance", y="feature", orientation="h", title="Top Regression Drivers", template="plotly_white"),
                    width="stretch",
                )

            # Interactive prediction simulator
            st.subheader("What-If Scenario Prediction Simulator")
            with st.form("reg_predict_form"):
                scenario: dict[str, Any] = {}
                p_cols = st.columns(3)
                work_df = ctx.featured_df if ctx.featured_df is not None else ctx.cleaned_df
                for idx, feat in enumerate(reg["features_used"][:9]):
                    with p_cols[idx % 3]:
                        if feat in reg["numeric_features"]:
                            med_v = float(work_df[feat].median()) if feat in work_df.columns else 0.0
                            scenario[feat] = st.number_input(feat, value=round(med_v, 2))
                        else:
                            opts = sorted(work_df[feat].dropna().astype(str).unique().tolist())[:20] if feat in work_df.columns else ["Unknown"]
                            scenario[feat] = st.selectbox(feat, opts or ["Unknown"])
                submitted = st.form_submit_button("Predict Target Value")
            if submitted:
                pred = predict_regression_scenario(reg, scenario)
                st.success(
                    f"**Predicted {reg['target']}:** {pred['predicted_value']:,.2f} "
                    f"(95% Interval: [{pred['lower_95']:,.2f}, {pred['upper_95']:,.2f}] using {pred['model_used']})"
                )
        else:
            st.info(reg.get("reason", "Regression unavailable for this dataset."))

    with tab_clf:
        clf = ml.get("classification") or {}
        if clf.get("available"):
            st.write(
                f"**Task:** {clf['task_description']} | **Positive Rate:** {clf['positive_class_rate_pct']}% | "
                f"**Best Model:** `{clf['best_model']}`"
            )
            st.dataframe(pd.DataFrame(clf["model_comparison"]), width="stretch", hide_index=True)
            if clf.get("confusion_matrix"):
                st.write("**Best Model Confusion Matrix (Test Set):**", clf["confusion_matrix"])
            if clf.get("top_predictors"):
                st.dataframe(pd.DataFrame(clf["top_predictors"]), width="stretch", hide_index=True)
        else:
            st.info(clf.get("reason", "Classification unavailable for this dataset."))

    with tab_clu:
        clu = ml.get("clustering") or {}
        if clu.get("available"):
            st.write(
                f"**Mode:** {clu['mode']} | **Entities:** {clu['entity_count']} | "
                f"**Optimal k:** {clu['optimal_k']} | **Silhouette Score:** {clu['silhouette_score']}"
            )
            st.plotly_chart(plot_clusters(clu), width="stretch")
            prof_rows = [
                {"Cluster": p["label"], "Size": p["size"], "Share (%)": p["share_pct"], **p["centroids"]}
                for p in clu["cluster_profiles"]
            ]
            st.dataframe(pd.DataFrame(prof_rows), width="stretch", hide_index=True)
        else:
            st.info(clu.get("reason", "Clustering unavailable for this dataset."))

    with tab_fc:
        fc = ml.get("forecasting") or {}
        if fc.get("available"):
            st.write(
                f"**Best Forecaster:** `{fc['best_model']}` | **Next Period Forecast:** {format_currency(fc['next_period_forecast'])} | "
                f"**Projected Avg vs. Last Actual:** {fc['projected_change_vs_last_pct']:+.2f}%"
            )
            st.plotly_chart(
                plot_forecast_chart((ctx.historical_results or {}).get("monthly_series", []), fc),
                width="stretch",
            )
            st.write("**Holdout Backtest Model Comparison:**")
            st.dataframe(pd.DataFrame(fc["model_comparison"]), width="stretch", hide_index=True)
            st.write("**Forecast Table (with 95% Prediction Intervals):**")
            st.dataframe(pd.DataFrame(fc["forecast_series"]), width="stretch", hide_index=True)
        else:
            st.info(fc.get("reason", "Forecasting unavailable for this dataset."))

# ---------------------------------------------------------------------------
# 8. CUSTOMER NEEDS & DEMAND INTELLIGENCE
# ---------------------------------------------------------------------------
def render_customer_needs() -> None:
    st.title("Customer Needs & Demand Intelligence")

    ctx = _require_context()
    if ctx is None:
        return

    results = ctx.customer_needs_results or {}

    if not results:
        st.warning("Customer needs analysis is not available. Run diagnostics first.")
        return

    st.subheader("Customer Demand Overview")

    if not results.get("direct_feedback_available"):
        st.warning(
            "No direct customer feedback, reviews, complaints, or survey data "
            "was found. Transaction data shows purchasing patterns only. "
            "Actual customer satisfaction and unmet needs cannot be confirmed."
        )
    else:
        st.info(
            "Potential feedback columns were detected. Sentiment analysis "
            "has not yet been performed."
        )

    summary = results.get("customer_summary", {})
    
    if summary:
        col1, col2, col3 = st.columns(3)
        col1.metric("Unique Customers", summary.get("unique_customers", 0))

        repeat = summary.get("repeat_customers")
        one_time = summary.get("one_time_customers")

        col2.metric(
            "Repeat Customers",
            repeat if repeat is not None else "Not Available",
        )
        col3.metric(
            "One-Time Customers",
            one_time if one_time is not None else "Not Available",
        )

        if summary.get("count_basis"):
            st.caption(f"Customer count basis: {summary['count_basis']}")

    st.subheader("Most Purchased Categories")

    categories = results.get("top_categories", [])

    if categories:
        st.dataframe(
            pd.DataFrame(categories),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Product category data is unavailable.")

    st.subheader("Most Purchased Products")
    products = results.get("top_products", [])

    if products:
        st.dataframe(
            pd.DataFrame(products),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Product-level demand data is unavailable.")

    st.subheader("Monthly Revenue Trend")
    trend = results.get("demand_trend", {}).get("monthly_revenue", {})

    if trend:
        trend_df = pd.DataFrame(
            list(trend.items()),
            columns=["Month", "Revenue"],
        ) 

        st.line_chart(trend_df.set_index("Month"))
    else:
        st.info("Monthly demand trend is unavailable.")

    st.subheader("Analysis Limitations")
    for limitation in results.get("limitations", []):
        st.write(f"- {limitation}")

    st.caption(
        "Note: Purchasing patterns are indirect demand evidence, "
        "not proof of customer preferences or satisfaction."
    )


# ---------------------------------------------------------------------------
# 9. AI AGENTS WORKSPACE
# ---------------------------------------------------------------------------

def render_agents_workspace() -> None:
    st.title("AI Agents Collaboration Workspace")
    ctx = _require_context()
    if ctx is None:
        return

    st.subheader("Agent Execution Pipeline Status")
    status_cols = st.columns(len(ctx.agent_statuses))
    for idx, (name, st_val) in enumerate(ctx.agent_statuses.items()):
        icon = "✅" if st_val == "completed" else ("❌" if st_val == "failed" else "⏳")
        status_cols[idx].metric(name.replace("Agent", ""), f"{icon} {st_val}")

    st.subheader("Detailed Agent Outputs & Structured Reasoning")
    for ag_name, res in ctx.agent_results.items():
        with st.expander(
            f"{res.role_title} — [{res.status.upper()}] | Mode: {res.reasoning_mode} | "
            f"Confidence: {res.confidence:.0%} | {res.execution_ms:.1f} ms",
            expanded=(ag_name == "VerificationAgent"),
        ):
            st.write(f"**Summary:** {res.summary}")
            st.info(f"**Reasoning Narrative:** {res.narrative}")
            if res.evidence:
                st.markdown("**Structured Evidence:**")
                for ev in res.evidence:
                    st.write(f"- {ev}")
            if res.warnings:
                for w in res.warnings:
                    st.warning(w)
            if res.errors:
                for err in res.errors:
                    st.error(err)

    st.subheader("Orchestration Execution Log")
    st.dataframe(pd.DataFrame(ctx.execution_logs), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# 9. STRATEGY COMPARISON
# ---------------------------------------------------------------------------

def render_strategy_comparison() -> None:
    st.title("Strategy Comparison & Decision Evaluation (Agents 4 & 5)")
    ctx = _require_context()
    if ctx is None:
        return

    from analysis.decision_simulator import run_decision_simulation
    from analysis.decision_explainer import build_decision_explanation

    st.divider()
    st.header("Business Decision Simulator")
    st.write(
        "Explore different business decisions and compare their "
        "possible financial impact."
    )

    st.caption(
        "Edit the example assumptions below. These are scenario calculations, "
        "not guaranteed outcomes or ML forecasts."
    )

    # STEP 1: USER INPUT FORM
    with st.form("business_decision_simulator"):

        st.subheader("1. Marketing Campaign")
        c1, c2 = st.columns(2)

        with c1:
            marketing_revenue = st.number_input(
                "Expected revenue change (%)",
                value=10.0,
                key="marketing_revenue"
            )

        with c2:
            marketing_cost = st.number_input(
                "Expected cost change (%)",
                value=5.0,
                key="marketing_cost"
            )

        st.subheader("2. Cost Reduction")
        c1, c2 = st.columns(2)

        with c1:
            reduction_revenue = st.number_input(
                "Expected revenue change (%)",
                value=0.0,
                key="reduction_revenue"
            )

        with c2:
            reduction_cost = st.number_input(
                "Expected cost change (%)",
                value=-10.0,
                key="reduction_cost"
            )

        st.subheader("3. Business Expansion")
        c1, c2 = st.columns(2)

        with c1:
            expansion_revenue = st.number_input(
                "Expected revenue change (%)",
                value=20.0,
                key="expansion_revenue"
            )

        with c2:
            expansion_cost = st.number_input(
                "Expected cost change (%)",
                value=15.0,
                key="expansion_cost"
            )

        simulate = st.form_submit_button(
            "Compare Business Decisions",
            type="primary",
            width="stretch"
        )

    # STEP 2: RUN SIMULATION AFTER FORM SUBMISSION
    if simulate:

        scenarios = [
            {
                "scenario": "Marketing Campaign",
                "revenue_change_pct": marketing_revenue,
                "cost_change_pct": marketing_cost,
            },
            {
                "scenario": "Cost Reduction",
                "revenue_change_pct": reduction_revenue,
                "cost_change_pct": reduction_cost,
            },
            {
                "scenario": "Business Expansion",
                "revenue_change_pct": expansion_revenue,
                "cost_change_pct": expansion_cost,
            },
        ]

        st.session_state["decision_simulation"] = (
            run_decision_simulation(
                ctx.historical_results or {},
                scenarios
            )
        )

    # STEP 3: GET SAVED SIMULATION RESULTS
    simulation = st.session_state.get("decision_simulation")

    if simulation is not None:

        if not simulation["available"]:
            st.warning(simulation["reason"])

        else:
            st.subheader("Simulation Results")

            baseline = simulation["baseline"]

            st.metric(
                "Current Business Profit",
                format_currency(baseline["profit"])
            )

            # STEP 4: DISPLAY COMPARISON TABLE
            rows = [
                {
                    "Decision": "Current Business",
                    "Revenue": baseline["revenue"],
                    "Total Cost": baseline["cost"],
                    "Profit": baseline["profit"],
                    "Profit Change": 0,
                    "Status": "Baseline",
                }
            ]

            for item in simulation["scenarios"]:
                rows.append({
                    "Decision": item["scenario"],
                    "Revenue": item["revenue"],
                    "Total Cost": item["cost"],
                    "Profit": item["profit"],
                    "Profit Change": item["profit_change"],
                    "Status": item["opportunity_or_risk"],
                })

            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True
            )
                        # STEP 4.1: FINANCIAL SCENARIO COMPARISON CHART
            st.subheader("Financial Scenario Comparison")

            chart_df = pd.DataFrame(rows)

            fig = px.bar(
                chart_df,
                x="Decision",
                y=["Revenue", "Total Cost", "Profit"],
                barmode="group",
                title="Revenue, Cost and Profit Across Business Decisions",
                labels={
                    "value": "Amount",
                    "variable": "Financial Metric",
                    "Decision": "Business Scenario",
                },
                text_auto=".2s",
            )

            fig.update_layout(
                template="plotly_white",
                legend_title="Financial Metric",
                xaxis_title="Business Decision",
                yaxis_title="Amount",
            )

            st.plotly_chart(fig, width="stretch")

            # STEP 5: BEST SCENARIO
            best = simulation["best_scenario"]

            if best:
                st.subheader("Best Result in These Scenarios")

                if best["profit_change"] > 0:
                    st.success(
                        f"{best['scenario']} shows the highest simulated "
                        f"profit: {format_currency(best['profit'])}. "
                        f"Profit change: +{format_currency(best['profit_change'])}."
                    )

                elif best["profit_change"] < 0:
                    st.warning(
                        f"{best['scenario']} has the highest profit among "
                        f"the tested scenarios, but profit still decreases "
                        f"by {format_currency(abs(best['profit_change']))}."
                    )

                else:
                    st.info(
                        "The best scenario has no change in profit."
                    )

            if simulation["errors"]:
                for error in simulation["errors"]:
                    st.warning(error)

            st.caption(simulation["calculation_basis"])

            # STEP 6: AGENT-BASED DECISION EXPLANATION
            st.divider()
            st.subheader("Decision Intelligence Explanation")

            st.write(
                "Understand why each simulated decision may be an "
                "opportunity or risk using findings from B-DIAG agents."
            )

            for item in simulation["scenarios"]:

                explanation = build_decision_explanation(ctx, item)

                with st.expander(
                    f"{item['scenario']} — "
                    f"{item['opportunity_or_risk']}"
                ):

                    st.markdown("**1. Financial Impact**")

                    st.write(
                        f"Simulated profit: "
                        f"{format_currency(item['profit'])}"
                    )

                    st.write(
                        f"Profit change: "
                        f"{format_currency(item['profit_change'])}"
                    )

                    st.markdown("**2. Related Business Problems**")

                    if explanation["related_problems"]:
                        for problem in explanation["related_problems"]:
                            st.write(
                                f"- {problem.get('description', problem.get('problem_type', 'Detected problem'))}"
                            )
                    else:
                        st.info(
                            "No directly matching detected problem "
                            "was found for this decision."
                        )

                    st.markdown("**3. Root Cause Investigation**")

                    if explanation["root_cause_investigations"]:

                        for investigation in explanation["root_cause_investigations"]:

                            st.write("**Verified evidence:**")

                            for evidence in investigation.get(
                                "verified_evidence", []
                            ):
                                st.write(f"- {evidence}")

                            st.write("**Correlated factors:**")

                            for factor in investigation.get(
                                "correlated_factors", []
                            ):
                                st.write(f"- {factor}")

                            st.write("**Unverified hypotheses:**")

                            for hypothesis in investigation.get(
                                "unverified_hypotheses", []
                            ):
                                st.write(f"- {hypothesis}")

                    else:
                        st.info(
                            "No directly linked root-cause investigation "
                            "was found."
                        )

                    st.markdown("**4. Related Agent Recommendations**")

                    if explanation["related_strategies"]:

                        for strategy in explanation["related_strategies"]:
                            st.write(
                                f"- **{strategy.get('title', 'Strategy')}**: "
                                f"{strategy.get('rationale', 'No rationale available.')}"
                            )

                    else:
                        st.info(
                            "No existing strategy was directly linked "
                            "to the detected problems."
                        )

                    st.markdown("**5. Verification Audit**")

                    audit = explanation["verification"]

                    st.write(
                        f"Overall Verification Verdict: "
                        f"**{audit['verdict']}**"
                    )

                    if audit["warnings"]:
                        for warning in audit["warnings"]:
                            st.warning(warning)

                    if audit["rejected_findings"]:
                        for finding in audit["rejected_findings"]:
                            st.error(finding)

                    st.caption(explanation["limitations"])

            st.caption(
                "Note: Cost change applies to combined costs and expenses. "
                "External market conditions are not included."
            )

    # STEP 7: EXISTING STRATEGY COMPARISON
    evaluated = ctx.evaluated_strategies or []

    if not evaluated:
        st.info("No corrective strategies were generated.")
        return

    rec = ctx.recommended_strategy or evaluated[0]

    st.success(
        f"**Recommended Top Strategy (#1 — Score {rec['overall_score']}/10):** "
        f"{rec['title']}\n\n"
        f"**Impact [ESTIMATE]:** {rec['estimated_impact_label']} | "
        f"**Estimated Cost:** {rec['estimated_cost_level']} "
        f"(~{format_currency(rec.get('estimated_cost_usd'))}) | "
        f"**Timeline:** {rec.get('timeline')}"
    )

    st.plotly_chart(
        plot_strategy_comparison(evaluated),
        width="stretch"
    )

    table_rows = [
        {
            "Rank": s["rank"],
            "Strategy": s["title"],
            "Category": s["category"],
            "Score (/10)": s["overall_score"],
            "Cost Level": s["estimated_cost_level"],
            "Difficulty": s["implementation_difficulty"],
            "Timeline": s["timeline"],
            "Expected Impact [ESTIMATE]": s["estimated_impact_label"],
        }
        for s in evaluated
    ]

    st.dataframe(
        pd.DataFrame(table_rows),
        width="stretch",
        hide_index=True
    )

        # STEP 8: MARKET IMPROVEMENT ACTION PRIORITIES
    st.divider()
    st.header("Market Improvement Action Priorities")

    st.write(
        "Prioritized business improvement suggestions based on "
        "the severity of related detected problems."
    )

    action_priorities = ctx.market_action_priorities or []

    if action_priorities:

        priority_rows = [
            {
                "Rank": action["rank"],
                "Priority": action["priority"],
                "Improvement Action": action["suggestion"],
                "Related Problems": action["related_problem_count"],
                "Evidence Status": action["evidence_status"],
            }
            for action in action_priorities
        ]

        st.dataframe(
            pd.DataFrame(priority_rows),
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Priority is based on the severity of matching detected problems. "
            "Actions without a direct problem match receive Normal priority."
        )

    else:
        st.info(
            "No market improvement priorities are available. "
            "Run Full Diagnostics first."
        )

    st.subheader(
        "Detailed Strategy Breakdown (Actual Measurements vs. Estimates)"
    )

    for s in evaluated:

        with st.expander(
            f"Rank #{s['rank']}: {s['title']} ({s['overall_score']}/10)",
            expanded=s.get("is_recommended", False)
        ):

            c1, c2 = st.columns(2)

            with c1:
                st.markdown("**Action Plan:**")

                for act in s.get("actions", []):
                    st.write(f"- {act}")

                st.markdown("**Advantages (Pros):**")

                for pr in s.get("pros", []):
                    st.write(f"- {pr}")

            with c2:
                st.markdown("**Risks & Disadvantages (Cons):**")

                for cn in s.get("cons", []):
                    st.write(f"- {cn}")

                st.caption(
                    f"Measured Baseline Revenue: "
                    f"{format_currency(s['actual_baseline_measurements'].get('total_revenue_observed'))} | "
                    f"Measured Margin: "
                    f"{format_pct(s['actual_baseline_measurements'].get('profit_margin_observed_pct'))}"
                )

                st.caption(
                    s.get("estimated_projections_note", "")
                )

# ---------------------------------------------------------------------------
# 10. FINAL BUSINESS REPORT
# ---------------------------------------------------------------------------
def render_final_report() -> None:
    st.title("Final Business Diagnostic Report & Verification")
    ctx = _require_context()
    if ctx is None:
        return

    ver = ctx.verification_results or {}
    verdict = ver.get("verdict", "UNKNOWN")
    if verdict == "APPROVED":
        st.success(f"**Verification Agent Verdict: APPROVED** ({ver.get('passed_count')}/{ver.get('total_checks')} checks passed)")
    elif verdict == "APPROVED_WITH_WARNINGS":
        st.warning(f"**Verification Agent Verdict: APPROVED WITH WARNINGS** ({ver.get('passed_count')}/{ver.get('total_checks')} checks passed)")
    else:
        st.error(f"**Verification Agent Verdict: {verdict}** — Review flagged issues below before acting.")

    st.subheader("Verification Audit Checklist")
    if ver.get("checks"):
        st.dataframe(pd.DataFrame(ver["checks"]), width="stretch", hide_index=True)

    st.subheader("Download Reports (PDF & CSV)")
    d1, d2, d3, d4, d5 = st.columns(5)

    pdf_bytes = generate_pdf_report(ctx)
    d1.download_button(
        "Download PDF Report",
        data=pdf_bytes,
        file_name=f"BDIAG_Report_{ctx.dataset_name}.pdf",
        mime="application/pdf",
        type="primary",
        width="stretch",
    )
    d2.download_button(
        "Summary CSV",
        data=export_executive_summary_csv(ctx),
        file_name=f"BDIAG_Summary_{ctx.dataset_name}.csv",
        mime="text/csv",
        width="stretch",
    )
    d3.download_button(
        "KPIs CSV",
        data=export_kpis_csv(ctx),
        file_name=f"BDIAG_KPIs_{ctx.dataset_name}.csv",
        mime="text/csv",
        width="stretch",
    )
    d4.download_button(
        "Problems CSV",
        data=export_problems_csv(ctx),
        file_name=f"BDIAG_Problems_{ctx.dataset_name}.csv",
        mime="text/csv",
        width="stretch",
    )
    d5.download_button(
        "Strategies CSV",
        data=export_strategies_csv(ctx),
        file_name=f"BDIAG_Strategies_{ctx.dataset_name}.csv",
        mime="text/csv",
        width="stretch",
    )

    st.download_button(
        "Download Cleaned & Feature-Engineered Dataset (CSV)",
        data=export_cleaned_dataset_csv(ctx),
        file_name=f"BDIAG_Cleaned_{ctx.dataset_name}.csv",
        mime="text/csv",
    )

    st.subheader("15-Section Executive Report Preview")
    rec = ctx.recommended_strategy or {}
    st.markdown(
        f"""
        - **1. Business Domain:** {ctx.business_domain}
        - **2. Dataset:** {ctx.dataset_name} ({len(ctx.cleaned_df):,} rows) {'`[SYNTHETIC DEMO]`' if ctx.is_synthetic_demo else ''}
        - **3. Data Quality Score:** {(ctx.eda_results.get('quality') or {}).get('quality_score', 'N/A')}/100
        - **4. Detected Problems:** {len(ctx.detected_problems)}
        - **5. Strategies Evaluated:** {len(ctx.evaluated_strategies)}
        - **6. Recommended Priority:** {rec.get('title', 'N/A')} (Score: {rec.get('overall_score', 'N/A')}/10)
        - **7. Verification Status:** {verdict}
        """
    )
