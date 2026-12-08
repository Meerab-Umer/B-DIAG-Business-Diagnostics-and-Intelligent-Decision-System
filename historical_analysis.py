"""Historical business performance analysis, period comparisons, KPIs, and decline onset detection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analysis.statistics import compare_two_periods_statistically, compute_trend_slope
from utils.helpers import pct_change, safe_divide


def _resolve_col(df: pd.DataFrame, mapping: dict[str, str | None], role: str) -> str | None:
    col = mapping.get(role)
    return col if (col and col in df.columns) else None


def compute_business_kpis(
    df: pd.DataFrame, mapping: dict[str, str | None]
) -> dict[str, Any]:
    """Compute core business KPIs from available mapped columns."""
    rev_col = _resolve_col(df, mapping, "revenue")
    cost_col = _resolve_col(df, mapping, "cost")
    exp_col = _resolve_col(df, mapping, "expense")
    profit_col = _resolve_col(df, mapping, "profit")
    qty_col = _resolve_col(df, mapping, "quantity")
    price_col = _resolve_col(df, mapping, "unit_price")
    cust_col = _resolve_col(df, mapping, "customer_id")
    inv_col = _resolve_col(df, mapping, "inventory")
    order_col = _resolve_col(df, mapping, "order_id")

    total_records = int(len(df))
    order_count = int(df[order_col].nunique()) if order_col else total_records

    total_revenue = float(df[rev_col].sum()) if rev_col else None
    total_cost = float(df[cost_col].sum()) if cost_col else None
    total_expense = float(df[exp_col].sum()) if exp_col else None

    if profit_col:
        total_profit = float(df[profit_col].sum())
    elif total_revenue is not None and (total_cost is not None or total_expense is not None):
        total_profit = total_revenue - (total_cost or 0.0) - (total_expense or 0.0)
    else:
        total_profit = None

    profit_margin_pct = (
        round(safe_divide(total_profit, total_revenue) * 100.0, 2)
        if (total_profit is not None and total_revenue is not None and total_revenue != 0)
        else None
    )

    total_units = float(df[qty_col].sum()) if qty_col else None
    avg_order_value = (
        round(safe_divide(total_revenue, order_count), 2)
        if total_revenue is not None
        else None
    )
    avg_unit_price = (
        round(float(df[price_col].mean()), 2)
        if price_col
        else (
            round(safe_divide(total_revenue, total_units), 2)
            if (total_revenue is not None and total_units)
            else None
        )
    )

    unique_customers = int(df[cust_col].nunique()) if cust_col else None
    repeat_customer_rate = None
    avg_purchase_freq = None
    if cust_col:
        cust_counts = df.groupby(cust_col).size()
        repeat_count = int((cust_counts > 1).sum())
        repeat_customer_rate = round(safe_divide(repeat_count, len(cust_counts)) * 100.0, 2)
        avg_purchase_freq = round(float(cust_counts.mean()), 2)

    avg_inventory = round(float(df[inv_col].mean()), 2) if inv_col else None
    inventory_turnover = None
    if inv_col and avg_inventory and avg_inventory > 0:
        basis = total_cost if total_cost is not None else total_units
        if basis is not None:
            inventory_turnover = round(safe_divide(basis, avg_inventory), 2)

    return {
        "total_records": total_records,
        "order_count": order_count,
        "total_revenue": round(total_revenue, 2) if total_revenue is not None else None,
        "total_cost": round(total_cost, 2) if total_cost is not None else None,
        "total_expense": round(total_expense, 2) if total_expense is not None else None,
        "total_profit": round(total_profit, 2) if total_profit is not None else None,
        "profit_margin_pct": profit_margin_pct,
        "total_units": round(total_units, 2) if total_units is not None else None,
        "avg_order_value": avg_order_value,
        "avg_unit_price": avg_unit_price,
        "unique_customers": unique_customers,
        "repeat_customer_rate_pct": repeat_customer_rate,
        "avg_purchase_frequency": avg_purchase_freq,
        "avg_inventory": avg_inventory,
        "inventory_turnover": inventory_turnover,
    }


def _aggregate_time_series(
    df: pd.DataFrame, mapping: dict[str, str | None], freq: str = "ME"
) -> pd.DataFrame:
    """Aggregate transactional records into chronological periods."""
    date_col = _resolve_col(df, mapping, "date")
    if not date_col:
        return pd.DataFrame()

    temp = df.copy()
    temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")
    temp = temp.dropna(subset=[date_col]).sort_values(date_col)
    if temp.empty:
        return pd.DataFrame()

    temp["__period"] = temp[date_col].dt.to_period("M" if freq == "ME" else "W").dt.to_timestamp()

    agg_dict: dict[str, Any] = {date_col: "count"}
    rename_map: dict[str, str] = {date_col: "order_count"}

    for role in ("revenue", "cost", "expense", "profit", "quantity"):
        col = _resolve_col(temp, mapping, role)
        if col and pd.api.types.is_numeric_dtype(temp[col]):
            agg_dict[col] = "sum"
            rename_map[col] = role

    inv_col = _resolve_col(temp, mapping, "inventory")
    if inv_col and pd.api.types.is_numeric_dtype(temp[inv_col]):
        agg_dict[inv_col] = "mean"
        rename_map[inv_col] = "avg_inventory"

    price_col = _resolve_col(temp, mapping, "unit_price")
    if price_col and pd.api.types.is_numeric_dtype(temp[price_col]):
        agg_dict[price_col] = "mean"
        rename_map[price_col] = "avg_unit_price"

    cust_col = _resolve_col(temp, mapping, "customer_id")
    if cust_col:
        agg_dict[cust_col] = "nunique"
        rename_map[cust_col] = "active_customers"

    grouped = temp.groupby("__period", as_index=False).agg(agg_dict).rename(columns=rename_map)
    grouped = grouped.rename(columns={"__period": "period"}).sort_values("period").reset_index(drop=True)

    # Derived period metrics
    if "revenue" in grouped.columns:
        if "profit" not in grouped.columns and ("cost" in grouped.columns or "expense" in grouped.columns):
            grouped["profit"] = (
                grouped["revenue"]
                - grouped.get("cost", 0.0)
                - grouped.get("expense", 0.0)
            )
        grouped["aov"] = grouped.apply(
            lambda r: round(safe_divide(r["revenue"], r["order_count"]), 2), axis=1
        )
        grouped["revenue_mom_pct"] = grouped["revenue"].pct_change().mul(100.0).round(2)

    if "profit" in grouped.columns and "revenue" in grouped.columns:
        grouped["profit_margin_pct"] = grouped.apply(
            lambda r: round(safe_divide(r["profit"], r["revenue"]) * 100.0, 2), axis=1
        )

    return grouped


def _detect_decline_onset(ts: pd.DataFrame, metric_col: str = "revenue") -> dict[str, Any] | None:
    """Identify when a sustained performance decline began relative to earlier baseline."""
    if ts.empty or metric_col not in ts.columns or len(ts) < 4:
        return None

    values = ts[metric_col].astype(float).values
    periods = ts["period"].dt.strftime("%Y-%m-%d").tolist()

    # Use first half (or up to peak) as initial baseline
    split_idx = max(2, len(values) // 2)
    baseline_mean = float(np.mean(values[:split_idx]))
    if baseline_mean <= 0:
        return None

    # Find first point after initial period where metric drops >=12% below baseline and stays below
    onset_idx = None
    for idx in range(2, len(values)):
        drop_pct = pct_change(values[idx], baseline_mean)
        if drop_pct <= -12.0:
            # Verify persistence across remaining periods (or at least 2 consecutive periods)
            remaining_mean = float(np.mean(values[idx:]))
            if pct_change(remaining_mean, baseline_mean) <= -10.0:
                onset_idx = idx
                break

    if onset_idx is None:
        return None

    pre_mean = float(np.mean(values[:onset_idx]))
    post_mean = float(np.mean(values[onset_idx:]))
    return {
        "metric": metric_col,
        "onset_period": periods[onset_idx],
        "onset_index": int(onset_idx),
        "pre_onset_avg": round(pre_mean, 2),
        "post_onset_avg": round(post_mean, 2),
        "change_pct": round(pct_change(post_mean, pre_mean), 2),
        "pre_periods_count": int(onset_idx),
        "post_periods_count": int(len(values) - onset_idx),
    }


def _breakdown_dimension(
    df: pd.DataFrame,
    dim_col: str,
    date_col: str,
    split_date: pd.Timestamp,
    mapping: dict[str, str | None],
) -> list[dict[str, Any]]:
    """Compare baseline vs recent period across a categorical dimension (e.g., category, region)."""
    rev_col = _resolve_col(df, mapping, "revenue")
    profit_col = _resolve_col(df, mapping, "profit")
    qty_col = _resolve_col(df, mapping, "quantity")
    inv_col = _resolve_col(df, mapping, "inventory")

    before_df = df[df[date_col] < split_date]
    after_df = df[df[date_col] >= split_date]
    if before_df.empty or after_df.empty:
        return []

    # Normalize to monthly run-rate so unequal period durations are fairly compared!
    months_before = max((before_df[date_col].max() - before_df[date_col].min()).days / 30.44, 1.0)
    months_after = max((after_df[date_col].max() - after_df[date_col].min()).days / 30.44, 1.0)

    categories = sorted(set(df[dim_col].dropna().astype(str).unique()))[:25]
    rows: list[dict[str, Any]] = []
    for cat in categories:
        b_sub = before_df[before_df[dim_col].astype(str) == cat]
        a_sub = after_df[after_df[dim_col].astype(str) == cat]

        entry: dict[str, Any] = {
            "dimension": dim_col,
            "segment": cat,
            "baseline_orders_per_month": round(len(b_sub) / months_before, 2),
            "recent_orders_per_month": round(len(a_sub) / months_after, 2),
        }
        if rev_col:
            b_rev_rate = float(b_sub[rev_col].sum()) / months_before
            a_rev_rate = float(a_sub[rev_col].sum()) / months_after
            entry["baseline_monthly_revenue"] = round(b_rev_rate, 2)
            entry["recent_monthly_revenue"] = round(a_rev_rate, 2)
            entry["revenue_change_pct"] = round(pct_change(a_rev_rate, b_rev_rate), 2)
            entry["revenue_delta_per_month"] = round(a_rev_rate - b_rev_rate, 2)
        if profit_col:
            b_prof_rate = float(b_sub[profit_col].sum()) / months_before
            a_prof_rate = float(a_sub[profit_col].sum()) / months_after
            entry["profit_change_pct"] = round(pct_change(a_prof_rate, b_prof_rate), 2)
        if qty_col:
            b_qty_rate = float(b_sub[qty_col].sum()) / months_before
            a_qty_rate = float(a_sub[qty_col].sum()) / months_after
            entry["quantity_change_pct"] = round(pct_change(a_qty_rate, b_qty_rate), 2)
        if inv_col:
            entry["baseline_avg_inventory"] = round(float(b_sub[inv_col].mean()), 2) if not b_sub.empty else None
            entry["recent_avg_inventory"] = round(float(a_sub[inv_col].mean()), 2) if not a_sub.empty else None

        rows.append(entry)

    if rev_col:
        rows.sort(key=lambda x: x.get("revenue_delta_per_month", 0.0))
    return rows


def _analyze_customer_behavior(
    df: pd.DataFrame, date_col: str | None, split_date: pd.Timestamp | None, mapping: dict[str, str | None]
) -> dict[str, Any]:
    """Analyze customer retention, churn, purchase frequency, and cohort shift."""
    cust_col = _resolve_col(df, mapping, "customer_id")
    rev_col = _resolve_col(df, mapping, "revenue")
    if not cust_col:
        return {"available": False, "reason": "No Customer ID column mapped."}

    cust_summary = df.groupby(cust_col).agg(orders=(cust_col, "count"))
    if rev_col:
        cust_summary["total_spend"] = df.groupby(cust_col)[rev_col].sum()

    result: dict[str, Any] = {
        "available": True,
        "total_unique_customers": int(len(cust_summary)),
        "repeat_customers": int((cust_summary["orders"] > 1).sum()),
        "one_time_customers": int((cust_summary["orders"] == 1).sum()),
        "repeat_rate_pct": round(safe_divide((cust_summary["orders"] > 1).sum(), len(cust_summary)) * 100.0, 2),
        "avg_orders_per_customer": round(float(cust_summary["orders"].mean()), 2),
    }

    if date_col and split_date is not None:
        before_custs = set(df.loc[df[date_col] < split_date, cust_col].dropna().astype(str))
        after_custs = set(df.loc[df[date_col] >= split_date, cust_col].dropna().astype(str))
        retained = before_custs & after_custs
        churned = before_custs - after_custs
        new_custs = after_custs - before_custs

        result.update(
            {
                "baseline_active_customers": int(len(before_custs)),
                "recent_active_customers": int(len(after_custs)),
                "retained_customers": int(len(retained)),
                "churned_customers": int(len(churned)),
                "new_customers": int(len(new_custs)),
                "retention_rate_pct": round(safe_divide(len(retained), len(before_custs)) * 100.0, 2),
                "churn_rate_pct": round(safe_divide(len(churned), len(before_custs)) * 100.0, 2),
                "active_customer_change_pct": round(pct_change(len(after_custs), len(before_custs)), 2),
            }
        )

    return result


def _analyze_inventory_health(
    df: pd.DataFrame, mapping: dict[str, str | None], date_col: str | None = None, split_date: pd.Timestamp | None = None
) -> dict[str, Any]:
    """Identify stockout risks and overstocking across products or categories."""
    inv_col = _resolve_col(df, mapping, "inventory")
    if not inv_col:
        return {"available": False, "reason": "No Inventory column mapped."}

    qty_col = _resolve_col(df, mapping, "quantity")
    prod_col = _resolve_col(df, mapping, "product_id") or _resolve_col(df, mapping, "product_category")
    recent_df = df[df[date_col] >= split_date] if (date_col and split_date is not None) else df
    if recent_df.empty:
        recent_df = df

    inv_series = recent_df[inv_col].dropna()
    low_stock_rows = int((inv_series <= 5).sum())
    zero_stock_rows = int((inv_series <= 0).sum())

    item_health: list[dict[str, Any]] = []
    if prod_col:
        grp = recent_df.groupby(prod_col).agg(
            avg_inventory=(inv_col, "mean"),
            min_inventory=(inv_col, "min"),
            max_inventory=(inv_col, "max"),
            records=(inv_col, "count"),
        )
        if qty_col:
            grp["total_qty_sold"] = recent_df.groupby(prod_col)[qty_col].sum()
        else:
            grp["total_qty_sold"] = grp["records"]

        median_inv = float(grp["avg_inventory"].median()) if not grp.empty else 0.0
        for item, row in grp.iterrows():
            avg_inv = float(row["avg_inventory"])
            sold = float(row["total_qty_sold"])
            inv_to_sales = safe_divide(avg_inv, max(sold / max(row["records"], 1), 0.1))
            status = "Healthy"
            if avg_inv <= 10 or row["min_inventory"] <= 2:
                status = "Stockout Risk"
            elif avg_inv > max(median_inv * 2.2, 60) and inv_to_sales > 12:
                status = "Overstocked"
            item_health.append(
                {
                    "item": str(item),
                    "avg_inventory": round(avg_inv, 2),
                    "min_inventory": round(float(row["min_inventory"]), 2),
                    "total_qty_sold": round(sold, 2),
                    "inventory_status": status,
                }
            )

    stockout_items = [x for x in item_health if x["inventory_status"] == "Stockout Risk"]
    overstock_items = [x for x in item_health if x["inventory_status"] == "Overstocked"]

    return {
        "available": True,
        "overall_avg_inventory": round(float(inv_series.mean()), 2) if not inv_series.empty else 0.0,
        "zero_stock_records": zero_stock_rows,
        "low_stock_records": low_stock_rows,
        "low_stock_pct": round(safe_divide(low_stock_rows, len(inv_series)) * 100.0, 2),
        "stockout_risk_items": stockout_items[:15],
        "overstocked_items": overstock_items[:15],
        "item_health": item_health[:25],
    }


def run_historical_analysis(
    df: pd.DataFrame, mapping: dict[str, str | None]
) -> dict[str, Any]:
    """Run complete historical comparison, KPI calculation, decomposition, and segment analysis."""
    kpis = compute_business_kpis(df, mapping)
    date_col = _resolve_col(df, mapping, "date")

    if not date_col or not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        return {
            "has_time_series": False,
            "missing_requirements": ["Valid Date column required for historical trend and period comparisons."],
            "kpis": kpis,
            "monthly_series": [],
            "period_comparison": None,
            "decline_onset": None,
            "statistical_tests": [],
            "segment_breakdowns": {},
            "customer_analysis": _analyze_customer_behavior(df, None, None, mapping),
            "inventory_analysis": _analyze_inventory_health(df, mapping),
        }

    valid_df = df.dropna(subset=[date_col]).sort_values(date_col).copy()
    span_days = int((valid_df[date_col].max() - valid_df[date_col].min()).days)
    freq = "ME" if span_days >= 60 else "W"
    ts = _aggregate_time_series(valid_df, mapping, freq=freq)

    # Determine optimal comparison split:
    # Check if there is a clear decline onset; otherwise compare last ~33% of periods vs earlier baseline
    onset_info = _detect_decline_onset(ts, metric_col="revenue") if "revenue" in ts.columns else None

    split_date: pd.Timestamp | None = None
    period_comparison: dict[str, Any] | None = None
    stat_tests: list[dict[str, Any]] = []

    if len(ts) >= 4:
        if onset_info and 2 <= onset_info["onset_index"] <= len(ts) - 1:
            split_idx = onset_info["onset_index"]
        else:
            split_idx = max(2, int(len(ts) * 0.65))
            if split_idx >= len(ts):
                split_idx = len(ts) - 1

        split_date = pd.Timestamp(ts.loc[split_idx, "period"])
        before_ts = ts.iloc[:split_idx]
        after_ts = ts.iloc[split_idx:]

        before_df = valid_df[valid_df[date_col] < split_date]
        after_df = valid_df[valid_df[date_col] >= split_date]

        metrics_cmp: dict[str, Any] = {}
        for col in ("revenue", "cost", "expense", "profit", "quantity", "order_count", "aov", "active_customers", "profit_margin_pct"):
            if col in ts.columns:
                b_avg = float(before_ts[col].mean())
                a_avg = float(after_ts[col].mean())
                metrics_cmp[col] = {
                    "baseline_period_avg": round(b_avg, 2),
                    "recent_period_avg": round(a_avg, 2),
                    "change_pct": round(pct_change(a_avg, b_avg), 2),
                }

        # Run statistical significance tests on monthly/period series & transaction records
        for role in ("revenue", "cost", "expense", "profit", "quantity", "unit_price"):
            col_name = _resolve_col(valid_df, mapping, role)
            if col_name and col_name in valid_df.columns:
                stat_tests.append(
                    compare_two_periods_statistically(before_df[col_name], after_df[col_name], label=f"Transaction {role}")
                )
        if "revenue" in ts.columns:
            stat_tests.append(
                compare_two_periods_statistically(before_ts["revenue"], after_ts["revenue"], label="Period Revenue")
            )

        period_comparison = {
            "frequency": "Monthly" if freq == "ME" else "Weekly",
            "baseline_start": before_ts["period"].min().strftime("%Y-%m-%d"),
            "baseline_end": before_ts["period"].max().strftime("%Y-%m-%d"),
            "recent_start": after_ts["period"].min().strftime("%Y-%m-%d"),
            "recent_end": after_ts["period"].max().strftime("%Y-%m-%d"),
            "baseline_periods": int(len(before_ts)),
            "recent_periods": int(len(after_ts)),
            "metrics": metrics_cmp,
            "revenue_trend": compute_trend_slope(ts["revenue"]) if "revenue" in ts.columns else None,
            "profit_trend": compute_trend_slope(ts["profit"]) if "profit" in ts.columns else None,
        }

    segment_breakdowns: dict[str, list[dict[str, Any]]] = {}
    if split_date is not None:
        for role in ("product_category", "region", "product_id"):
            dim_col = _resolve_col(valid_df, mapping, role)
            if dim_col:
                segment_breakdowns[role] = _breakdown_dimension(
                    valid_df, dim_col, date_col, split_date, mapping
                )

    customer_analysis = _analyze_customer_behavior(valid_df, date_col, split_date, mapping)
    inventory_analysis = _analyze_inventory_health(valid_df, mapping, date_col, split_date)

    # Convert timestamp to ISO strings for clean JSON/UI consumption
    ts_records = ts.copy()
    ts_records["period"] = ts_records["period"].dt.strftime("%Y-%m-%d")

    return {
        "has_time_series": True,
        "span_days": span_days,
        "kpis": kpis,
        "monthly_series": ts_records.to_dict(orient="records"),
        "period_comparison": period_comparison,
        "decline_onset": onset_info,
        "statistical_tests": stat_tests,
        "segment_breakdowns": segment_breakdowns,
        "customer_analysis": customer_analysis,
        "inventory_analysis": inventory_analysis,
    }
