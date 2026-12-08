"""Automated business feature engineering with formula transparency and importance."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from utils.helpers import safe_divide


def engineer_business_features(
    df: pd.DataFrame, mapping: dict[str, str | None]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate meaningful business features when required source columns exist."""
    feat_df = df.copy()
    created_features: list[dict[str, Any]] = []

    date_col = mapping.get("date")
    rev_col = mapping.get("revenue")
    cost_col = mapping.get("cost")
    exp_col = mapping.get("expense")
    profit_col = mapping.get("profit")
    qty_col = mapping.get("quantity")
    price_col = mapping.get("unit_price")
    cust_col = mapping.get("customer_id")
    inv_col = mapping.get("inventory")

    def _has(col: str | None) -> bool:
        return bool(col and col in feat_df.columns)

    # 1. Computed Profit (if missing but Revenue & Cost/Expense present)
    if not _has(profit_col) and _has(rev_col) and (_has(cost_col) or _has(exp_col)):
        cost_vals = feat_df[cost_col] if _has(cost_col) else 0.0
        exp_vals = feat_df[exp_col] if _has(exp_col) else 0.0
        feat_df["eng_profit"] = feat_df[rev_col] - cost_vals - exp_vals
        created_features.append(
            {
                "name": "eng_profit",
                "label": "Derived Profit",
                "formula": "Revenue - Cost - Expense",
                "mean": round(float(feat_df["eng_profit"].mean()), 2),
            }
        )
        effective_profit_col = "eng_profit"
    else:
        effective_profit_col = profit_col if _has(profit_col) else None

    # 2. Profit Margin (%)
    if effective_profit_col and _has(rev_col):
        feat_df["eng_profit_margin_pct"] = feat_df.apply(
            lambda r: safe_divide(r[effective_profit_col], r[rev_col]) * 100.0, axis=1
        )
        created_features.append(
            {
                "name": "eng_profit_margin_pct",
                "label": "Profit Margin (%)",
                "formula": "(Profit / Revenue) * 100",
                "mean": round(float(feat_df["eng_profit_margin_pct"].mean()), 2),
            }
        )

    # 3. Revenue per Unit / Effective Unit Price
    if _has(rev_col) and _has(qty_col):
        feat_df["eng_revenue_per_unit"] = feat_df.apply(
            lambda r: safe_divide(r[rev_col], r[qty_col]), axis=1
        )
        created_features.append(
            {
                "name": "eng_revenue_per_unit",
                "label": "Revenue per Unit",
                "formula": "Revenue / Quantity",
                "mean": round(float(feat_df["eng_revenue_per_unit"].mean()), 2),
            }
        )

    # 4. Cost-to-Revenue Ratio
    if (_has(cost_col) or _has(exp_col)) and _has(rev_col):
        total_out = (feat_df[cost_col] if _has(cost_col) else 0.0) + (
            feat_df[exp_col] if _has(exp_col) else 0.0
        )
        feat_df["eng_cost_ratio_pct"] = [
            safe_divide(c, r) * 100.0 for c, r in zip(total_out, feat_df[rev_col])
        ]
        created_features.append(
            {
                "name": "eng_cost_ratio_pct",
                "label": "Cost-to-Revenue Ratio (%)",
                "formula": "((Cost + Expense) / Revenue) * 100",
                "mean": round(float(feat_df["eng_cost_ratio_pct"].mean()), 2),
            }
        )

    # 5. Inventory Turnover Ratio (record-level proxy)
    if _has(qty_col) and _has(inv_col):
        feat_df["eng_inventory_turnover_proxy"] = feat_df.apply(
            lambda r: safe_divide(r[qty_col], max(float(r[inv_col]), 1.0)), axis=1
        )
        created_features.append(
            {
                "name": "eng_inventory_turnover_proxy",
                "label": "Inventory Turnover Proxy",
                "formula": "Quantity / max(Inventory, 1)",
                "mean": round(float(feat_df["eng_inventory_turnover_proxy"].mean()), 4),
            }
        )

    # 6. Temporal & Rolling features
    if _has(date_col) and pd.api.types.is_datetime64_any_dtype(feat_df[date_col]):
        feat_df = feat_df.sort_values(date_col).reset_index(drop=True)
        feat_df["eng_month"] = feat_df[date_col].dt.month
        feat_df["eng_day_of_week"] = feat_df[date_col].dt.dayofweek
        feat_df["eng_quarter"] = feat_df[date_col].dt.quarter
        created_features.extend(
            [
                {"name": "eng_month", "label": "Calendar Month", "formula": "Date.month", "mean": round(float(feat_df["eng_month"].mean()), 2)},
                {"name": "eng_day_of_week", "label": "Day of Week", "formula": "Date.dayofweek (0=Mon)", "mean": round(float(feat_df["eng_day_of_week"].mean()), 2)},
            ]
        )

        if _has(rev_col):
            feat_df["eng_rolling_10tx_revenue"] = (
                feat_df[rev_col].rolling(window=min(10, len(feat_df)), min_periods=1).mean()
            )
            created_features.append(
                {
                    "name": "eng_rolling_10tx_revenue",
                    "label": "Rolling 10-Transaction Revenue Avg",
                    "formula": "RollingMean(Revenue, window=10)",
                    "mean": round(float(feat_df["eng_rolling_10tx_revenue"].mean()), 2),
                }
            )

            # Monthly revenue & MoM growth mapped back to transactions
            ym = feat_df[date_col].dt.to_period("M")
            monthly_rev = feat_df.groupby(ym)[rev_col].sum()
            monthly_growth = monthly_rev.pct_change().mul(100.0).fillna(0.0)
            feat_df["eng_monthly_revenue_total"] = ym.map(monthly_rev).astype(float)
            feat_df["eng_monthly_sales_growth_pct"] = ym.map(monthly_growth).astype(float)
            created_features.extend(
                [
                    {
                        "name": "eng_monthly_revenue_total",
                        "label": "Monthly Revenue Total",
                        "formula": "Sum(Revenue) grouped by Year-Month",
                        "mean": round(float(feat_df["eng_monthly_revenue_total"].mean()), 2),
                    },
                    {
                        "name": "eng_monthly_sales_growth_pct",
                        "label": "Monthly Sales Growth (%)",
                        "formula": "MoM % change in Monthly Revenue",
                        "mean": round(float(feat_df["eng_monthly_sales_growth_pct"].mean()), 2),
                    },
                ]
            )

    # 7. Customer Purchase Frequency & Lifetime Spend
    if _has(cust_col):
        cust_freq = feat_df.groupby(cust_col)[cust_col].transform("count")
        feat_df["eng_customer_purchase_frequency"] = cust_freq.astype(float)
        created_features.append(
            {
                "name": "eng_customer_purchase_frequency",
                "label": "Customer Purchase Frequency",
                "formula": "Total orders per Customer_ID",
                "mean": round(float(feat_df["eng_customer_purchase_frequency"].mean()), 2),
            }
        )
        if _has(rev_col):
            cust_aov = feat_df.groupby(cust_col)[rev_col].transform("mean")
            feat_df["eng_customer_avg_order_value"] = cust_aov.astype(float)
            created_features.append(
                {
                    "name": "eng_customer_avg_order_value",
                    "label": "Customer Average Order Value",
                    "formula": "Mean(Revenue) per Customer_ID",
                    "mean": round(float(feat_df["eng_customer_avg_order_value"].mean()), 2),
                }
            )

    # 8. Feature importance relative to primary target (Revenue or Profit) using Mutual Information
    importance_rows: list[dict[str, Any]] = []
    target_col = rev_col if _has(rev_col) else (effective_profit_col if effective_profit_col else None)
    if target_col and len(feat_df) >= 20:
        eng_cols = [
            f["name"]
            for f in created_features
            if f["name"] in feat_df.columns
            and f["name"] not in {"eng_monthly_revenue_total", "eng_rolling_10tx_revenue"}
            and pd.api.types.is_numeric_dtype(feat_df[f["name"]])
        ]
        if eng_cols:
            X = feat_df[eng_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            y = pd.to_numeric(feat_df[target_col], errors="coerce").fillna(0.0)
            if y.nunique() > 3:
                try:
                    mi = mutual_info_regression(X, y, random_state=42)
                    for fname, score in zip(eng_cols, mi):
                        importance_rows.append(
                            {"feature": fname, "mutual_info_score": round(float(score), 4)}
                        )
                    importance_rows.sort(key=lambda x: x["mutual_info_score"], reverse=True)
                except Exception:
                    pass

    return feat_df, {
        "feature_count": len(created_features),
        "features": created_features,
        "importance_target": target_col,
        "feature_importance": importance_rows,
    }
