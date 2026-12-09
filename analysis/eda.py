"""Exploratory Data Analysis (EDA) and business pattern discovery."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analysis.preprocessing import assess_data_quality
from analysis.statistics import (
    analyze_categorical_associations,
    compute_correlations,
    compute_numeric_summary,
)


def run_eda(
    df: pd.DataFrame, column_mapping: dict[str, str | None] | None = None
) -> dict[str, Any]:
    """Perform comprehensive EDA on the working DataFrame."""
    column_mapping = column_mapping or {}
    quality = assess_data_quality(df)

    # Column profile
    column_profile: list[dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        column_profile.append(
            {
                "column": str(col),
                "dtype": str(s.dtype),
                "non_null": int(s.notna().sum()),
                "missing": int(s.isna().sum()),
                "missing_pct": round(float(s.isna().mean() * 100.0), 2),
                "unique": int(s.nunique(dropna=True)),
                "sample_values": [str(v) for v in s.dropna().head(3).tolist()],
            }
        )

    numeric_summary = compute_numeric_summary(df)
    correlations = compute_correlations(df)

    # Outlier breakdown per numeric column
    outliers: dict[str, dict[str, Any]] = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        s = df[col].dropna()
        if len(s) < 8:
            continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (s < lower) | (s > upper)
        count = int(mask.sum())
        if count > 0:
            outliers[col] = {
                "count": count,
                "pct": round((count / len(s)) * 100.0, 2),
                "lower_bound": round(lower, 4),
                "upper_bound": round(upper, 4),
                "min_outlier": round(float(s[mask].min()), 4),
                "max_outlier": round(float(s[mask].max()), 4),
            }

    # Categorical distributions (top categories)
    categorical_distributions: dict[str, list[dict[str, Any]]] = {}
    rev_col = column_mapping.get("revenue")
    for role in ("product_category", "region", "product_id"):
        col = column_mapping.get(role)
        if col and col in df.columns:
            vc = df[col].astype(str).value_counts().head(10)
            dist_rows: list[dict[str, Any]] = []
            for k, cnt in vc.items():
                entry: dict[str, Any] = {
                    "value": k,
                    "count": int(cnt),
                    "share_pct": round((cnt / max(len(df), 1)) * 100.0, 2),
                }
                if rev_col and rev_col in df.columns and pd.api.types.is_numeric_dtype(df[rev_col]):
                    entry["total_revenue"] = round(
                        float(df.loc[df[col].astype(str) == k, rev_col].sum()), 2
                    )
                dist_rows.append(entry)
            categorical_distributions[col] = dist_rows

    # Categorical vs primary numeric target associations
    target_col = rev_col or column_mapping.get("profit") or column_mapping.get("expense")
    associations = analyze_categorical_associations(df, target_col=target_col)

    # Business patterns summary
    patterns: list[str] = []
    if correlations["significant_pairs"]:
        top_corr = correlations["significant_pairs"][0]
        patterns.append(
            f"Strongest numeric relationship: '{top_corr['feature_a']}' vs '{top_corr['feature_b']}' "
            f"(Pearson r = {top_corr['pearson_r']}, p = {top_corr['pearson_p']})."
        )
    if associations:
        top_assoc = associations[0]
        if top_assoc["significant"]:
            patterns.append(
                f"'{top_assoc['categorical_column']}' shows statistically significant variation in "
                f"'{top_assoc['target_column']}' (ANOVA F = {top_assoc['anova_f']}, p = {top_assoc['p_value']})."
            )
    if outliers:
        top_out_col = max(outliers, key=lambda k: outliers[k]["count"])
        patterns.append(
            f"Column '{top_out_col}' contains {outliers[top_out_col]['count']} IQR outlier(s) "
            f"({outliers[top_out_col]['pct']}% of records)."
        )

    date_col = column_mapping.get("date")
    date_span = None
    if date_col and date_col in df.columns and pd.api.types.is_datetime64_any_dtype(df[date_col]):
        valid_dates = df[date_col].dropna()
        if not valid_dates.empty:
            date_span = {
                "start": valid_dates.min().strftime("%Y-%m-%d"),
                "end": valid_dates.max().strftime("%Y-%m-%d"),
                "days": int((valid_dates.max() - valid_dates.min()).days),
            }

    return {
        "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "quality": quality,
        "date_span": date_span,
        "column_profile": column_profile,
        "numeric_summary": numeric_summary,
        "correlations": correlations,
        "outliers": outliers,
        "categorical_distributions": categorical_distributions,
        "categorical_associations": associations,
        "discovered_patterns": patterns,
    }
