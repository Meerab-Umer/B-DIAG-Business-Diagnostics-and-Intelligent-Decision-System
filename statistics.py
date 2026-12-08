"""Statistical summaries, hypothesis tests, correlations, and trend inference."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from utils.helpers import pct_change, safe_divide


def compute_numeric_summary(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute descriptive statistics for every numeric column."""
    rows: list[dict[str, Any]] = []
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        mean_val = float(s.mean())
        std_val = float(s.std(ddof=1)) if len(s) > 1 else 0.0
        rows.append(
            {
                "column": col,
                "count": int(len(s)),
                "missing": int(df[col].isna().sum()),
                "mean": round(mean_val, 4),
                "median": round(float(s.median()), 4),
                "std": round(std_val, 4),
                "min": round(float(s.min()), 4),
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "max": round(float(s.max()), 4),
                "skew": round(float(s.skew()), 4) if len(s) > 2 else 0.0,
                "kurtosis": round(float(s.kurtosis()), 4) if len(s) > 3 else 0.0,
                "cv_pct": round(safe_divide(std_val, abs(mean_val)) * 100.0, 2),
            }
        )
    return rows


def compute_correlations(
    df: pd.DataFrame, max_cols: int = 12, threshold: float = 0.25
) -> dict[str, Any]:
    """Compute Pearson and Spearman correlation matrices plus significant pairs with p-values."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()[:max_cols]
    # Drop constant columns
    num_cols = [c for c in num_cols if df[c].dropna().nunique() > 1]
    if len(num_cols) < 2:
        return {"columns": num_cols, "pearson_matrix": {}, "significant_pairs": []}

    pearson_df = df[num_cols].corr(method="pearson").round(4)
    significant_pairs: list[dict[str, Any]] = []

    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            c1, c2 = num_cols[i], num_cols[j]
            valid = df[[c1, c2]].dropna()
            if len(valid) < 5 or valid[c1].nunique() < 2 or valid[c2].nunique() < 2:
                continue
            r_p, p_p = stats.pearsonr(valid[c1], valid[c2])
            r_s, p_s = stats.spearmanr(valid[c1], valid[c2])
            if abs(r_p) >= threshold or abs(r_s) >= threshold:
                strength = "strong" if abs(r_p) >= 0.7 else ("moderate" if abs(r_p) >= 0.4 else "weak")
                significant_pairs.append(
                    {
                        "feature_a": c1,
                        "feature_b": c2,
                        "pearson_r": round(float(r_p), 4),
                        "pearson_p": round(float(p_p), 6),
                        "spearman_r": round(float(r_s), 4),
                        "spearman_p": round(float(p_s), 6),
                        "strength": strength,
                        "direction": "positive" if r_p >= 0 else "negative",
                        "statistically_significant": bool(p_p < 0.05),
                    }
                )

    significant_pairs.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)
    return {
        "columns": num_cols,
        "pearson_matrix": pearson_df.to_dict(),
        "significant_pairs": significant_pairs,
    }


def compare_two_periods_statistically(
    before: pd.Series, after: pd.Series, label: str = "Metric"
) -> dict[str, Any]:
    """Run Welch's t-test, Mann-Whitney U test, and Cohen's d between two historical samples."""
    s1 = pd.to_numeric(before, errors="coerce").dropna()
    s2 = pd.to_numeric(after, errors="coerce").dropna()

    if len(s1) < 3 or len(s2) < 3:
        return {
            "metric": label,
            "sufficient_sample": False,
            "before_n": int(len(s1)),
            "after_n": int(len(s2)),
            "note": "Insufficient records (<3 per period) for statistical significance testing.",
        }

    mean_1, mean_2 = float(s1.mean()), float(s2.mean())
    sum_1, sum_2 = float(s1.sum()), float(s2.sum())
    t_stat, t_pval = stats.ttest_ind(s1, s2, equal_var=False)
    try:
        u_stat, u_pval = stats.mannwhitneyu(s1, s2, alternative="two-sided")
    except ValueError:
        u_stat, u_pval = 0.0, 1.0

    pooled_std = np.sqrt(((s1.std(ddof=1) ** 2) + (s2.std(ddof=1) ** 2)) / 2.0)
    cohens_d = safe_divide(mean_2 - mean_1, float(pooled_std), default=0.0)

    return {
        "metric": label,
        "sufficient_sample": True,
        "before_n": int(len(s1)),
        "after_n": int(len(s2)),
        "before_mean": round(mean_1, 4),
        "after_mean": round(mean_2, 4),
        "before_sum": round(sum_1, 2),
        "after_sum": round(sum_2, 2),
        "mean_change_pct": round(pct_change(mean_2, mean_1), 2),
        "sum_change_pct": round(pct_change(sum_2, sum_1), 2),
        "welch_t_stat": round(float(t_stat), 4),
        "welch_p_value": round(float(t_pval), 6),
        "mann_whitney_u": round(float(u_stat), 2),
        "mann_whitney_p_value": round(float(u_pval), 6),
        "cohens_d": round(float(cohens_d), 4),
        "statistically_significant": bool(t_pval < 0.05 or u_pval < 0.05),
    }


def analyze_categorical_associations(
    df: pd.DataFrame, target_col: str | None = None
) -> list[dict[str, Any]]:
    """Test association (ANOVA) between categorical columns and a numeric target."""
    if not target_col or target_col not in df.columns:
        return []
    if not pd.api.types.is_numeric_dtype(df[target_col]):
        return []

    results: list[dict[str, Any]] = []
    cat_cols = [
        c for c in df.columns
        if c != target_col and not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c])
    ]

    for col in cat_cols:
        nunique = df[col].nunique(dropna=True)
        if nunique < 2 or nunique > 25:
            continue
        groups = [
            grp[target_col].dropna().values
            for _, grp in df.groupby(col)
            if len(grp[target_col].dropna()) >= 2
        ]
        if len(groups) < 2:
            continue
        try:
            f_stat, p_val = stats.f_oneway(*groups)
            if np.isnan(f_stat) or np.isnan(p_val):
                continue
            results.append(
                {
                    "categorical_column": col,
                    "target_column": target_col,
                    "groups": int(len(groups)),
                    "anova_f": round(float(f_stat), 4),
                    "p_value": round(float(p_val), 6),
                    "significant": bool(p_val < 0.05),
                }
            )
        except Exception:
            continue

    results.sort(key=lambda x: x["p_value"])
    return results


def compute_trend_slope(values: pd.Series | list[float]) -> dict[str, Any]:
    """Fit linear trend over ordered period values using scipy.stats.linregress."""
    arr = np.asarray(pd.to_numeric(pd.Series(values), errors="coerce").dropna(), dtype=float)
    if len(arr) < 3 or np.all(arr == arr[0]):
        return {
            "sufficient_points": False,
            "slope": 0.0,
            "r_squared": 0.0,
            "p_value": 1.0,
            "direction": "flat",
        }
    x = np.arange(len(arr), dtype=float)
    res = stats.linregress(x, arr)
    direction = "increasing" if res.slope > 0 else ("decreasing" if res.slope < 0 else "flat")
    return {
        "sufficient_points": True,
        "points": int(len(arr)),
        "slope": round(float(res.slope), 4),
        "r_squared": round(float(res.rvalue ** 2), 4),
        "p_value": round(float(res.pvalue), 6),
        "direction": direction,
        "significant_trend": bool(res.pvalue < 0.05),
    }
