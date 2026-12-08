"""Non-destructive data cleaning, type coercion, and data quality scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class CleaningReport:
    """Audit trail of transformations applied to a working copy of the dataset."""

    original_rows: int
    cleaned_rows: int
    original_cols: int
    cleaned_cols: int
    duplicates_removed: int
    missing_cells_before: int
    missing_cells_after: int
    missing_filled_by_column: dict[str, int] = field(default_factory=dict)
    outliers_flagged_by_column: dict[str, int] = field(default_factory=dict)
    parsed_date_columns: list[str] = field(default_factory=list)
    parsed_numeric_columns: list[str] = field(default_factory=list)
    quality_score: float = 100.0
    notes: list[str] = field(default_factory=list)


def assess_data_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Compute a transparent 0-100 data quality score on the raw or cleaned DataFrame."""
    total_cells = max(int(df.shape[0] * df.shape[1]), 1)
    missing_cells = int(df.isna().sum().sum())
    missing_pct = (missing_cells / total_cells) * 100.0
    duplicate_rows = int(df.duplicated().sum())
    dup_pct = (duplicate_rows / max(len(df), 1)) * 100.0

    # Check numeric IQR outliers
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    outlier_count = 0
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 8:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outlier_count += int(((series < lower) | (series > upper)).sum())

    outlier_pct = (outlier_count / max(len(df) * max(len(numeric_cols), 1), 1)) * 100.0
    score = max(0.0, min(100.0, 100.0 - missing_pct * 1.5 - dup_pct * 1.2 - outlier_pct * 0.5))

    return {
        "quality_score": round(score, 1),
        "missing_cells": missing_cells,
        "missing_pct": round(missing_pct, 2),
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": round(dup_pct, 2),
        "outlier_cells": outlier_count,
        "outlier_pct": round(outlier_pct, 2),
    }


def clean_dataset(
    raw_df: pd.DataFrame,
    column_mapping: dict[str, str | None] | None = None,
    remove_duplicates: bool = True,
    impute_missing: bool = True,
    cap_outliers: bool = False,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean a working copy of raw_df while keeping raw_df completely untouched."""
    working_df = raw_df.copy(deep=True)
    column_mapping = column_mapping or {}

    original_rows, original_cols = working_df.shape
    missing_before = int(working_df.isna().sum().sum())
    notes: list[str] = []
    parsed_date_cols: list[str] = []
    parsed_num_cols: list[str] = []

    # 1. Parse mapped date column (and any obvious date columns)
    date_col = column_mapping.get("date")
    if date_col and date_col in working_df.columns:
        if not pd.api.types.is_datetime64_any_dtype(working_df[date_col]):
            converted = pd.to_datetime(working_df[date_col], errors="coerce", format="mixed")
            if converted.notna().sum() >= max(1, int(0.5 * len(working_df))):
                working_df[date_col] = converted
                parsed_date_cols.append(date_col)
                bad_dates = int(converted.isna().sum())
                if bad_dates > 0:
                    notes.append(f"Coerced {bad_dates} unparseable value(s) in '{date_col}' to NaT.")

    # 2. Parse numeric mapped columns stored as formatted strings (e.g., "$1,250.00")
    numeric_roles = {"revenue", "cost", "expense", "profit", "quantity", "unit_price", "inventory"}
    for role in numeric_roles:
        col = column_mapping.get(role)
        if col and col in working_df.columns and not pd.api.types.is_numeric_dtype(working_df[col]):
            cleaned_str = (
                working_df[col]
                .astype(str)
                .str.replace(r"[\$,\s%]", "", regex=True)
                .replace({"nan": np.nan, "None": np.nan, "": np.nan})
            )
            num_series = pd.to_numeric(cleaned_str, errors="coerce")
            if num_series.notna().sum() >= max(1, int(0.5 * len(working_df))):
                working_df[col] = num_series
                parsed_num_cols.append(col)

    # 3. Remove exact duplicates on working copy if requested
    duplicates_removed = 0
    if remove_duplicates:
        dup_count = int(working_df.duplicated().sum())
        if dup_count > 0:
            working_df = working_df.drop_duplicates().reset_index(drop=True)
            duplicates_removed = dup_count
            notes.append(f"Removed {dup_count} exact duplicate row(s) from working copy.")

    # 4. Handle missing values
    missing_filled: dict[str, int] = {}
    if impute_missing:
        for col in working_df.columns:
            n_miss = int(working_df[col].isna().sum())
            if n_miss == 0:
                continue
            if col == date_col:
                # Drop rows missing the primary date rather than fabricating dates
                before_len = len(working_df)
                working_df = working_df.dropna(subset=[col]).reset_index(drop=True)
                dropped = before_len - len(working_df)
                if dropped > 0:
                    notes.append(f"Dropped {dropped} row(s) missing valid timestamp in '{col}'.")
                continue
            if pd.api.types.is_numeric_dtype(working_df[col]):
                median_val = working_df[col].median()
                fill_val = 0.0 if pd.isna(median_val) else float(median_val)
                working_df[col] = working_df[col].fillna(fill_val)
                missing_filled[col] = n_miss
            elif pd.api.types.is_datetime64_any_dtype(working_df[col]):
                continue
            else:
                mode_series = working_df[col].mode(dropna=True)
                fill_str = str(mode_series.iloc[0]) if not mode_series.empty else "Unknown"
                working_df[col] = working_df[col].fillna(fill_str)
                missing_filled[col] = n_miss

        if missing_filled:
            notes.append(
                f"Imputed missing values across {len(missing_filled)} column(s) "
                f"(median for numeric, mode/'Unknown' for categorical)."
            )

    # 5. Flag (and optionally winsorize/cap) numeric IQR outliers
    outliers_flagged: dict[str, int] = {}
    for col in working_df.select_dtypes(include=[np.number]).columns:
        series = working_df[col]
        if len(series) < 8:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (series < lower) | (series > upper)
        count = int(mask.sum())
        if count > 0:
            outliers_flagged[col] = count
            if cap_outliers:
                working_df[col] = series.clip(lower=lower, upper=upper)

    if outliers_flagged and cap_outliers:
        notes.append("Capped extreme IQR outliers on numeric columns in working copy.")

    # Sort chronologically if date column is present
    if date_col and date_col in working_df.columns and pd.api.types.is_datetime64_any_dtype(working_df[date_col]):
        working_df = working_df.sort_values(date_col).reset_index(drop=True)

    missing_after = int(working_df.isna().sum().sum())
    quality_info = assess_data_quality(raw_df)

    report = CleaningReport(
        original_rows=original_rows,
        cleaned_rows=int(len(working_df)),
        original_cols=original_cols,
        cleaned_cols=int(working_df.shape[1]),
        duplicates_removed=duplicates_removed,
        missing_cells_before=missing_before,
        missing_cells_after=missing_after,
        missing_filled_by_column=missing_filled,
        outliers_flagged_by_column=outliers_flagged,
        parsed_date_columns=parsed_date_cols,
        parsed_numeric_columns=parsed_num_cols,
        quality_score=quality_info["quality_score"],
        notes=notes,
    )
    return working_df, report
