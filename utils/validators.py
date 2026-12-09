"""Input validation utilities for uploaded files, DataFrames, and column mappings."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json"}
DEFAULT_MAX_FILE_MB = 50


@dataclass
class ValidationResult:
    """Structured result for file or dataset validation."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_uploaded_file(
    filename: str,
    file_size_bytes: int | None = None,
    max_mb: int = DEFAULT_MAX_FILE_MB,
) -> ValidationResult:
    """Validate uploaded filename extension and size without executing file content."""
    errors: list[str] = []
    warnings: list[str] = []

    if not filename or not isinstance(filename, str):
        errors.append("Filename is missing or invalid.")
        return ValidationResult(is_valid=False, errors=errors)

    safe_name = os.path.basename(filename.strip())
    _, ext = os.path.splitext(safe_name.lower())

    if ext not in ALLOWED_EXTENSIONS:
        errors.append(
            f"Unsupported file format '{ext or 'unknown'}'. "
            f"Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )

    if file_size_bytes is not None:
        if file_size_bytes <= 0:
            errors.append("Uploaded file is empty (0 bytes).")
        elif file_size_bytes > max_mb * 1024 * 1024:
            errors.append(
                f"File size ({file_size_bytes / (1024 * 1024):.1f} MB) exceeds "
                f"maximum allowed limit of {max_mb} MB."
            )
        elif file_size_bytes > 20 * 1024 * 1024:
            warnings.append("Large dataset detected (>20 MB); sampling may be used for interactive plots.")

    return ValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings)


def validate_dataframe(df: pd.DataFrame, min_rows: int = 5, min_cols: int = 2) -> ValidationResult:
    """Validate that a parsed DataFrame has sufficient structure for diagnostics."""
    errors: list[str] = []
    warnings: list[str] = []

    if df is None or not isinstance(df, pd.DataFrame):
        return ValidationResult(is_valid=False, errors=["Dataset is not a valid table."])

    if df.empty:
        return ValidationResult(is_valid=False, errors=["Dataset contains zero rows."])

    if len(df) < min_rows:
        errors.append(
            f"Dataset has only {len(df)} row(s); at least {min_rows} rows are required for analysis."
        )

    if df.shape[1] < min_cols:
        errors.append(
            f"Dataset has only {df.shape[1]} column(s); at least {min_cols} columns are required."
        )

    if df.columns.duplicated().any():
        warnings.append("Duplicate column names detected; suffixes will be added automatically.")

    all_null_cols = [str(c) for c in df.columns if df[c].isna().all()]
    if all_null_cols:
        warnings.append(f"Columns with 100% missing values: {', '.join(all_null_cols[:5])}.")

    return ValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings)


def validate_column_mapping(
    df: pd.DataFrame, mapping: dict[str, str | None]
) -> ValidationResult:
    """Validate that mapped column names actually exist in the DataFrame."""
    errors: list[str] = []
    warnings: list[str] = []

    if df is None or df.empty:
        return ValidationResult(is_valid=False, errors=["Cannot validate mapping against empty DataFrame."])

    available_cols = set(df.columns.astype(str))
    for role, col_name in mapping.items():
        if col_name and str(col_name) not in available_cols:
            errors.append(f"Mapped column '{col_name}' for role '{role}' does not exist in dataset.")

    if not mapping.get("revenue") and not mapping.get("expense") and not mapping.get("quantity"):
        warnings.append(
            "No primary financial or volume column (Revenue, Expense, or Quantity) is mapped. "
            "Business diagnostics will be limited to general EDA."
        )

    if not mapping.get("date"):
        warnings.append(
            "No Date column is mapped. Historical period comparisons and forecasting will be skipped."
        )

    return ValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings)


def sanitize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of DataFrame with stripped, unique string column names."""
    copy_df = df.copy()
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for raw_col in copy_df.columns:
        base = str(raw_col).strip() or "unnamed_col"
        if base in seen:
            seen[base] += 1
            new_cols.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 0
            new_cols.append(base)
    copy_df.columns = new_cols
    return copy_df
