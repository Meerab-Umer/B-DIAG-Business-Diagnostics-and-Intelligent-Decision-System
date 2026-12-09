"""Shared utility helpers for B-DIAG."""

from __future__ import annotations

import json
import math
import re
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers, returning default when denominator is zero or NaN."""
    if denominator is None or numerator is None:
        return default
    try:
        num = float(numerator)
        den = float(denominator)
        if den == 0.0 or math.isnan(num) or math.isnan(den) or math.isinf(den):
            return default
        result = num / den
        return default if (math.isnan(result) or math.isinf(result)) else result
    except (TypeError, ValueError):
        return default


def pct_change(current: float, previous: float, default: float = 0.0) -> float:
    """Compute percentage change ((current - previous) / abs(previous)) * 100."""
    if previous is None or current is None:
        return default
    try:
        prev = float(previous)
        curr = float(current)
        if prev == 0.0 or math.isnan(prev) or math.isnan(curr):
            return default
        return ((curr - prev) / abs(prev)) * 100.0
    except (TypeError, ValueError):
        return default


def format_currency(value: float | int | None, symbol: str = "$") -> str:
    """Format numeric value cleanly as currency."""
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "N/A"
    val = float(value)
    if abs(val) >= 1_000_000:
        return f"{symbol}{val / 1_000_000:,.2f}M"
    if abs(val) >= 1_000:
        return f"{symbol}{val:,.0f}"
    return f"{symbol}{val:,.2f}"


def format_pct(value: float | int | None, decimals: int = 1) -> str:
    """Format numeric value as percentage string."""
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "N/A"
    return f"{float(value):.{decimals}f}%"


def normalize_column_name(name: str) -> str:
    """Normalize a column name for fuzzy semantic matching."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower())
    return cleaned.strip("_")


def to_serializable(obj: Any) -> Any:
    """Recursively convert NumPy, Pandas, and datetime objects into JSON-safe Python primitives."""
    if obj is None:
        return None
    if isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.ndarray,)):
        return [to_serializable(item) for item in obj.tolist()]
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, pd.Series):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, pd.DataFrame):
        return [to_serializable(row) for row in obj.to_dict(orient="records")]
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_serializable(item) for item in obj]
    if pd.isna(obj):
        return None
    return str(obj)


def safe_json_dumps(obj: Any, indent: int | None = None) -> str:
    """Serialize any analysis structure safely to JSON."""
    return json.dumps(to_serializable(obj), indent=indent, ensure_ascii=False)


def truncate_text(text: str, max_len: int = 240) -> str:
    """Truncate long text cleanly with an ellipsis."""
    if not text:
        return ""
    text = str(text).strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."
