"""Schema-agnostic data ingestion, column role detection, and multi-dataset inspection."""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from utils.helpers import normalize_column_name
from utils.validators import sanitize_column_names, validate_dataframe, validate_uploaded_file

SEMANTIC_ROLE_PATTERNS: dict[str, dict[str, Any]] = {
    "date": {
        "exact": {"date", "order_date", "transaction_date", "sale_date", "timestamp", "period", "month", "created_at", "invoice_date"},
        "partial": ["date", "time", "month", "day", "period", "created"],
        "kind": "date",
    },
    "revenue": {
        "exact": {"revenue", "sales", "total_sales", "total_amount", "net_sales", "gross_sales", "amount", "turnover", "income", "total_revenue"},
        "partial": ["revenue", "sales", "turnover", "gross_amount", "net_amount", "amount", "total_price"],
        "kind": "numeric",
    },
    "cost": {
        "exact": {"cost", "cogs", "unit_cost", "total_cost", "product_cost", "cost_of_goods"},
        "partial": ["cost", "cogs"],
        "kind": "numeric",
    },
    "expense": {
        "exact": {"expense", "expenses", "operating_expense", "opex", "marketing_spend", "overhead", "expenditure"},
        "partial": ["expense", "opex", "spend", "overhead", "expenditure"],
        "kind": "numeric",
    },
    "profit": {
        "exact": {"profit", "net_profit", "gross_profit", "margin_amount", "earnings", "ebitda"},
        "partial": ["profit", "earning", "net_income"],
        "kind": "numeric",
    },
    "quantity": {
        "exact": {"quantity", "qty", "units", "units_sold", "volume", "order_qty", "count"},
        "partial": ["qty", "quantity", "units", "volume"],
        "kind": "numeric",
    },
    "unit_price": {
        "exact": {"unit_price", "price", "selling_price", "item_price", "rate"},
        "partial": ["unit_price", "price", "rate"],
        "kind": "numeric",
    },
    "product_id": {
        "exact": {"product_id", "sku", "item_id", "product_code", "product", "product_name", "item_name"},
        "partial": ["product_id", "sku", "item_id", "product_code", "product_name", "product"],
        "kind": "any",
    },
    "product_category": {
        "exact": {"product_category", "category", "department", "segment", "product_line", "sub_category"},
        "partial": ["category", "department", "product_line", "segment"],
        "kind": "categorical",
    },
    "customer_id": {
        "exact": {"customer_id", "client_id", "cust_id", "user_id", "account_id", "customer_name", "customer"},
        "partial": ["customer", "client", "cust_id", "account_id", "buyer"],
        "kind": "any",
    },
    "region": {
        "exact": {"region", "area", "territory", "country", "state", "city", "location", "branch", "store"},
        "partial": ["region", "territory", "location", "country", "state", "city", "branch", "store"],
        "kind": "categorical",
    },
    "inventory": {
        "exact": {"inventory", "stock", "stock_level", "on_hand", "qty_on_hand", "inventory_level", "available_stock"},
        "partial": ["inventory", "stock", "on_hand"],
        "kind": "numeric",
    },
    "order_id": {
        "exact": {"order_id", "invoice_id", "transaction_id", "receipt_id", "tx_id"},
        "partial": ["order_id", "invoice", "transaction_id", "receipt"],
        "kind": "any",
    },
}


@dataclass
class LoadedDataset:
    """Container for a loaded dataset and ingestion metadata."""

    name: str
    filename: str
    file_format: str
    raw_df: pd.DataFrame
    suggested_mapping: dict[str, str | None]
    mapping_confidence: dict[str, str]
    mapping_candidates: dict[str, list[str]]
    column_types: dict[str, str]
    warnings: list[str] = field(default_factory=list)
    sheet_names: list[str] = field(default_factory=list)


def _read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Read CSV bytes across common encodings and delimiters."""
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
    last_err: Exception | None = None
    for enc in encodings:
        try:
            text = raw_bytes.decode(enc)
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
            if not df.empty or len(df.columns) > 0:
                return df
        except Exception as exc:  # pragma: no cover - fallback path
            last_err = exc
            try:
                text = raw_bytes.decode(enc)
                return pd.read_csv(io.StringIO(text))
            except Exception as inner_exc:
                last_err = inner_exc
    raise ValueError(f"Unable to parse CSV file: {last_err}")


def _read_json_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Read JSON records, columnar dicts, or JSON-lines safely."""
    text = raw_bytes.decode("utf-8-sig")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Try JSON Lines
        return pd.read_json(io.StringIO(text), lines=True)

    if isinstance(parsed, list):
        if parsed and isinstance(parsed[0], dict):
            return pd.json_normalize(parsed)
        return pd.DataFrame(parsed)

    if isinstance(parsed, dict):
        # Check common wrapper keys like {"data": [...]} or {"records": [...]}
        for key in ("data", "records", "rows", "items", "sales", "transactions"):
            if key in parsed and isinstance(parsed[key], list):
                return pd.json_normalize(parsed[key])
        if all(isinstance(v, list) for v in parsed.values()):
            return pd.DataFrame(parsed)
        return pd.json_normalize([parsed])

    raise ValueError("Unsupported JSON structure; expected a list of records or columnar object.")


def load_dataset(
    source: str | Any,
    filename: str | None = None,
    sheet_name: str | int = 0,
    max_mb: int = 50,
) -> LoadedDataset:
    """Load CSV, Excel (.xlsx/.xls), or JSON safely without executing uploaded code."""
    if isinstance(source, str):
        if not os.path.exists(source):
            raise FileNotFoundError(f"Dataset file not found: {source}")
        fname = filename or os.path.basename(source)
        file_size = os.path.getsize(source)
        with open(source, "rb") as f:
            raw_bytes = f.read()
    else:
        fname = filename or getattr(source, "name", "uploaded_dataset.csv")
        if hasattr(source, "getvalue"):
            raw_bytes = source.getvalue()
        elif hasattr(source, "read"):
            raw_bytes = source.read()
            if hasattr(source, "seek"):
                source.seek(0)
        else:
            raise TypeError("Unsupported data source type.")
        file_size = len(raw_bytes)

    file_val = validate_uploaded_file(fname, file_size_bytes=file_size, max_mb=max_mb)
    if not file_val.is_valid:
        raise ValueError("; ".join(file_val.errors))

    _, ext = os.path.splitext(fname.lower())
    warnings = list(file_val.warnings)
    sheet_names: list[str] = []

    if ext == ".csv":
        df = _read_csv_bytes(raw_bytes)
        file_format = "CSV"
    elif ext in {".xlsx", ".xls"}:
        engine = "openpyxl" if ext == ".xlsx" else "xlrd"
        excel_buffer = io.BytesIO(raw_bytes)
        xl = pd.ExcelFile(excel_buffer, engine=engine)
        sheet_names = [str(s) for s in xl.sheet_names]
        df = xl.parse(sheet_name=sheet_name)
        file_format = "Excel"
        if len(sheet_names) > 1:
            warnings.append(
                f"Workbook has {len(sheet_names)} sheets ({', '.join(sheet_names[:5])}); "
                f"loaded sheet '{sheet_names[sheet_name] if isinstance(sheet_name, int) else sheet_name}'."
            )
    elif ext == ".json":
        df = _read_json_bytes(raw_bytes)
        file_format = "JSON"
    else:
        raise ValueError(f"Unsupported extension: {ext}")

    df = sanitize_column_names(df)
    df_val = validate_dataframe(df)
    if not df_val.is_valid:
        raise ValueError("; ".join(df_val.errors))
    warnings.extend(df_val.warnings)

    col_types = detect_column_types(df)
    mapping, confidence, candidates = auto_detect_columns(df, col_types)

    return LoadedDataset(
        name=os.path.splitext(os.path.basename(fname))[0],
        filename=os.path.basename(fname),
        file_format=file_format,
        raw_df=df,
        suggested_mapping=mapping,
        mapping_confidence=confidence,
        mapping_candidates=candidates,
        column_types=col_types,
        warnings=warnings,
        sheet_names=sheet_names,
    )


def _is_parseable_date_series(series: pd.Series) -> bool:
    """Check whether an object/string series represents valid dates."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series):
        return False
    sample = series.dropna().astype(str).head(40)
    if sample.empty:
        return False
    # Reject purely numeric strings unless clearly YYYY-MM-DD / YYYYMMDD
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    valid_ratio = float(parsed.notna().mean())
    return valid_ratio >= 0.8


def _is_numeric_like_series(series: pd.Series) -> bool:
    """Check whether a series is numeric or currency/comma-formatted numbers."""
    if pd.api.types.is_numeric_dtype(series):
        return True
    sample = series.dropna().astype(str).head(40)
    if sample.empty:
        return False
    cleaned = sample.str.replace(r"[\$,\s%]", "", regex=True)
    numeric = pd.to_numeric(cleaned, errors="coerce")
    return float(numeric.notna().mean()) >= 0.85


def detect_column_types(df: pd.DataFrame) -> dict[str, str]:
    """Classify each column into datetime, numeric, categorical, identifier, or text."""
    col_types: dict[str, str] = {}
    n_rows = max(len(df), 1)
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            col_types[col] = "categorical"
        elif pd.api.types.is_datetime64_any_dtype(series) or _is_parseable_date_series(series):
            col_types[col] = "datetime"
        elif _is_numeric_like_series(series):
            col_types[col] = "numeric"
        else:
            nunique = series.nunique(dropna=True)
            norm = normalize_column_name(col)
            if ("id" in norm or "sku" in norm or "code" in norm) and nunique / n_rows > 0.3:
                col_types[col] = "identifier"
            elif nunique <= max(30, int(0.15 * n_rows)):
                col_types[col] = "categorical"
            else:
                col_types[col] = "text"
    return col_types


def auto_detect_columns(
    df: pd.DataFrame, col_types: dict[str, str] | None = None
) -> tuple[dict[str, str | None], dict[str, str], dict[str, list[str]]]:
    """Infer semantic business roles for columns via global best-score matching."""
    if col_types is None:
        col_types = detect_column_types(df)

    norm_map = {col: normalize_column_name(col) for col in df.columns}
    all_pairs: list[tuple[int, str, str]] = []
    candidates_by_role: dict[str, list[tuple[int, str]]] = {role: [] for role in SEMANTIC_ROLE_PATTERNS}

    for role, rules in SEMANTIC_ROLE_PATTERNS.items():
        expected_kind = rules["kind"]
        for col in df.columns:
            norm = norm_map[col]
            ctype = col_types.get(col, "text")
            kw_score = 0

            if norm in rules["exact"]:
                kw_score = 100
            else:
                for kw in rules["partial"]:
                    if kw in norm:
                        kw_score = 55
                        break

            # Only score columns that actually matched a keyword for this semantic role
            if kw_score == 0:
                continue

            score = kw_score
            if expected_kind == "date":
                score += 35 if ctype == "datetime" else -40
            elif expected_kind == "numeric":
                score += 25 if ctype == "numeric" else -50
            elif expected_kind == "categorical":
                score += 15 if ctype in ("categorical", "text") else -30

            if score > 0:
                candidates_by_role[role].append((score, col))
                all_pairs.append((score, role, col))

    # Global descending greedy assignment so strong exact matches always win over weak partial matches
    all_pairs.sort(key=lambda x: x[0], reverse=True)
    assigned_roles: set[str] = set()
    assigned_cols: set[str] = set()
    mapping: dict[str, str | None] = {role: None for role in SEMANTIC_ROLE_PATTERNS}
    confidence: dict[str, str] = {role: "none" for role in SEMANTIC_ROLE_PATTERNS}

    for score, role, col in all_pairs:
        if role in assigned_roles or col in assigned_cols:
            continue
        assigned_roles.add(role)
        assigned_cols.add(col)
        mapping[role] = col
        if score >= 110:
            confidence[role] = "high"
        elif score >= 65:
            confidence[role] = "medium"
        else:
            confidence[role] = "low"

    candidates: dict[str, list[str]] = {}
    for role, scored_list in candidates_by_role.items():
        scored_list.sort(key=lambda x: x[0], reverse=True)
        candidates[role] = [col for _, col in scored_list]

    # Fallback date detection purely by datetime dtype if no date keyword matched
    if mapping["date"] is None:
        dt_cols = [c for c, t in col_types.items() if t == "datetime" and c not in assigned_cols]
        if dt_cols:
            mapping["date"] = dt_cols[0]
            confidence["date"] = "medium"
            candidates["date"] = dt_cols

    return mapping, confidence, candidates


def inspect_multiple_datasets(datasets: dict[str, LoadedDataset]) -> dict[str, Any]:
    """Inspect multiple uploaded datasets for structural relationships before any merge."""
    if len(datasets) < 2:
        return {"dataset_count": len(datasets), "pairs": [], "summary": "Single dataset loaded."}

    names = list(datasets.keys())
    summaries: dict[str, Any] = {}
    for name, ds in datasets.items():
        date_col = ds.suggested_mapping.get("date")
        date_range = None
        if date_col and date_col in ds.raw_df.columns:
            parsed = pd.to_datetime(ds.raw_df[date_col], errors="coerce").dropna()
            if not parsed.empty:
                date_range = {
                    "min": parsed.min().strftime("%Y-%m-%d"),
                    "max": parsed.max().strftime("%Y-%m-%d"),
                }
        summaries[name] = {
            "rows": int(len(ds.raw_df)),
            "cols": int(ds.raw_df.shape[1]),
            "columns": list(ds.raw_df.columns),
            "date_range": date_range,
        }

    pairs: list[dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            left_name, right_name = names[i], names[j]
            df_l = datasets[left_name].raw_df
            df_r = datasets[right_name].raw_df

            norm_l = {normalize_column_name(c): c for c in df_l.columns}
            norm_r = {normalize_column_name(c): c for c in df_r.columns}
            common_norm = sorted(set(norm_l).intersection(set(norm_r)))

            key_candidates: list[dict[str, Any]] = []
            for nk in common_norm:
                cl, cr = norm_l[nk], norm_r[nk]
                vals_l = set(df_l[cl].dropna().astype(str).unique())
                vals_r = set(df_r[cr].dropna().astype(str).unique())
                if not vals_l or not vals_r:
                    overlap = 0.0
                else:
                    overlap = len(vals_l & vals_r) / max(min(len(vals_l), len(vals_r)), 1)
                key_candidates.append(
                    {
                        "left_column": cl,
                        "right_column": cr,
                        "overlap_ratio": round(overlap, 3),
                    }
                )

            best_overlap = max((k["overlap_ratio"] for k in key_candidates), default=0.0)
            is_related = len(common_norm) > 0 and best_overlap >= 0.25
            recommendation = (
                f"Related via common key(s); safe manual join possible (max key overlap {best_overlap:.0%})."
                if is_related
                else "Datasets appear structurally unrelated or have <25% key overlap; keep separate to avoid invalid merges."
            )
            pairs.append(
                {
                    "left": left_name,
                    "right": right_name,
                    "common_columns": [(norm_l[k], norm_r[k]) for k in common_norm],
                    "key_candidates": key_candidates,
                    "is_related": is_related,
                    "recommendation": recommendation,
                }
            )

    return {
        "dataset_count": len(datasets),
        "datasets": summaries,
        "pairs": pairs,
    }


def merge_related_datasets(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_key: str,
    right_key: str,
    how: str = "left",
) -> pd.DataFrame:
    """Explicitly merge two user-confirmed related datasets on chosen keys."""
    if left_key not in left_df.columns or right_key not in right_df.columns:
        raise ValueError("Selected join keys must exist in both datasets.")
    if how not in {"left", "inner", "outer"}:
        raise ValueError("Join type must be 'left', 'inner', or 'outer'.")

    l_copy = left_df.copy()
    r_copy = right_df.copy()
    l_copy[left_key] = l_copy[left_key].astype(str)
    r_copy[right_key] = r_copy[right_key].astype(str)
    merged = pd.merge(
        l_copy,
        r_copy,
        left_on=left_key,
        right_on=right_key,
        how=how,
        suffixes=("", "_joined"),
    )
    return sanitize_column_names(merged)
