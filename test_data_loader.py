"""Tests for schema-agnostic data ingestion (CSV, Excel, JSON), column detection, and multi-dataset inspection."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from analysis.data_loader import (
    inspect_multiple_datasets,
    load_dataset,
    merge_related_datasets,
)


def _sample_records() -> list[dict[str, object]]:
    return [
        {
            "Transaction_Date": "2026-01-05",
            "Total_Amount": 450.0,
            "COGS": 240.0,
            "Units": 3,
            "Department": "Electronics",
            "Client_ID": "C001",
            "Territory": "North",
        },
        {
            "Transaction_Date": "2026-01-12",
            "Total_Amount": 320.0,
            "COGS": 180.0,
            "Units": 2,
            "Department": "Apparel",
            "Client_ID": "C002",
            "Territory": "South",
        },
        {
            "Transaction_Date": "2026-02-04",
            "Total_Amount": 510.0,
            "COGS": 270.0,
            "Units": 4,
            "Department": "Electronics",
            "Client_ID": "C001",
            "Territory": "North",
        },
        {
            "Transaction_Date": "2026-02-18",
            "Total_Amount": 210.0,
            "COGS": 115.0,
            "Units": 2,
            "Department": "Apparel",
            "Client_ID": "C003",
            "Territory": "West",
        },
        {
            "Transaction_Date": "2026-03-03",
            "Total_Amount": 290.0,
            "COGS": 160.0,
            "Units": 2,
            "Department": "Home",
            "Client_ID": "C004",
            "Territory": "East",
        },
    ]


def test_load_csv_and_non_fixed_column_mapping(tmp_path: Path) -> None:
    df = pd.DataFrame(_sample_records())
    csv_path = tmp_path / "custom_sales.csv"
    df.to_csv(csv_path, index=False)

    loaded = load_dataset(str(csv_path))
    assert loaded.file_format == "CSV"
    assert len(loaded.raw_df) == 5
    assert loaded.suggested_mapping["date"] == "Transaction_Date"
    assert loaded.suggested_mapping["revenue"] == "Total_Amount"
    assert loaded.suggested_mapping["cost"] == "COGS"
    assert loaded.suggested_mapping["quantity"] == "Units"
    assert loaded.suggested_mapping["product_category"] == "Department"
    assert loaded.suggested_mapping["customer_id"] == "Client_ID"
    assert loaded.suggested_mapping["region"] == "Territory"


def test_load_excel_and_json(tmp_path: Path) -> None:
    df = pd.DataFrame(_sample_records())

    xlsx_path = tmp_path / "sales.xlsx"
    df.to_excel(xlsx_path, index=False)
    loaded_xl = load_dataset(str(xlsx_path))
    assert loaded_xl.file_format == "Excel"
    assert len(loaded_xl.raw_df) == 5

    json_path = tmp_path / "sales.json"
    json_path.write_text(json.dumps({"records": _sample_records()}), encoding="utf-8")
    loaded_js = load_dataset(str(json_path))
    assert loaded_js.file_format == "JSON"
    assert len(loaded_js.raw_df) == 5


def test_multi_dataset_inspection_related_vs_unrelated(tmp_path: Path) -> None:
    orders = pd.DataFrame(
        [
            {"Date": f"2026-01-0{i}", "Product_ID": f"P{i}", "Revenue": 100 * i}
            for i in range(1, 6)
        ]
    )
    products = pd.DataFrame(
        [
            {"Product_ID": f"P{i}", "Category": "CatA", "Stock": 20 * i}
            for i in range(1, 6)
        ]
    )
    unrelated = pd.DataFrame(
        [
            {"Employee_ID": f"E{i}", "Shift": "Morning", "Hours": 8}
            for i in range(1, 6)
        ]
    )

    p_ord = tmp_path / "orders.csv"
    p_prod = tmp_path / "products.csv"
    p_unr = tmp_path / "hr.csv"
    orders.to_csv(p_ord, index=False)
    products.to_csv(p_prod, index=False)
    unrelated.to_csv(p_unr, index=False)

    ds_map = {
        "orders": load_dataset(str(p_ord)),
        "products": load_dataset(str(p_prod)),
        "hr": load_dataset(str(p_unr)),
    }
    info = inspect_multiple_datasets(ds_map)
    pairs = {(p["left"], p["right"]): p for p in info["pairs"]}

    assert pairs[("orders", "products")]["is_related"] is True
    assert pairs[("orders", "hr")]["is_related"] is False

    merged = merge_related_datasets(
        ds_map["orders"].raw_df, ds_map["products"].raw_df, "Product_ID", "Product_ID", how="left"
    )
    assert "Stock" in merged.columns
    assert len(merged) == 5


def test_reject_invalid_extension(tmp_path: Path) -> None:
    bad_file = tmp_path / "script.py"
    bad_file.write_text("print('unsafe')", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_dataset(str(bad_file))
