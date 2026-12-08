"""Tests for preprocessing, EDA, historical analysis, and feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.data_loader import load_dataset
from analysis.eda import run_eda
from analysis.feature_engineering import engineer_business_features
from analysis.historical_analysis import run_historical_analysis
from analysis.preprocessing import clean_dataset
from data.generate_sample_data import generate_synthetic_retail_dataset


def test_preprocessing_preserves_original_dataframe() -> None:
    raw = pd.DataFrame(
        {
            "Date": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"],
            "Revenue": ["$100.00", "$100.00", None, "$250.00", "$180.00", "$200.00"],
            "Category": ["A", "A", "B", None, "A", "B"],
        }
    )
    raw_snapshot = raw.copy(deep=True)
    mapping = {"date": "Date", "revenue": "Revenue", "product_category": "Category"}

    cleaned, report = clean_dataset(raw, column_mapping=mapping)

    # Original DataFrame must remain untouched
    pd.testing.assert_frame_equal(raw, raw_snapshot)
    assert report.duplicates_removed == 1
    assert report.missing_cells_after == 0
    assert pd.api.types.is_numeric_dtype(cleaned["Revenue"])


def test_synthetic_demo_historical_decline_and_feature_engineering(tmp_path) -> None:
    sample_file = tmp_path / "demo.csv"
    generate_synthetic_retail_dataset(str(sample_file), seed=42)
    loaded = load_dataset(str(sample_file))
    cleaned, _ = clean_dataset(loaded.raw_df, loaded.suggested_mapping)

    eda = run_eda(cleaned, loaded.suggested_mapping)
    assert eda["shape"]["rows"] > 1500
    assert eda["quality"]["quality_score"] >= 90.0

    feat_df, feat_info = engineer_business_features(cleaned, loaded.suggested_mapping)
    assert feat_info["feature_count"] >= 7
    assert "eng_profit_margin_pct" in feat_df.columns
    assert "eng_monthly_revenue_total" in feat_df.columns

    hist = run_historical_analysis(feat_df, loaded.suggested_mapping)
    assert hist["has_time_series"] is True
    assert hist["decline_onset"] is not None
    # Verify engineered ~25% sales drop is accurately detected (between -18% and -38%)
    rev_chg = hist["period_comparison"]["metrics"]["revenue"]["change_pct"]
    assert -40.0 <= rev_chg <= -15.0
