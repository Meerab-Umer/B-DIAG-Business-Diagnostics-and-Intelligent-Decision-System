"""Tests for Regression, Classification, Clustering, Forecasting, and Anomaly Detection."""

from __future__ import annotations

from analysis.data_loader import load_dataset
from analysis.feature_engineering import engineer_business_features
from analysis.historical_analysis import run_historical_analysis
from analysis.preprocessing import clean_dataset
from data.generate_sample_data import generate_synthetic_retail_dataset
from models.anomaly_detection import run_anomaly_detection
from models.classification import run_classification_suite
from models.clustering import run_clustering_suite
from models.forecasting import run_forecasting_suite
from models.regression import predict_regression_scenario, run_regression_suite


def test_ml_suite_on_synthetic_dataset(tmp_path) -> None:
    sample_file = tmp_path / "ml_demo.csv"
    generate_synthetic_retail_dataset(str(sample_file), seed=42)
    loaded = load_dataset(str(sample_file))
    cleaned, _ = clean_dataset(loaded.raw_df, loaded.suggested_mapping)
    feat_df, _ = engineer_business_features(cleaned, loaded.suggested_mapping)
    hist = run_historical_analysis(feat_df, loaded.suggested_mapping)

    # 1. Regression (verify leakage prevention)
    reg = run_regression_suite(feat_df, loaded.suggested_mapping, target_role="revenue")
    assert reg["available"] is True
    assert reg["best_metrics"]["r2"] > 0.5
    assert "Profit" in reg["excluded_leakage_columns"]
    pred = predict_regression_scenario(reg, {"Quantity": 3, "Unit_Price": 150.0})
    assert pred["lower_95"] <= pred["predicted_value"] <= pred["upper_95"]

    # 2. Classification (customer churn)
    clf = run_classification_suite(feat_df, loaded.suggested_mapping)
    assert clf["available"] is True
    assert 0.0 <= clf["best_metrics"]["accuracy"] <= 1.0

    # 3. Clustering (RFM)
    clu = run_clustering_suite(feat_df, loaded.suggested_mapping)
    assert clu["available"] is True
    assert clu["mode"] == "customer_rfm"
    assert clu["optimal_k"] >= 2

    # 4. Forecasting
    fc = run_forecasting_suite(hist["monthly_series"], metric="revenue", horizon=4)
    assert fc["available"] is True
    assert len(fc["forecast_series"]) == 4

    # 5. Anomaly Detection
    anom = run_anomaly_detection(feat_df, loaded.suggested_mapping, hist["monthly_series"])
    assert anom["available"] is True
    assert anom["isolation_forest"]["anomalies_detected"] > 0
