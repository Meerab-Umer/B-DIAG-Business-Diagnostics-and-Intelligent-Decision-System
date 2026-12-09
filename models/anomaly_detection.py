"""Statistical and Isolation Forest anomaly detection across time-series and transactions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def run_anomaly_detection(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
    monthly_series: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Detect statistical time-series anomalies and multivariate transaction anomalies."""
    ts_anomalies: list[dict[str, Any]] = []

    # 1. Time-series Z-score anomaly detection on monthly/weekly metrics
    if monthly_series and len(monthly_series) >= 5:
        ts_df = pd.DataFrame(monthly_series)
        for metric in ("revenue", "cost", "expense", "profit", "order_count"):
            if metric not in ts_df.columns:
                continue
            vals = pd.to_numeric(ts_df[metric], errors="coerce")
            mean_v = float(vals.mean())
            std_v = float(vals.std(ddof=1))
            if std_v <= 0:
                continue
            z_scores = (vals - mean_v) / std_v
            for idx, z in enumerate(z_scores):
                if abs(z) >= 1.75:
                    direction = "spike" if z > 0 else "drop"
                    ts_anomalies.append(
                        {
                            "period": str(ts_df.loc[idx, "period"]),
                            "metric": metric,
                            "value": round(float(vals.iloc[idx]), 2),
                            "baseline_mean": round(mean_v, 2),
                            "z_score": round(float(z), 2),
                            "type": f"Unusual {direction}",
                            "severity": "High" if abs(z) >= 2.3 else "Medium",
                        }
                    )

    # 2. Multivariate Isolation Forest on operational numeric features
    candidate_roles = ("revenue", "cost", "expense", "profit", "quantity", "unit_price", "inventory")
    iso_cols: list[str] = []
    for role in candidate_roles:
        col = mapping.get(role)
        if col and col in df.columns and pd.api.types.is_numeric_dtype(df[col]) and col not in iso_cols:
            if df[col].dropna().nunique() > 2:
                iso_cols.append(col)

    record_anomalies: list[dict[str, Any]] = []
    iso_summary: dict[str, Any] = {"available": False}

    if len(iso_cols) >= 2 and len(df) >= 25:
        work = df[iso_cols].dropna().copy()
        if len(work) >= 25:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(work.values)
            iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=1)
            preds = iso.fit_predict(X_scaled)
            scores = iso.decision_function(X_scaled)

            anomaly_idx = work.index[preds == -1]
            iso_summary = {
                "available": True,
                "features_used": iso_cols,
                "records_evaluated": int(len(work)),
                "anomalies_detected": int(len(anomaly_idx)),
                "anomaly_rate_pct": round((len(anomaly_idx) / len(work)) * 100.0, 2),
            }

            date_col = mapping.get("date")
            cat_col = mapping.get("product_category")
            # Order most extreme anomalies first
            anom_pairs = sorted(
                zip(anomaly_idx, scores[preds == -1]),
                key=lambda x: x[1],
            )[:15]

            medians = work.median()
            for idx, sc in anom_pairs:
                row_info: dict[str, Any] = {
                    "row_index": int(idx),
                    "anomaly_score": round(float(sc), 4),
                }
                if date_col and date_col in df.columns:
                    row_info["date"] = str(df.loc[idx, date_col])[:10]
                if cat_col and cat_col in df.columns:
                    row_info["category"] = str(df.loc[idx, cat_col])

                # Highlight the feature with largest relative deviation from median
                deviations = {}
                for c in iso_cols:
                    val = float(df.loc[idx, c])
                    med = float(medians[c])
                    row_info[c] = round(val, 2)
                    if med != 0:
                        deviations[c] = abs(val - med) / abs(med)
                if deviations:
                    top_dev_col = max(deviations, key=deviations.get)
                    row_info["primary_deviation"] = (
                        f"{top_dev_col}={row_info[top_dev_col]} (median {round(float(medians[top_dev_col]), 2)})"
                    )
                record_anomalies.append(row_info)

    return {
        "available": bool(ts_anomalies or iso_summary.get("available")),
        "time_series_anomalies": ts_anomalies,
        "isolation_forest": iso_summary,
        "anomalous_records": record_anomalies,
    }
