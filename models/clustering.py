"""K-Means clustering for customer (RFM) and product/record segmentation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def _label_rfm_cluster(row: dict[str, Any], medians: dict[str, float]) -> str:
    """Assign intuitive business label to a customer RFM cluster centroid."""
    high_spend = row.get("monetary", 0) >= medians.get("monetary", 0)
    high_freq = row.get("frequency", 0) >= medians.get("frequency", 0)
    low_recency = row.get("recency_days", 999) <= medians.get("recency_days", 999)

    if high_spend and high_freq and low_recency:
        return "Champions / High-Value Loyal"
    if high_spend and not low_recency:
        return "At-Risk High-Value Customers"
    if low_recency and not high_spend:
        return "Recent / Growth Potential"
    if not low_recency and not high_freq:
        return "Dormant / Churned Segment"
    return "Core Mid-Tier Customers"


def run_clustering_suite(
    df: pd.DataFrame, mapping: dict[str, str | None]
) -> dict[str, Any]:
    """Perform K-Means segmentation with automatic silhouette-based k selection."""
    cust_col = mapping.get("customer_id")
    rev_col = mapping.get("revenue")
    date_col = mapping.get("date")
    qty_col = mapping.get("quantity")

    mode = "record"
    cluster_features: list[str] = []

    if cust_col and cust_col in df.columns and rev_col and rev_col in df.columns and df[cust_col].nunique() >= 15:
        mode = "customer_rfm"
        rfm = df.groupby(cust_col).agg(
            frequency=(cust_col, "count"),
            monetary=(rev_col, "sum"),
        )
        if qty_col and qty_col in df.columns:
            rfm["avg_units"] = df.groupby(cust_col)[qty_col].mean()
        if date_col and date_col in df.columns and pd.api.types.is_datetime64_any_dtype(df[date_col]):
            max_date = df[date_col].max()
            last_dates = df.groupby(cust_col)[date_col].max()
            rfm["recency_days"] = (max_date - last_dates).dt.days.astype(float)
        entity_df = rfm.dropna().reset_index()
        cluster_features = [c for c in entity_df.columns if c != cust_col]
    else:
        num_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if not str(c).startswith("eng_") and df[c].nunique() > 3
        ][:6]
        if len(num_cols) < 2 or len(df) < 15:
            return {
                "available": False,
                "reason": "Insufficient numeric features or rows (minimum 15 rows and 2 numeric features) for clustering.",
            }
        entity_df = df[num_cols].dropna().copy()
        cluster_features = num_cols

    if len(entity_df) < 15:
        return {
            "available": False,
            "reason": f"Only {len(entity_df)} valid entities available; at least 15 needed for K-Means.",
        }

    X = entity_df[cluster_features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    max_k = min(5, len(entity_df) - 1)
    if max_k < 2:
        return {"available": False, "reason": "Too few entities for clustering."}

    best_k = 2
    best_sil = -1.0
    best_labels = None
    k_scores: list[dict[str, Any]] = []

    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        if len(set(labels)) < 2:
            continue
        sil = float(silhouette_score(X_scaled, labels))
        k_scores.append({"k": k, "silhouette_score": round(sil, 4), "inertia": round(float(km.inertia_), 2)})
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_labels = labels

    if best_labels is None:
        return {"available": False, "reason": "Unable to form distinct clusters."}

    entity_df = entity_df.copy()
    entity_df["cluster_id"] = best_labels

    medians = {col: float(entity_df[col].median()) for col in cluster_features}
    profiles: list[dict[str, Any]] = []
    used_labels: dict[str, int] = {}

    for cid in sorted(entity_df["cluster_id"].unique()):
        sub = entity_df[entity_df["cluster_id"] == cid]
        centroid = {col: round(float(sub[col].mean()), 2) for col in cluster_features}
        if mode == "customer_rfm":
            base_label = _label_rfm_cluster(centroid, medians)
        else:
            base_label = f"Segment {cid + 1}"

        if base_label in used_labels:
            used_labels[base_label] += 1
            label = f"{base_label} ({used_labels[base_label]})"
        else:
            used_labels[base_label] = 1
            label = base_label

        profiles.append(
            {
                "cluster_id": int(cid),
                "label": label,
                "size": int(len(sub)),
                "share_pct": round((len(sub) / len(entity_df)) * 100.0, 2),
                "centroids": centroid,
            }
        )

    # Compact sample points for 2D scatter visualization
    viz_cols = cluster_features[:2]
    sample_viz = entity_df[viz_cols + ["cluster_id"]].head(400).to_dict(orient="records")

    return {
        "available": True,
        "mode": mode,
        "entity_count": int(len(entity_df)),
        "features_used": cluster_features,
        "optimal_k": int(best_k),
        "silhouette_score": round(best_sil, 4),
        "k_evaluation": k_scores,
        "cluster_profiles": profiles,
        "viz_columns": viz_cols,
        "sample_points": sample_viz,
    }
