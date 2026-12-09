"""Classification modeling for customer churn risk or low-margin transaction risk."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from utils.helpers import safe_divide


def _build_customer_churn_frame(
    df: pd.DataFrame, mapping: dict[str, str | None]
) -> tuple[pd.DataFrame, str] | None:
    """Create a leak-free customer churn dataset from baseline behavior -> recent inactivity."""
    date_col = mapping.get("date")
    cust_col = mapping.get("customer_id")
    rev_col = mapping.get("revenue")
    qty_col = mapping.get("quantity")
    if not (date_col and cust_col and rev_col):
        return None
    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        return None

    valid = df.dropna(subset=[date_col, cust_col]).sort_values(date_col)
    if valid[cust_col].nunique() < 25:
        return None

    min_d, max_d = valid[date_col].min(), valid[date_col].max()
    if (max_d - min_d).days < 60:
        return None

    # Use first 65% of timeline to build baseline features, last 35% to observe churn outcome
    cutoff = min_d + pd.Timedelta(days=int((max_d - min_d).days * 0.65))
    early = valid[valid[date_col] < cutoff]
    late = valid[valid[date_col] >= cutoff]

    if early[cust_col].nunique() < 20 or late.empty:
        return None

    late_active = set(late[cust_col].astype(str).unique())

    grp = early.groupby(cust_col).agg(
        early_orders=(cust_col, "count"),
        early_total_spend=(rev_col, "sum"),
        early_avg_spend=(rev_col, "mean"),
        last_early_date=(date_col, "max"),
        first_early_date=(date_col, "min"),
    )
    if qty_col and qty_col in early.columns:
        grp["early_total_qty"] = early.groupby(cust_col)[qty_col].sum()

    grp["early_recency_days"] = (cutoff - grp["last_early_date"]).dt.days.astype(float)
    grp["early_tenure_days"] = (grp["last_early_date"] - grp["first_early_date"]).dt.days.astype(float)
    grp["early_spend_per_day"] = [
        safe_divide(s, max(t, 1.0)) for s, t in zip(grp["early_total_spend"], grp["early_tenure_days"])
    ]
    grp["churned"] = [0 if str(cid) in late_active else 1 for cid in grp.index]
    grp = grp.drop(columns=["last_early_date", "first_early_date"]).reset_index(drop=True)

    return grp, "Customer Churn Risk (active in baseline period, zero purchases in recent period)"


def _build_low_margin_frame(
    df: pd.DataFrame, mapping: dict[str, str | None]
) -> tuple[pd.DataFrame, str] | None:
    """Fallback binary classification target: bottom-quartile margin or negative profit risk."""
    rev_col = mapping.get("revenue")
    profit_col = mapping.get("profit")
    cost_col = mapping.get("cost")

    if not rev_col or rev_col not in df.columns:
        return None
    if profit_col and profit_col in df.columns:
        margin = df.apply(lambda r: safe_divide(r[profit_col], r[rev_col]), axis=1)
    elif cost_col and cost_col in df.columns:
        margin = df.apply(lambda r: safe_divide(r[rev_col] - r[cost_col], r[rev_col]), axis=1)
    else:
        return None

    threshold = float(margin.quantile(0.25))
    target = (margin <= threshold).astype(int)
    if target.nunique() < 2 or int(target.sum()) < 10:
        return None

    # Exclude profit/revenue/margin features to prevent target leakage
    excluded = {
        rev_col,
        profit_col,
        cost_col,
        mapping.get("date"),
        mapping.get("customer_id"),
        mapping.get("order_id"),
        "eng_profit",
        "eng_profit_margin_pct",
        "eng_cost_ratio_pct",
        "eng_revenue_per_unit",
        "eng_monthly_revenue_total",
        "eng_rolling_10tx_revenue",
    }
    keep_cols = [
        c for c in df.columns
        if c not in excluded
        and not pd.api.types.is_datetime64_any_dtype(df[c])
        and (pd.api.types.is_numeric_dtype(df[c]) or 2 <= df[c].nunique(dropna=True) <= 20)
    ]
    if not keep_cols:
        return None

    out = df[keep_cols].copy()
    out["low_margin_risk"] = target.values
    return out, f"Low-Margin Order Risk (profit margin <= {threshold * 100:.1f}%)"


def run_classification_suite(
    df: pd.DataFrame, mapping: dict[str, str | None]
) -> dict[str, Any]:
    """Train and compare Logistic Regression, Decision Tree, and Random Forest classifiers."""
    churn_attempt = _build_customer_churn_frame(df, mapping)
    if churn_attempt is not None:
        clf_df, task_desc = churn_attempt
        target_col = "churned"
    else:
        margin_attempt = _build_low_margin_frame(df, mapping)
        if margin_attempt is None:
            return {
                "available": False,
                "reason": "Insufficient Customer/Date or Margin structure to formulate a leak-free classification target.",
            }
        clf_df, task_desc = margin_attempt
        target_col = "low_margin_risk"

    class_counts = clf_df[target_col].value_counts().to_dict()
    if len(class_counts) < 2 or min(class_counts.values()) < 8 or len(clf_df) < 30:
        return {
            "available": False,
            "task": task_desc,
            "reason": f"Insufficient class balance or sample count ({len(clf_df)} rows, counts={class_counts}).",
        }

    features = [c for c in clf_df.columns if c != target_col]
    num_cols = [c for c in features if pd.api.types.is_numeric_dtype(clf_df[c])]
    cat_cols = [c for c in features if c not in num_cols]

    X = clf_df[features]
    y = clf_df[target_col].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    transformers = []
    if num_cols:
        transformers.append(
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols)
        )
    if cat_cols:
        transformers.append(
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols)
        )
    prep = ColumnTransformer(transformers=transformers, remainder="drop")

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=500, class_weight="balanced", random_state=42),
        "Decision Tree Classifier": DecisionTreeClassifier(max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=42),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=80, max_depth=6, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=1),
    }

    comparisons: list[dict[str, Any]] = []
    best_pipe = None
    best_f1 = -1.0
    best_cm: list[list[int]] = []

    for name, est in candidates.items():
        pipe = Pipeline([("prep", prep), ("model", est)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None

        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, zero_division=0))
        rec = float(recall_score(y_test, preds, zero_division=0))
        f1 = float(f1_score(y_test, preds, zero_division=0))
        try:
            auc = float(roc_auc_score(y_test, probs)) if probs is not None and y_test.nunique() > 1 else None
        except ValueError:
            auc = None

        comparisons.append(
            {
                "model": name,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(auc, 4) if auc is not None else None,
            }
        )
        if f1 > best_f1:
            best_f1 = f1
            best_pipe = pipe
            best_cm = confusion_matrix(y_test, preds).tolist()

    comparisons.sort(key=lambda x: x["f1_score"], reverse=True)
    positive_rate = round(float(y.mean() * 100.0), 2)

    top_predictors: list[dict[str, Any]] = []
    if best_pipe is not None:
        try:
            feat_names = best_pipe.named_steps["prep"].get_feature_names_out()
            model_step = best_pipe.named_steps["model"]
            if hasattr(model_step, "feature_importances_"):
                vals = model_step.feature_importances_
            elif hasattr(model_step, "coef_"):
                vals = np.abs(model_step.coef_[0])
                vals = vals / (float(np.sum(vals)) or 1.0)
            else:
                vals = np.zeros(len(feat_names))
            for fn, v in zip(feat_names, vals):
                top_predictors.append(
                    {"feature": str(fn).replace("num__", "").replace("cat__", ""), "importance": round(float(v), 4)}
                )
            top_predictors.sort(key=lambda x: x["importance"], reverse=True)
        except Exception:
            pass

    return {
        "available": True,
        "task_description": task_desc,
        "target_column": target_col,
        "total_samples": int(len(clf_df)),
        "positive_class_rate_pct": positive_rate,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "features_used": features,
        "best_model": comparisons[0]["model"],
        "best_metrics": comparisons[0],
        "model_comparison": comparisons,
        "confusion_matrix": best_cm,
        "top_predictors": top_predictors[:8],
    }
