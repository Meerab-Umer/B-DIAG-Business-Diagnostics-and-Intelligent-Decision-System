"""Regression modeling with leakage prevention, model comparison, and prediction intervals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


def _select_regression_features(
    df: pd.DataFrame, target_col: str, mapping: dict[str, str | None]
) -> tuple[list[str], list[str], list[str]]:
    """Select leak-free numeric and categorical predictors for target_col."""
    rev_col = mapping.get("revenue")
    profit_col = mapping.get("profit")
    cost_col = mapping.get("cost")
    exp_col = mapping.get("expense")
    date_col = mapping.get("date")
    cust_col = mapping.get("customer_id")
    order_col = mapping.get("order_id")

    # Prevent target leakage: exclude derived financial ratios or exact target proxies
    leak_cols = {
        target_col,
        "eng_profit",
        "eng_profit_margin_pct",
        "eng_revenue_per_unit",
        "eng_cost_ratio_pct",
        "eng_monthly_revenue_total",
        "eng_monthly_sales_growth_pct",
        "eng_rolling_10tx_revenue",
        "eng_customer_avg_order_value",
    }
    if target_col == rev_col:
        if profit_col:
            leak_cols.add(profit_col)
    if target_col == profit_col:
        if rev_col:
            leak_cols.add(rev_col)
    if target_col in {cost_col, exp_col} and profit_col:
        leak_cols.add(profit_col)

    excluded_ids = {c for c in (date_col, cust_col, order_col) if c}

    num_features: list[str] = []
    cat_features: list[str] = []
    for col in df.columns:
        if col in leak_cols or col in excluded_ids:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].dropna().nunique() > 1:
                num_features.append(col)
        else:
            nunique = df[col].dropna().nunique()
            if 2 <= nunique <= 20:
                cat_features.append(col)

    return num_features, cat_features, sorted(leak_cols & set(df.columns))


def run_regression_suite(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
    target_role: str = "revenue",
) -> dict[str, Any]:
    """Train and compare Linear Regression, Decision Tree, and Random Forest regressors."""
    target_col = mapping.get(target_role) or mapping.get("revenue") or mapping.get("profit")
    if not target_col or target_col not in df.columns:
        return {
            "available": False,
            "reason": f"No numeric target column found for role '{target_role}'.",
        }

    work = df.dropna(subset=[target_col]).copy()
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
    work = work.dropna(subset=[target_col])

    if len(work) < 30 or work[target_col].nunique() < 5:
        return {
            "available": False,
            "target": target_col,
            "reason": f"Insufficient rows ({len(work)}) or variance for reliable regression (minimum 30 rows required).",
        }

    num_features, cat_features, excluded_leakage = _select_regression_features(work, target_col, mapping)
    all_features = num_features + cat_features
    if not all_features:
        return {
            "available": False,
            "target": target_col,
            "reason": "No leak-free predictor features available after excluding target derivatives and IDs.",
        }

    date_col = mapping.get("date")
    if date_col and date_col in work.columns and pd.api.types.is_datetime64_any_dtype(work[date_col]):
        work = work.sort_values(date_col).reset_index(drop=True)
        split_idx = int(len(work) * 0.8)
        train_df, test_df = work.iloc[:split_idx], work.iloc[split_idx:]
        split_method = "Chronological 80/20 split"
    else:
        train_df, test_df = train_test_split(work, test_size=0.2, random_state=42)
        split_method = "Random 80/20 split"

    X_train, y_train = train_df[all_features], train_df[target_col].values
    X_test, y_test = test_df[all_features], test_df[target_col].values

    transformers = []
    if num_features:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_features,
            )
        )
    if cat_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_features,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=80, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=1
        ),
    }

    comparisons: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}
    residual_stds: dict[str, float] = {}

    for name, est in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("model", est)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        res_std = float(np.std(y_test - preds, ddof=1)) if len(y_test) > 2 else rmse

        comparisons.append(
            {
                "model": name,
                "r2": round(r2, 4),
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "uncertainty_interval_95": round(1.96 * res_std, 2),
            }
        )
        trained_pipelines[name] = pipe
        residual_stds[name] = res_std

    comparisons.sort(key=lambda x: x["r2"], reverse=True)
    best_name = comparisons[0]["model"]
    best_pipe = trained_pipelines[best_name]

    # Extract feature importance / coefficients from best model
    feature_importances: list[dict[str, Any]] = []
    try:
        feat_names = best_pipe.named_steps["prep"].get_feature_names_out()
        model_step = best_pipe.named_steps["model"]
        if hasattr(model_step, "feature_importances_"):
            scores = model_step.feature_importances_
        elif hasattr(model_step, "coef_"):
            scores = np.abs(model_step.coef_)
            total = float(np.sum(scores)) or 1.0
            scores = scores / total
        else:
            scores = np.zeros(len(feat_names))

        for fname, sc in zip(feat_names, scores):
            clean_name = str(fname).replace("num__", "").replace("cat__", "")
            feature_importances.append({"feature": clean_name, "importance": round(float(sc), 4)})
        feature_importances.sort(key=lambda x: x["importance"], reverse=True)
    except Exception:
        pass

    return {
        "available": True,
        "target": target_col,
        "split_method": split_method,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "features_used": all_features,
        "numeric_features": num_features,
        "categorical_features": cat_features,
        "excluded_leakage_columns": excluded_leakage,
        "best_model": best_name,
        "best_metrics": comparisons[0],
        "model_comparison": comparisons,
        "top_feature_importances": feature_importances[:10],
        "residual_std": round(residual_stds[best_name], 4),
        "_pipeline": best_pipe,
    }


def predict_regression_scenario(
    regression_result: dict[str, Any], scenario_inputs: dict[str, Any]
) -> dict[str, Any]:
    """Predict target value with 95% uncertainty interval for custom user inputs."""
    if not regression_result.get("available") or "_pipeline" not in regression_result:
        raise ValueError("Trained regression pipeline is unavailable.")

    pipe: Pipeline = regression_result["_pipeline"]
    features: list[str] = regression_result["features_used"]
    row = {col: scenario_inputs.get(col, np.nan) for col in features}
    input_df = pd.DataFrame([row])
    pred = float(pipe.predict(input_df)[0])
    margin = 1.96 * float(regression_result.get("residual_std", 0.0))

    return {
        "predicted_value": round(pred, 2),
        "lower_95": round(pred - margin, 2),
        "upper_95": round(pred + margin, 2),
        "model_used": regression_result["best_model"],
    }
