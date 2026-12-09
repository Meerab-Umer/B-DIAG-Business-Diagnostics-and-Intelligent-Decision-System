"""Time-series forecasting using Holt-Winters Exponential Smoothing and Linear Trend models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from utils.helpers import pct_change, safe_divide


def _holt_winters_forecast(series: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit damped or additive Exponential Smoothing and produce forecasts + fitted values."""
    if len(series) >= 24:
        model = ExponentialSmoothing(
            series, trend="add", damped_trend=True, seasonal="add", seasonal_periods=12
        ).fit(optimized=True)
    elif len(series) >= 6:
        model = ExponentialSmoothing(
            series, trend="add", damped_trend=True, seasonal=None
        ).fit(optimized=True)
    else:
        model = ExponentialSmoothing(series, trend=None, seasonal=None).fit(optimized=True)

    fitted = np.asarray(model.fittedvalues, dtype=float)
    preds = np.asarray(model.forecast(steps), dtype=float)
    return fitted, preds


def _linear_trend_forecast(series: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit simple linear trend regression on time index."""
    X_train = np.arange(len(series), dtype=float).reshape(-1, 1)
    reg = LinearRegression()
    reg.fit(X_train, series)
    fitted = reg.predict(X_train)
    X_fut = np.arange(len(series), len(series) + steps, dtype=float).reshape(-1, 1)
    preds = reg.predict(X_fut)
    return fitted, preds


def run_forecasting_suite(
    monthly_series: list[dict[str, Any]],
    metric: str = "revenue",
    horizon: int = 4,
) -> dict[str, Any]:
    """Forecast future periods with backtest evaluation and 95% prediction intervals."""
    if not monthly_series or len(monthly_series) < 4:
        return {
            "available": False,
            "metric": metric,
            "reason": "At least 4 historical time periods are required for reliable forecasting.",
        }

    ts_df = pd.DataFrame(monthly_series)
    if metric not in ts_df.columns or "period" not in ts_df.columns:
        return {
            "available": False,
            "metric": metric,
            "reason": f"Metric '{metric}' is unavailable in aggregated time-series.",
        }

    ts_df["period_dt"] = pd.to_datetime(ts_df["period"])
    ts_df = ts_df.sort_values("period_dt").reset_index(drop=True)
    values = pd.to_numeric(ts_df[metric], errors="coerce").dropna().values.astype(float)

    if len(values) < 4:
        return {
            "available": False,
            "metric": metric,
            "reason": "Insufficient non-null periods for forecasting.",
        }

    # Determine step frequency (Monthly vs Weekly)
    diffs = ts_df["period_dt"].diff().dropna().dt.days
    median_days = float(diffs.median()) if not diffs.empty else 30.0
    is_monthly = median_days >= 20

    # Backtest on last 2-3 periods if enough history
    test_size = min(3, max(1, len(values) // 4)) if len(values) >= 6 else 1
    train_vals = values[:-test_size]
    test_vals = values[-test_size:]

    candidates: dict[str, dict[str, Any]] = {}
    for name, fn in [
        ("Holt-Winters Exponential Smoothing", _holt_winters_forecast),
        ("Linear Trend Regression", _linear_trend_forecast),
    ]:
        try:
            _, bt_preds = fn(train_vals, test_size)
            mae = float(mean_absolute_error(test_vals, bt_preds))
            rmse = float(np.sqrt(mean_squared_error(test_vals, bt_preds)))
            mape = float(
                np.mean([abs(safe_divide(a - p, a)) * 100.0 for a, p in zip(test_vals, bt_preds) if a != 0])
            ) if np.any(test_vals != 0) else 0.0
            candidates[name] = {
                "model": name,
                "backtest_mae": round(mae, 2),
                "backtest_rmse": round(rmse, 2),
                "backtest_mape_pct": round(mape, 2),
                "fn": fn,
            }
        except Exception:
            continue

    if not candidates:
        return {"available": False, "metric": metric, "reason": "All forecasting estimators failed to converge."}

    ranked = sorted(candidates.values(), key=lambda x: x["backtest_rmse"])
    best = ranked[0]
    fitted_full, future_preds = best["fn"](values, horizon)

    # Residual std for uncertainty bounds (expanding slightly with horizon step)
    residuals = values - fitted_full
    res_std = float(np.std(residuals, ddof=1)) if len(residuals) > 2 else best["backtest_rmse"]
    res_std = max(res_std, float(best["backtest_rmse"]) * 0.5)

    last_date = ts_df["period_dt"].max()
    forecast_rows: list[dict[str, Any]] = []
    for step in range(1, horizon + 1):
        next_dt = (
            last_date + pd.DateOffset(months=step)
            if is_monthly
            else last_date + pd.Timedelta(weeks=step)
        )
        pred_val = max(0.0, float(future_preds[step - 1]))
        margin = 1.96 * res_std * np.sqrt(step)
        forecast_rows.append(
            {
                "period": next_dt.strftime("%Y-%m-%d"),
                "forecast": round(pred_val, 2),
                "lower_95": round(max(0.0, pred_val - margin), 2),
                "upper_95": round(pred_val + margin, 2),
            }
        )

    last_actual = float(values[-1])
    next_forecast = forecast_rows[0]["forecast"]
    avg_forecast = float(np.mean([r["forecast"] for r in forecast_rows]))

    model_comp = [
        {k: v for k, v in item.items() if k != "fn"}
        for item in ranked
    ]

    return {
        "available": True,
        "metric": metric,
        "frequency": "Monthly" if is_monthly else "Weekly",
        "historical_periods": int(len(values)),
        "backtest_periods": int(test_size),
        "best_model": best["model"],
        "model_comparison": model_comp,
        "last_actual_period": last_date.strftime("%Y-%m-%d"),
        "last_actual_value": round(last_actual, 2),
        "next_period_forecast": next_forecast,
        "avg_forecast_horizon": round(avg_forecast, 2),
        "projected_change_vs_last_pct": round(pct_change(avg_forecast, last_actual), 2),
        "forecast_series": forecast_rows,
    }
