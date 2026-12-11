from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .features import DEFAULT_FEATURES


def forecast_future(
    history: pd.DataFrame,
    model: Any,
    horizon: int = 24,
    future_weather: pd.DataFrame | None = None,
    start_timestamp: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Generate an iterative forecast beginning at any date after the history.

    If future weather is unavailable, the most recent 24-hour weather profile is
    repeated. For a start date beyond the next historical hour, the latest 168
    observed loads anchor the scenario; predictions then proceed recursively.
    """
    if not 1 <= horizon <= 24 * 366:
        raise ValueError("Forecast horizon must be between 1 hour and 366 days.")
    required = {"timestamp", "load_kw", "temperature_c", "humidity_pct"}
    if not required.issubset(history.columns):
        raise ValueError(f"History is missing: {sorted(required.difference(history.columns))}")
    if len(history) < 168:
        raise ValueError("At least 168 historical hours are required for forecasting.")

    working = history.copy().sort_values("timestamp").reset_index(drop=True)
    next_hour = pd.Timestamp(working["timestamp"].iloc[-1]) + pd.Timedelta(hours=1)
    start = pd.Timestamp(start_timestamp) if start_timestamp is not None else next_hour
    if start.tzinfo is not None:
        start = start.tz_localize(None)
    start = start.floor("h")
    if start < next_hour:
        raise ValueError(f"Forecast start must be on or after {next_hour}.")
    future_timestamps = pd.date_range(start, periods=horizon, freq="h")

    if future_weather is not None:
        weather = future_weather.copy()
        weather["timestamp"] = pd.to_datetime(weather["timestamp"])
        weather = weather.set_index("timestamp").reindex(future_timestamps)
        if weather[["temperature_c", "humidity_pct"]].isna().any().any():
            raise ValueError("Future weather must cover every forecast timestamp.")
    else:
        profile = working.tail(24)[["temperature_c", "humidity_pct"]].reset_index(drop=True)
        weather = pd.concat([profile] * int(np.ceil(horizon / 24)), ignore_index=True).iloc[:horizon]
        weather.index = future_timestamps

    load_history = working["load_kw"].astype(float).tolist()
    rows: list[dict[str, object]] = []
    for timestamp in future_timestamps:
        month = timestamp.month
        recent_24 = np.asarray(load_history[-24:], dtype=float)
        recent_168 = np.asarray(load_history[-168:], dtype=float)
        features = {
            "temperature_c": float(weather.loc[timestamp, "temperature_c"]),
            "humidity_pct": float(weather.loc[timestamp, "humidity_pct"]),
            "is_weekend": int(timestamp.dayofweek >= 5),
            "season_code": 1 if month in (11, 12, 1, 2) else 2 if month in (3, 4, 5, 6) else 0,
            "hour_sin": np.sin(2 * np.pi * timestamp.hour / 24),
            "hour_cos": np.cos(2 * np.pi * timestamp.hour / 24),
            "dow_sin": np.sin(2 * np.pi * timestamp.dayofweek / 7),
            "dow_cos": np.cos(2 * np.pi * timestamp.dayofweek / 7),
            "month_sin": np.sin(2 * np.pi * (month - 1) / 12),
            "month_cos": np.cos(2 * np.pi * (month - 1) / 12),
            "lag_1h": load_history[-1],
            "lag_24h": load_history[-24],
            "lag_168h": load_history[-168],
            "rolling_mean_24h": recent_24.mean(),
            "rolling_std_24h": recent_24.std(ddof=1),
            "rolling_mean_168h": recent_168.mean(),
        }
        row = pd.DataFrame([[features[name] for name in DEFAULT_FEATURES]], columns=DEFAULT_FEATURES)
        prediction = max(0.0, float(model.predict(row)[0]))
        load_history.append(prediction)
        rows.append(
            {
                "timestamp": timestamp,
                "forecast_load_kw": prediction,
                "temperature_c": features["temperature_c"],
                "humidity_pct": features["humidity_pct"],
            }
        )
    return pd.DataFrame(rows)


def estimate_forecast_electrical_params(
    forecast: pd.DataFrame,
    telemetry_history: pd.DataFrame,
) -> pd.DataFrame:
    """Estimate Voltage (kV), Power Factor, and derived Current (A) for predicted loads.

    Uses the historical seasonal-hourly profile for Voltage and Power Factor, then
    derives three-phase line current from P = sqrt(3) * V_kV * I_A * PF.
    """
    result = forecast.copy()
    required = {"timestamp", "voltage_kv", "power_factor"}
    if result.empty or not required.issubset(telemetry_history.columns):
        return result

    hist = telemetry_history.dropna(subset=["voltage_kv", "power_factor"]).copy()
    if hist.empty:
        return result

    hist_ts = pd.to_datetime(hist["timestamp"])
    hist["hour"] = hist_ts.dt.hour
    if "season_code" not in hist.columns:
        hist["season_code"] = np.where(
            hist_ts.dt.month.isin([11, 12, 1, 2]),
            1,
            np.where(hist_ts.dt.month.isin([3, 4, 5, 6]), 2, 0),
        )

    seasonal_hour = hist.groupby(["season_code", "hour"])[["voltage_kv", "power_factor"]].mean()
    hourly = hist.groupby("hour")[["voltage_kv", "power_factor"]].mean()
    global_v = float(hist["voltage_kv"].mean())
    global_pf = float(hist["power_factor"].mean())

    f_ts = pd.to_datetime(result["timestamp"])
    voltages: list[float] = []
    power_factors: list[float] = []
    for ts in f_ts:
        season = 1 if ts.month in (11, 12, 1, 2) else 2 if ts.month in (3, 4, 5, 6) else 0
        hour = int(ts.hour)
        if (season, hour) in seasonal_hour.index:
            v = float(seasonal_hour.loc[(season, hour), "voltage_kv"])
            pf = float(seasonal_hour.loc[(season, hour), "power_factor"])
        elif hour in hourly.index:
            v = float(hourly.loc[hour, "voltage_kv"])
            pf = float(hourly.loc[hour, "power_factor"])
        else:
            v, pf = global_v, global_pf
        voltages.append(round(v, 2))
        power_factors.append(round(float(np.clip(pf, 0.05, 1.0)), 3))

    v_arr = np.asarray(voltages, dtype=float)
    pf_arr = np.asarray(power_factors, dtype=float)
    load_arr = result["forecast_load_kw"].astype(float).to_numpy()
    current_arr = load_arr / (np.sqrt(3.0) * v_arr * pf_arr)

    result["voltage_kv"] = v_arr
    result["current_a"] = np.round(current_arr, 1)
    result["power_factor"] = pf_arr
    return result


def attach_historical_reference(forecast: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Attach measured historical load from the matching calendar day and hour."""
    result = forecast.copy()
    if result.empty or not {"timestamp", "load_kw"}.issubset(history.columns):
        return result

    hist = history.dropna(subset=["timestamp", "load_kw"]).copy()
    hist_ts = pd.to_datetime(hist["timestamp"])
    hist["month"] = hist_ts.dt.month
    hist["day"] = hist_ts.dt.day
    hist["hour"] = hist_ts.dt.hour
    lookup = hist.groupby(["month", "day", "hour"])["load_kw"].mean()

    f_ts = pd.to_datetime(result["timestamp"])
    days = np.where((f_ts.dt.month == 2) & (f_ts.dt.day == 29), 28, f_ts.dt.day)
    keys = pd.MultiIndex.from_arrays([f_ts.dt.month, days, f_ts.dt.hour])
    result["historical_reference_kw"] = lookup.reindex(keys).to_numpy(dtype=float)
    return result
