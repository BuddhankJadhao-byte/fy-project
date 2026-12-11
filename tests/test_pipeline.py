from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.data import attach_electrical_telemetry, forward_fill_missing, iqr_replace_outliers, validate_dataset
from src.features import DEFAULT_FEATURES, build_features, temporal_split
from src.forecasting import attach_historical_reference, estimate_forecast_electrical_params, forecast_future
from src.modeling import build_random_forest, regression_metrics
from src.reporting import build_forecast_report


def sample_data(hours: int = 24 * 40) -> pd.DataFrame:
    timestamp = pd.date_range("2021-01-01", periods=hours, freq="h")
    hour = timestamp.hour.to_numpy()
    load = 1500 + 400 * np.sin(2 * np.pi * hour / 24) + np.arange(hours) * 0.05
    return pd.DataFrame({
        "timestamp": timestamp,
        "load_kw": load,
        "temperature_c": 28 + 5 * np.sin(2 * np.pi * hour / 24),
        "humidity_pct": 65 - 10 * np.sin(2 * np.pi * hour / 24),
    })


class PipelineTests(unittest.TestCase):
    def test_synopsis_preprocessing(self) -> None:
        values = pd.DataFrame({"load_kw": [100.0, np.nan, 102.0]})
        filled = forward_fill_missing(values)
        self.assertEqual(filled.loc[1, "load_kw"], 100.0)
        data = sample_data()
        data.loc[500, "load_kw"] = 1_000_000.0
        cleaned = iqr_replace_outliers(data, factor=1.5)
        self.assertEqual(cleaned.loc[500, "load_outlier_flag"], 1)
        self.assertLess(cleaned.loc[500, "load_kw"], 1_000_000.0)

    def test_random_forest_pipeline_uses_minmax_scaling(self) -> None:
        model = build_random_forest({"n_estimators": 10, "max_depth": 4}, random_state=1)
        self.assertEqual(list(model.named_steps), ["scaler", "regressor"])
        self.assertEqual(model.named_steps["scaler"].__class__.__name__, "MinMaxScaler")

    def test_validation_and_features(self) -> None:
        data = sample_data()
        validate_dataset(data)
        featured = build_features(data)
        self.assertEqual(len(featured), len(data) - 168)
        self.assertFalse(featured[DEFAULT_FEATURES].isna().any().any())
        self.assertAlmostEqual(featured.iloc[0]["lag_168h"], data.iloc[0]["load_kw"])

    def test_temporal_split_is_ordered(self) -> None:
        train, test = temporal_split(build_features(sample_data()), 0.2)
        self.assertLess(train["timestamp"].max(), test["timestamp"].min())

    def test_metrics(self) -> None:
        metrics = regression_metrics([100, 200, 300], [110, 190, 310])
        self.assertAlmostEqual(metrics.mae_kw, 10.0)
        self.assertGreater(metrics.r2, 0.9)

    def test_iterative_forecast(self) -> None:
        data = sample_data()
        featured = build_features(data)
        model = RandomForestRegressor(n_estimators=10, random_state=1).fit(featured[DEFAULT_FEATURES], featured["load_kw"])
        forecast = forecast_future(data, model, 24)
        self.assertEqual(len(forecast), 24)
        self.assertTrue(np.isfinite(forecast["forecast_load_kw"]).all())
        self.assertTrue((forecast["forecast_load_kw"] >= 0).all())

    def test_forecast_can_start_on_an_arbitrary_future_date(self) -> None:
        data = sample_data()
        featured = build_features(data)
        model = RandomForestRegressor(n_estimators=10, random_state=1).fit(featured[DEFAULT_FEATURES], featured["load_kw"])
        forecast = forecast_future(data, model, 48, start_timestamp="2027-01-01")
        self.assertEqual(forecast["timestamp"].iloc[0], pd.Timestamp("2027-01-01"))
        self.assertEqual(forecast["timestamp"].iloc[-1], pd.Timestamp("2027-01-02 23:00:00"))

    def test_forecast_accepts_a_full_leap_year_horizon(self) -> None:
        data = sample_data()
        featured = build_features(data)
        model = RandomForestRegressor(n_estimators=1, max_depth=2, random_state=1).fit(
            featured[DEFAULT_FEATURES], featured["load_kw"]
        )
        forecast = forecast_future(data, model, 24 * 366, start_timestamp="2024-01-01")
        self.assertEqual(len(forecast), 24 * 366)
        self.assertEqual(forecast["timestamp"].iloc[-1], pd.Timestamp("2024-12-31 23:00:00"))

    def test_pdf_report(self) -> None:
        metrics = pd.DataFrame([{"model": "Random Forest", "mae_kw": 10, "rmse_kw": 12, "mape_pct": 1, "r2": 0.98}])
        pdf = build_forecast_report(metrics, {"rows": 8760, "start": "2021-01-01"})
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 1000)

    def test_attach_electrical_telemetry_for_display_only(self) -> None:
        data = sample_data(hours=48)
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_csv = Path(tmpdir) / "raw.csv"
            pd.DataFrame({
                "VOLTAGE": [11.5] * 48,
                "CURRENT": [100.0] * 48,
                "PF": [0.95] * 48,
            }).to_csv(raw_csv, index=False)
            enriched = attach_electrical_telemetry(data, raw_csv)
            self.assertEqual(len(enriched), 48)
            self.assertAlmostEqual(enriched["voltage_kv"].iloc[0], 11.5)
            self.assertAlmostEqual(enriched["current_a"].iloc[0], 100.0)
            self.assertAlmostEqual(enriched["power_factor"].iloc[0], 0.95)
            missing_source = attach_electrical_telemetry(data, Path(tmpdir) / "missing.csv")
            self.assertEqual(list(missing_source.columns), list(data.columns))
        for col in ("voltage_kv", "current_a", "power_factor"):
            self.assertNotIn(col, DEFAULT_FEATURES)

    def test_estimate_forecast_electrical_params(self) -> None:
        data = sample_data(hours=24 * 10)
        data["voltage_kv"] = 11.5
        data["power_factor"] = 0.95
        featured = build_features(data)
        model = RandomForestRegressor(n_estimators=10, random_state=1).fit(featured[DEFAULT_FEATURES], featured["load_kw"])
        forecast = forecast_future(data, model, 24)
        enriched = estimate_forecast_electrical_params(forecast, data)
        self.assertTrue({"voltage_kv", "current_a", "power_factor"}.issubset(enriched.columns))
        expected_i = enriched["forecast_load_kw"] / (np.sqrt(3.0) * enriched["voltage_kv"] * enriched["power_factor"])
        np.testing.assert_allclose(enriched["current_a"], np.round(expected_i, 1), atol=0.1)

    def test_attach_historical_reference(self) -> None:
        data = sample_data(hours=24 * 60)
        forecast = pd.DataFrame({
            "timestamp": pd.to_datetime(["2024-01-05 10:00:00", "2024-02-29 12:00:00"]),
            "forecast_load_kw": [1600.0, 1700.0],
        })
        enriched = attach_historical_reference(forecast, data)
        jan5_expected = data.loc[data["timestamp"] == pd.Timestamp("2021-01-05 10:00:00"), "load_kw"].iloc[0]
        feb28_expected = data.loc[data["timestamp"] == pd.Timestamp("2021-02-28 12:00:00"), "load_kw"].iloc[0]
        self.assertAlmostEqual(enriched["historical_reference_kw"].iloc[0], jan5_expected)
        self.assertAlmostEqual(enriched["historical_reference_kw"].iloc[1], feb28_expected)


if __name__ == "__main__":
    unittest.main()
