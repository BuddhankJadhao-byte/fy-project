from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib.pyplot as plt
import pandas as pd

from src.config import ensure_output_directories, load_config
from src.data import attach_electrical_telemetry, dataset_summary, load_dataset, prepare_godishala_dataset
from src.features import build_features
from src.forecasting import estimate_forecast_electrical_params, forecast_future
from src.modeling import load_model_artifacts, train_and_evaluate
from src.reporting import build_forecast_report


def create_figures(config: dict, data: pd.DataFrame) -> None:
    output = config["paths"]["figure_dir"]
    predictions = pd.read_csv(config["paths"]["output_dir"] / "test_predictions.csv", parse_dates=["timestamp"])
    metrics = pd.read_csv(config["paths"]["output_dir"] / "model_metrics.csv")
    importance = pd.read_csv(config["paths"]["output_dir"] / "feature_importance.csv").head(12)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 4.8))
    recent = predictions.tail(24 * 14)
    ax.plot(recent["timestamp"], recent["actual_kw"], label="Actual", linewidth=1.5)
    ax.plot(recent["timestamp"], recent["random_forest_kw"], label="Random Forest", linewidth=1.3)
    ax.set(title="Actual vs Predicted Load - Final 14 Test Days", ylabel="Load (kW)", xlabel="Timestamp")
    ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(output / "actual_vs_predicted.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bar_colors = ["#0B6E75", "#4C78A8", "#F58518", "#54A24B"][: len(metrics)]
    ax.bar(metrics["model"], metrics["mae_kw"], color=bar_colors)
    ax.set(title="Model MAE Comparison", ylabel="MAE (kW)")
    ax.tick_params(axis="x", rotation=12); fig.tight_layout()
    fig.savefig(output / "model_comparison.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.2))
    view = importance.sort_values("importance")
    ax.barh(view["feature"], view["importance"], color="#0B6E75")
    ax.set(title="Random Forest Feature Importance", xlabel="Importance")
    fig.tight_layout(); fig.savefig(output / "feature_importance.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4.8))
    monthly = data.set_index("timestamp")["load_kw"].resample("ME").mean()
    ax.plot(monthly.index, monthly.values, marker="o", color="#123B5D")
    ax.set(title="Monthly Average Substation Load - 2021", ylabel="Average load (kW)", xlabel="Month")
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(output / "monthly_load.png", dpi=180); plt.close(fig)

    eda = data.copy()
    eda["hour"] = eda["timestamp"].dt.hour
    seasonal = eda.groupby(["season_code", "hour"], as_index=False)["load_kw"].mean()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for code, label, color in [(1, "Winter", "#123B5D"), (2, "Summer", "#F58518"), (0, "Rainy", "#0B6E75")]:
        subset = seasonal[seasonal["season_code"] == code].sort_values("hour")
        if not subset.empty:
            ax.plot(subset["hour"], subset["load_kw"], marker="o", markersize=4, label=label, color=color, linewidth=1.8)
    ax.set(title="Average Hourly Load Profile for Different Seasons", xlabel="Hour of day", ylabel="Average load (kW)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(); fig.tight_layout(); fig.savefig(output / "seasonal_load_profile.png", dpi=180); plt.close(fig)

    last_seven = predictions[
        (predictions["timestamp"] >= "2021-12-25") & (predictions["timestamp"] <= "2021-12-31 23:00:00")
    ]
    if not last_seven.empty:
        fig, ax = plt.subplots(figsize=(12, 4.8))
        ax.plot(last_seven["timestamp"], last_seven["actual_kw"], label="Actual load", color="#123B5D", linewidth=1.6)
        ax.plot(
            last_seven["timestamp"],
            last_seven["random_forest_kw"],
            label="Random Forest prediction",
            color="#E67E22",
            linewidth=1.5,
        )
        ax.set(
            title="Actual Load and Random Forest Prediction (25-31 Dec 2021)",
            ylabel="Load (kW)",
            xlabel="Date",
        )
        ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
        fig.savefig(output / "actual_vs_predicted_last_7_days.png", dpi=180); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete reproducible project pipeline.")
    parser.add_argument("--no-tune", action="store_true", help="Skip time-series RF tuning for a quick development run.")
    args = parser.parse_args()
    config = load_config()
    ensure_output_directories(config)

    data = prepare_godishala_dataset(
        config["paths"]["raw_data"],
        config["paths"]["processed_data"],
        iqr_factor=config["training"]["iqr_factor"],
    )
    featured = build_features(data)
    metrics, metadata = train_and_evaluate(
        featured, config["paths"]["model_dir"], config["paths"]["output_dir"],
        config["training"]["random_forest"], config["training"]["test_fraction"],
        not args.no_tune, config["project"]["random_state"],
        config["training"].get("include_arima", False),
    )
    model, _ = load_model_artifacts(config["paths"]["model_dir"])
    telemetry_data = attach_electrical_telemetry(data, config["paths"]["raw_data"])
    forecast = estimate_forecast_electrical_params(forecast_future(data, model, 24), telemetry_data)
    forecast_path = config["paths"]["forecast_dir"] / "next_24_hours.csv"
    forecast.to_csv(forecast_path, index=False)
    create_figures(config, data)
    report_path = config["paths"]["report_dir"] / "AI_Load_Forecasting_Report.pdf"
    summary = dataset_summary(data)
    build_forecast_report(metrics, summary, forecast, report_path)
    run_summary = {"dataset": summary, "training": metadata, "metrics": metrics.to_dict(orient="records")}
    with (config["paths"]["output_dir"] / "run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(run_summary, handle, indent=2, default=str)
    print("Pipeline completed successfully.")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Dashboard command: streamlit run {ROOT / 'app.py'}")


if __name__ == "__main__":
    main()
