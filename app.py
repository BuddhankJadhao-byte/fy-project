from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import src.forecasting as forecasting_module
from src.config import load_config
from src.data import attach_electrical_telemetry, dataset_summary, load_dataset
from src.modeling import load_model_artifacts
from src.reporting import build_forecast_report

# Reload src.forecasting if Streamlit Cloud hot-reloads app.py in a running process after git pull.
if not hasattr(forecasting_module, "attach_historical_reference"):
    forecasting_module = importlib.reload(forecasting_module)

attach_historical_reference = forecasting_module.attach_historical_reference
estimate_forecast_electrical_params = forecasting_module.estimate_forecast_electrical_params
forecast_future = forecasting_module.forecast_future

st.set_page_config(page_title="AI Microgrid Load Forecasting", page_icon="⚡", layout="wide")

st.markdown(
    """
    <style>
    :root {color-scheme: light;}
    .stApp, [data-testid="stAppViewContainer"] {background-color: #FFFFFF; color: #172B3A;}
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {background: #f1f7f8; border: 1px solid #d2e4e7; padding: 12px; border-radius: 10px;}
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"], [data-testid="stMetricDelta"] {color: #123B5D !important; opacity: 1 !important;}
    button[data-baseweb="tab"] p, button[data-baseweb="tab"] div {color: #123B5D !important; opacity: 1 !important;}
    [data-testid="stSidebar"] {background-color: #F1F7F8;}
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label {color: #172B3A !important;}
    h1, h2, h3 {color: #123B5D;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_data(path: Path) -> pd.DataFrame:
    return load_dataset(path)


@st.cache_data
def get_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["timestamp"] if "predictions" in path.name else None)


@st.cache_resource
def get_model(model_dir: Path):
    return load_model_artifacts(model_dir)


def _has_telemetry(frame: pd.DataFrame) -> bool:
    cols = {"voltage_kv", "current_a", "power_factor"}
    return cols.issubset(frame.columns) and not frame[list(cols)].isna().all().all()


def _telemetry_customdata(frame: pd.DataFrame):
    return frame[["voltage_kv", "current_a", "power_factor"]].to_numpy()


def _build_selected_comparison_figure(
    frame: pd.DataFrame,
    reference_col: str,
    reference_label: str,
    title: str,
) -> go.Figure:
    fig = go.Figure()
    has_tel = _has_telemetry(frame)
    pred_kwargs: dict[str, object] = {}
    if has_tel:
        pred_kwargs["customdata"] = _telemetry_customdata(frame)
        pred_kwargs["hovertemplate"] = (
            "%{y:,.2f} kW | Est. Voltage: %{customdata[0]:.2f} kV | "
            "Derived Current: %{customdata[1]:.1f} A | Est. PF: %{customdata[2]:.3f}<extra></extra>"
        )
    else:
        pred_kwargs["hovertemplate"] = "%{y:,.2f} kW<extra></extra>"
    fig.add_trace(
        go.Scatter(
            x=frame["timestamp"],
            y=frame[reference_col],
            name=reference_label,
            line=dict(color="#123B5D", width=2),
            hovertemplate="%{y:,.2f} kW<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=frame["timestamp"],
            y=frame["forecast_load_kw"],
            name="Predicted load (Random Forest)",
            line=dict(color="#E67E22", width=2),
            **pred_kwargs,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Timestamp (Selected Dates)",
        yaxis_title="Load (kW)",
        hovermode="x unified",
        legend=dict(orientation="h"),
    )
    return fig


config = load_config()
data_path = config["paths"]["processed_data"]
raw_path = config["paths"]["raw_data"]
model_path = config["paths"]["model_dir"] / "random_forest.joblib"
if not data_path.exists() or not model_path.exists():
    st.error("Project artifacts are missing. Run `python scripts/run_pipeline.py` first.")
    st.stop()

data = get_data(data_path)
telemetry_data = attach_electrical_telemetry(data, raw_path)
model, metadata = get_model(config["paths"]["model_dir"])
metrics = pd.read_csv(config["paths"]["output_dir"] / "model_metrics.csv")
predictions = pd.read_csv(config["paths"]["output_dir"] / "test_predictions.csv", parse_dates=["timestamp"])
predictions_with_telemetry = attach_electrical_telemetry(predictions, raw_path)
importance = pd.read_csv(config["paths"]["output_dir"] / "feature_importance.csv")
summary = dataset_summary(data)

st.title("⚡ AI-Based Load Forecasting for Microgrids")
st.caption("Random Forest short-term forecasting | Software-only microgrid-scale case study using Godishala 33/11 kV Substation data")

with st.sidebar:
    st.header("Project controls")
    display_days = st.slider("Chart window (days)", 2, 60, 14)
    st.info("Dataset: 8,760 hourly records covering all of 2021. Target: active power load (kW).")
    st.caption("For one-hour records, average kW × 1 hour gives hourly energy in kWh.")
    st.markdown("**Core model:** Random Forest Regressor")
    st.markdown("**Validation:** chronological 80/20 split")

tab_forecast, tab_overview, tab_data, tab_results, tab_about = st.tabs(
    ["Predict Load", "Overview", "Historical Data", "Model Results", "Methodology"]
)

with tab_overview:
    cols = st.columns(5)
    cols[0].metric("Hourly samples", f"{summary['rows']:,}")
    cols[1].metric("Average load", f"{summary['load_mean_kw']:,.0f} kW")
    cols[2].metric("Peak load", f"{summary['load_max_kw']:,.0f} kW")
    rf_metric = metrics.loc[metrics["model"] == "Random Forest"].iloc[0]
    cols[3].metric("RF MAE", f"{rf_metric['mae_kw']:.1f} kW")
    cols[4].metric("RF R²", f"{rf_metric['r2']:.3f}")

    monthly_cols = {"load_kw": ("load_kw", "mean")}
    if _has_telemetry(telemetry_data):
        monthly_cols.update(
            {
                "voltage_kv": ("voltage_kv", "mean"),
                "current_a": ("current_a", "mean"),
                "power_factor": ("power_factor", "mean"),
            }
        )
    monthly = telemetry_data.set_index("timestamp").resample("ME").agg(**monthly_cols).reset_index()
    fig = go.Figure()
    monthly_kwargs: dict[str, object] = {}
    if _has_telemetry(monthly):
        monthly_kwargs["customdata"] = _telemetry_customdata(monthly)
        monthly_kwargs["hovertemplate"] = (
            "<b>%{x|%b %Y}</b><br>Avg Load: %{y:,.1f} kW<br>"
            "Avg Voltage: %{customdata[0]:.2f} kV<br>"
            "Avg Current: %{customdata[1]:.1f} A<br>"
            "Avg Power Factor: %{customdata[2]:.3f}<extra></extra>"
        )
    else:
        monthly_kwargs["hovertemplate"] = "<b>%{x|%b %Y}</b><br>Avg Load: %{y:,.1f} kW<extra></extra>"
    fig.add_trace(
        go.Scatter(
            x=monthly["timestamp"],
            y=monthly["load_kw"],
            mode="lines+markers",
            name="Monthly Avg Load",
            line=dict(color="#0B6E75", width=3),
            **monthly_kwargs,
        )
    )
    fig.update_layout(title="Monthly Average Electrical Load", yaxis_title="Average load (kW)", xaxis_title="Month")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Exploratory Data Analysis — Seasonal Hourly Load Profile")
    st.caption(
        "Hourly, daily, weekly, and seasonal demand behaviour studied before building the model. "
        "Hover over any hour to inspect average Load (kW), Voltage (kV), Current (A), and Power Factor."
    )
    eda_frame = telemetry_data.copy()
    eda_frame["hour"] = eda_frame["timestamp"].dt.hour
    seasonal_agg: dict[str, tuple[str, str]] = {"load_kw": ("load_kw", "mean")}
    if _has_telemetry(eda_frame):
        seasonal_agg.update(
            {
                "voltage_kv": ("voltage_kv", "mean"),
                "current_a": ("current_a", "mean"),
                "power_factor": ("power_factor", "mean"),
            }
        )
    seasonal_hourly = eda_frame.groupby(["season_code", "hour"], as_index=False).agg(**seasonal_agg)
    season_meta = [
        (1, "Winter (Nov–Feb)", "#123B5D"),
        (2, "Summer (Mar–Jun)", "#F58518"),
        (0, "Rainy (Jul–Oct)", "#0B6E75"),
    ]
    seasonal_fig = go.Figure()
    for code, label, color in season_meta:
        subset = seasonal_hourly[seasonal_hourly["season_code"] == code].sort_values("hour")
        if subset.empty:
            continue
        trace_kwargs: dict[str, object] = {}
        if _has_telemetry(subset):
            trace_kwargs["customdata"] = _telemetry_customdata(subset)
            trace_kwargs["hovertemplate"] = (
                "Avg Load: %{y:,.1f} kW | Voltage: %{customdata[0]:.2f} kV | "
                "Current: %{customdata[1]:.1f} A | PF: %{customdata[2]:.3f}<extra></extra>"
            )
        else:
            trace_kwargs["hovertemplate"] = "Avg Load: %{y:,.1f} kW<extra></extra>"
        seasonal_fig.add_trace(
            go.Scatter(
                x=subset["hour"],
                y=subset["load_kw"],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2.5),
                marker=dict(size=6),
                **trace_kwargs,
            )
        )
    seasonal_fig.update_layout(
        title="Average Hourly Load Profile for Different Seasons",
        xaxis_title="Hour of day",
        yaxis_title="Average load (kW)",
        xaxis=dict(tickmode="linear", tick0=0, dtick=2, range=[-0.5, 23.5]),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(seasonal_fig, width="stretch")

    st.subheader("System workflow")
    st.markdown("**Hourly data → forward-fill and IQR cleaning → time/lag features → chronological split → MinMax normalization → tuned Random Forest and baselines → dashboard, CSV and PDF reports**")
    st.success(f"Preprocessing verified: no missing values; {summary.get('iqr_outliers_replaced', 0)} IQR load outlier(s) replaced without breaking the hourly timeline.")

with tab_data:
    st.subheader("Historical data explorer (2021 only)")
    st.info("This tab displays measured historical data only. To select 2022 or a later date, use the **Predict Load** tab.")
    date_range = st.date_input(
        "Historical period (January–December 2021)",
        value=(data["timestamp"].min().date(), min((pd.Timestamp(data["timestamp"].min()) + pd.Timedelta(days=display_days)).date(), data["timestamp"].max().date())),
        min_value=data["timestamp"].min().date(),
        max_value=data["timestamp"].max().date(),
        key="historical_period_2021_v2",
        help="Only measured 2021 dates are available here.",
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
        view = telemetry_data[(telemetry_data["timestamp"] >= start) & (telemetry_data["timestamp"] < end)]
    else:
        view = telemetry_data.head(24 * display_days)

    st.subheader("Raw hourly records")
    st.caption(
        f"Showing {len(view):,} hourly rows. Voltage, Current, and Power Factor are displayed for electrical inspection "
        "and are excluded from model training to prevent target leakage."
    )
    raw_metrics = st.columns(4)
    raw_metrics[0].metric("Rows shown", f"{len(view):,}")
    raw_metrics[1].metric("Average load", f"{view['load_kw'].mean():,.1f} kW")
    raw_metrics[2].metric("Maximum load", f"{view['load_kw'].max():,.1f} kW")
    raw_metrics[3].metric("Average temperature", f"{view['temperature_c'].mean():.1f} °C")

    st.dataframe(
        view,
        width="stretch",
        height=520,
        row_height=38,
        hide_index=True,
        key="historical_raw_data_table",
        column_config={
            "timestamp": st.column_config.DatetimeColumn("Date and time", format="DD MMM YYYY, HH:mm", pinned=True),
            "load_kw": st.column_config.NumberColumn("Load (kW)", format="%.2f", pinned=True),
            "voltage_kv": st.column_config.NumberColumn("Voltage (kV)", format="%.2f"),
            "current_a": st.column_config.NumberColumn("Current (A)", format="%.1f"),
            "power_factor": st.column_config.NumberColumn("Power Factor", format="%.3f"),
            "temperature_c": st.column_config.NumberColumn("Temperature (°C)", format="%.1f"),
            "humidity_pct": st.column_config.NumberColumn("Humidity (%)", format="%.1f"),
            "is_weekend": st.column_config.NumberColumn("Weekend (0/1)", format="%d"),
            "season_code": st.column_config.NumberColumn("Season code", format="%d"),
            "substation_shutdown": st.column_config.NumberColumn("Shutdown (0/1)", format="%d"),
            "load_outlier_flag": st.column_config.NumberColumn("Outlier replaced (0/1)", format="%d"),
        },
    )
    with st.container(horizontal=True):
        st.download_button(
            "Download displayed rows",
            view.to_csv(index=False).encode(),
            "selected_historical_data.csv",
            "text/csv",
            icon=":material/download:",
        )
        st.download_button(
            "Download all 2021 data",
            data.to_csv(index=False).encode(),
            "godishala_microgrid_hourly_2021.csv",
            "text/csv",
            icon=":material/download:",
        )

    st.subheader("Load and temperature chart")
    chart = go.Figure()
    load_kwargs: dict[str, object] = {}
    if _has_telemetry(view):
        load_kwargs["customdata"] = _telemetry_customdata(view)
        load_kwargs["hovertemplate"] = (
            "%{y:,.2f} kW | Voltage: %{customdata[0]:.2f} kV | "
            "Current: %{customdata[1]:.1f} A | PF: %{customdata[2]:.3f}<extra></extra>"
        )
    else:
        load_kwargs["hovertemplate"] = "%{y:,.2f} kW<extra></extra>"
    chart.add_trace(
        go.Scatter(x=view["timestamp"], y=view["load_kw"], name="Load (kW)", line=dict(color="#123B5D"), **load_kwargs)
    )
    chart.add_trace(
        go.Scatter(
            x=view["timestamp"],
            y=view["temperature_c"],
            name="Temperature (°C)",
            yaxis="y2",
            line=dict(color="#F58518"),
            hovertemplate="%{y:.1f} °C<extra></extra>",
        )
    )
    chart.update_layout(
        title="Hourly Load and Temperature", xaxis_title="Timestamp", yaxis=dict(title="Load (kW)"),
        yaxis2=dict(title="Temperature (°C)", overlaying="y", side="right"),
        hovermode="x unified",
        legend=dict(orientation="h"),
    )
    st.plotly_chart(chart, width="stretch")

with tab_forecast:
    st.subheader("Predict electrical load")
    st.caption("Choose a day or period. The app automatically uses the existing 2021 load and weather dataset with the trained Random Forest model.")
    forecast_mode = st.segmented_control(
        "What do you want to predict?",
        ["Today", "Tomorrow", "Any day", "Date range", "Full year"],
        default="Tomorrow",
        key="forecast_period_mode_v4",
    )
    earliest_date = (pd.Timestamp(data["timestamp"].max()) + pd.Timedelta(hours=1)).date()
    today = max(pd.Timestamp.now().date(), earliest_date)
    tomorrow = max((pd.Timestamp.now().normalize() + pd.Timedelta(days=1)).date(), earliest_date)
    max_forecast_date = (pd.Timestamp.now() + pd.DateOffset(years=10)).date()
    if forecast_mode == "Any day":
        start_date = st.date_input(
            "Day to predict",
            value=tomorrow,
            min_value=earliest_date,
            max_value=max_forecast_date,
            key="single_forecast_day_v4",
        )
        forecast_days = 1
    elif forecast_mode == "Date range":
        selected_range = st.date_input(
            "Forecast date range (up to 366 days)",
            value=(tomorrow, min(tomorrow + pd.Timedelta(days=6), max_forecast_date)),
            min_value=earliest_date,
            max_value=max_forecast_date,
            key="future_forecast_range_v4",
            help="Choose any period from 2022 onward, including a complete previous or future year.",
        )
        if isinstance(selected_range, tuple) and len(selected_range) == 2:
            start_date, end_date = selected_range
        else:
            start_date = end_date = selected_range[0] if isinstance(selected_range, tuple) else selected_range
        forecast_days = (end_date - start_date).days + 1
        if forecast_days > 366:
            st.error("Please select no more than 366 days for one forecast.")
            st.stop()
    elif forecast_mode == "Full year":
        available_years = list(range(2022, max_forecast_date.year + 1))
        selected_year = st.selectbox(
            "Year to predict",
            available_years,
            index=available_years.index(pd.Timestamp.now().year),
            key="full_forecast_year_v4",
        )
        start_date = pd.Timestamp(selected_year, 1, 1).date()
        end_date = pd.Timestamp(selected_year, 12, 31).date()
        forecast_days = (end_date - start_date).days + 1
        st.info(f"Full-year forecast: {start_date:%d %B %Y} to {end_date:%d %B %Y}")
    elif forecast_mode == "Today":
        start_date, forecast_days = today, 1
        st.info(f"Today's forecast: {start_date:%d %B %Y} (24 hourly values)")
    else:
        start_date, forecast_days = tomorrow, 1
        st.info(f"Tomorrow's forecast: {start_date:%d %B %Y} (24 hourly values)")
    horizon = forecast_days * 24
    start_timestamp = pd.Timestamp(start_date)
    if st.button("Predict load", type="primary", icon=":material/bolt:"):
        try:
            with st.spinner(f"Generating {forecast_days:,}-day forecast..."):
                forecast = forecast_future(data, model, horizon, start_timestamp=start_timestamp)
                forecast = estimate_forecast_electrical_params(forecast, telemetry_data)
            st.session_state["forecast"] = forecast
        except Exception as exc:
            st.error(f"Forecast could not be generated: {exc}")

    if "forecast" in st.session_state:
        forecast = st.session_state["forecast"]
        if not _has_telemetry(forecast):
            forecast = estimate_forecast_electrical_params(forecast, telemetry_data)
            st.session_state["forecast"] = forecast
        c1, c2, c3 = st.columns(3)
        c1.metric("Average forecast", f"{forecast['forecast_load_kw'].mean():,.1f} kW")
        c2.metric("Peak forecast", f"{forecast['forecast_load_kw'].max():,.1f} kW")
        c3.metric("Minimum forecast", f"{forecast['forecast_load_kw'].min():,.1f} kW")
        st.caption(
            f"Forecast period: {forecast['timestamp'].min():%d %b %Y %H:%M} to {forecast['timestamp'].max():%d %b %Y %H:%M}. "
            "Voltage (kV) and Power Factor use the historical seasonal-hourly profile, and Current (A) is derived from three-phase active power (P = √3 × V × I × PF)."
        )
        fig = go.Figure()
        if _has_telemetry(forecast):
            custom = forecast[["voltage_kv", "current_a", "power_factor", "temperature_c", "humidity_pct"]].to_numpy()
            hovertemplate = (
                "Forecast Load: %{y:,.1f} kW | Voltage: %{customdata[0]:.2f} kV | "
                "Current: %{customdata[1]:.1f} A | PF: %{customdata[2]:.3f}<br>"
                "Temperature: %{customdata[3]:.1f} °C | Humidity: %{customdata[4]:.0f}%<extra></extra>"
            )
        else:
            custom = forecast[["temperature_c", "humidity_pct"]].to_numpy()
            hovertemplate = (
                "Forecast Load: %{y:,.1f} kW | Temperature: %{customdata[0]:.1f} °C | "
                "Humidity: %{customdata[1]:.0f}%<extra></extra>"
            )
        fig.add_trace(
            go.Scatter(
                x=forecast["timestamp"],
                y=forecast["forecast_load_kw"],
                mode="lines+markers",
                name="Forecast load",
                line=dict(color="#0B6E75", width=3),
                customdata=custom,
                hovertemplate=hovertemplate,
            )
        )
        fig.update_layout(
            title="Future Load Forecast",
            xaxis_title="Timestamp",
            yaxis_title="Forecast load (kW)",
            hovermode="x unified",
        )
        st.plotly_chart(fig, width="stretch")
        col1, col2 = st.columns(2)
        col1.download_button("Download forecast CSV", forecast.to_csv(index=False).encode(), "future_load_forecast.csv", "text/csv")
        pdf = build_forecast_report(metrics, summary, forecast)
        col2.download_button("Download forecast PDF report", pdf, "AI_Load_Forecasting_Report.pdf", "application/pdf")
        st.dataframe(
            forecast,
            width="stretch",
            hide_index=True,
            column_config={
                "timestamp": st.column_config.DatetimeColumn("Date and time", format="DD MMM YYYY, HH:mm"),
                "forecast_load_kw": st.column_config.NumberColumn("Forecast Load (kW)", format="%.2f"),
                "voltage_kv": st.column_config.NumberColumn("Est. Voltage (kV)", format="%.2f"),
                "current_a": st.column_config.NumberColumn("Derived Current (A)", format="%.1f"),
                "power_factor": st.column_config.NumberColumn("Est. Power Factor", format="%.3f"),
                "temperature_c": st.column_config.NumberColumn("Temperature (°C)", format="%.1f"),
                "humidity_pct": st.column_config.NumberColumn("Humidity (%)", format="%.1f"),
            },
        )

with tab_results:
    st.subheader("Leakage-safe holdout performance")
    formatted = metrics.copy()
    for column in ["mae_kw", "rmse_kw", "mape_pct", "r2"]:
        formatted[column] = formatted[column].map(lambda value: f"{value:.3f}")
    st.dataframe(formatted, width="stretch", hide_index=True)

    st.subheader("Selected-Date Load Comparison")
    if "forecast" not in st.session_state or st.session_state["forecast"].empty:
        st.info(
            "Select a date or date range in the **Predict Load** tab and click **Predict load** "
            "to view the comparison strictly for your selected dates."
        )
        if st.button("Compare default Tomorrow forecast", icon=":material/bolt:", key="results_default_compare"):
            default_fc = forecast_future(data, model, horizon, start_timestamp=start_timestamp)
            default_fc = estimate_forecast_electrical_params(default_fc, telemetry_data)
            st.session_state["forecast"] = default_fc
            st.rerun()

    left, right = st.columns([1.45, 1])
    with left:
        if "forecast" in st.session_state and not st.session_state["forecast"].empty:
            selected_fc = st.session_state["forecast"].copy()
            comparison = attach_historical_reference(selected_fc, data)
            reference_col = "historical_reference_kw"
            reference_label = "Historical reference load (2021 same day/hour)"
            uploaded_actuals = st.file_uploader(
                "Optional: Upload actual load CSV for the selected dates (`timestamp`, `load_kw`)",
                type=["csv"],
                key="selected_actuals_csv",
            )
            if uploaded_actuals is not None:
                try:
                    actual_df = pd.read_csv(uploaded_actuals)
                    if {"timestamp", "load_kw"}.issubset(actual_df.columns):
                        actual_df["timestamp"] = pd.to_datetime(actual_df["timestamp"])
                        merged = comparison.merge(
                            actual_df[["timestamp", "load_kw"]].rename(columns={"load_kw": "uploaded_actual_kw"}),
                            on="timestamp",
                            how="left",
                        )
                        if not merged["uploaded_actual_kw"].isna().all():
                            comparison = merged
                            reference_col = "uploaded_actual_kw"
                            reference_label = "Actual load (uploaded)"
                        else:
                            st.warning("Uploaded timestamps did not match the selected forecast dates; showing 2021 same-day/hour reference.")
                    else:
                        st.warning("Uploaded CSV must contain `timestamp` and `load_kw` columns.")
                except Exception as exc:
                    st.warning(f"Could not read uploaded actuals CSV: {exc}")

            period_str = f"{comparison['timestamp'].min():%d %b %Y} to {comparison['timestamp'].max():%d %b %Y}"
            fig = _build_selected_comparison_figure(
                comparison,
                reference_col,
                reference_label,
                f"Predicted Load vs {reference_label} ({period_str})",
            )
            st.plotly_chart(fig, width="stretch")
            if reference_col == "historical_reference_kw":
                st.caption(
                    f"Showing only your selected forecast dates ({period_str}). "
                    "Because measured actual data in the dataset covers 2021, the navy curve shows the 2021 measured load from the matching calendar day and hour."
                )
            else:
                st.caption(f"Showing uploaded actual load vs predicted load strictly for your selected dates ({period_str}).")
            st.download_button(
                "Download selected-date comparison CSV",
                comparison.to_csv(index=False).encode(),
                "selected_date_comparison.csv",
                "text/csv",
            )
    with right:
        imp_fig = px.bar(importance.head(12).sort_values("importance"), x="importance", y="feature", orientation="h", title="Feature Importance")
        imp_fig.update_traces(marker_color="#0B6E75")
        st.plotly_chart(imp_fig, width="stretch")

with tab_about:
    st.subheader("Methodology and safeguards")
    st.markdown(
        """
        - **Objective:** predict short-term active power demand for localized energy management.
        - **Inputs:** historical load, temperature, humidity, calendar cycles, 1/24/168-hour lags, and shifted rolling statistics.
        - **Preprocessing:** forward-fill missing values, IQR outlier detection/replacement, and training-only MinMax normalization.
        - **Core model:** TimeSeriesSplit-tuned Random Forest Regressor; compared with Linear Regression, ARIMA, and a 24-hour seasonal-naive baseline.
        - **Validation:** the last 20% of records are held out chronologically; no random shuffling is used.
        - **Leakage prevention:** voltage, current, and power factor are excluded from model training because they directly calculate active power; measured historical values are shown only as hover/inspection telemetry on the dashboard charts.
        - **Scope:** the substation dataset is used as a software-only microgrid-scale forecasting case study; the modular pipeline can be retrained on residential/campus smart-meter data.
        - **Limitations:** this is decision-support software, not an automatic grid controller. Forecast quality depends on data and future weather quality.
        """
    )
    st.markdown("**Dataset attribution:** Veeramsetty et al., *Electric power load dataset*, Mendeley Data, DOI 10.17632/tj54nv46hj.2, CC BY 4.0.")
    st.json(metadata, expanded=False)
