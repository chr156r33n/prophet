import streamlit as st
from prophet import Prophet
from prophet.plot import plot_components_plotly
import plotly.graph_objects as go
from backtesting import (parse_dates, make_model,
                         raw_predictions, rolling_cv, metrics, comparison, calibrate_intervals)
from forecast_config import DEFAULTS, TREATMENTS, dump_config, load_config, validate_columns
from importlib.metadata import version
from regressor_projection import METHODS, project_regressor
import pandas as pd
import numpy as np
from plotly.io import to_html
import zipfile
import io
import plotly.express as px
import hashlib

# ----------------------------
# Helpers
# ----------------------------
def plot_forecast_plotly(model: Prophet, forecast: pd.DataFrame, history: pd.DataFrame):
    """Plot historical observations and forecast without Prophet's plot_plotly."""
    fig = go.Figure()
    pred = forecast.sort_values("ds")
    if {"yhat_lower", "yhat_upper"}.issubset(pred.columns):
        fig.add_trace(go.Scatter(
            x=pred["ds"], y=pred["yhat_upper"], mode="lines",
            line=dict(width=0), hoverinfo="skip", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=pred["ds"], y=pred["yhat_lower"], mode="lines",
            line=dict(width=0), fill="tonexty",
            fillcolor="rgba(31, 119, 180, 0.18)",
            name=f"Prediction interval (target {model.interval_width:.0%})",
            hoverinfo="skip",
        ))
    fig.add_trace(go.Scatter(
        x=pred["ds"], y=pred["yhat"], mode="lines",
        name="Forecast", line=dict(color="#1f77b4"),
    ))
    if history is not None and not history.empty:
        fig.add_trace(go.Scatter(
            x=history["ds"], y=history["y_raw"], mode="markers",
            name="Historical observations", marker=dict(color="#444444", size=5),
        ))
    fig.update_layout(
        xaxis_title="Date", yaxis_title="Metric (raw scale)",
        hovermode="x unified",
    )
    return fig


def file_hash_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def coerce_numeric_allow_blanks(series: pd.Series) -> pd.Series:
    raw = series.astype(str).str.strip()
    raw = raw.str.replace(",", "", regex=False)
    return pd.to_numeric(raw, errors="coerce")

def find_true_non_numeric_examples(original_series: pd.Series, coerced: pd.Series, max_examples: int = 5):
    raw = original_series.astype(str).str.strip()
    na_like = {"", "nan", "NaN", "none", "None", "null", "NULL", "NA", "N/A"}
    bad_mask = coerced.isna() & ~raw.isin(na_like)
    examples = raw[bad_mask].dropna().unique()
    return list(examples[:max_examples])

def safe_log1p(y):
    return np.log1p(y)

def safe_expm1(y):
    return np.expm1(y)

def render_backtest(cv, title):
    st.subheader(title)
    st.caption("Raw-scale errors; bias and coverage are fractions. Seasonal-naive comparisons use identical eligible predictions.")
    st.dataframe(comparison(cv))
    with st.expander("Metrics by forecast lead"):
        st.dataframe(metrics(cv))
    with st.expander("CV predictions"):
        st.dataframe(cv)

def compute_baseline_history_view(model: Prophet, hist_df: pd.DataFrame, regressor_cols: list[str], use_log_y: bool):
    pred_in = hist_df[["ds"] + regressor_cols].copy() if regressor_cols else hist_df[["ds"]].copy()
    pred_out = model.predict(pred_in)

    out = pd.DataFrame({
        "ds": pd.to_datetime(pred_out["ds"]),
        "trend": pred_out["trend"].astype(float),
    })

    out = out.merge(hist_df[["ds", "y"]], on="ds", how="left").rename(columns={"y": "y_model_scale"})
    if use_log_y:
        out["y_actual"] = safe_expm1(out["y_model_scale"])
        out["baseline"] = safe_expm1(out["trend"])
    else:
        out["y_actual"] = out["y_model_scale"]
        out["baseline"] = out["trend"]

    out["ratio_actual_to_baseline"] = out["y_actual"] / out["baseline"].replace(0, np.nan)
    return out.sort_values("ds")

def stability_sweep_trends(train_df_model_scale: pd.DataFrame,
                           cps_values: list[float],
                           sps: float, seasonality_mode: str,
                           hist_ds: pd.Series, settings, freq):
    curves = []
    for cps in cps_values:
        m = make_model({**settings, "changepoint_prior_scale":float(cps)}, freq,
                       train_df_model_scale.ds.max(), [], [])
        m.fit(train_df_model_scale[["ds", "y"]], seed=settings["random_seed"])
        pred = m.predict(pd.DataFrame({"ds": hist_ds}))
        curves.append(pd.Series(pred["trend"].astype(float).values, name=str(cps)))
    trend_mat = pd.concat(curves, axis=1)
    return trend_mat

def short_history_scenario(train, df, future, forecast, cols, events, log_y, cps, sps, mode, standard_cols, event_cols, event_prior, prediction_inputs, settings, freq):
    # Complete cases only; never backfill unavailable historical observations.
    observed = train.dropna(subset=cols).sort_values("ds")
    if len(observed) < max(6, len(cols) + 3):
        raise ValueError("Too few complete regressor observations. Select fewer regressors.")
    start = observed["ds"].min()
    pre = train.loc[train["ds"] < start, ["ds", "y"] + standard_cols]
    if len(pre) < 12:
        raise ValueError("Short-history mode requires at least 12 pre-regime observations.")
    base = make_model({**settings, "manual_changepoints":""}, freq, pre.ds.max(), [], [])
    active = [c for c in standard_cols if pre[c].nunique() > 1]
    for c in active:
        if c in event_cols:
            base.add_regressor(c, prior_scale=event_prior, standardize=False, mode="additive")
        else:
            base.add_regressor(c)
    base.fit(pre[["ds", "y"] + active], seed=settings["random_seed"])
    expected = base.predict(observed[["ds"] + active])["yhat"].to_numpy()
    residual = observed["y"].to_numpy() - expected
    x = observed[cols].to_numpy(dtype=float)
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    z = (x - center) / scale
    intercept = residual.mean()
    # Fixed strong ridge penalty; no tuning on eleven observations.
    alpha = 10.0
    beta = np.linalg.solve(z.T @ z + alpha * np.eye(len(cols)), z.T @ (residual - intercept))
    st.write("Complete regressor observations:", len(observed), "Regime start:", start.date())
    st.dataframe(pd.DataFrame({"regressor": cols, "coefficient_per_sd_model_scale": beta}))
    dates = future.loc[future["ds"] > train["ds"].max(), ["ds"]].copy()
    if dates.empty:
        raise ValueError("Specify future periods or supply future rows for scenario modelling.")
    values = dates.merge(df[["ds"] + cols], on="ds", how="left")
    for c in cols:
        if c in events:
            values[c] = values[c].fillna(0)
        else:
            origin = observed["ds"].min()
            t = (observed["ds"] - origin).dt.total_seconds().to_numpy() / 86400
            future_t = (values["ds"] - origin).dt.total_seconds().to_numpy() / 86400
            slope, intercept_x = np.polyfit(t, observed[c].to_numpy(dtype=float), 1)
            projected = intercept_x + slope * future_t
            if observed[c].ge(0).all():
                projected = np.maximum(projected, 0)
            values[c] = values[c].fillna(pd.Series(projected, index=values.index))
    baseline = base.predict(dates.merge(prediction_inputs[["ds"] + active], on="ds", how="left"))["yhat"].to_numpy()
    adjusted = baseline + intercept + ((values[cols].to_numpy(dtype=float) - center) / scale) @ beta
    inv = np.expm1 if log_y else lambda v: v
    result = dates.copy()
    result["full_history_baseline"] = inv(forecast.set_index("ds").loc[dates["ds"], "yhat"].to_numpy())
    result["pre_regime_baseline"] = inv(baseline)
    result["new_normal"] = inv(baseline + intercept)
    result["regressor_adjusted"] = inv(adjusted)
    for c in cols:
        result["assumption_" + c] = values[c].to_numpy()
    st.warning("Scenario assumptions: missing future events default to zero; short-history regressors use a fitted linear trend unless future values are supplied (nonnegative historical series are floored at zero). Ridge penalty = 10; no causal interpretation or validated scenario intervals. Pre-regime model uses automatic changepoints.")
    return result


def suggest_event_like(cols: list[str]) -> list[str]:
    # Heuristic: people often name these like event_, shock_, promo_, campaign_
    prefixes = ("event", "shock", "promo", "campaign", "update", "algo")
    out = []
    for c in cols:
        lc = c.lower()
        if any(lc.startswith(p) for p in prefixes) or any(p in lc for p in prefixes):
            out.append(c)
    return out

# ----------------------------
# App
# ----------------------------
st.set_page_config(page_title="Prophet Forecasting App", layout="wide")

st.title("Prophet Forecasting App")
st.markdown(
    "This App takes Meta's Prophet Forecasting model and lets you apply it to SEO data to establish forecasts based on historic data. "
    "By Chris Green - https://www.chris-green.net/"
)

with st.expander("How to use this app"):
    st.markdown("""
    **Step 1. Upload your CSV file**  
    **Step 2. Select the forecast target and regressors in the sidebar (no re-upload needed)**  
    **Step 3. Run forecast**  
    **Step 4. (Optional) Backtest + Baseline tests**
    """)

# ----------------------------
# Session init
# ----------------------------
defaults = {
    "file_hash": None,
    "data_raw": None,               # original parsed dataframe
    "cols": None,                   # list of columns
    "date_col": None,
    "metric_col": None,
    "all_regressors": [],
    "target_regressor_settings": {},
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ----------------------------
# Sidebar config
# ----------------------------
st.sidebar.header("Forecast Settings")

# Import before instantiating any settings widgets.
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value
config_file = st.sidebar.file_uploader("Import forecast configuration (JSON)", type=["json"])
if st.sidebar.button("Apply imported configuration", disabled=config_file is None):
    try:
        imported = load_config(config_file.getvalue())
        for key, value in imported["settings"].items():
            st.session_state[key] = value
        st.session_state["imported_config"] = imported
        st.session_state["imported_applied_hash"] = None
        st.sidebar.success("Settings imported. Upload a CSV containing the saved target and regressors.")
    except Exception as e:
        st.sidebar.error(f"Configuration import failed: {e}")
if st.sidebar.button("Clear imported column mapping"):
    st.session_state.pop("imported_config", None)
    st.session_state.pop("imported_applied_hash", None)

with st.sidebar.form("config_form", clear_on_submit=False):
    st.subheader("Target and seasonality")
    use_log_y = st.checkbox("Model on log(1+y) scale", key="use_log_y")
    seasonality_mode = st.selectbox("Seasonality mode", ["additive","multiplicative"], key="seasonality_mode")
    yearly_order = st.number_input("Monthly yearly Fourier order", min_value=1, max_value=10, key="yearly_order")
    if use_log_y and seasonality_mode == "multiplicative":
        st.warning("Log-scale multiplicative seasonality can amplify errors. Prefer additive seasonality on the log scale.")
    changepoint_prior_scale = st.slider("Changepoint Prior Scale", 0.001, 1.0, step=0.001, key="changepoint_prior_scale")
    seasonality_prior_scale = st.slider("Seasonality Prior Scale", 1.0, 20.0, step=0.5, key="seasonality_prior_scale")
    manual_changepoints = st.text_area("Manual Changepoints (comma-separated ISO dates)", key="manual_changepoints")
    date_style = st.selectbox("Input dates", ["UK / ISO","US / ISO"], key="date_style")
    freq_choice = st.selectbox("Frequency", ["Infer Automatically","Daily","Weekly","Monthly","Yearly"], key="freq_choice")
    forecast_periods = st.number_input("Future periods if no future rows supplied", min_value=0, max_value=10000, step=1, key="forecast_periods")
    forecast_end = st.text_input("Fixed forecast end date (optional, YYYY-MM-DD)", key="forecast_end",
                                 help="Use 2027-12-31 to keep the same calendar-year endpoint after December actuals arrive.")
    st.subheader("Backtest (rolling origin)")
    run_backtest = st.checkbox("Run backtest (CV)", key="run_backtest")
    cv_mode = st.selectbox("Regressor evaluation", ["Predictive","Retrospective"], key="cv_mode",
                           help="Predictive: project standard regressors using training history only. Retrospective: use held-out regressor values (oracle).")
    st.selectbox("Standard regressor forecast method", METHODS, key="regressor_projection",
                 help="Used for missing future values and in predictive CV. Binary standard regressors carry forward; event flags default to zero. Supplied future values override projections in the final forecast.")
    st.caption("Monthly data uses these calendar-month windows:")
    bt_initial_months = st.number_input("Initial training months", min_value=12, max_value=1200, key="bt_initial_months")
    bt_period_months = st.number_input("Months between cutoffs", min_value=1, max_value=1200, key="bt_period_months")
    bt_horizon_months = st.number_input("Forecast horizon (months)", min_value=1, max_value=1200, key="bt_horizon_months")
    st.caption("Other frequencies use day windows:")
    bt_initial_days = st.number_input("Initial training window (days)", min_value=30, max_value=36500, key="bt_initial_days")
    bt_period_days = st.number_input("Period between cutoffs (days)", min_value=7, max_value=36500, key="bt_period_days")
    bt_horizon_days = st.number_input("Forecast horizon (days)", min_value=7, max_value=36500, key="bt_horizon_days")
    interval_width = st.number_input("Prediction interval coverage", min_value=0.5, max_value=0.99, step=0.01, key="interval_width")
    calibrate = st.checkbox("Widen monthly prediction intervals using CV residuals", key="calibrate")
    random_seed = st.number_input("Random seed", min_value=1, max_value=2147483647, key="random_seed")
    run_baseline_tests = st.checkbox("Run baseline tests (trend reliability)", key="run_baseline_tests")
    sweep_points = st.selectbox("Baseline stability sweep size", [3,5,7], key="sweep_points")
    applied = st.form_submit_button("Apply settings")

st.sidebar.divider()
run_clicked = st.sidebar.button("Run Forecast", type="primary")

# ----------------------------
# File upload + parse once
# ----------------------------
uploaded_file = st.file_uploader(
    "Upload your CSV file (first column = date; choose the forecast target afterwards)",
    type=["csv"]
)

if not uploaded_file:
    st.info("Upload a CSV to begin.")
    st.stop()

file_bytes = uploaded_file.getvalue()
fh = file_hash_bytes(file_bytes)

# New file -> reset dataset-specific state
if st.session_state.file_hash != fh:
    st.session_state.file_hash = fh
    st.session_state.data_raw = None
    st.session_state.cols = None
    st.session_state.date_col = None
    st.session_state.metric_col = None
    st.session_state.all_regressors = []
    st.session_state.target_regressor_settings = {}


# Parse data if not already parsed
if st.session_state.data_raw is None:
    try:
        data = pd.read_csv(io.BytesIO(file_bytes))
        if data.columns.duplicated().any():
            raise ValueError("Duplicate column names detected.")
        if data.empty:
            raise ValueError("The uploaded CSV contains no data.")
        if len(data.columns) < 2:
            raise ValueError("The file must have at least two columns: date and a forecast target.")
    except Exception as e:
        st.error(f"CSV parsing failed: {e}")
        st.exception(e)
        st.stop()
    st.session_state.data_raw = data
    st.session_state.cols = list(data.columns)

    st.session_state.date_col = data.columns[0]

data = st.session_state.data_raw.copy()
date_col = st.session_state.date_col
target_options = [c for c in data.columns if c != date_col]
target_key = "forecast_target_" + fh
imported = st.session_state.get("imported_config")
apply_mapping = imported is not None and st.session_state.get("imported_applied_hash") != fh

# Apply an imported target before rendering the selector. Validate against the
# full dataset, but never expose the current target as a regressor.
if apply_mapping:
    try:
        imported_target = imported["metric_column"]
        if imported_target not in target_options:
            raise ValueError(f"Imported forecast target '{imported_target}' is missing from this CSV.")
        validate_columns(imported, date_col, imported_target,
                         [c for c in target_options if c != imported_target])
    except ValueError as e:
        st.error(str(e) + " Clear the imported column mapping to continue with a different dataset.")
        st.stop()
    st.session_state[target_key] = imported_target
if target_key not in st.session_state:
    st.session_state[target_key] = target_options[0]
metric_col = st.sidebar.selectbox("Forecast target", target_options, key=target_key,
                                  help="Choose any non-date column. The target is automatically excluded from regressors.")
st.session_state.metric_col = metric_col
all_regressors = [c for c in target_options if c != metric_col]
st.session_state.all_regressors = all_regressors

st.write("Uploaded Data Preview:", data.head())
st.info(f"Date column: '{date_col}', Metric column: '{metric_col}'")
st.info(f"Available regressors: {', '.join(all_regressors) if all_regressors else '(none)'}")

# ----------------------------
# Regressor selection (no re-upload needed)
# ----------------------------
st.sidebar.subheader("Regressor treatments")
treatments = {}
# Keep treatments separately per target so switching between regions cannot
# silently reuse another region's demand assumptions. Persist outside widget
# state because Streamlit cleans up widgets not shown on the current rerun.
saved_treatments = st.session_state.target_regressor_settings
if apply_mapping:
    saved_treatments[metric_col] = {c: imported["regressors"].get(c, "Excluded") for c in all_regressors}
    st.session_state["imported_applied_hash"] = fh
target_treatments = saved_treatments.get(metric_col, {})
for c in all_regressors:
    key = "treatment_" + fh + repr((metric_col, c))
    if apply_mapping or key not in st.session_state:
        st.session_state[key] = target_treatments.get(c, "Event flag" if c.lower().startswith("event_") else "Excluded")
    treatments[c] = st.sidebar.selectbox(c, TREATMENTS, key=key)
saved_treatments[metric_col] = treatments.copy()
st.session_state.target_regressor_settings = saved_treatments
event_regressors = [c for c in all_regressors if treatments[c] == "Event flag"]
selected_regressors = [c for c in all_regressors if treatments[c] in ("Event flag", "Standard")]
short_cols = [c for c in all_regressors if treatments[c] == "Short-history"]
short_events = []
event_prior = st.sidebar.number_input("Event prior scale", min_value=0.001, max_value=10.0, step=0.01, key="event_prior")
settings = {k: st.session_state[k] for k in DEFAULTS}
runtime_versions = {package: version(package) for package in ("prophet", "pandas", "numpy", "streamlit")}
config_json = dump_config(settings, treatments, date_col, metric_col, runtime_versions)
st.sidebar.download_button("Export forecast configuration", config_json, file_name="forecast_config.json", mime="application/json")
if imported and imported.get("runtime_versions") and imported["runtime_versions"] != runtime_versions:
    st.warning("Runtime package versions differ from the imported configuration. Results may differ slightly.")
st.sidebar.caption("Regressor treatments are remembered separately for each target. Other columns are excluded unless selected (event_ columns default to event flags).")
st.sidebar.caption("Event flags must be 0 or 1. Blank event values default to zero; blank short-history values remain missing.")

# ----------------------------
# Validate + coerce types
# ----------------------------
try:
    data[date_col] = parse_dates(data[date_col], date_style)
    if data[date_col].isna().any():
        st.error(f"Invalid dates detected in column '{date_col}'.")
        st.stop()

    metric_coerced = coerce_numeric_allow_blanks(data[metric_col])
    bad_metric = find_true_non_numeric_examples(data[metric_col], metric_coerced)
    if bad_metric:
        st.error(f"Non-numeric values detected in metric column '{metric_col}'. Examples: {', '.join(bad_metric)}")
        st.stop()
    if not np.isfinite(metric_coerced.dropna()).all() or metric_coerced.dropna().lt(0).any():
        raise ValueError("Target must be finite and nonnegative.")
    if data[date_col].duplicated().any():
        raise ValueError("Duplicate observation dates.")
    data[metric_col] = metric_coerced

    for reg_col in selected_regressors + short_cols:
        reg_coerced = coerce_numeric_allow_blanks(data[reg_col])
        bad_reg = find_true_non_numeric_examples(data[reg_col], reg_coerced)
        if bad_reg:
            st.error(f"Non-numeric values detected in regressor '{reg_col}'. Examples: {', '.join(bad_reg)}")
            st.stop()
        if reg_col in event_regressors and not reg_coerced.dropna().isin([0, 1]).all():
            raise ValueError(f"Event flag {reg_col} must contain only 0, 1 or blanks.")
        if not np.isfinite(reg_coerced.dropna()).all():
            raise ValueError(f"Regressor {reg_col} contains non-finite values.")
        data[reg_col] = reg_coerced

except Exception as e:
    st.error(f"Failed to validate/coerce the uploaded file: {e}")
    st.exception(e)
    st.stop()

# ----------------------------
# Only run heavy work on button click
# ----------------------------
if not run_clicked:
    st.info("Pick regressors in the sidebar, then click **Run Forecast**.")
    st.stop()

# ----------------------------
# Main logic
# ----------------------------
try:
    df = data.rename(columns={date_col: "ds", metric_col: "y_raw"}).copy()
    df = df.sort_values("ds").reset_index(drop=True)

    # Apply target transform (model scale)
    df["y"] = safe_log1p(df["y_raw"]) if use_log_y else df["y_raw"]

    # Resolve frequency using current pandas offset aliases.
    if freq_choice == "Infer Automatically":
        inferred = pd.infer_freq(df["ds"]) if len(df) >= 3 else None
        if inferred:
            freq = inferred
            st.info(f"Inferred frequency: {freq}")
        else:
            freq = "D"
            st.warning("Could not infer frequency. Defaulting to Daily ('D').")
    else:
        freq_map = {"Daily": "D", "Weekly": "W", "Monthly": "MS", "Yearly": "YE"}
        freq = freq_map[freq_choice]
        if freq_choice == "Weekly" and df["ds"].dt.dayofweek.nunique() == 1:
            freq = "W-" + ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"][df["ds"].dt.dayofweek.iloc[0]]
        elif freq_choice == "Yearly" and df["ds"].dt.is_year_start.all():
            freq = "YS"

    st.write("Processed Data (pre-resample):", df[["ds", "y_raw", "y"] + selected_regressors].head())

    with st.spinner("Running forecast..."):
        # Reject misaligned dates instead of silently dropping observations.
        original_dates = pd.DatetimeIndex(df["ds"])
        aligned_dates = pd.date_range(original_dates.min(), original_dates.max(), freq=freq)
        if not original_dates.isin(aligned_dates).all():
            raise ValueError(f"Some input dates do not align with frequency {freq}. Choose the correct frequency.")
        df = df.set_index("ds").asfreq(freq).reset_index()
        cv_input = df.copy()  # preserve missing values for fold-local preprocessing

        # Separate historical dates from future dates before filling regressors.
        last_actual = df.loc[df["y_raw"].notna(), "ds"].max()
        if pd.isna(last_actual):
            st.error("No historical (non-null) metric values found to train on.")
            st.stop()
        first_actual = df.loc[df.y_raw.notna(), "ds"].min()
        historical = df["ds"] <= last_actual
        for reg_col in selected_regressors:
            hist_values = df.loc[historical, reg_col]
            if hist_values.isna().any():
                st.warning(f"Regressor '{reg_col}' has missing historical values. Filling historical gaps only.")
                if reg_col in event_regressors:
                    hist_values = hist_values.fillna(0.0)
                else:
                    hist_values = hist_values.ffill()
                if hist_values.loc[df.loc[historical,"ds"] >= first_actual].isna().any():
                    raise ValueError(f"Regressor '{reg_col}' has missing values during target history. Supply values or use Short-history mode.")
                df.loc[historical, reg_col] = hist_values

        train_df = df.loc[df["y_raw"].notna()].copy()
        missing_future_df = df.loc[~historical].copy()

        # Build model
        model = make_model(settings, freq, last_actual, selected_regressors, event_regressors)
        model.fit(train_df[["ds", "y"] + selected_regressors], seed=random_seed)

        # Predict historical dates with their real regressors and future dates
        # with supplied values or explicit defaults.
        if forecast_end.strip():
            end = pd.to_datetime(forecast_end, format="%Y-%m-%d", errors="raise")
            if end <= last_actual:
                raise ValueError("Fixed forecast end must be after the last actual observation.")
            future = pd.DataFrame({"ds": pd.date_range(df.ds.min(), end, freq=freq)})
        elif not missing_future_df.empty:
            future = df[["ds"]].copy()
            st.info(f"Detected {len(missing_future_df)} future rows. Forecasting those dates from your file.")
        else:
            future = model.make_future_dataframe(periods=int(forecast_periods), freq=freq)
            # Include internal historical gaps as well as observed training dates.
            future = pd.concat([df[["ds"]], future[["ds"]]], ignore_index=True).drop_duplicates().sort_values("ds").reset_index(drop=True)

        # Earlier rows may provide regressor-only history, not target predictions.
        future = future[future.ds >= first_actual].reset_index(drop=True)
        future = future.merge(df[["ds"] + selected_regressors], on="ds", how="left", validate="one_to_one")
        future_mask = future["ds"] > last_actual
        regressor_assumptions = future.loc[future_mask, ["ds"]].copy()
        if selected_regressors and future_mask.any():
            for reg_col in selected_regressors:
                supplied = future.loc[future_mask, ["ds", reg_col]].set_index("ds")[reg_col]
                if reg_col in event_regressors:
                    future.loc[future_mask, reg_col] = supplied.fillna(0).to_numpy()
                    regressor_assumptions["source__"+reg_col] = np.where(supplied.notna(), "Supplied", "Event default zero")
                else:
                    projection = project_regressor(cv_input.loc[cv_input.ds <= last_actual],
                                                   future.loc[future_mask, "ds"], reg_col, settings, freq, supplied)
                    future.loc[future_mask, reg_col] = projection.value.to_numpy()
                    regressor_assumptions["source__"+reg_col] = projection.source.to_numpy()
                regressor_assumptions[reg_col] = future.loc[future_mask, reg_col].to_numpy()
            st.subheader("Future regressor assumptions")
            st.caption("Supplied values override final projections. Predictive CV uses only data available by each cutoff.")
            st.dataframe(regressor_assumptions)
        for reg_col in selected_regressors:
            if future[reg_col].isna().any():
                raise ValueError(f"Regressor '{reg_col}' still contains missing prediction values.")

        np.random.seed(random_seed)
        forecast = model.predict(future)
        event_impact = None
        if event_regressors:
            event_impact = forecast[["ds"] + event_regressors].copy()
            st.subheader("Estimated event contributions (model scale)")
            st.dataframe(event_impact.loc[future[event_regressors].ne(0).any(axis=1).to_numpy()])
        scenario = None
        if short_cols:
            scenario = short_history_scenario(train_df, df, future, forecast, short_cols, short_events, use_log_y, changepoint_prior_scale, seasonality_prior_scale, seasonality_mode, selected_regressors, event_regressors, event_prior, future, settings, freq)
            st.subheader("Short-history regressor scenarios (exploratory)")
            st.caption("Baseline forecast remains unchanged. Adjusted scenarios are not validated predictions and have no calibrated intervals.")
            st.dataframe(scenario)
            st.plotly_chart(px.line(scenario, x="ds", y=["full_history_baseline", "pre_regime_baseline", "new_normal", "regressor_adjusted"]), use_container_width=True)

        # Convert yhat back to raw scale for display if log used
        pred = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        pred["ds"] = pd.to_datetime(pred["ds"])

        pred = raw_predictions(pred, use_log_y, train_df.y_raw.max()).rename(columns={
            "yhat":"yhat_raw", "yhat_lower":"yhat_lower_raw", "yhat_upper":"yhat_upper_raw"})
        pred["prophet_lower_raw"] = pred.yhat_lower_raw
        pred["prophet_upper_raw"] = pred.yhat_upper_raw
        pred["calibration_n"] = 0

        # No stale session cache: run both comparisons from this exact configuration.
        cv_df = perf_df = cv_base = perf_base = None
        if run_backtest:
            st.caption("Monthly backtests use complete calendar-month horizons. Overlapping folds are not independent.")
            if selected_regressors and cv_mode == "Predictive":
                st.caption("Standard regressor projection method: " + settings["regressor_projection"])
            if selected_regressors and cv_mode == "Retrospective":
                st.warning("Retrospective/oracle CV uses actual held-out regressor values; not a deployable forecast.")
            if short_cols:
                st.info("CV evaluates the primary Prophet model, not short-history scenarios.")
            if manual_changepoints.strip():
                st.warning("Manual changepoints are restricted to each training period; dates chosen using hindsight may still cause optimism.")
            try:
                with st.spinner("Running rolling backtests..."):
                    cv_df = rolling_cv(cv_input, settings, freq, selected_regressors, event_regressors)
                    perf_df = metrics(cv_df)
                    if run_baseline_tests:
                        cv_base = cv_df.copy() if not selected_regressors else rolling_cv(cv_input, settings, freq)
                        perf_base = metrics(cv_base)
                if calibrate and (not selected_regressors or cv_mode == "Predictive"):
                    pred = calibrate_intervals(pred, cv_df, last_actual, freq, interval_width)
                    count = int((pred.calibration_n > 0).sum())
                    st.caption(f"Empirically widened intervals for {count} future dates (minimum 8 distinct validation targets per lead, more for high coverage). Other dates retain Prophet intervals. Coverage shown is uncalibrated; widened intervals are exploratory, not independently validated.")
            except Exception as e:
                cv_df = perf_df = cv_base = perf_base = None
                st.error(f"Backtest rejected: {e}. Forecast may be inspected, but no backtest results will be exported.")
        if cv_df is not None:
            render_backtest(cv_df, "Backtest Results (Main model)")
        if cv_base is not None:
            render_backtest(cv_base, "Baseline-only backtest (no regressors)")

        # Combine history + predictions for matrix, using raw scale
        hist = df.loc[df.ds >= first_actual, ["ds", "y_raw"]].copy()
        combined = pd.merge(
            hist,
            pred[["ds", "yhat_raw", "yhat_lower_raw", "yhat_upper_raw", "prophet_lower_raw", "prophet_upper_raw", "calibration_n"]],
            on="ds",
            how="outer"
        ).sort_values("ds")

        combined["final"] = combined["y_raw"].combine_first(combined["yhat_raw"])
        combined["year"] = combined["ds"].dt.year
        combined["month"] = combined["ds"].dt.month

        matrix = combined.pivot_table(index="month", columns="year", values="final", aggfunc="mean").round(2)
        if matrix.shape[1] >= 2:
            prev, curr = matrix.columns[-2], matrix.columns[-1]
            denom = matrix[prev].replace(0, pd.NA)
            matrix["% Change"] = ((matrix[curr] - matrix[prev]) / denom).astype(float).round(4) * 100

        st.write("Forecast Matrix (Monthly by Year):")
        st.dataframe(matrix)

        st.write("Year-on-Year Comparison Line Chart:")
        plot_mat = matrix.drop(columns=["% Change"], errors="ignore")
        yoy = plot_mat.reset_index().melt(id_vars="month", var_name="year", value_name="value")
        fig_yoy = px.line(
            yoy, x="month", y="value", color="year",
            labels={"month": "Month", "value": "Metric"}
        )
        st.plotly_chart(fig_yoy, use_container_width=True)

        st.write("Forecast Plot:")
        fig_forecast = plot_forecast_plotly(model, pred.rename(columns={
            "yhat_raw":"yhat","yhat_lower_raw":"yhat_lower","yhat_upper_raw":"yhat_upper"}), train_df)
        st.plotly_chart(fig_forecast, use_container_width=True)

        st.write("Decomposition Plot:")
        fig_decomp = plot_components_plotly(model, forecast)
        st.plotly_chart(fig_decomp, use_container_width=True)

        # -----------------------
        # Baseline tests (trend reliability)
        # -----------------------
        if run_baseline_tests:
            st.header("Baseline tests")

            st.caption(
                "These tests treat baseline as the model trend. If baseline is unstable here, it will be unreliable in planning."
            )

            st.subheader("Baseline vs Actual (history)")
            baseline_hist = compute_baseline_history_view(
                model,
                train_df[["ds", "y"] + selected_regressors],
                selected_regressors,
                use_log_y
            )
            st.dataframe(baseline_hist.head(30))

            fig_base = px.line(
                baseline_hist,
                x="ds",
                y=["y_actual", "baseline"],
                labels={"value": "Metric", "variable": ""},
                title="History: Actual vs Baseline (trend)"
            )
            st.plotly_chart(fig_base, use_container_width=True)

            fig_ratio = px.line(
                baseline_hist,
                x="ds",
                y="ratio_actual_to_baseline",
                labels={"ratio_actual_to_baseline": "Actual / Baseline"},
                title="History: Actual divided by Baseline (trend)"
            )
            st.plotly_chart(fig_ratio, use_container_width=True)

            # Baseline stability sweep (trend sensitivity to CPS)
            st.subheader("Baseline stability sweep (trend sensitivity)")
            base = float(changepoint_prior_scale)
            if sweep_points == 3:
                cps_values = sorted({max(0.001, base * 0.5), base, min(1.0, base * 2.0)})
            elif sweep_points == 5:
                cps_values = sorted({
                    max(0.001, base * 0.25),
                    max(0.001, base * 0.5),
                    base,
                    min(1.0, base * 1.5),
                    min(1.0, base * 2.0),
                })
            else:
                cps_values = sorted({
                    max(0.001, base * 0.2),
                    max(0.001, base * 0.4),
                    max(0.001, base * 0.7),
                    base,
                    min(1.0, base * 1.3),
                    min(1.0, base * 1.7),
                    min(1.0, base * 2.2),
                })

            hist_ds = train_df["ds"].sort_values().reset_index(drop=True)
            trend_mat = stability_sweep_trends(
                train_df_model_scale=train_df[["ds", "y"]],
                cps_values=cps_values,
                sps=seasonality_prior_scale,
                seasonality_mode=seasonality_mode,
                hist_ds=hist_ds, settings=settings, freq=freq
            )
            trend_mean = trend_mat.mean(axis=1)
            trend_std = trend_mat.std(axis=1)
            denom = trend_mean.replace(0, np.nan).abs()
            stability_cv = (trend_std / denom).replace([np.inf, -np.inf], np.nan)
            stability_score = float(np.nanmedian(stability_cv.values))
            st.metric("Baseline stability score (median CV of trend)", f"{stability_score:.4f}")

            # Convert to raw scale if log used
            if use_log_y:
                plot_df = pd.DataFrame({"ds": hist_ds})
                for col in trend_mat.columns:
                    plot_df[f"trend_cps_{col}"] = safe_expm1(trend_mat[col].astype(float).values)
            else:
                plot_df = pd.DataFrame({"ds": hist_ds})
                for col in trend_mat.columns:
                    plot_df[f"trend_cps_{col}"] = trend_mat[col].astype(float).values

            line_cols = [c for c in plot_df.columns if c.startswith("trend_cps_")]
            long_trend = plot_df.melt(id_vars="ds", value_vars=line_cols, var_name="variant", value_name="baseline")
            long_trend["variant"] = long_trend["variant"].str.replace("trend_cps_", "CPS=")

            fig_sweep = px.line(
                long_trend,
                x="ds",
                y="baseline",
                color="variant",
                title="Baseline (trend) across CPS variants (baseline-only models)"
            )
            st.plotly_chart(fig_sweep, use_container_width=True)

        # -----------------------
        # Prepare download ZIP
        # -----------------------
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr("forecast_config.json", config_json)
            if selected_regressors and not regressor_assumptions.empty:
                zf.writestr("future_regressor_values.csv", regressor_assumptions.to_csv(index=False))
            if scenario is not None:
                zf.writestr("short_history_scenarios.csv", scenario.to_csv(index=False))
            if event_impact is not None:
                zf.writestr("event_contributions_model_scale.csv", event_impact.to_csv(index=False))
            zf.writestr("regressor_configuration.csv", pd.DataFrame({"column": list(treatments), "treatment": list(treatments.values()), "event_prior_scale": event_prior}).to_csv(index=False))
            csv_combined = io.StringIO()
            combined.to_csv(csv_combined, index=False)
            zf.writestr("combined_data.csv", csv_combined.getvalue())

            csv_matrix = io.StringIO()
            matrix.to_csv(csv_matrix, index=True)
            zf.writestr("forecast_matrix.csv", csv_matrix.getvalue())

            zf.writestr("yoy_comparison.html", to_html(fig_yoy, full_html=True, include_plotlyjs="cdn"))
            zf.writestr("forecast.html", to_html(fig_forecast, full_html=True, include_plotlyjs="cdn"))
            zf.writestr("components.html", to_html(fig_decomp, full_html=True, include_plotlyjs="cdn"))

            if run_backtest and cv_df is not None and perf_df is not None:
                csv_cv = io.StringIO()
                cv_df.to_csv(csv_cv, index=False)
                zf.writestr("backtest_cv_predictions.csv", csv_cv.getvalue())

                csv_perf = io.StringIO()
                perf_df.to_csv(csv_perf, index=False)
                zf.writestr("backtest_performance_metrics.csv", csv_perf.getvalue())
                zf.writestr("backtest_model_comparison.csv", comparison(cv_df).to_csv(index=False))

            if run_baseline_tests and run_backtest:
                if cv_base is not None and perf_base is not None:
                    csv_cvb = io.StringIO()
                    cv_base.to_csv(csv_cvb, index=False)
                    zf.writestr("baseline_only_backtest_cv_predictions.csv", csv_cvb.getvalue())

                    csv_perfb = io.StringIO()
                    perf_base.to_csv(csv_perfb, index=False)
                    zf.writestr("baseline_only_backtest_performance_metrics.csv", csv_perfb.getvalue())
                    zf.writestr("baseline_only_model_comparison.csv", comparison(cv_base).to_csv(index=False))

        buffer.seek(0)
        st.success("Done. Download your results below.")
        st.download_button(
            "Download Results",
            data=buffer,
            file_name="forecast_results.zip",
            mime="application/zip",
        )

except Exception as e:
    st.error(f"Forecast processing failed: {e}")
    st.exception(e)

