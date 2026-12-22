"""Rolling-origin evaluation on raw target units; no held-out values in predictive mode."""
import numpy as np
import pandas as pd
from regressor_projection import project_regressor


def parse_dates(values, style="UK / ISO"):
    strings = values.astype(str).str.strip()
    iso = strings.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    slash = strings.str.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}")
    result = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    result.loc[iso] = pd.to_datetime(strings[iso], format="%Y-%m-%d", errors="coerce")
    fmt = "%d/%m/%Y" if style == "UK / ISO" else "%m/%d/%Y"
    result.loc[slash] = pd.to_datetime(strings[slash], format=fmt, errors="coerce")
    if result.isna().any():
        raise ValueError("Invalid dates; use YYYY-MM-DD or the selected slash-date format.")
    return result


def monthly_frequency(freq):
    return isinstance(pd.tseries.frequencies.to_offset(freq), (pd.offsets.MonthBegin, pd.offsets.MonthEnd))


def model_kwargs(settings, freq, cutoff=None):
    cps = parse_dates(pd.Series([v.strip() for v in settings["manual_changepoints"].split(",") if v.strip()]), settings["date_style"])
    if cutoff is not None:
        cps = cps[cps <= cutoff]
    kwargs = dict(changepoint_prior_scale=settings["changepoint_prior_scale"],
                  seasonality_prior_scale=settings["seasonality_prior_scale"],
                  seasonality_mode=settings["seasonality_mode"],
                  interval_width=settings["interval_width"])
    if monthly_frequency(freq):
        kwargs.update(yearly_seasonality=settings["yearly_order"], weekly_seasonality=False, daily_seasonality=False)
    if settings["manual_changepoints"].strip():
        kwargs["changepoints"] = cps.tolist()
    return kwargs


def make_model(settings, freq, cutoff, active, events, model_class=None):
    if model_class is None:
        from prophet import Prophet
        model_class = Prophet
    model = model_class(**model_kwargs(settings, freq, cutoff))
    for col in active:
        if col in events:
            model.add_regressor(col, prior_scale=settings["event_prior"], standardize=False, mode="additive")
        else:
            model.add_regressor(col)
    return model


def raw_predictions(frame, log_y, max_training=None):
    result = frame.copy()
    cols = [c for c in ["y", "yhat", "yhat_lower", "yhat_upper"] if c in result]
    with np.errstate(over="ignore", invalid="ignore"):
        if log_y:
            result[cols] = np.expm1(result[cols].astype(float))
    if not np.isfinite(result[cols].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite predictions after inverse transformation.")
    if (result[[c for c in ["y", "yhat"] if c in result]] < 0).any().any():
        raise ValueError("Negative target or point forecast; check transform and model configuration.")
    if max_training is not None and (result[["yhat", "yhat_upper"]] > max(1., max_training) * 100).any().any():
        raise ValueError("Explosive predictions (>100× maximum training value); simplify the model.")
    if (result.yhat_lower > result.yhat_upper).any():
        raise ValueError("Reversed uncertainty limits.")
    # Nonnegative support for visit counts; do not change the point estimate.
    result["yhat_lower"] = result.yhat_lower.clip(lower=0)
    result["yhat_upper"] = result.yhat_upper.clip(lower=0)
    return result


def fold_inputs(history, validation, regressors, events, mode, settings=None, freq="MS", projection_model_class=None):
    """Fill solely from training history, then use declared evaluation assumptions."""
    train = history.copy()
    future = validation[["ds"]].copy()
    active = []
    for col in regressors:
        series = train[col].fillna(0) if col in events else train[col].ffill()
        train[col] = series
        observed = series[train.y_raw.notna()].dropna()
        if observed.nunique() < 2:
            continue  # a constant/unseen regressor cannot be learned in this fold
        active.append(col)
        default = 0. if col in events else series.dropna().iloc[-1]
        if mode == "Retrospective":
            future[col] = validation[col].to_numpy()
            if col in events:
                future[col] = future[col].fillna(0)
            else:
                future[col] = future[col].ffill().fillna(default)
        elif col in events:
            future[col] = default
        else:
            projected = project_regressor(history, future.ds, col, settings or {}, freq,
                                          model_class=projection_model_class)
            future[col] = projected.value.to_numpy()
    train = train.dropna(subset=["y_raw"] + active)
    return train, future, active


def rolling_cv(data, settings, freq, regressors=(), events=(), model_class=None, projection_model_class=None):
    """Calendar-aligned monthly windows; day windows for other frequencies."""
    data = data.sort_values("ds").reset_index(drop=True)
    actual = data[data.y_raw.notna()]
    start, end = actual.ds.min(), actual.ds.max()
    monthly = monthly_frequency(freq)
    if monthly:
        initial, period, horizon = (settings[k] for k in ("bt_initial_months", "bt_period_months", "bt_horizon_months"))
        dates = pd.date_range(start, end, freq=freq)
        cutoffs = [(dates[i], dates[i+horizon]) for i in range(initial-1, len(dates)-horizon, period)]
    else:
        initial, period, horizon = (settings[k] for k in ("bt_initial_days", "bt_period_days", "bt_horizon_days"))
        cutoffs = [(c, c+pd.Timedelta(days=horizon)) for c in pd.date_range(start+pd.Timedelta(days=initial), end-pd.Timedelta(days=horizon), freq=f"{period}D")]
    if not cutoffs:
        raise ValueError("Insufficient history for a complete backtest window; reduce the horizon or initial window.")
    results = []
    for cutoff, end_date in cutoffs:
        hist = data[data.ds <= cutoff]
        valid = actual[(actual.ds > cutoff) & (actual.ds <= end_date)].copy()
        if valid.empty or (monthly and len(valid) != horizon):
            continue
        train, future, active = fold_inputs(hist, valid, regressors, events, settings["cv_mode"], settings, freq, projection_model_class)
        if len(train) < (initial if monthly else 2):
            continue
        train["y"] = np.log1p(train.y_raw) if settings["use_log_y"] else train.y_raw
        model = make_model(settings, freq, cutoff, active, events, model_class)
        model.fit(train[["ds", "y"] + active], seed=settings["random_seed"])
        old_state = np.random.get_state()
        try:
            np.random.seed(settings["random_seed"])
            prediction = model.predict(future)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
        finally:
            np.random.set_state(old_state)
        prediction = raw_predictions(prediction, settings["use_log_y"], train.y_raw.max())
        prediction = prediction.merge(valid[["ds", "y_raw"]].rename(columns={"y_raw":"y"}), on="ds", validate="one_to_one")
        prediction["cutoff"] = cutoff
        prediction["horizon"] = prediction.ds - cutoff
        if monthly:
            prediction["horizon_step"] = (prediction.ds.dt.year-cutoff.year)*12 + prediction.ds.dt.month-cutoff.month
        else:
            prediction["horizon_step"] = prediction.horizon.dt.days
        lookup = actual[actual.ds <= cutoff].set_index("ds").y_raw
        if monthly:
            # 12 months prior, preserving month-start vs month-end alignment.
            prior = prediction.ds - (pd.offsets.MonthBegin(12) if isinstance(pd.tseries.frequencies.to_offset(freq), pd.offsets.MonthBegin) else pd.offsets.MonthEnd(12))
        else:
            prior = prediction.ds - pd.DateOffset(years=1)
        prediction["seasonal_naive"] = prior.map(lookup)
        prediction["active_regressors"] = ", ".join(active)
        prediction["regressor_projection"] = settings.get("regressor_projection","Carry-forward") if settings["cv_mode"]=="Predictive" else "Retrospective"
        # Audit assumptions against observed validation values only after forecasting.
        for col in active:
            prediction["projected__"+col] = prediction.ds.map(future.set_index("ds")[col])
            prediction["observed__"+col] = prediction.ds.map(valid.set_index("ds")[col])
        results.append(prediction)
    if not results:
        raise ValueError("No complete eligible folds after checking missing observations and regressor history.")
    return pd.concat(results, ignore_index=True)


def score(frame, point="yhat"):
    sample = frame.dropna(subset=["y", point])
    if sample.empty:
        return dict(n=0, mse=np.nan, rmse=np.nan, mae=np.nan, mape=np.nan, mdape=np.nan, smape=np.nan, bias=np.nan, coverage=np.nan)
    y, p = sample.y.astype(float), sample[point].astype(float)
    error = p-y
    ape = error.abs()/y.abs().replace(0, np.nan)
    mse = (error**2).mean()
    out = dict(n=len(sample), mse=mse, rmse=np.sqrt(mse), mae=error.abs().mean(),
               mape=ape.mean(), mdape=ape.median(),
               smape=(2*error.abs()/(y.abs()+p.abs()).replace(0,np.nan)).mean(),
               bias=error.sum()/y.sum() if y.sum() else np.nan,
               coverage=((y >= sample.yhat_lower) & (y <= sample.yhat_upper)).mean() if point=="yhat" else np.nan)
    if not np.isfinite([out["mse"],out["mae"],out["rmse"]]).all():
        raise ValueError("Non-finite error metrics.")
    return out


def metrics(cv):
    return pd.DataFrame([{"horizon_step": step, "horizon": group.horizon.median(), **score(group)}
                         for step, group in cv.groupby("horizon_step")])


def comparison(cv):
    paired = cv.dropna(subset=["seasonal_naive"])
    if paired.empty:
        return pd.DataFrame([{"model":"Prophet (all folds)", **score(cv)}])
    return pd.DataFrame([{"model":"Prophet (all folds)", **score(cv)},
                         {"model":"Prophet (paired)", **score(paired)},
                         {"model":"Seasonal naive (paired)", **score(paired, "seasonal_naive")}])


def calibrate_intervals(pred, cv, last_actual, freq, width, minimum=8):
    """Conservative empirical widening; one error per target per lead, no extrapolation."""
    calibrated = pred.copy()
    calibrated["calibration_n"] = 0
    if not monthly_frequency(freq):
        return calibrated
    for idx, row in calibrated[calibrated.ds > last_actual].iterrows():
        step = (row.ds.year-last_actual.year)*12 + row.ds.month-last_actual.month
        eligible = cv[cv.horizon_step == step].sort_values("cutoff").drop_duplicates("ds", keep="last")
        n = len(eligible)
        rank = int(np.ceil((n+1)*width))
        if n < minimum or rank > n:
            continue
        errors = np.sort(np.abs(eligible.yhat-eligible.y))
        radius = errors[rank-1]
        calibrated.loc[idx, "yhat_lower_raw"] = max(0, min(row.yhat_lower_raw, row.yhat_raw-radius))
        calibrated.loc[idx, "yhat_upper_raw"] = max(row.yhat_upper_raw, row.yhat_raw+radius)
        calibrated.loc[idx, "calibration_n"] = n
    return calibrated
