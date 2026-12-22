"""Point forecasts of standard regressors, fitted only to available history."""
import numpy as np
import pandas as pd

METHODS = ["Carry-forward", "Seasonal naive", "Independent Prophet"]


def _lag(freq):
    offset = pd.tseries.frequencies.to_offset(freq)
    if isinstance(offset, pd.offsets.MonthBegin):
        return pd.offsets.MonthBegin(12)
    if isinstance(offset, pd.offsets.MonthEnd):
        return pd.offsets.MonthEnd(12)
    if isinstance(offset, pd.offsets.Week):
        return pd.Timedelta(weeks=52)
    return pd.DateOffset(years=1)


def _prophet_points(observed, dates, freq, seed, model_class=None):
    if model_class is None:
        from prophet import Prophet
        model_class = Prophet
    offset = pd.tseries.frequencies.to_offset(freq)
    annual = isinstance(offset, (pd.offsets.YearBegin, pd.offsets.YearEnd))
    monthly = isinstance(offset, (pd.offsets.MonthBegin, pd.offsets.MonthEnd))
    # Require two cycles for annual seasonality; annual series have no within-year seasonality.
    minimum = 3 if annual else 24
    span_ok = annual or (monthly and (observed.index[-1].to_period("M") - observed.index[0].to_period("M")).n >= 23) or (not monthly and (observed.index[-1]-observed.index[0]).days >= 700)
    if len(observed) < minimum or not span_ok:
        raise ValueError("Independent Prophet needs at least two years of regressor history (24 monthly observations); annual series need three observations.")
    model = model_class(growth="linear", seasonality_mode="additive",
                        yearly_seasonality=False if annual else 3,
                        weekly_seasonality=isinstance(offset, pd.offsets.Day),
                        daily_seasonality=False, changepoint_prior_scale=.05,
                        seasonality_prior_scale=10., uncertainty_samples=0)
    train = observed.rename("y").rename_axis("ds").reset_index()
    model.fit(train, seed=seed)
    values = model.predict(pd.DataFrame({"ds":dates})).set_index("ds").yhat.reindex(dates)
    if observed.ge(0).all():
        values = values.clip(lower=0)
    if not np.isfinite(values).all() or (values.abs() > max(1., observed.abs().max())*100).any():
        raise ValueError("Independent Prophet returned invalid or explosive regressor projections.")
    return values


def project_regressor(history, dates, column, settings, freq, supplied=None, model_class=None):
    """History ends at cutoff. Supplied future values are optional production overrides, never CV inputs.

    Returns values and provenance aligned to requested dates. Binary standard
    regressors are persistent intervention states, not continuous demand series.
    """
    dates = pd.DatetimeIndex(dates)
    out = pd.DataFrame(index=dates, columns=["value","source"])
    if dates.empty:
        return out
    if history.empty or dates.min() <= history.ds.max():
        raise ValueError("Regressor projection dates must follow the training history.")
    observed = history.set_index("ds")[column].sort_index().dropna().astype(float)
    if observed.empty or not np.isfinite(observed).all():
        raise ValueError(f"Regressor {column} has no finite observations.")
    method = settings.get("regressor_projection", "Carry-forward")
    if method not in METHODS:
        raise ValueError(f"Unknown regressor projection method: {method}")
    state = observed.isin([0., 1.]).all()
    if state:
        method = "Carry-forward"
    # Expand through forecast gaps so seasonal recurrence works for >12 months.
    offset = pd.tseries.frequencies.to_offset(freq)
    grid = pd.date_range(history.ds.max()+offset, dates.max(), freq=freq)
    if not dates.isin(grid).all():
        raise ValueError(f"Regressor {column} forecast dates do not align with {freq}.")
    supplied = pd.Series(dtype=float) if supplied is None else supplied.astype(float).dropna()
    if not np.isfinite(supplied).all():
        raise ValueError(f"Regressor {column} supplied values are non-finite.")
    source = pd.Series(index=grid,dtype=object)
    values = pd.Series(index=grid,dtype=float)
    known = observed.reindex(pd.date_range(observed.index.min(), history.ds.max(), freq=freq)).ffill().to_dict()
    if method == "Independent Prophet" and observed.nunique() > 1:
        missing_dates = grid[~grid.isin(supplied.index)]
        points = _prophet_points(observed, missing_dates, freq, settings.get("random_seed",42), model_class) if len(missing_dates) else pd.Series(dtype=float)
    else:
        points = pd.Series(dtype=float)
    last = observed.iloc[-1]
    for date in grid:
        if date in supplied.index:
            value, label = supplied.loc[date], "Supplied"
        elif method == "Carry-forward" or observed.nunique() == 1:
            value, label = last, "Carry-forward (binary state)" if state else "Carry-forward (constant)" if observed.nunique()==1 else method
        elif method == "Seasonal naive":
            lagged = date - _lag(freq)
            if lagged not in known or not np.isfinite(known[lagged]):
                raise ValueError(f"Regressor {column}: no previous-season value for {date.date()}. Supply longer history or select carry-forward.")
            value, label = known[lagged], method
        else:
            value, label = points.loc[date], method
        known[date] = value
        last = value
        values.loc[date] = value
        source.loc[date] = label
    out["value"] = values.reindex(dates).astype(float)
    out["source"] = source.reindex(dates)
    return out
