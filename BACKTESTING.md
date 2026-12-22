# Forecast and backtest reproducibility

1. Upload the CSV (date column first, target second). Dates accept ISO YYYY-MM-DD or the selected UK/US slash-date convention.
2. In Forecast Settings, choose frequency and model parameters, then Apply settings. Monthly defaults: raw target, additive seasonality, Fourier order 3, initial training window 24 months and 12-month evaluation horizon, one month between cutoffs.
3. For a fixed calendar-year forecast, enter the year-end date (e.g. 2027-12-31). If no fixed end is provided, supplied future rows take priority over the requested number of future periods.
4. Select regressor treatments, run the forecast, and save the results ZIP. It contains forecast_config.json; the same configuration can be exported separately from the sidebar.
5. Later, upload the revised CSV, import forecast_config.json, click Apply imported configuration, and Run Forecast. The target/date column names must match; configured active regressors must exist. New columns are excluded by default when importing. Reimport the most recent config if you modified the settings after import. The JSON stores package versions and the app warns on version changes; identical config is not a guarantee of identical output across versions or changed observations.

## Evaluation

- Predictive CV fits a fresh model at each cutoff; regular regressors use last-known values, events default to zero. This evaluates the carry-forward assumption, not an externally forecast Trends series. Retrospective CV is explicitly oracle evaluation and may use actual validation regressors. Neither mode validates short-history scenario adjustments.
- Missing standard regressor values are forward-filled within each training fold only. Unseen or constant regressors are not fitted within a fold. Manual changepoints are restricted to training dates, but hindsight selection can still bias evaluation.
- Monthly horizons are calendar months; only complete validation horizons are scored. Other frequencies use day windows. All absolute errors are calculated on raw target units; MAPE and interval coverage are fractions, and signed bias is total error divided by actual total.
- The seasonal-naive benchmark uses the previous year's observation only when it was available at cutoff. Compare paired rows rather than comparing the all-fold Prophet score to an incomplete naive benchmark. Monthly overlapping windows are not independent.
- Invalid/non-finite, negative point forecasts or explosive predictions over 100 times the training maximum are rejected, not scored. Backtests are recomputed when the forecast runs rather than cached.
- Optional exploratory empirical widening uses absolute held-out residuals at the same monthly lead (at least eight distinct validation targets, more at high coverage levels), and never narrows Prophet's bounds. It does not extrapolate beyond evaluated leads, is not applied to oracle regressor CV, and has not been independently calibrated/validated. Original bounds and calibration sample counts remain in combined_data.csv.
- Run locally using the repository requirements and Python 3.12: `python -m unittest discover -s tests -v`. The Streamlit integration test uses the recent AppTest file-uploader API (tested with Streamlit 1.69.0).

