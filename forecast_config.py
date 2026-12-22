"""Versioned, data-independent forecast configuration."""
import json
import math
from regressor_projection import METHODS

DEFAULTS = {
    "use_log_y": False, "seasonality_mode": "additive", "yearly_order": 3,
    "changepoint_prior_scale": 0.05, "seasonality_prior_scale": 10.0,
    "manual_changepoints": "", "date_style": "UK / ISO", "freq_choice": "Infer Automatically",
    "forecast_periods": 0, "forecast_end": "", "run_backtest": False,
    "bt_initial_days": 730, "bt_period_days": 30, "bt_horizon_days": 90,
    "bt_initial_months": 24, "bt_period_months": 1, "bt_horizon_months": 12,
    "cv_mode": "Predictive", "regressor_projection": "Carry-forward", "interval_width": 0.8, "calibrate": True,
    "run_baseline_tests": True, "sweep_points": 5, "event_prior": 0.1,
    "random_seed": 42,
}
CHOICES = {"seasonality_mode": ["additive","multiplicative"], "date_style": ["UK / ISO","US / ISO"],
           "freq_choice": ["Infer Automatically","Daily","Weekly","Monthly","Yearly"],
           "cv_mode": ["Predictive","Retrospective"], "regressor_projection":METHODS, "sweep_points":[3,5,7]}
RANGES = {"yearly_order":(1,10), "changepoint_prior_scale":(.001,1), "seasonality_prior_scale":(1,20),
          "forecast_periods":(0,10000), "bt_initial_days":(30,36500), "bt_period_days":(7,36500),
          "bt_horizon_days":(7,36500), "bt_initial_months":(12,1200), "bt_period_months":(1,1200),
          "bt_horizon_months":(1,1200), "interval_width":(.5,.99), "event_prior":(.001,10),
          "random_seed":(1,2147483647)}
TREATMENTS = ["Excluded","Event flag","Standard","Short-history"]


def dump_config(settings, treatments, date_col, metric_col, versions=None):
    return json.dumps({"schema_version":2, "settings":settings, "regressors":treatments,
                       "date_column":date_col, "metric_column":metric_col, "runtime_versions":versions or {}},
                      indent=2, allow_nan=False, sort_keys=True)


def load_config(raw):
    obj = json.loads(raw)
    if not isinstance(obj,dict) or obj.get("schema_version") not in (1,2):
        raise ValueError("Unsupported configuration version.")
    settings = obj.get("settings")
    if obj["schema_version"] == 1 and isinstance(settings,dict) and set(settings) == set(DEFAULTS)-{"regressor_projection"}:
        settings["regressor_projection"] = "Carry-forward"
        obj["schema_version"] = 2
    if not isinstance(settings,dict) or set(settings) != set(DEFAULTS):
        raise ValueError("Configuration settings are missing or unknown.")
    for key, default in DEFAULTS.items():
        val = settings[key]
        if type(default) is bool and type(val) is not bool:
            raise ValueError(f"Invalid {key}.")
        if type(default) is int and type(val) is not int:
            raise ValueError(f"Invalid {key}.")
        if type(default) is float and (type(val) not in (int,float) or not math.isfinite(val)):
            raise ValueError(f"Invalid {key}.")
        if type(default) is str and not isinstance(val,str):
            raise ValueError(f"Invalid {key}.")
        if key in CHOICES and val not in CHOICES[key]:
            raise ValueError(f"Invalid {key}.")
        if key in RANGES and not RANGES[key][0] <= val <= RANGES[key][1]:
            raise ValueError(f"Invalid {key}.")
    regs = obj.get("regressors")
    if not isinstance(regs,dict) or any(v not in TREATMENTS for v in regs.values()):
        raise ValueError("Invalid regressor treatments.")
    if not all(isinstance(obj.get(k),str) and obj[k] for k in ("date_column","metric_column")):
        raise ValueError("Missing date or metric column.")
    return obj


def validate_columns(config, date_col, metric_col, columns):
    if config["date_column"] != date_col or config["metric_column"] != metric_col:
        raise ValueError("Imported config targets different date/metric columns.")
    missing = [c for c,v in config["regressors"].items() if v != "Excluded" and c not in columns]
    if missing:
        raise ValueError("Imported config requires missing regressors: " + ", ".join(missing))
