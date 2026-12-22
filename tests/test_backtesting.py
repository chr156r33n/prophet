import json
import unittest
import numpy as np
import pandas as pd
from backtesting import (parse_dates, model_kwargs, raw_predictions, fold_inputs, rolling_cv,
                         metrics, comparison, calibrate_intervals)
from forecast_config import DEFAULTS, dump_config, load_config, validate_columns


def sample(n=47):
    t = np.arange(n)
    return pd.DataFrame({"ds":pd.date_range("2023-01-01", periods=n, freq="MS"),
                         "y_raw":1_700_000 - t*2500 + 150_000*np.cos(t*2*np.pi/12),
                         "demand":100 + t, "event":(t==30).astype(int)})


class FakeModel:
    def __init__(self, **kwargs):
        self.kwargs=kwargs
    def add_regressor(self, col, **kwargs):
        pass
    def fit(self, df, **kwargs):
        self.value=df.y.iloc[-1]
    def predict(self, df):
        return pd.DataFrame({"ds":df.ds,"yhat":self.value,"yhat_lower":self.value-.05,
                             "yhat_upper":self.value+.05})


class TestBacktesting(unittest.TestCase):
    def test_dates_and_monthly_model(self):
        self.assertEqual(list(parse_dates(pd.Series(["01/02/2024","2024-03-01"])).dt.month),[2,3])
        self.assertEqual(parse_dates(pd.Series(["01/02/2024"]), "US / ISO").iloc[0].month,1)
        with self.assertRaises(ValueError):
            parse_dates(pd.Series(["31/02/2024"]))
        kw=model_kwargs(DEFAULTS,"MS")
        self.assertEqual(kw["yearly_seasonality"],3)
        self.assertFalse(kw["weekly_seasonality"])
        self.assertFalse(kw["daily_seasonality"])
        kw=model_kwargs({**DEFAULTS,"manual_changepoints":"2024-01-01,2026-01-01"}, "MS", pd.Timestamp("2025-01-01"))
        self.assertEqual(kw["changepoints"],[pd.Timestamp("2024-01-01")])

    def test_transform_and_rejection(self):
        d=pd.DataFrame({"yhat":[np.log1p(100.)],"yhat_lower":[np.log1p(80.)],"yhat_upper":[np.log1p(120.)]})
        self.assertAlmostEqual(raw_predictions(d,True,100).yhat.iloc[0],100)
        for bad in [-1.,np.inf,1e8]:
            with self.assertRaises(ValueError):
                raw_predictions(d.assign(yhat=bad),False,100)
        with self.assertRaises(ValueError):
            raw_predictions(d.assign(yhat=1000.),True,100)

    def test_predictive_has_no_oracle_regressors(self):
        data=sample()
        hist=data.iloc[:24].copy()
        hist.loc[hist.index[:2],"demand"]=np.nan
        hist.loc[hist.index[5],"demand"]=np.nan
        valid=data.iloc[24:36].copy()
        train, p, active=fold_inputs(hist,valid,["demand","event"],["event"],"Predictive")
        self.assertEqual(active,["demand"])  # unseen event cannot be estimated
        self.assertEqual(len(train),22)
        self.assertTrue(p.demand.eq(hist.demand.iloc[-1]).all())
        alt=valid.assign(demand=99999,event=1)
        _, p2,_=fold_inputs(hist,alt,["demand","event"],["event"],"Predictive")
        pd.testing.assert_frame_equal(p,p2)
        _, oracle,_=fold_inputs(hist,alt,["demand","event"],["event"],"Retrospective")
        self.assertTrue(oracle.demand.eq(99999).all())

    def test_calendar_horizon_and_naive(self):
        data=sample()
        cv=rolling_cv(data,DEFAULTS,"MS",model_class=FakeModel)
        self.assertEqual(cv.cutoff.nunique(),12)
        self.assertEqual(len(cv),144)
        self.assertEqual(set(cv.horizon_step),set(range(1,13)))
        self.assertTrue((cv.ds>cv.cutoff).all())
        self.assertEqual(cv.seasonal_naive.notna().sum(),144)
        self.assertEqual(len(comparison(cv)),3)
        self.assertTrue((metrics(cv)[["mse","mae","mape"]]>=0).all().all())
        with self.assertRaises(ValueError):
            rolling_cv(data.iloc[:25],DEFAULTS,"MS",model_class=FakeModel)
        cv_log=rolling_cv(data,{**DEFAULTS,"use_log_y":True},"MS",model_class=FakeModel)
        np.testing.assert_allclose(cv_log.yhat,cv.yhat,rtol=1e-12)

    def test_calibration_does_not_shrink_or_extrapolate(self):
        data=sample()
        cv=rolling_cv(data,DEFAULTS,"MS",model_class=FakeModel)
        last=data.ds.max()
        pred=pd.DataFrame({"ds":pd.date_range(last+pd.offsets.MonthBegin(),periods=13,freq="MS"),
                           "yhat_raw":1000000.,"yhat_lower_raw":999999.,"yhat_upper_raw":1000001.})
        cal=calibrate_intervals(pred,cv,last,"MS",.8)
        self.assertTrue((cal.iloc[:12].yhat_lower_raw<=pred.iloc[:12].yhat_lower_raw).all())
        self.assertEqual(cal.iloc[-1].calibration_n,0)
        self.assertEqual(cal.iloc[-1].yhat_upper_raw,pred.iloc[-1].yhat_upper_raw)

    def test_config_roundtrip(self):
        settings={**DEFAULTS,"forecast_end":"2027-12-31","run_backtest":True,"event_prior":.2}
        config=load_config(dump_config(settings,{"Demand":"Standard","Other":"Excluded"},"Month","Visits"))
        self.assertEqual(settings,config["settings"])
        validate_columns(config,"Month","Visits",["Demand","New"])
        with self.assertRaises(ValueError):
            validate_columns(config,"Month","Visits",["Other"])
        with self.assertRaises(ValueError):
            validate_columns(config,"Month","Revenue",["Demand"])
        config["settings"]["interval_width"]=1.5
        with self.assertRaises(ValueError):
            load_config(json.dumps(config))


class TestRealProphet(unittest.TestCase):
    def test_real_monthly_backtest(self):
        data=sample()
        settings={**DEFAULTS,"bt_period_months":5}
        cv=rolling_cv(data,settings,"MS",["demand","event"],["event"])
        self.assertEqual(len(cv),36)
        self.assertTrue(np.isfinite(cv.yhat).all())
        self.assertTrue((cv.yhat>0).all())
        self.assertTrue((cv.yhat_lower<=cv.yhat_upper).all())
        self.assertEqual(len(metrics(cv)),12)


if __name__=="__main__":
    unittest.main()
