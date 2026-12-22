import json
import unittest
import numpy as np
import pandas as pd
from regressor_projection import project_regressor
from forecast_config import DEFAULTS, dump_config, load_config
from backtesting import fold_inputs, rolling_cv
from test_backtesting import FakeModel, sample


class TestRegressorProjection(unittest.TestCase):
    def test_seasonal_naive_repeats_and_overrides(self):
        data=sample()
        hist=data.iloc[:24]
        dates=data.ds.iloc[24:37]
        cfg={**DEFAULTS,"regressor_projection":"Seasonal naive"}
        pred=project_regressor(hist,dates,"demand",cfg,"MS")
        np.testing.assert_allclose(pred.value,hist.demand.iloc[12:].tolist()+[hist.demand.iloc[12]])
        overrides=pd.Series([999.],index=[dates.iloc[0]])
        pred=project_regressor(hist,dates,"demand",cfg,"MS",overrides)
        self.assertEqual(pred.value.iloc[0],999.)
        self.assertEqual(pred.value.iloc[-1],999.)
        self.assertEqual(pred.source.iloc[0],"Supplied")

    def test_month_end_and_binary_step(self):
        hist=sample().iloc[:24].copy()
        hist["ds"]=hist.ds+pd.offsets.MonthEnd(0)
        hist["state"]=[0]*18+[1]*6
        dates=pd.date_range(hist.ds.max()+pd.offsets.MonthEnd(),periods=13,freq="ME")
        cfg={**DEFAULTS,"regressor_projection":"Seasonal naive"}
        pred=project_regressor(hist,dates,"demand",cfg,"ME")
        self.assertEqual(pred.value.iloc[1],hist.demand.iloc[13])
        self.assertEqual(pred.value.iloc[-1],hist.demand.iloc[12])
        for method in ["Seasonal naive","Independent Prophet"]:
            pred=project_regressor(hist,dates,"state",{**cfg,"regressor_projection":method},"ME")
            self.assertTrue(pred.value.eq(1).all())
            self.assertTrue(pred.source.eq("Carry-forward (binary state)").all())

    def test_independent_fit_uses_actual_history_only(self):
        hist=sample().iloc[:24].copy()
        hist["demand"]=hist.demand.astype(float)
        hist.loc[hist.index[-1],"demand"]=np.nan
        dates=pd.date_range("2025-01-01",periods=3,freq="MS")
        cfg={**DEFAULTS,"regressor_projection":"Independent Prophet"}
        with self.assertRaises(ValueError):
            project_regressor(hist,dates,"demand",cfg,"MS",model_class=FakeModel)
        hist.loc[hist.index[-1],"demand"]=123
        values=project_regressor(hist,dates,"demand",cfg,"MS",model_class=FakeModel)
        self.assertTrue(values.value.eq(123).all())
        self.assertTrue(values.source.eq("Independent Prophet").all())

    def test_fold_no_lookahead_all_methods_and_event(self):
        data=sample()
        hist=data.iloc[:32]
        valid=data.iloc[32:44]
        for method in ["Carry-forward","Seasonal naive","Independent Prophet"]:
            cfg={**DEFAULTS,"regressor_projection":method}
            _, p, active=fold_inputs(hist,valid,["demand","event"],["event"],"Predictive",cfg,"MS",FakeModel)
            _, q, _=fold_inputs(hist,valid.assign(demand=1e6,event=1),["demand","event"],["event"],"Predictive",cfg,"MS",FakeModel)
            self.assertEqual(active,["demand","event"])
            self.assertTrue(p.event.eq(0).all())
            pd.testing.assert_frame_equal(p,q)
        cv=rolling_cv(data, {**DEFAULTS,"regressor_projection":"Seasonal naive"}, "MS",["demand"],[],FakeModel)
        self.assertEqual(cv.cutoff.nunique(),12)
        self.assertEqual(cv["projected__demand"].iloc[0],data.demand.iloc[12])
        self.assertEqual(cv["observed__demand"].iloc[0],data.demand.iloc[24])

    def test_regressor_history_predates_target(self):
        data=sample(59)
        data.loc[:11,"y_raw"]=np.nan
        cfg={**DEFAULTS,"regressor_projection":"Seasonal naive"}
        cv=rolling_cv(data,cfg,"MS",["demand"],[],FakeModel)
        self.assertEqual(cv.cutoff.nunique(),12)
        self.assertEqual(cv["projected__demand"].iloc[0],data.demand.iloc[24])
        # Only 12 months of target history initially; independent demand fit still
        # has 24 months of observations, including the target-free prefix.
        cv=rolling_cv(data,{**cfg,"regressor_projection":"Independent Prophet","bt_initial_months":12},
                   "MS",["demand"],[],FakeModel,FakeModel)
        self.assertEqual(cv["projected__demand"].iloc[0],data.demand.iloc[23])

    def test_old_configs_migrate(self):
        c=json.loads(dump_config(DEFAULTS,{},"Month","Visits"))
        c["schema_version"]=1
        del c["settings"]["regressor_projection"]
        upgraded=load_config(json.dumps(c))
        self.assertEqual(upgraded["schema_version"],2)
        self.assertEqual(upgraded["settings"]["regressor_projection"],"Carry-forward")
        for method in ["Seasonal naive","Independent Prophet"]:
            cfg={**DEFAULTS,"regressor_projection":method}
            self.assertEqual(load_config(dump_config(cfg,{},"Month","Visits"))["settings"],cfg)


class TestRealProjection(unittest.TestCase):
    def test_real_independent_prophet(self):
        data=sample()
        cfg={**DEFAULTS,"regressor_projection":"Independent Prophet","bt_period_months":12}
        cv=rolling_cv(data,cfg,"MS",["demand"],[])
        self.assertEqual(len(cv),12)
        self.assertTrue(np.isfinite(cv["projected__demand"]).all())
        self.assertGreater(cv["projected__demand"].nunique(),1)
        self.assertTrue(np.isfinite(cv.yhat).all())


if __name__=="__main__":
    unittest.main()
