"""Streamlit smoke test: import config, refresh the CSV, and reforecast."""
import unittest
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest
from forecast_config import DEFAULTS, dump_config


class TestApp(unittest.TestCase):
    def test_import_and_refresh(self):
        def content(n):
            t=np.arange(n)
            return pd.DataFrame({"Month":pd.date_range("2023-01-01",periods=n,freq="MS").strftime("%d/%m/%Y"),
                                 "Visits":1_700_000-t*2000+150_000*np.cos(t*2*np.pi/12),
                                 "Demand":100+t}).to_csv(index=False).encode()
        cfg={**DEFAULTS,"forecast_end":"2027-12-31","run_backtest":True,
             "bt_period_months":5,"run_baseline_tests":False,"regressor_projection":"Seasonal naive"}
        at=AppTest.from_file("../prophet_1.py",default_timeout=90).run()
        self.assertFalse(at.exception)
        at.get("file_uploader")[0].upload("nov.csv",content(47),"text/csv").run()
        at.get("file_uploader")[1].upload("forecast_config.json",dump_config(cfg,{"Demand":"Standard"},"Month","Visits").encode(),"application/json").run()
        next(b for b in at.button if b.label=="Apply imported configuration").click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertEqual(at.session_state["forecast_end"],"2027-12-31")
        self.assertEqual(at.session_state["regressor_projection"],"Seasonal naive")
        self.assertEqual(next(w for w in at.selectbox if w.label=="Demand").value,"Standard")
        next(b for b in at.button if b.label=="Run Forecast").click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error, str(at.error))
        self.assertTrue(any("Download your results" in x.value for x in at.success))
        at.get("file_uploader")[0].set_value(("dec.csv",content(48),"text/csv")).run()
        self.assertFalse(at.exception)
        self.assertEqual(next(w for w in at.selectbox if w.label=="Demand").value,"Standard")
        self.assertEqual(at.session_state["forecast_end"],"2027-12-31")
        self.assertEqual(at.session_state["regressor_projection"],"Seasonal naive")
        next(b for b in at.button if b.label=="Run Forecast").click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error, str(at.error))
        self.assertTrue(any("Download your results" in x.value for x in at.success))

if __name__=="__main__":
    unittest.main()
