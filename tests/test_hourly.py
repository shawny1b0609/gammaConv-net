import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gammaconv.hourly.assimilation import GammaFilter, RainErrors
from gammaconv.hourly.experiment import MODELS, evaluate, read_data, replay, run
from gammaconv.hourly.metrics import events, metrics
from gammaconv.hourly.model import GammaConvNet


def example():
    n = 120
    t = pd.date_range("2024-03-01 01:00", periods=n, freq="h", tz="UTC")
    issue = t[::3].repeat(3) - pd.Timedelta(hours=1)
    return pd.DataFrame(
        {
            "time_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "flow_m3s": 4 + np.sin(np.arange(n)),
            "observed_mm": np.arange(n) % 4,
            "forecast_mm": np.ones(n),
            "run_utc": issue - pd.Timedelta(hours=3),
            "ready_utc": issue - pd.Timedelta(hours=1),
        },
        index=t,
    )


class HourlyTests(unittest.TestCase):
    def test_events_include_first_peak_and_preserve_signed_time(self):
        p = np.zeros(50)
        p[[4, 30]] = 6
        q = np.ones(50)
        q[[6, 7, 31]] = 9
        spans = events(q, p, 5)
        self.assertEqual(len(spans), 2)
        result = metrics(q, np.roll(q, 2), spans)
        self.assertEqual(result["peak_time_mae_h"], 2.0)
        self.assertEqual(result["peak_mape_pct"], 0.0)
        self.assertIsNone(metrics(q, q, [])["peak_time_mae_h"])

    def test_model_data_and_time_guard(self):
        root = Path(__file__).resolve().parents[1]
        d, i, j = read_data(
            root / "data/hourly/archdale.csv", "2024-05-01", "2024-07-01"
        )
        self.assertEqual((i, j - i, len(d) - j), (2160, 1464, 2208))
        self.assertTrue(d.forecast_mm.iloc[:i].isna().all())
        with tempfile.TemporaryDirectory() as f:
            bad = example()
            bad.iloc[-1, bad.columns.get_loc("ready_utc")] = bad.index[-1]
            path = Path(f) / "bad.csv"
            bad.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "postdates"):
                read_data(path, bad.index[59], bad.index[89])

    def test_no_future_measurement_can_change_a_published_block(self):
        d = example()
        calib = RainErrors(0.8, 0.4, np.eye(3))
        model = GammaConvNet(3)
        scales = {"q": 5.0, "p": 4.0}
        a = replay(d, 90, model, scales, calib, 42)
        changed = d.copy()
        changed.iloc[93:95, 1:3] += 8
        b = replay(changed, 90, model, scales, calib, 42)
        fields = ["fixed", "gamma_only", "joint", "alpha", "beta", "adjusted_mm"]
        np.testing.assert_array_equal(a[fields].iloc[:6], b[fields].iloc[:6])
        self.assertNotAlmostEqual(a.alpha[6], b.alpha[6])
        self.assertEqual(a.lead_h[:6].tolist(), [1, 2, 3, 1, 2, 3])
        self.assertFalse(a.updated[0])

    def test_dry_update_and_correlated_rain_errors(self):
        c = RainErrors.calibrate(np.ones(12), np.ones((4, 3)), np.zeros((4, 3)))
        self.assertEqual(c.persistence, 0)
        np.testing.assert_allclose(c.correct([0, 2, 3], 1), [0, 1, 1])
        c.persistence = 0.5
        np.testing.assert_allclose(c.correct([0, 0, 0], 8), [4, 2, 1])
        f = GammaFilter(4, 1.2, c.covariance)
        self.assertFalse(f.update(np.zeros(30), np.zeros(3), np.zeros(3)))
        self.assertTrue(f.update(np.ones(30), np.zeros(3), np.ones(3)))
        self.assertTrue(np.isfinite(f.z).all())

    def test_last_lead_peaks_use_only_common_target_hours(self):
        prediction = pd.DataFrame(
            {
                "time_utc": np.arange(1, 10),
                "issued_at_utc": np.repeat([0, 3, 6], 3),
                "observed_m3s": [1, 2, 8, 12, 9, 5, 3, 2, 1],
                "observed_mm": [0, 4, 0, 0, 0, 0, 0, 0, 0],
                "horizon": 3,
                "lead_h": [1, 2, 3] * 3,
            }
        )
        for name in MODELS:
            prediction[name] = [1, 2, 4, 12, 7, 6, 3, 2, 1]
        scores, floods = evaluate(prediction, 5)
        self.assertEqual(scores[0]["peak_mape_pct"], 0)
        self.assertEqual(scores[0]["at_peak_mape_pct"], 0)
        self.assertEqual(scores[0]["endpoint_peak_mape_pct"], 25)
        self.assertEqual(scores[0]["endpoint_peak_time_mae_h"], 3)
        self.assertEqual(floods[0]["lead_at_observed_peak_h"], 1)
        self.assertEqual(floods[0]["endpoint_observed_time"], 3)
        self.assertEqual(floods[0]["endpoint_forecast_time"], 6)

    def test_training_replay_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            d = example()
            d.to_csv(path, index=False)
            out = Path(tmp) / "run"
            scores = run(path, out, d.time_utc.iat[59], d.time_utc.iat[89], 1, 42)
            self.assertEqual(len(scores), 12)
            for h in (1, 3):
                ckpt = torch.load(
                    out / f"h{h}.pt", map_location="cpu", weights_only=True
                )
                model = GammaConvNet(h)
                model.load_state_dict(ckpt["weights"])
                self.assertEqual(ckpt["horizon"], h)
            all_points = pd.read_csv(out / "hourly_predictions.csv")
            self.assertEqual(len(all_points), 60)


if __name__ == "__main__":
    unittest.main()
