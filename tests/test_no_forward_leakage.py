"""Verify zero forward-looking PlayAll data or synthetic data enters demand training/benchmarks."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class TestNoForwardLeakage(unittest.TestCase):
    def test_demand_model_not_calibrated_on_forward_actuals(self) -> None:
        meta = json.loads((ROOT / "data" / "pilot" / "predictions" / "demand_model.json").read_text(encoding="utf-8"))
        self.assertFalse(meta.get("calibrated_on_actuals", True))
        self.assertIn("Ridge, rival venues only", meta.get("chosen", ""))
        self.assertEqual(meta["rival_rows"]["hudle"], 542)
        self.assertEqual(meta["rival_rows"]["playo"], 222)

    def test_demand_prediction_hides_uncalibrated_util(self) -> None:
        dp = pd.read_csv(ROOT / "data" / "features" / "demand_prediction.csv")
        self.assertTrue(dp["pred_utilisation"].isna().all(), "Expected pred_utilisation to remain NaN until actuals arrive")
        self.assertTrue(dp["pctile_all"].notna().all())

    def test_economics_benchmark_uses_completed_data_only(self) -> None:
        bm = json.loads((ROOT / "data" / "features" / "economics_benchmark.json").read_text(encoding="utf-8"))
        self.assertTrue(bm.get("zero_forward_playall_used", False))
        methods = {m["id"]: m for m in bm["hudle_542_cv_benchmark"]["methods"]}
        self.assertGreater(methods["current_demand"]["oos_rho_all"], 0.35)
        self.assertGreater(methods["current_demand"]["hudle_only_train_rho_all"], 0.35)


if __name__ == "__main__":
    unittest.main()
