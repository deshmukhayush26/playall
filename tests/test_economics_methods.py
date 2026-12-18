"""Verify 3-method benchmark outputs (venue_economics_methods.csv & economics_benchmark.json)."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class TestEconomicsMethods(unittest.TestCase):
    def test_venue_economics_table_complete_and_finite(self) -> None:
        df = pd.read_csv(ROOT / "data" / "features" / "venue_economics_methods.csv")
        self.assertGreaterEqual(len(df), 32)
        req_cols = [
            "site_id", "loc_id", "venue", "affluence_rent_vs_noida73",
            "breakeven_util_pct", "hudle_floor_util_pct", "viability_margin_pts",
            "rank_current_demand", "rank_affluence_rent", "rank_breakeven",
        ]
        for col in req_cols:
            self.assertIn(col, df.columns)
            self.assertEqual(int(df[col].isna().sum()), 0, f"Unexpected NaNs in {col}")

        self.assertTrue(((df["breakeven_util_pct"] >= 0.0) & (df["breakeven_util_pct"] <= 100.0)).all())

    def test_noida73_anchor_normalization(self) -> None:
        df = pd.read_csv(ROOT / "data" / "features" / "venue_economics_methods.csv")
        n73 = df[df["loc_id"] == "S30"]
        self.assertEqual(len(n73), 1)
        self.assertAlmostEqual(float(n73["affluence_rent_vs_noida73"].iloc[0]), 1.0, places=2)

        bm = json.loads((ROOT / "data" / "features" / "economics_benchmark.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(float(bm["playall_noida73_check"]["actual_365d_util_pct"]), 40.8, places=1)
        self.assertEqual(len(bm["sport_cv_benchmark"]), 3)


if __name__ == "__main__":
    unittest.main()
