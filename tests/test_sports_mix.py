"""Verify Sports Mix Decision Engine constraints and sport hierarchy."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sports_mix import LocalMarketSignals, SiteConstraints, recommend_sports_mix


class TestSportsMix(unittest.TestCase):
    def test_standalone_with_far_prefers_badminton_anchor(self) -> None:
        rec = recommend_sports_mix(
            SiteConstraints(usable_area_sqft=14000, construction_permitted=True, is_rectangular=True),
            LocalMarketSignals(city="Delhi", affluence_rwi=1.2, young_share=0.31, rival_venues_5km=15),
        )
        sports = [a.sport for a in rec.allocations]
        self.assertIn("Badminton", sports)
        badminton = next(a for a in rec.allocations if a.sport == "Badminton")
        self.assertGreaterEqual(badminton.courts, 4)
        self.assertEqual(badminton.role, "Primary Anchor")

    def test_no_far_school_skips_badminton_uses_turf(self) -> None:
        rec = recommend_sports_mix(
            SiteConstraints(
                usable_area_sqft=10000, construction_permitted=False, is_rectangular=True,
                has_existing_basketball_court=True, host_type="school",
            ),
            LocalMarketSignals(city="Noida", affluence_rwi=1.05, young_share=0.30, rival_venues_5km=12),
        )
        sports = [a.sport for a in rec.allocations]
        self.assertNotIn("Badminton", sports)
        self.assertTrue(any("Box Cricket" in s or "Futsal" in s for s in sports))
        self.assertTrue(any("Pickleball" in s for s in sports))


if __name__ == "__main__":
    unittest.main()
