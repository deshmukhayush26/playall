"""
Freeze the new-location predictions for the Delhi NCR pilot neighbourhoods (deliverable 2).

Scores every pilot neighbourhood with the dashboard's default settings (blended catchment,
measured market data, inventory-based overlap) and writes:

  data/pilot/predictions/pilot_neighbourhoods_<date>.csv   the frozen ranking (measured population)
  data/pilot/ceo_neighbourhood_ratings_TEMPLATE.csv        a 1–5 opinion form for Vishal, listed by
                                                           city and name (not in our order)
It also prints how the ranking changes between hand-estimated and WorldPop populations.

Usage:  .venv\\Scripts\\python.exe pilot_predictions.py
"""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd

logging.getLogger("streamlit").setLevel(logging.ERROR)
import app  # noqa: E402
import market as mk  # noqa: E402
import site_model as sm  # noqa: E402

for _n in list(logging.root.manager.loggerDict):
    if _n.startswith("streamlit"):
        logging.getLogger(_n).setLevel(logging.ERROR)

OUT_DIR = app.DATA_DIR / "predictions"
FORM = app.DATA_DIR / "ceo_neighbourhood_ratings_TEMPLATE.csv"
RENDITION = "blended"
COLUMNS = ["city_rank", "national_rank", "city", "hub_name", "demand_score", "recommendation", "base_score",
           "overlap_index", "nearest_venue", "nearest_venue_min", "reach_pop", "addressable_young",
           "young_share_pct", "affluence_index", "courts_used", "booked_share", "rate_used", "market_src",
           "lat", "lon"]


def score(pop_source: str) -> pd.DataFrame:
    base, _ = app.load_data(False, app._file_mtime(app.NEIGHBOURHOODS_CSV), pop_source,
                            app._file_mtime(app.MEASURED_CSV))
    sig = mk.data_signature()
    base = app.attach_market(base, sig, True)
    ov = dict(app.DEFAULT_OVERLAP, strength_src="inventory")
    venues = app.load_venues(app._file_mtime(app.VENUES_CSV), sig, "inventory")
    s = app.compute_scores(base, app.DEFAULT_CATCH, app.DEFAULT_WEIGHTS, app.DEFAULT_DECAY)
    s = app.compute_overlap(s, venues, app.DEFAULT_CATCH, ov)
    s = app.finalize_scores(s, ov)
    return app.apply_rendition(s, RENDITION)


def main() -> None:
    measured = score("measured" if app.MEASURED_CSV.exists() else "hand")
    hand = score("hand")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"pilot_neighbourhoods_{date.today():%Y-%m-%d}.csv"
    cols = [c for c in COLUMNS if c in measured.columns]
    out = measured.sort_values("national_rank")[cols].copy()
    out.insert(0, "population_source", "WorldPop 2026" if app.MEASURED_CSV.exists() else "hand estimates")
    out.to_csv(path, index=False)

    cmp = measured[["hub_id", "hub_name", "city", "national_rank", "demand_score", "recommendation"]].merge(
        hand[["hub_id", "national_rank", "demand_score", "recommendation"]], on="hub_id", suffixes=("", "_hand"))
    print(f"Pilot neighbourhoods: {len(out)} · rank correlation measured vs hand populations: "
          f"{sm.spearman(cmp['national_rank'], cmp['national_rank_hand']):+.2f}")
    moved = cmp[cmp["recommendation"] != cmp["recommendation_hand"]]
    for r in moved.itertuples():
        print(f"  {r.hub_name:<28} {r.city:<14} {r.recommendation_hand:<13} → {r.recommendation}")
    print("\nTop 10 (measured population):")
    print(out.head(10)[["national_rank", "city", "hub_name", "demand_score", "recommendation"]].to_string(index=False))

    form = out[["city", "hub_name"]].sort_values(["city", "hub_name"]).copy()
    form["would_open_1to5"] = ""
    form["comment"] = ""
    form.to_csv(FORM, index=False)
    print(f"\nFrozen to {path}\nRating form: {FORM}")


if __name__ == "__main__":
    main()
