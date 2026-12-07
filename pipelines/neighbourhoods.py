"""Measured inputs for the dashboard's new-locations model (data/pilot/neighbourhoods_measured.csv).

The app scores neighbourhoods from ring populations (0–2, 2–4, 4–6 km) and a young share. Those
were hand-estimated; this replaces them with WorldPop 2026 sums (pipeline 2's rasters):
  pop_0_2km, pop_2_4km, pop_4_6km   residents in each ring (straight-line annuli)
  young_share_pct                   ages 14–30 (the Excel schema band, the app's YOUNG_BAND) as % of residents within 6 km.
                                    WorldPop applies district-level age shares, so this differs
                                    between districts, not between neighbourhoods of one district.
Hand estimates are kept for affluence_index, competitor_courts, avg_peak_rate_inr and metro access
(the app already overrides competitors and prices with the Playo scrape when that is switched on).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .common import ROOT, log, read_feature, utm_epsg
from .population import GROUPS, Rasters, fetch

OUT = ROOT / "data" / "pilot" / "neighbourhoods_measured.csv"
RINGS_KM = [(0, 2), (2, 4), (4, 6)]


def _disk(lat: float, lon: float, r_km: float):
    from pyproj import Transformer
    from shapely.geometry import Point
    from shapely.ops import transform

    epsg = utm_epsg(lon, lat)
    fwd = Transformer.from_crs(4326, epsg, always_xy=True)
    inv = Transformer.from_crs(epsg, 4326, always_xy=True)
    x, y = fwd.transform(lon, lat)
    return transform(inv.transform, Point(x, y).buffer(r_km * 1000, 64))


def ring_stats(R: Rasters, lat: float, lon: float) -> dict:
    out = {}
    prev = None
    for a, b in RINGS_KM:
        disk = _disk(lat, lon, b)
        ring = disk if prev is None else disk.difference(prev)
        out[f"pop_{a}_{b}km"] = round(R.sums(ring)["pop"])
        prev = disk
    s = R.sums(prev)
    out["young_share_pct"] = round(100 * s["young_14_30"] / s["pop"], 2) if s["pop"] else np.nan
    return out


def build() -> pd.DataFrame:
    import logging
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    import app

    base, _ = app.load_data(True, 0.0)            # the embedded hand-estimated set
    R = Rasters(fetch())
    rows = []
    for i, r in enumerate(base.itertuples(), 1):
        rows.append({"city": r.city, "hub_name": r.hub_name, **ring_stats(R, r.lat, r.lon)})
        if i % 25 == 0 or i == len(base):
            log(f"  neighbourhoods: {i}/{len(base)}")
    m = pd.DataFrame(rows)
    keep = [c for c in app.HUB_COLUMNS if c not in m.columns or c in ("city", "hub_name")] + ["state", "tier"]
    out = base[keep].merge(m, on=["city", "hub_name"])
    out["population_source"] = "WorldPop 2026 (100 m), young share = district-level 14–30"
    return out[app.HUB_COLUMNS + ["state", "tier", "population_source"]]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pipelines neighbourhoods", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    log("Neighbourhoods: WorldPop ring populations for the app's new-locations model")
    df = build()
    df.to_csv(OUT, index=False)
    log(f"  wrote {OUT.relative_to(ROOT)} ({len(df)} rows)")


if __name__ == "__main__":
    main()
