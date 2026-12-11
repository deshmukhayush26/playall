"""Grid-and-zones discovery: score every point of a city region, then pick opportunity zones.

Step 1  grid      a point every GRID_KM over the region; WorldPop residents in the 0–2, 2–4 and
                  4–6 km rings of every point (one in-memory raster window, so ~1 s for the region)
                  and the 12–20 share; points with too few residents nearby are dropped.
Step 2  score     the dashboard's new-locations model (section ②, default settings): blended
                  catchment, measured rival courts and booking rates, overlap with existing PlayAll
                  venues. Scores are relative to the best grid point of the region.
                  Affluence is unknown for grid points, so every point takes its city's median:
                  it does not separate points until locality prices are collected.
Step 3  zones     greedy peak picking within each city: take the best point, suppress every point
                  within ZONE_SEP_KM, repeat, up to ZONES_PER_CITY zones per city. Each zone is named by reverse geocoding (OSM Nominatim) and compared with
                  the hand-picked neighbourhood list.
Step 4  enrich    zones are written to data/pipelines/discovery_zones.csv; the locations registry
                  picks them up (kind "zone"), so `python -m pipelines all` gives them drive-time
                  areas, population, competitors, affluence and a Playo scrape-centre entry.

Outputs: data/features/discovery_grid.csv, data/features/discovery_zones.csv,
         data/pipelines/discovery_zones.csv (registry input)
"""

from __future__ import annotations

import argparse
import logging
import math

import numpy as np
import pandas as pd

from .common import FEATURES, INPUTS, cached_request, haversine_km, log, read_feature, slug, write_output

REGIONS = {  # name: (west, south, east, north, cities scored): the 10 cities with a PlayAll venue
    "ncr": (76.80, 28.30, 77.60, 28.90,
            ["Delhi", "Gurugram", "Noida", "Greater Noida", "Ghaziabad", "Faridabad"]),
    "chennai": (80.05, 12.80, 80.35, 13.25, ["Chennai"]),
    "coimbatore": (76.85, 10.88, 77.10, 11.15, ["Coimbatore"]),
    "jaipur": (75.65, 26.75, 75.95, 27.05, ["Jaipur"]),
    "raipur": (81.50, 21.15, 81.75, 21.35, ["Raipur"]),
}
GRID_KM = 2.0
ZONE_SEP_KM = 3.0
MIN_POP_2KM = 40_000            # residents within 2 km (≈ 3,200 / km²): below this is not urban demand
ZONES_PER_CITY = 5              # shortlist size per city (scores stay region-relative)
CITY_MATCH_KM = 15.0
LISTED_MATCH_KM = 3.0
NOMINATIM_REVERSE = "https://nominatim.openstreetmap.org/reverse"
ZONES_INPUT = INPUTS / "discovery_zones.csv"


# ── Step 1: grid and ring populations ───────────────────────────────────────

def grid_points(west: float, south: float, east: float, north: float, km: float) -> pd.DataFrame:
    lat0 = (south + north) / 2
    dlat, dlon = km / 110.574, km / (111.320 * math.cos(math.radians(lat0)))
    lats = np.arange(south + dlat / 2, north, dlat)
    lons = np.arange(west + dlon / 2, east, dlon)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    ii, jj = np.meshgrid(np.arange(len(lats)), np.arange(len(lons)), indexing="ij")
    return pd.DataFrame({"gi": ii.ravel(), "gj": jj.ravel(), "lat": la.ravel().round(6), "lon": lo.ravel().round(6)})


def ring_populations(pts: pd.DataFrame, bounds: tuple) -> pd.DataFrame:
    """Residents in 0–2 / 2–4 / 4–6 km rings for every point, from one 100 m WorldPop window."""
    from rasterio.windows import Window, from_bounds

    from .population import GROUPS, Rasters, fetch

    R = Rasters(fetch())
    west, south, east, north = bounds
    pad = 0.07                                    # > 6 km
    win = from_bounds(west - pad, south - pad, east + pad, north + pad, R.pop.transform).round_offsets().round_lengths()
    pop = R.pop.read(1, window=win, boundless=True, fill_value=0).astype("float64")
    pop[pop < 0] = 0
    tr = R.pop.window_transform(win)
    cell_x, cell_y = tr.a, -tr.e                  # degrees
    lat0 = (south + north) / 2
    kx, ky = cell_x * 111.320 * math.cos(math.radians(lat0)), cell_y * 110.574   # km per cell
    rx, ry = int(math.ceil(6.0 / kx)), int(math.ceil(6.0 / ky))
    yy, xx = np.mgrid[-ry:ry + 1, -rx:rx + 1]
    dist = np.hypot(xx * kx, yy * ky)
    masks = [(dist < 2.0), (dist >= 2.0) & (dist < 4.0), (dist >= 4.0) & (dist < 6.0)]
    padded = np.pad(pop, ((ry, ry), (rx, rx)))
    inv = ~tr
    cols, rows = inv * (pts["lon"].to_numpy(), pts["lat"].to_numpy())
    cols, rows = np.floor(cols).astype(int), np.floor(rows).astype(int)
    out = np.zeros((len(pts), 3))
    for k, (r, c) in enumerate(zip(rows, cols)):
        block = padded[r:r + 2 * ry + 1, c:c + 2 * rx + 1]
        if block.shape != dist.shape:
            continue
        out[k] = [float(block[m].sum()) for m in masks]

    # 12–20 share: district-level in WorldPop, so the 1 km cell under the point is enough
    w1 = from_bounds(west - pad, south - pad, east + pad, north + pad, R.pop1k.transform).round_offsets().round_lengths()
    sh = R._group_shares(w1, (int(w1.height), int(w1.width)))["young_12_20"]
    t1 = ~R.pop1k.window_transform(w1)
    c1, r1 = t1 * (pts["lon"].to_numpy(), pts["lat"].to_numpy())
    c1 = np.clip(np.floor(c1).astype(int), 0, sh.shape[1] - 1)
    r1 = np.clip(np.floor(r1).astype(int), 0, sh.shape[0] - 1)
    share = sh[r1, c1]
    df = pts.copy()
    df["pop_0_2km"], df["pop_2_4km"], df["pop_4_6km"] = out[:, 0].round(), out[:, 1].round(), out[:, 2].round()
    df["young_share_pct"] = np.round(100 * share, 2)
    df["young_share_pct"] = df["young_share_pct"].fillna(df["young_share_pct"].median())
    return df


# ── Step 2: score with the new-locations model ──────────────────────────────

def _app():
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    import app
    for name in list(logging.root.manager.loggerDict):
        if name.startswith("streamlit"):
            logging.getLogger(name).setLevel(logging.ERROR)
    return app


CITY_KEYS = [("Gurugram", ("gurugram", "gurgaon")), ("Faridabad", ("faridabad",)),
             ("Ghaziabad", ("ghaziabad",)), ("Greater Noida", ("greater noida",)),
             ("Noida", ("noida", "gautam buddha nagar", "gautam buddh nagar")),
             ("Chennai", ("chennai",)), ("Coimbatore", ("coimbatore",)), ("Jaipur", ("jaipur",)),
             ("Raipur", ("raipur",))]


def _admin_city(lat: float, lon: float) -> str | None:
    """City from OSM administrative areas (Nominatim reverse at district level, cached)."""
    res = cached_request("nominatim_reverse", "GET", NOMINATIM_REVERSE, params={
        "lat": f"{lat:.5f}", "lon": f"{lon:.5f}", "format": "jsonv2", "zoom": 10, "addressdetails": 1})
    a = res.get("address", {}) if isinstance(res, dict) else {}
    if a.get("state") == "Delhi":
        return "Delhi"
    text = " | ".join(str(a.get(k, "")) for k in ("city", "town", "county", "state_district", "district")).lower()
    for city, keys in CITY_KEYS:
        if any(k in text for k in keys):
            return city
    return None


def assign_city(df: pd.DataFrame, cities: list[str]) -> pd.Series:
    """Administrative city for each point; Noida vs Greater Noida (one district) falls back to the
    nearest listed location of either. Points outside the region's cities get None."""
    ref = read_feature("locations")
    ref = ref[ref["city"].isin(cities)]
    d = haversine_km(df["lat"].to_numpy()[:, None], df["lon"].to_numpy()[:, None],
                     ref["lat"].to_numpy()[None, :], ref["lon"].to_numpy()[None, :])
    nearest = pd.Series(ref["city"].to_numpy()[d.argmin(axis=1)], index=df.index)
    out = []
    for i, (lat, lon) in enumerate(zip(df["lat"], df["lon"])):
        c = _admin_city(lat, lon)
        if c == "Noida" and nearest.iat[i] in ("Noida", "Greater Noida"):
            c = nearest.iat[i]
        out.append(c if c in cities else None)
        if (i + 1) % 100 == 0:
            log(f"    city lookup {i + 1}/{len(df)}")
    return pd.Series(out, index=df.index)


def score_grid(df: pd.DataFrame) -> pd.DataFrame:
    import market as mk
    app = _app()
    hubs, _ = app.load_data(True, 0.0)
    med = hubs.groupby("city")[["affluence_index", "competitor_courts", "avg_peak_rate_inr"]].median()
    # Cities with no hand-picked neighbourhoods (Chennai, Raipur) take the all-city medians
    med = med.reindex(sorted(set(med.index) | set(df["city"]))).fillna(med.median())
    g = df.copy()
    g["hub_name"] = "Grid " + g["gi"].astype(str) + "," + g["gj"].astype(str)
    g["hub_id"] = g["city"] + " · " + g["hub_name"]
    g["state"] = g["city"].map(lambda c: app.CITY_META.get(c, ("Unknown", "Tier 1"))[0])
    g["tier"] = g["city"].map(lambda c: app.CITY_META.get(c, ("Unknown", "Tier 1"))[1])
    for c in med.columns:
        g[c] = g["city"].map(med[c])
    g["metro_walk_min"], g["metro_dirs"] = np.nan, 0      # unknown for grid points: no metro term
    sig = mk.data_signature()
    mkt = mk.load_market()
    hm = mk.hub_market(g, mkt)
    g = g.join(hm)
    g["courts_used"] = g["rival_turf_eq"].fillna(g["competitor_courts"])
    g["rate_used"] = g["turf_rate"].fillna(g["avg_peak_rate_inr"])
    ov = dict(app.DEFAULT_OVERLAP, strength_src="inventory")
    venues = app.load_venues(app._file_mtime(app.VENUES_CSV), sig, "inventory")
    s = app.compute_scores(g, app.DEFAULT_CATCH, app.DEFAULT_WEIGHTS, app.DEFAULT_DECAY)
    s = app.compute_overlap(s, venues, app.DEFAULT_CATCH, ov)
    s = app.finalize_scores(s, ov)
    return app.apply_rendition(s, "blended")


# ── Step 3: zones ───────────────────────────────────────────────────────────

def pick_zones(s: pd.DataFrame, sep_km: float = ZONE_SEP_KM, per_city: int = ZONES_PER_CITY) -> pd.DataFrame:
    """Greedy peak picking within each city: best point, suppress points within sep_km, repeat,
    up to `per_city` zones. Scores stay region-relative, so cities remain comparable; the
    within-city rank is what a city manager would use."""
    out = []
    for city, cs in s.dropna(subset=["demand_score"]).groupby("city"):
        cand = cs.sort_values("demand_score", ascending=False)
        lat, lon = cand["lat"].to_numpy(), cand["lon"].to_numpy()
        taken = np.zeros(len(cand), bool)
        k = 0
        for i in range(len(cand)):
            if taken[i] or k >= per_city:
                continue
            d = haversine_km(lat[i], lon[i], lat, lon)
            members = (d <= sep_km) & ~taken
            taken |= d <= sep_km
            sub = cand[members]
            k += 1
            row = cand.iloc[i].to_dict()
            row.update(city_rank=k, members=int(members.sum()),
                       members_mean_score=round(float(sub["demand_score"].mean()), 1))
            out.append(row)
    z = pd.DataFrame(out)
    return z.sort_values("demand_score", ascending=False).reset_index(drop=True) if len(z) else z


def _reverse_name(lat: float, lon: float) -> str | None:
    res = cached_request("nominatim_reverse", "GET", NOMINATIM_REVERSE, params={
        "lat": f"{lat:.5f}", "lon": f"{lon:.5f}", "format": "jsonv2", "zoom": 15, "addressdetails": 1})
    a = res.get("address", {}) if isinstance(res, dict) else {}
    for k in ("neighbourhood", "suburb", "quarter", "city_district", "residential", "village", "town"):
        if a.get(k):
            return a[k]
    return None


def describe_zones(z: pd.DataFrame) -> pd.DataFrame:
    z = z.copy()
    z["zone_name"] = [(_reverse_name(a, b) or f"Grid {i},{j}") for a, b, i, j in zip(z["lat"], z["lon"], z["gi"], z["gj"])]
    hubs = read_feature("locations").query("kind == 'candidate'")
    d = haversine_km(z["lat"].to_numpy()[:, None], z["lon"].to_numpy()[:, None],
                     hubs["lat"].to_numpy()[None, :], hubs["lon"].to_numpy()[None, :])
    j = d.argmin(axis=1)
    z["nearest_listed"] = hubs["name"].to_numpy()[j]
    z["nearest_listed_km"] = d.min(axis=1).round(1)
    z["listed_match"] = np.where(z["nearest_listed_km"] <= LISTED_MATCH_KM, "on the hand-picked list", "new")
    z["zone_rank"] = np.arange(1, len(z) + 1)
    z["loc_id"] = [f"Z-{slug(c)}-{int(k)}" for c, k in zip(z["city"], z["city_rank"])]
    return z


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pipelines discovery", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", default="all", choices=["all", *REGIONS],
                    help="one region, or all of them (default); the outputs always hold every region run")
    ap.add_argument("--grid-km", type=float, default=GRID_KM)
    ap.add_argument("--zone-sep-km", type=float, default=ZONE_SEP_KM)
    a = ap.parse_args(argv)

    scored = []
    for region in (list(REGIONS) if a.region == "all" else [a.region]):
        west, south, east, north, cities = REGIONS[region]
        pts = grid_points(west, south, east, north, a.grid_km)
        log(f"Discovery {region}: {len(pts)} grid points every {a.grid_km} km")
        pts = ring_populations(pts, (west, south, east, north))
        pts = pts[pts["pop_0_2km"] >= MIN_POP_2KM].copy()
        if pts.empty:
            log(f"  no point has ≥ {MIN_POP_2KM:,} residents within 2 km: skipped")
            continue
        pts["city"] = assign_city(pts, cities)
        pts = pts.dropna(subset=["city"]).reset_index(drop=True)
        log(f"  {len(pts)} points with ≥ {MIN_POP_2KM:,} residents within 2 km, inside {', '.join(cities)}")
        if len(pts):
            scored.append(score_grid(pts).assign(region=region))   # scores relative to the region's best point
    s = pd.concat(scored, ignore_index=True)
    grid_cols = ["region", "gi", "gj", "city", "lat", "lon", "pop_0_2km", "pop_2_4km", "pop_4_6km", "young_share_pct",
                 "demand_score", "recommendation", "base_score", "overlap_index", "nearest_venue",
                 "nearest_venue_min", "courts_used", "booked_share", "market_src", "reach_pop", "addressable_young"]
    grid = s[[c for c in grid_cols if c in s.columns]].copy()
    write_output(grid, "discovery_grid", {"pipeline": "discovery grid", "region": a.region, "grid_km": a.grid_km,
                                          "min_pop_2km": MIN_POP_2KM, "model": "section ② defaults, blended"})

    z = describe_zones(pick_zones(s, a.zone_sep_km))
    keep = ["zone_rank", "city_rank", "loc_id", "zone_name", "city", "lat", "lon", "demand_score", "recommendation",
            "members", "members_mean_score", "pop_0_2km", "pop_2_4km", "pop_4_6km", "booked_share", "courts_used",
            "market_src", "nearest_venue", "nearest_venue_min", "overlap_index", "nearest_listed",
            "nearest_listed_km", "listed_match"]
    z = z[[c for c in keep if c in z.columns]]
    write_output(z, "discovery_zones", {"pipeline": "discovery zones", "zone_sep_km": a.zone_sep_km,
                                        "zones_per_city": ZONES_PER_CITY})
    INPUTS.mkdir(parents=True, exist_ok=True)
    z.assign(name=z["zone_name"] + " (zone " + z["city_rank"].astype(int).astype(str) + ")")[
        ["loc_id", "name", "city", "lat", "lon"]].to_csv(ZONES_INPUT, index=False)
    log(f"  {len(z)} zones · {int((z['listed_match'] == 'new').sum())} not on the hand-picked list · "
        f"registry input: data/pipelines/{ZONES_INPUT.name}")
    log("  next: `python -m pipelines all` adds drive-time areas, population, competitors and affluence for them")


if __name__ == "__main__":
    main()
