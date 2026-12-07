"""Rival venues as extra training rows for the demand model (demand_model.py).

The 32 PlayAll venues are too few to fit a demand model on their own. The team's Playo scrape has
booked / listed slot counts for 222 rival venues, so this pipeline computes the same catchment
features for each of them that pipelines 1–4 compute for PlayAll venues and candidate sites:

  * car 5/10/15-min isochrones (Valhalla, cached, one request per venue at most 1 per second)
  * population, young 14–30, working-age 25–59 and households inside them (WorldPop, local files)
  * affluence satellite proxies inside the 15-min area (Meta RWI + GHSL, local files)
  * competitors inside the 10/15-min areas, *excluding the venue itself*

It also writes competition counts for the 162 registry locations with the same self-exclusion for
existing PlayAll venues (their own Playo listing usually sits on the same pin), so every training
row is measured the same way.

Outputs (data/features/):
  rival_locations.csv     one row per labelled rival: loc_id R###, Playo id, coordinates, label counts
  rival_features.csv      catchment features for those rivals, same column names as pipelines 2–4
  competition_model.csv   competitor features for the 162 registry locations (self excluded for
                          existing venues), same columns as rival_features' competitor block

  python -m pipelines rivals [--refresh]

With --source hudle it does the same for the Delhi NCR venues on Hudle (scrape_hudle.py), minus
the ones matched to a PlayAll venue or a Playo rival (hudle_overlaps.csv), and writes
hudle_rival_locations.csv (loc_id H###), hudle_rival_features.csv and hudle_rival_isochrones.geojson.
The Playo outputs and competition_model.csv are left alone.

  python -m pipelines rivals --source hudle [--refresh]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import FEATURES, ROOT, haversine_km, log, read_feature, write_output
from . import affluence as af
from . import competitors as cp
from . import drive_time as dt
from . import population as pop

PRICING = ROOT / "data" / "pilot" / "scraped_data" / "competitor_supply_pricing.csv"
HUDLE = ROOT / "hudle_scrape_output"
HUDLE_CITY = {"Dwarka": "Delhi", "East Delhi": "Delhi", "North Delhi": "Delhi", "South Delhi": "Delhi",
              "West Delhi": "Delhi", "Central Delhi": "Delhi", "New Delhi": "Delhi", "Delhi": "Delhi",
              "Gurgaon": "Gurugram", "Sohna": "Gurugram", "Noida Extension": "Greater Noida"}
HUDLE_STATE = {"Bahadurgarh": "Haryana"}
SELF_RADIUS_M = 200          # a Playo listing this close to an existing PlayAll pin is the venue itself
CAR_MINUTES = [5, 10, 15]
TAGS = ("car10", "car15")


def rival_registry() -> pd.DataFrame:
    """Every Playo venue whose slots were scraped successfully, with pooled booked / listed counts."""
    import market as mk

    pr = pd.read_csv(PRICING)
    ok = pr[pr["scrape_status"] == "ok"].copy()
    cols = ["wkday_eve_slots_booked", "wkday_eve_slots_listed", "wkend_allday_slots_booked",
            "wkend_allday_slots_listed"]
    ok[cols] = ok[cols].fillna(0)
    lab = ok.groupby("playo_venue_id").agg(
        name=("competitor_venue", "first"), city=("site_city", "first"),
        sports=("playall_sport_group", lambda s: ", ".join(sorted(set(s.dropna())))),
        n_sports=("playall_sport_group", "nunique"),
        booked_wkday_eve=("wkday_eve_slots_booked", "sum"), listed_wkday_eve=("wkday_eve_slots_listed", "sum"),
        booked_wkend=("wkend_allday_slots_booked", "sum"), listed_wkend=("wkend_allday_slots_listed", "sum"),
        rate_median=("peak_rate_weekday_6to10pm_inr_hr", "median"),
        rating_count=("playo_rating_count", "max")).reset_index()
    lab["slots_booked"] = lab["booked_wkday_eve"] + lab["booked_wkend"]
    lab["slots_listed"] = lab["listed_wkday_eve"] + lab["listed_wkend"]

    rv = mk.load_market()["rivals"]
    geo = rv.groupby("playo_venue_id").agg(lat=("lat", "first"), lon=("lon", "first"),
                                           turf_eq=("turf_eq", "sum")).reset_index()
    df = lab.merge(geo, on="playo_venue_id", how="left").dropna(subset=["lat", "lon"])
    df = df.sort_values(["city", "playo_venue_id"]).reset_index(drop=True)
    df.insert(0, "loc_id", [f"R{i + 1:03d}" for i in range(len(df))])
    return df


def hudle_registry() -> pd.DataFrame:
    """Hudle venues with offered hours in the window, not matched to a PlayAll venue or Playo rival."""
    v = pd.read_csv(HUDLE / "hudle_venue_summary.csv")
    ov = pd.read_csv(HUDLE / "hudle_overlaps.csv")
    dup = set(ov.loc[ov["is_match"], "venue_uuid"])
    v = v[~v["venue_uuid"].isin(dup) & (v["bookable_hours"].fillna(0) > 0)].dropna(subset=["latitude", "longitude"])
    df = pd.DataFrame({
        "hudle_venue_uuid": v["venue_uuid"], "name": v["name"],
        "city": v["city"].map(lambda c: HUDLE_CITY.get(c, c)), "hudle_city": v["city"],
        "state": v["city"].map(HUDLE_STATE), "sports": v["sports_sampled"],
        "booked_hours": v["booked_hours"], "bookable_hours": v["bookable_hours"],
        "released_share": v["released_share"], "booked_inr_month": v["booked_inr_month"],
        "host_type": v["host_type"], "created_at": v["created_at"], "rating_count": v["rating_count"],
        "lat": v["latitude"].astype(float), "lon": v["longitude"].astype(float)})
    df = df.sort_values(["city", "hudle_venue_uuid"]).reset_index(drop=True)
    df.insert(0, "loc_id", [f"H{i + 1:03d}" for i in range(len(df))])
    log(f"  Hudle: {len(v) + len(dup)} venues with offered hours or a match; {len(dup)} matched to PlayAll/Playo "
        f"and left out; {len(df)} kept")
    return df


def _competition(geom, comp: pd.DataFrame, sites: pd.DataFrame, tag: str) -> dict:
    out = cp.summarise(geom, comp, sites, tag)
    return {k: v for k, v in out.items() if not k.startswith("playo_coverage")}


def _exclude_self(comp: pd.DataFrame, lat: float, lon: float, venue_id: str | None) -> pd.DataFrame:
    if venue_id is not None:
        return comp[comp["venue_id"] != venue_id]
    d = haversine_km(lat, lon, comp["lat"].to_numpy(), comp["lon"].to_numpy()) * 1000
    return comp[~((comp["source"] == "playo") & (d <= SELF_RADIUS_M))]


def rival_features(reg: pd.DataFrame, refresh: bool) -> tuple[pd.DataFrame, list[dict]]:
    from shapely.geometry import mapping, shape
    from shapely.validation import make_valid

    from .common import area_km2

    locs = read_feature("locations")
    sites = locs[locs["kind"] == "existing"]
    state_of = locs.drop_duplicates("city").set_index("city")["state"]
    hh = pop._household_sizes()
    A = af.Affluence(af.fetch(), pop.fetch())
    R = A.pop
    comp = pd.read_csv(FEATURES / "competitors.csv")

    rows, feats, failed = [], [], 0
    for i, r in enumerate(reg.itertuples(), 1):
        res = dt._isochrone(r.lat, r.lon, "auto", CAR_MINUTES, dt.SNAP_MIN_ROAD_CLASS, refresh)
        if "_error" in res:
            failed += 1
            continue
        polys = {}
        for f in res["features"]:
            g = make_valid(shape(f["geometry"]))
            m = int(f["properties"]["contour"])
            polys[f"car{m}"] = g
            feats.append({"type": "Feature", "geometry": mapping(g),
                          "properties": {"loc_id": r.loc_id, "profile": "car", "minutes": m,
                                         "area_km2": round(area_km2(g), 2)}})
        state = getattr(r, "state", None)
        state = state if isinstance(state, str) else state_of.get(r.city)
        size = float(hh.get(state, hh.get("_default", pop.DEFAULT_HH_SIZE)))
        row = {"loc_id": r.loc_id, "avg_household_size": size}
        pid = getattr(r, "playo_venue_id", None)     # Hudle venues: drop Playo listings on the same pin
        mine = _exclude_self(comp, r.lat, r.lon, f"playo-{pid}" if isinstance(pid, str) else None)
        for tag in ("car5", *TAGS):
            g = polys.get(tag)
            if g is None:
                continue
            s = R.sums(g)
            a = round(area_km2(g), 2)
            row[f"area_km2_{tag}"] = a
            row[f"pop_{tag}"] = round(s["pop"])
            for k in ("young_14_30", "young_12_20", "working_25_59"):
                row[f"{k}_{tag}"] = round(s.get(k, np.nan))
            row[f"households_{tag}"] = round(s["pop"] / size)
            row[f"pop_density_{tag}"] = round(s["pop"] / a) if a else np.nan
            row[f"hh_density_{tag}"] = round(s["pop"] / size / a) if a else np.nan
            row[f"young_14_30_share_{tag}"] = round(s["young_14_30"] / s["pop"], 4) if s["pop"] else np.nan
            if tag in TAGS:
                row.update(_competition(g, mine, sites, tag))
        if "car15" in polys:
            s = A.summarise(polys["car15"])
            row["rwi_car15"] = round(s["rwi"], 3) if np.isfinite(s["rwi"]) else np.nan
            row["res_m3_per_cap_car15"] = round(s["res_m3"] / s["pop"], 1) if s["pop"] else np.nan
        rows.append(row)
        if i % 25 == 0 or i == len(reg):
            log(f"  rivals: {i}/{len(reg)} ({failed} isochrone failures)")
    return pd.DataFrame(rows), feats


def registry_competition() -> pd.DataFrame:
    """Competitor features for the 162 registry locations, excluding existing venues' own listings."""
    from shapely.geometry import shape

    locs = read_feature("locations").set_index("loc_id")
    sites = locs[locs["kind"] == "existing"].reset_index()
    comp = pd.read_csv(FEATURES / "competitors.csv")
    iso = json.loads((FEATURES / "isochrones.geojson").read_text(encoding="utf-8"))["features"]
    rows: dict[str, dict] = {}
    for f in iso:
        p = f["properties"]
        tag = f"{p['profile']}{p['minutes']}"
        if tag not in TAGS:
            continue
        lid = p["loc_id"]
        loc = locs.loc[lid]
        mine = _exclude_self(comp, loc["lat"], loc["lon"], None) if loc["kind"] == "existing" else comp
        rows.setdefault(lid, {"loc_id": lid}).update(_competition(shape(f["geometry"]), mine, sites, tag))
    return pd.DataFrame(rows.values())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pipelines rivals", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-request isochrones instead of using the cache")
    ap.add_argument("--source", choices=["playo", "hudle"], default="playo")
    a = ap.parse_args(argv)
    if a.source == "hudle":
        reg = hudle_registry()
        log(f"Hudle rivals: {len(reg)} venues · isochrones via {dt.VALHALLA_URL}")
        reg.to_csv(FEATURES / "hudle_rival_locations.csv", index=False)
        feats, polys = rival_features(reg, a.refresh)
        write_output(feats, "hudle_rival_features", {
            "pipeline": "rivals --source hudle", "rivals": len(reg), "with_features": len(feats),
            "label": "Hudle booked / offered hours, last 28 completed days (scrape_hudle.py)",
            "self_exclusion": f"Playo listings within {SELF_RADIUS_M} m",
            "isochrones": f"Valhalla auto {CAR_MINUTES} min ({dt.VALHALLA_URL}), snap {dt.SNAP_MIN_ROAD_CLASS}"})
        (FEATURES / "hudle_rival_isochrones.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": polys}), encoding="utf-8")
        log(f"  wrote hudle_rival_locations.csv ({len(reg)}), hudle_rival_features.csv ({len(feats)}), "
            "hudle_rival_isochrones.geojson")
        return

    reg = rival_registry()
    log(f"Rivals: {len(reg)} Playo venues with scraped slots · isochrones via {dt.VALHALLA_URL}")
    reg.to_csv(FEATURES / "rival_locations.csv", index=False)
    feats, polys = rival_features(reg, a.refresh)
    write_output(feats, "rival_features", {
        "pipeline": "rivals", "rivals": len(reg), "with_features": len(feats),
        "label": "Playo slots booked / listed: weekday 6-10 pm + weekend all day, 4 sampled dates",
        "self_exclusion": f"own Playo id for rivals; Playo listings within {SELF_RADIUS_M} m for PlayAll venues",
        "isochrones": f"Valhalla auto {CAR_MINUTES} min ({dt.VALHALLA_URL}), snap {dt.SNAP_MIN_ROAD_CLASS}"})
    (FEATURES / "rival_isochrones.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": polys}), encoding="utf-8")
    log(f"  wrote rival_locations.csv ({len(reg)}), rival_features.csv ({len(feats)}), rival_isochrones.geojson")

    rc = registry_competition()
    rc.to_csv(FEATURES / "competition_model.csv", index=False)
    log(f"  wrote competition_model.csv ({len(rc)} registry locations, self-listings excluded)")
