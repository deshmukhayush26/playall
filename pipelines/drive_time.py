"""Pipeline 1 — drive time: catchment polygons and drive-time matrix for every location.

For each location in data/features/locations.csv:
  * Valhalla isochrones: car 5 / 10 / 15 min and walking 15 min (free-flow, OSM roads)
  * drive minutes to every existing PlayAll venue within MATRIX_RADIUS_KM (for the overlap model)

Outputs (data/features/):
  isochrones.geojson   one polygon per location × profile × minutes
  drive_time.csv       areas, implied straight-line speed, snapping flag, nearest PlayAll venue
  drive_matrix.csv     loc_id × PlayAll venue: drive minutes and road km

Engine: the public FOSSGIS Valhalla server (what the team used) unless VALHALLA_URL points
elsewhere, e.g. a local Docker Valhalla (`docker run -p 8002:8002 ghcr.io/valhalla/valhalla-scripted`).
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import pandas as pd

from .common import FEATURES, ROOT, cached_request, haversine_km, log, read_feature, write_output

VALHALLA_URL = os.environ.get("VALHALLA_URL", "https://valhalla1.openstreetmap.de").rstrip("/")
PROFILES = {"car": ("auto", [5, 10, 15]), "walk": ("pedestrian", [15])}
# Snap start points to public roads only. A pin inside a gated society or campus otherwise
# snaps to an internal service road, and Valhalla's gate / private-road penalties (minutes
# each) eat most of the time budget. That produced the team's implausibly small isochrones
# (Gaurcity 1: 2.1 km² at 15 min → 9.7 km² with this filter; ordinary venues are unchanged).
SNAP_MIN_ROAD_CLASS = "residential"
GENERALIZE_M = 50          # polygon simplification (the team used ~55 m)
MATRIX_RADIUS_KM = 30.0    # PlayAll venues further than this straight-line are ignored
MATRIX_MAX_PAIRS = 100     # public server limit: sources × targets per request
SNAP_FLAG_KM2 = 4.0        # a 15-min car isochrone smaller than this is suspicious


def _loc(lat: float, lon: float, snap: str | None) -> dict:
    loc = {"lat": round(float(lat), 6), "lon": round(float(lon), 6)}
    if snap:
        loc["search_filter"] = {"min_road_class": snap}
    return loc


def _isochrone(lat: float, lon: float, costing: str, minutes: list[int], snap: str | None,
               refresh: bool, quick: bool = False) -> dict:
    payload = {
        "locations": [_loc(lat, lon, snap)],
        "costing": costing, "contours": [{"time": m} for m in minutes],
        "polygons": True, "denoise": 0.5, "generalize": GENERALIZE_M,
    }
    return cached_request("valhalla_isochrone", "POST", f"{VALHALLA_URL}/isochrone", payload=payload,
                          refresh=refresh, quick=quick)


def _matrix(src: pd.DataFrame, tgt: pd.DataFrame, refresh: bool, quick: bool = False) -> dict:
    payload = {
        "sources": [_loc(a, b, SNAP_MIN_ROAD_CLASS) for a, b in zip(src["lat"], src["lon"])],
        "targets": [_loc(a, b, SNAP_MIN_ROAD_CLASS) for a, b in zip(tgt["lat"], tgt["lon"])],
        "costing": "auto",
    }
    return cached_request("valhalla_matrix", "POST", f"{VALHALLA_URL}/sources_to_targets", payload=payload,
                          refresh=refresh, quick=quick)


def isochrones(locs: pd.DataFrame, profiles: list[str], snap: str | None, refresh: bool) -> list[dict]:
    from shapely.geometry import mapping, shape
    from shapely.validation import make_valid

    from .common import area_km2

    feats = []
    n = len(locs)
    for i, r in enumerate(locs.itertuples(), 1):
        for prof in profiles:
            costing, minutes = PROFILES[prof]
            res = _isochrone(r.lat, r.lon, costing, minutes, snap, refresh)
            if "_error" in res:
                log(f"  [{i}/{n}] {r.loc_id} {prof}: error {res['_error']} {res['_body'][:120]}")
                continue
            for f in res.get("features", []):
                g = make_valid(shape(f["geometry"]))
                feats.append({"type": "Feature", "geometry": mapping(g), "properties": {
                    "loc_id": r.loc_id, "kind": r.kind, "name": r.name, "city": r.city, "profile": prof,
                    "minutes": int(f["properties"]["contour"]), "area_km2": round(area_km2(g), 3),
                    "engine": f"Valhalla {costing} ({VALHALLA_URL.split('//')[1]}), free-flow",
                    "snap_min_road_class": snap or "any"}})
        if i % 20 == 0 or i == n:
            log(f"  isochrones: {i}/{n} locations")
    return feats


def drive_matrix(locs: pd.DataFrame, venues: pd.DataFrame, refresh: bool) -> pd.DataFrame:
    """One request per location, to the PlayAll venues within MATRIX_RADIUS_KM of it.
    The public server allows at most MATRIX_MAX_PAIRS source × target pairs per request."""
    rows = []
    d_all = haversine_km(locs["lat"].to_numpy()[:, None], locs["lon"].to_numpy()[:, None],
                         venues["lat"].to_numpy()[None, :], venues["lon"].to_numpy()[None, :])
    for k in range(len(locs)):
        src = locs.iloc[[k]]
        tgt = venues[d_all[k] <= MATRIX_RADIUS_KM]
        if tgt.empty:
            continue
        if len(tgt) > MATRIX_MAX_PAIRS:
            tgt = tgt.iloc[np.argsort(d_all[k][d_all[k] <= MATRIX_RADIUS_KM])[:MATRIX_MAX_PAIRS]]
        res = _matrix(src, tgt, refresh)
        if "_error" in res:
            log(f"  matrix {src['loc_id'].iat[0]}: error {res['_error']} {res['_body'][:160]}")
            continue
        for row in res["sources_to_targets"]:
            for c in row:
                s, t = src.iloc[c["from_index"]], tgt.iloc[c["to_index"]]
                km_line = float(haversine_km(s["lat"], s["lon"], t["lat"], t["lon"]))
                if km_line > MATRIX_RADIUS_KM or c.get("time") is None:
                    continue
                rows.append({"loc_id": s["loc_id"], "venue_loc_id": t["loc_id"], "venue": t["name"],
                             "minutes": round(c["time"] / 60, 1), "road_km": round(c["distance"], 2),
                             "line_km": round(km_line, 2)})
    return pd.DataFrame(rows)


def summarise(locs: pd.DataFrame, feats: list[dict], mat: pd.DataFrame) -> pd.DataFrame:
    a = pd.DataFrame([f["properties"] for f in feats])
    out = locs[["loc_id", "kind", "name", "city"]].copy()
    if not a.empty:
        piv = a.pivot_table(index="loc_id", columns=["profile", "minutes"], values="area_km2", aggfunc="first")
        piv.columns = [f"{p}_{m}min_km2" for p, m in piv.columns]
        out = out.merge(piv, left_on="loc_id", right_index=True, how="left")
    if "car_15min_km2" in out:
        # Straight-line speed that would give the same area as a circle: what the app's circle model needs
        out["car_15min_equiv_kmh"] = (np.sqrt(out["car_15min_km2"] / math.pi) / 0.25).round(1)
        out["snap_flag"] = np.where(out["car_15min_km2"] < SNAP_FLAG_KM2, "small 15-min area: check pin", "")

    # Compare with the team's isochrones for existing venues (same engine, default snapping)
    team = ROOT / "data" / "pilot" / "scraped_data" / "catchment_polygons.geojson"
    if team.exists():
        t = pd.DataFrame([f["properties"] for f in json.loads(team.read_text(encoding="utf-8"))["features"]])
        t = t[t["drive_minutes"] == 15].assign(loc_id=lambda x: "S" + x["site_id"].astype(int).astype(str).str.zfill(2))
        out["team_car_15min_km2"] = out["loc_id"].map(t.set_index("loc_id")["area_km2"])

    if not mat.empty:
        m = mat[mat["loc_id"] != mat["venue_loc_id"]]           # a venue is not its own neighbour
        nearest = m.sort_values("minutes").drop_duplicates("loc_id").set_index("loc_id")
        out["nearest_playall"] = out["loc_id"].map(nearest["venue"])
        out["nearest_playall_min"] = out["loc_id"].map(nearest["minutes"])
        for t_min in (10, 15):
            cnt = m[m["minutes"] <= t_min].groupby("loc_id").size()
            out[f"playall_within_{t_min}min"] = out["loc_id"].map(cnt).fillna(0).astype(int)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pipelines drive_time", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma-separated loc_id prefixes to process (e.g. S,H-noida)")
    ap.add_argument("--profiles", default="car,walk", help="car,walk")
    ap.add_argument("--snap", default=SNAP_MIN_ROAD_CLASS,
                    help="lowest road class a start point may snap to ('any' = Valhalla default)")
    ap.add_argument("--no-matrix", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="ignore cached server responses")
    a = ap.parse_args(argv)

    locs = read_feature("locations")
    if a.only:
        pre = tuple(p.strip() for p in a.only.split(","))
        locs = locs[locs["loc_id"].str.startswith(pre)]
    profiles = [p.strip() for p in a.profiles.split(",") if p.strip() in PROFILES]
    log(f"Drive time: {len(locs)} locations · {', '.join(profiles)} · {VALHALLA_URL}")

    snap = None if a.snap == "any" else a.snap
    feats = isochrones(locs, profiles, snap, a.refresh)
    venues = read_feature("locations").query("kind == 'existing'")
    mat = pd.DataFrame() if a.no_matrix else drive_matrix(locs, venues, a.refresh)
    summary = summarise(locs, feats, mat)

    FEATURES.mkdir(parents=True, exist_ok=True)
    (FEATURES / "isochrones.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    log(f"  wrote data/features/isochrones.geojson ({len(feats)} polygons)")
    meta = {"pipeline": "1 drive_time", "engine": VALHALLA_URL, "profiles": {p: PROFILES[p] for p in profiles},
            "snap_min_road_class": a.snap, "generalize_m": GENERALIZE_M, "traffic": "free-flow",
            "matrix_radius_km": MATRIX_RADIUS_KM}
    write_output(summary, "drive_time", meta)
    if not mat.empty:
        write_output(mat, "drive_matrix", meta)


if __name__ == "__main__":
    main()
