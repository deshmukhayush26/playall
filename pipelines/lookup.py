"""On-demand statistics for any point: the "click a button" view of pipelines 1–4.

    python -m pipelines lookup --lat 28.5355 --lon 77.3910 [--name "Sector 18"] [--city Noida]

Calls the free Valhalla server for the drive-time areas and the drive time to PlayAll venues (if it
refuses or times out, typical-size circles and a distance-based drive time stand in, flagged in
"approx"), and reads everything else from local files: the lookup pack (data/lookup_pack/, the cities
we cover) or, anywhere else, the full downloads from `python -m pipelines population` and `affluence`.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from .common import FEATURES, RAW, haversine_km, log, read_feature
from . import affluence as af
from . import lookup_pack as lp
from . import competitors as cp
from . import drive_time as dt
from . import population as pop

LOOKUP_POLYGONS = [("car", 5), ("car", 10), ("car", 15), ("walk", 15)]

# Fallbacks for when the public Valhalla server refuses or times out (it rate-limits shared cloud IPs,
# which is what the hosted dashboard runs on). Both are fitted on our own Valhalla results:
# - radius of a circle with the median area of the 182 measured drive-time areas (drive_time.csv);
# - drive minutes ≈ a × straight-line km + b over 1,854 measured venue pairs (drive_matrix.csv:
#   mean miss 7.9 min, rank correlation 0.90).
FALLBACK_RADIUS_KM = {("car", 5): 0.53, ("car", 10): 1.33, ("car", 15): 2.31, ("walk", 15): 0.85}
FALLBACK_MIN_PER_KM, FALLBACK_MIN_BASE = 2.88, 17.4


def _circle(lat: float, lon: float, radius_km: float):
    """A true circle on the ground (buffered in the local UTM zone), returned in lon/lat."""
    from pyproj import Transformer
    from shapely.geometry import Point
    from shapely.ops import transform

    from .common import utm_epsg

    epsg = utm_epsg(lon, lat)
    fwd = Transformer.from_crs(4326, epsg, always_xy=True)
    back = Transformer.from_crs(epsg, 4326, always_xy=True)
    x, y = fwd.transform(lon, lat)
    return transform(back.transform, Point(x, y).buffer(radius_km * 1000, 64))


class OutsideCoverage(Exception):
    """The point is outside the lookup pack and the full rasters are not on this machine."""


def _full_rasters_present() -> bool:
    """The full downloads in data/raw/ (checked without touching the network)."""
    d = RAW / "worldpop"
    return (d / pop.POP_100M.rsplit("/", 1)[1]).exists() and (RAW / "affluence").exists() and \
        any((RAW / "affluence").glob("*.zip"))


@lru_cache(maxsize=6)
def _open(region: str | None):
    """Rasters and tables for one pack region (None = the full rasters), opened once per process."""
    if region is None:
        A = af.Affluence(af.fetch(), pop.fetch())
    else:
        r = next(b for b in json.loads(lp.INDEX.read_text(encoding="utf-8"))["regions"] if b["name"] == region)
        paths = {k: lp.PACK / region / f for k, f in r["files"].items()}
        wp = {k: v for k, v in paths.items() if k not in ("rwi", "ghsl_total", "ghsl_nres")}
        A = af.Affluence({k: paths[k] for k in ("rwi", "ghsl_total", "ghsl_nres")}, wp)
    comp = pd.read_csv(FEATURES / "competitors.csv") if (FEATURES / "competitors.csv").exists() else pd.DataFrame()
    aff = pd.read_csv(FEATURES / "affluence.csv") if (FEATURES / "affluence.csv").exists() else pd.DataFrame()
    locs = read_feature("locations")
    return A, comp, aff, locs


def _sources(lat: float, lon: float):
    """The lookup pack's cut-outs when the point is inside a covered city (same numbers, works on the
    hosted dashboard); else the full rasters if this machine has them; else OutsideCoverage."""
    region = lp.region_for(lat, lon)
    if region is not None:
        return _open(region["name"])
    if _full_rasters_present():
        return _open(None)
    raise OutsideCoverage("This point is outside the cities the hosted lookup covers ("
                          + ", ".join(lp.covered_cities()) + "). Run the dashboard locally with the full "
                          "rasters (`python -m pipelines population` and `affluence`) to look up anywhere in India.")


def lookup(lat: float, lon: float, name: str = "Custom point", city: str | None = None) -> dict:
    from shapely.geometry import mapping, shape
    from shapely.validation import make_valid

    from .common import area_km2

    A, comp, aff, locs = _sources(lat, lon)
    R = A.pop
    venues = locs[locs["kind"] == "existing"]
    if city is None:
        d = haversine_km(lat, lon, locs["lat"].to_numpy(), locs["lon"].to_numpy())
        city = locs["city"].iat[int(np.argmin(d))] if d.min() < 40 else "Unknown"
    out = {"name": name, "city": city, "lat": lat, "lon": lon, "errors": [], "approx": []}

    # 1. Drive-time areas (Valhalla, free-flow); circles of the typical area if the server fails
    polys, feats = {}, []
    unreachable = False     # after a network failure, skip the server for the rest of this lookup
    for prof in ("car", "walk"):
        costing, minutes = dt.PROFILES[prof]
        res = ({"_error": "network"} if unreachable else
               dt._isochrone(lat, lon, costing, minutes, dt.SNAP_MIN_ROAD_CLASS, False, quick=True))
        unreachable = unreachable or res.get("_error") == "network"
        if "_error" in res or not res.get("features"):
            why = res.get("_error", "no area returned")
            out["approx"].append(f"{prof} areas are circles of the typical size (routing server: {why})")
            res = {"features": [{"geometry": mapping(_circle(lat, lon, FALLBACK_RADIUS_KM[(prof, m)])),
                                 "properties": {"contour": m}} for m in minutes]}
            approx = True
        else:
            approx = False
        for f in res["features"]:
            g = make_valid(shape(f["geometry"]))
            m = int(f["properties"]["contour"])
            polys[(prof, m)] = g
            feats.append({"type": "Feature", "geometry": mapping(g),
                          "properties": {"profile": prof, "minutes": m, "area_km2": round(area_km2(g), 2),
                                         "approximate": approx}})
    out["isochrones"] = {"type": "FeatureCollection", "features": feats}

    # 2. Population, ages, households
    hh = pop._household_sizes()
    size = float(hh.get("_default", pop.DEFAULT_HH_SIZE))
    for (prof, m), g in polys.items():
        if (prof, m) not in LOOKUP_POLYGONS:
            continue
        tag = f"{prof}{m}"
        s = R.sums(g)
        out[f"area_km2_{tag}"] = round(area_km2(g), 2)
        out[f"pop_{tag}"] = round(s["pop"])
        out[f"young_14_30_{tag}"] = round(s["young_14_30"])
        out[f"young_12_20_{tag}"] = round(s["young_12_20"])
        out[f"households_{tag}"] = round(s["pop"] / size)

    # 3. Affluence (satellite proxies; city percentile against the pipeline's locations)
    if ("car", 15) in polys and not aff.empty:
        a = A.summarise(polys[("car", 15)])
        out["rwi_car15"] = round(a["rwi"], 3) if np.isfinite(a["rwi"]) else np.nan
        out["res_m3_per_cap_car15"] = round(a["res_m3"] / a["pop"], 1) if a["pop"] else np.nan
        ref = aff.merge(locs[["loc_id", "city"]], on="loc_id")
        lr, lv = ref["rwi_car15"], np.log(ref["res_m3_per_cap_car15"])
        comp_ref = 0.5 * (lr - lr.mean()) / lr.std(ddof=0) + 0.5 * (lv - lv.mean()) / lv.std(ddof=0)
        mine = 0.5 * (out["rwi_car15"] - lr.mean()) / lr.std(ddof=0) + \
            0.5 * (np.log(out["res_m3_per_cap_car15"]) - lv.mean()) / lv.std(ddof=0)
        out["affluence_index_car15"] = round(float((comp_ref < mine).mean() * 100), 1)
        same = comp_ref[ref["city"] == city]
        out["affluence_city_pct_car15"] = round(float((same < mine).mean() * 100), 1) if len(same) else np.nan

    # 3b. Property price within 2 km (team research + data/pipelines/locality_prices.csv)
    prices = af.load_prices()
    if prices is not None:
        ip = af.interpolate_prices(pd.DataFrame({"loc_id": ["_pt"], "city": [city], "lat": [lat], "lon": [lon]}),
                                   prices).iloc[0]
        if ip.get("price_points", 0) > 0:
            out["property_inr_per_sqft"] = float(ip["property_inr_per_sqft"])
            out["price_nearest_km"] = float(ip["price_nearest_km"])

    # 4. Competitors inside the drive-time areas
    sites = venues
    for m in (10, 15):
        g = polys.get(("car", m))
        if g is not None and not comp.empty:
            out.update(cp.summarise(g, comp, sites, f"car{m}"))
    if ("car", 15) in polys and not comp.empty:
        g = polys[("car", 15)]
        inside = comp[cp._inside(g, comp["lat"].to_numpy(), comp["lon"].to_numpy())]
        out["competitors"] = inside
    else:
        out["competitors"] = pd.DataFrame()

    # 5. Drive time to existing PlayAll venues
    d = haversine_km(lat, lon, venues["lat"].to_numpy(), venues["lon"].to_numpy())
    near = venues[d <= dt.MATRIX_RADIUS_KM].copy()
    if len(near):
        near = near.iloc[np.argsort(d[d <= dt.MATRIX_RADIUS_KM])[:dt.MATRIX_MAX_PAIRS]]
        res = ({"_error": "network"} if unreachable else
               dt._matrix(pd.DataFrame({"lat": [lat], "lon": [lon]}), near, False, quick=True))
        if "_error" in res or not res.get("sources_to_targets"):
            out["approx"].append(f"drive times to PlayAll venues are estimated from distance "
                                 f"(routing server: {res.get('_error', 'no answer')})")
            mins = FALLBACK_MIN_PER_KM * np.sort(d[d <= dt.MATRIX_RADIUS_KM])[:len(near)] + FALLBACK_MIN_BASE
        else:
            mins = [c["time"] / 60 if c.get("time") is not None else np.nan for c in res["sources_to_targets"][0]]
        near["drive_min"] = np.round(mins, 1)
        near = near.sort_values("drive_min")
        out["playall_nearby"] = near[["loc_id", "name", "city", "drive_min"]]
        out["nearest_playall"] = near["name"].iat[0]
        out["nearest_playall_min"] = float(near["drive_min"].iat[0])
        out["playall_within_15min"] = int((near["drive_min"] <= 15).sum())
    out.setdefault("playall_nearby", pd.DataFrame())
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pipelines lookup", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--name", default="Custom point")
    ap.add_argument("--city")
    a = ap.parse_args(argv)
    r = lookup(a.lat, a.lon, a.name, a.city)
    flat = {k: v for k, v in r.items() if not isinstance(v, (pd.DataFrame, dict))}
    log(json.dumps(flat, indent=2, default=str))
    if len(r["playall_nearby"]):
        log(r["playall_nearby"].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
