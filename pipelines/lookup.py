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

from .common import FEATURES, RAW, ROOT, haversine_km, log, read_feature
PIPELINES = ROOT / "data" / "pipelines"
from . import affluence as af
from . import climate as cl
from . import lookup_pack as lp
from . import competitors as cp
from . import drive_time as dt
from . import metro as mt
from . import pois as ps
from . import population as pop

CITY_STATE = {
    "Delhi": "Delhi", "Gurugram": "Haryana", "Faridabad": "Haryana", "Noida": "Uttar Pradesh",
    "Greater Noida": "Uttar Pradesh", "Ghaziabad": "Uttar Pradesh", "Lucknow": "Uttar Pradesh",
    "Kanpur": "Uttar Pradesh", "Agra": "Uttar Pradesh", "Varanasi": "Uttar Pradesh",
    "Mumbai": "Maharashtra", "Pune": "Maharashtra", "Nagpur": "Maharashtra", "Nashik": "Maharashtra",
    "Bengaluru": "Karnataka", "Mysuru": "Karnataka", "Chennai": "Tamil Nadu",
    "Coimbatore": "Tamil Nadu", "Madurai": "Tamil Nadu", "Hyderabad": "Telangana",
    "Visakhapatnam": "Andhra Pradesh", "Kolkata": "West Bengal", "Ahmedabad": "Gujarat",
    "Surat": "Gujarat", "Vadodara": "Gujarat", "Jaipur": "Rajasthan", "Indore": "Madhya Pradesh",
    "Bhopal": "Madhya Pradesh", "Raipur": "Chhattisgarh", "Kochi": "Kerala",
    "Thiruvananthapuram": "Kerala", "Bhubaneswar": "Odisha", "Ludhiana": "Punjab",
    "Amritsar": "Punjab", "Chandigarh": "Chandigarh", "Dehradun": "Uttarakhand", "Patna": "Bihar",
}


def _rent_guardrail(city: str) -> dict:
    p = PIPELINES / "commercial_rents.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p).set_index("city")
    row = df.loc[city] if city in df.index else (df.loc["_tier2_default"] if "_tier2_default" in df.index else None)
    if row is None:
        return {}
    return {
        "rent_benchmark_inr_sqft_mo": float(row["default_rent_inr_sqft_mo"]),
        "rent_ultra_prime_inr_sqft_mo": float(row["ultra_prime_rent_inr_sqft_mo"]),
        "max_viable_rent_pct_rev": float(row["max_viable_rent_pct_rev"]),
        "rent_benchmark_source": str(row["source"]),
        "rent_benchmark_notes": str(row.get("notes", "")),
    }


def _predict_demand_model(out: dict, host_type: str = "standalone", active_surfaces: float = 4.0) -> dict:
    """Evaluate the production demand_model.json (Section 1 Rivals-Only Ridge) on a lookup point."""
    dm_path = ROOT / "data" / "pilot" / "predictions" / "demand_model.json"
    if not dm_path.exists():
        return {}
    dm = json.loads(dm_path.read_text(encoding="utf-8"))
    coefs = dm.get("fitted_coefficients") or {}
    mu = dm.get("scaling", {}).get("mean", {})
    sd = dm.get("scaling", {}).get("sd", {})
    if not coefs or not mu:
        return {}

    pop15 = float(out.get("pop_car15") or 0.0)
    hh_dens = float(out.get("hh_density_car10") or 0.0)
    young_share = float(out.get("young_14_30_car15") or 0.0) / pop15 if pop15 > 0 else 0.30
    work_share = float(out.get("working_25_59_car15") or 0.0) / pop15 if pop15 > 0 else 0.47
    unmet = out.get("playo_booked_share_car15")
    unmet = float(unmet) if unmet is not None and np.isfinite(unmet) else float(mu.get("f_unmet", 0.16))
    comp_v = float(out.get("playo_venues_car15") or 0) + float(out.get("osm_facilities_car15") or 0)
    young_cnt = max(float(out.get("young_14_30_car15") or 1.0), 1.0)
    turf_eq = float(out.get("playo_turf_eq_car15") or 0.0)

    raw_f = {
        "f_population": np.log1p(pop15),
        "f_households": np.log1p(hh_dens),
        "f_young": young_share,
        "f_working": work_share,
        "f_unmet": unmet,
        "f_comp_venues": np.log1p(comp_v),
        "f_comp_capacity": np.log1p(turf_eq / young_cnt * 1e4),
        "f_overlap": np.log1p(float(out.get("playall_within_15min") or 0)),
        "f_schools": np.log1p(float(out.get("osm_schools_car10") or 0)),
        "f_offices": np.log1p(float(out.get("osm_offices_car10") or 0)),
        "f_host_school": 1.0 if host_type in ("school", "college") else 0.0,
        "f_host_mall": 1.0 if host_type == "mall" else 0.0,
        "f_age": np.log1p(24.0),
        "f_inventory": np.log1p(active_surfaces),
    }

    z_score = 0.0
    for k, w in coefs.items():
        if k in raw_f and sd.get(k, 0) > 0:
            z_score += float(w) * ((raw_f[k] - float(mu[k])) / float(sd[k]))

    # Compute pure Rivals-Only Demand Percentile (0-100) against registry locations — NO forward PlayAll % scaling
    dp_path = FEATURES / "demand_prediction.csv"
    overall_pctile = np.nan
    if dp_path.exists():
        dp = pd.read_csv(dp_path)
        if "demand_score" in dp.columns and len(dp) > 5:
            overall_pctile = float((dp["demand_score"].to_numpy() < z_score).mean() * 100.0)

    res_dm = {
        "dm_raw_score": round(float(z_score), 3),
        "dm_demand_pctile": round(overall_pctile, 0) if np.isfinite(overall_pctile) else np.nan,
        "dm_model_name": dm.get("chosen", "Ridge, rival venues only (Hudle 28d + Playo)"),
    }

    # Sport-specific Rivals-Only Demand Percentiles (demand_model_sport.json)
    sp_path = ROOT / "data" / "pilot" / "predictions" / "demand_model_sport.json"
    dp_sp_path = FEATURES / "demand_prediction_sport.csv"
    if sp_path.exists():
        sp_json = json.loads(sp_path.read_text(encoding="utf-8"))
        dp_sp = pd.read_csv(dp_sp_path) if dp_sp_path.exists() else pd.DataFrame()
        for skey, sinfo in sp_json.get("sports", {}).items():
            sc = sinfo.get("fitted_coefficients") or {}
            smu = sinfo.get("scaling", {}).get("mean", {})
            ssd = sinfo.get("scaling", {}).get("sd", {})
            sz = 0.0
            for k, w in sc.items():
                if k in raw_f and ssd.get(k, 0) > 0:
                    sz += float(w) * ((raw_f[k] - float(smu[k])) / float(ssd[k]))
            if len(dp_sp) and f"{skey}_raw_score" in dp_sp.columns:
                pct = float((dp_sp[f"{skey}_raw_score"].to_numpy() < sz).mean() * 100.0)
                res_dm[f"dm_{skey}_pctile"] = round(pct, 0)
    return res_dm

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
        if d.min() < 40:
            city = locs["city"].iat[int(np.argmin(d))]
        else:
            reg_box = lp.region_for(lat, lon)
            city = reg_box["cities"][0] if reg_box and reg_box.get("cities") else "Unknown"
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

    # 2. Population, ages, households (Census 2011 state household size)
    hh = pop._household_sizes()
    st_name = CITY_STATE.get(city, "_default")
    size = float(hh.get(st_name, hh.get("_default", pop.DEFAULT_HH_SIZE)))
    out["state"] = st_name if st_name != "_default" else "Unknown"
    out["household_size_used"] = size
    for (prof, m), g in polys.items():
        if (prof, m) not in LOOKUP_POLYGONS:
            continue
        tag = f"{prof}{m}"
        s = R.sums(g)
        akm2 = round(area_km2(g), 2)
        out[f"area_km2_{tag}"] = akm2
        out[f"pop_{tag}"] = round(s["pop"])
        out[f"young_14_30_{tag}"] = round(s["young_14_30"])
        out[f"young_12_20_{tag}"] = round(s["young_12_20"])
        out[f"working_25_59_{tag}"] = round(s.get("working_25_59", 0.0))
        out[f"households_{tag}"] = round(s["pop"] / size)
        if akm2 > 0:
            out[f"hh_density_{tag}"] = round((s["pop"] / size) / akm2, 1)
    if out.get("pop_car15", 0) > 0:
        out["young_14_30_share_car15"] = round(out["young_14_30_car15"] / out["pop_car15"], 4)
        out["working_25_59_share_car15"] = round(out["working_25_59_car15"] / out["pop_car15"], 4)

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

    # 4b. Tier-1 Hudle live commercial venues (Wave 2 scrape: city-level counts & starting prices)
    h1_path = FEATURES / "tier1_hudle_venues.csv"
    if h1_path.exists():
        h1 = pd.read_csv(h1_path)
        if len(h1):
            m_city = (h1["metro"].str.lower() == str(city).lower()) | (h1["city"].str.lower() == str(city).lower())
            in_city = h1[m_city]
            out["hudle_tier1_city_venues"] = int(len(in_city))
            if len(in_city) and in_city["price_onwards_inr"].notna().any():
                out["hudle_tier1_median_price_inr"] = float(in_city["price_onwards_inr"].median())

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

    # 6. Unified Section 1 features: OSM Schools, Offices & Nearest Metro (cached Overpass)
    try:
        from shapely import contains_xy
        g10 = polys.get(("car", 10))
        if g10 is not None:
            minx, miny, maxx, maxy = g10.bounds
            pad = 0.02
            for kind, col_out in (("school", "osm_schools_car10"), ("office", "osm_offices_car10")):
                res_p = cp._overpass(ps.poi_query(kind, miny - pad, minx - pad, maxy + pad, maxx + pad), False)
                pts = ps.parse(res_p, kind)
                out[col_out] = int(contains_xy(g10, pts["lon"].to_numpy(), pts["lat"].to_numpy()).sum()) if len(pts) else 0
        # Nearest metro / light-rail station within ~15 km
        res_m = cp._overpass(mt.station_query(lat - 0.15, lon - 0.15, lat + 0.15, lon + 0.15), False)
        m_els = [e for e in res_m.get("elements", []) if e.get("lat", e.get("center", {}).get("lat")) is not None]
        if m_els:
            mlat = np.array([e.get("lat", e.get("center", {}).get("lat")) for e in m_els], dtype=float)
            mlon = np.array([e.get("lon", e.get("center", {}).get("lon")) for e in m_els], dtype=float)
            md = haversine_km(lat, lon, mlat, mlon)
            j = int(np.argmin(md))
            out["metro_km"] = round(min(float(md[j]), mt.CAP_KM), 2)
            out["metro_station"] = m_els[j].get("tags", {}).get("name", "")
        else:
            out["metro_km"] = mt.CAP_KM
            out["metro_station"] = "None within 15 km"
    except Exception as exc:
        out["errors"].append(f"OSM POIs/metro unavailable: {exc}")

    # 7. Climate profile (Open-Meteo 2025 daily archive, cached)
    try:
        out.update(cl.climate_for_point(lat, lon))
    except Exception as exc:
        out["errors"].append(f"Climate unavailable: {exc}")

    # 8. Commercial rent guardrail (editable tier benchmark)
    out.update(_rent_guardrail(city))

    # 9. Unified Section 1 Demand Model prediction (demand_model.json)
    out.update(_predict_demand_model(out))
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
