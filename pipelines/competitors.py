"""Pipeline 3 — competitors: every known sports venue near each location, by sport.

Sources (no API keys):
  playo  the team's Playo scrape (data/pilot/scraped_data): venues within 5 km of the 32 PlayAll
         sites, with courts, peak rate and evening booking rate. Best quality, limited footprint.
  osm    OpenStreetMap via Overpass: leisure = pitch / sports_centre / sports_hall / stadium with
         a sport tag, for the whole bounding box of each city's locations. Free and national, but
         it includes school and park grounds and misses many commercial venues.
An OSM facility within DEDUPE_M of a Playo venue offering the same sport is treated as that venue.

Per location and catchment (car 10 / 15 min):
  playo_venues, playo_turf_eq, playo_booked_share   measured supply and demand (Playo)
  osm_facilities, osm_named                          OSM facilities (named ones are likelier venues)
  venues_<sport>                                     unique venues offering each PlayAll sport
  playo_coverage                                     share of the catchment inside the Playo scrape
                                                     footprint (low = Playo numbers are incomplete)

Outputs: data/features/competitors.csv (one row per venue × sport), competition.csv (per location)
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import FEATURES, cached_request, haversine_km, log, read_feature, write_output

OVERPASS = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter",
            "https://overpass-api.de/api/interpreter",
            "https://overpass.private.coffee/api/interpreter"]
BBOX_PAD_DEG = 0.15
DEDUPE_M = 150
SCRAPE_RADIUS_KM = 5.0
POLYGONS = [("car", 10), ("car", 15)]
PLAYALL_SPORTS = ["Box Cricket", "Futsal/Football", "Badminton", "Pickleball", "Basketball", "Table Tennis"]
SPORT_KEY = {"Box Cricket": "box_cricket", "Futsal/Football": "futsal", "Badminton": "badminton",
             "Pickleball": "pickleball", "Basketball": "basketball", "Table Tennis": "table_tennis"}
OSM_SPORT = {  # OSM sport=* value → PlayAll sport group
    "cricket": "Box Cricket", "cricket_nets": "Box Cricket", "box_cricket": "Box Cricket",
    "soccer": "Futsal/Football", "futsal": "Futsal/Football", "football": "Futsal/Football",
    "badminton": "Badminton", "pickleball": "Pickleball", "basketball": "Basketball",
    "table_tennis": "Table Tennis",
}


def _overpass(query: str, refresh: bool = False) -> dict:
    last = None
    for url in OVERPASS:
        res = cached_request("overpass", "POST", url, form={"data": query}, refresh=refresh, timeout=200)
        if "_error" not in res:
            return res
        last = res
        log(f"    {url.split('/')[2]}: {res['_error']} — trying next server")
    raise SystemExit(f"All Overpass servers failed: {last}")


def osm_query(south: float, west: float, north: float, east: float) -> str:
    b = f"({south:.4f},{west:.4f},{north:.4f},{east:.4f})"
    return (f'[out:json][timeout:180];('
            f'nwr["leisure"~"^(pitch|sports_centre|sports_hall|stadium)$"]["sport"]{b};'
            f'nwr["leisure"="sports_centre"]["name"]{b};);out center tags;')


def parse_osm(res: dict) -> pd.DataFrame:
    rows = []
    for e in res.get("elements", []):
        t = e.get("tags", {})
        lat = e.get("lat", e.get("center", {}).get("lat"))
        lon = e.get("lon", e.get("center", {}).get("lon"))
        if lat is None:
            continue
        sports = [x.strip() for x in t.get("sport", "").replace(",", ";").split(";") if x.strip()]
        groups = sorted({OSM_SPORT[s] for s in sports if s in OSM_SPORT}) or (["Multi / other"] if sports or
                                                                               t.get("leisure") == "sports_centre" else [])
        for g in groups:
            rows.append({"venue_id": f"osm-{e['type'][0]}{e['id']}", "source": "osm", "name": t.get("name"),
                         "lat": lat, "lon": lon, "sport_group": g, "leisure": t.get("leisure"),
                         "access": t.get("access"), "osm_sport": t.get("sport")})
    return pd.DataFrame(rows)


def osm_facilities(locs: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    parts = []
    for city, g in locs.groupby("city"):
        q = osm_query(g["lat"].min() - BBOX_PAD_DEG, g["lon"].min() - BBOX_PAD_DEG,
                      g["lat"].max() + BBOX_PAD_DEG, g["lon"].max() + BBOX_PAD_DEG)
        df = parse_osm(_overpass(q, refresh))
        log(f"  OSM {city}: {df['venue_id'].nunique() if len(df) else 0} facilities")
        parts.append(df)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return out.drop_duplicates(["venue_id", "sport_group"]).reset_index(drop=True)


def playo_venues() -> pd.DataFrame:
    import market as mk
    m = mk.load_market()
    if m is None:
        return pd.DataFrame()
    rv = m["rivals"]
    return pd.DataFrame({
        "venue_id": "playo-" + rv["playo_venue_id"].astype(str), "source": "playo", "name": rv["venue"],
        "lat": rv["lat"], "lon": rv["lon"], "sport_group": rv["sport_group"], "courts": rv["courts_est"],
        "turf_eq": rv["turf_eq"], "rate_inr": rv["rate"], "slots_listed": rv["listed"],
        "slots_booked": rv["booked"]})


def merge_sources(playo: pd.DataFrame, osm: pd.DataFrame) -> pd.DataFrame:
    """Drop OSM rows that duplicate a Playo venue (same sport within DEDUPE_M)."""
    if osm.empty or playo.empty:
        return pd.concat([playo, osm], ignore_index=True)
    d = haversine_km(osm["lat"].to_numpy()[:, None], osm["lon"].to_numpy()[:, None],
                     playo["lat"].to_numpy()[None, :], playo["lon"].to_numpy()[None, :]) * 1000
    same_sport = osm["sport_group"].to_numpy()[:, None] == playo["sport_group"].to_numpy()[None, :]
    dup = ((d <= DEDUPE_M) & same_sport).any(axis=1)
    log(f"  OSM rows matching a Playo venue (dropped): {int(dup.sum())} of {len(osm)}")
    return pd.concat([playo, osm[~dup]], ignore_index=True)


def _inside(geom, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    from shapely import contains_xy
    return contains_xy(geom, lon, lat)


def scrape_coverage(geom, sites: pd.DataFrame, n: int = 400) -> float:
    """Share of the polygon within SCRAPE_RADIUS_KM of a PlayAll site (where Playo was scraped)."""
    minx, miny, maxx, maxy = geom.bounds
    rng = np.random.default_rng(0)
    xs, ys = rng.uniform(minx, maxx, n * 3), rng.uniform(miny, maxy, n * 3)
    m = _inside(geom, ys, xs)
    xs, ys = xs[m][:n], ys[m][:n]
    if xs.size == 0:
        return np.nan
    d = haversine_km(ys[:, None], xs[:, None], sites["lat"].to_numpy()[None, :], sites["lon"].to_numpy()[None, :])
    return float((d.min(axis=1) <= SCRAPE_RADIUS_KM).mean())


def summarise(geom, comp: pd.DataFrame, sites: pd.DataFrame, tag: str) -> dict:
    inside = comp[_inside(geom, comp["lat"].to_numpy(), comp["lon"].to_numpy())] if len(comp) else comp
    pl = inside[inside["source"] == "playo"]
    os_ = inside[inside["source"] == "osm"]
    L, B = pl["slots_listed"].sum(), pl["slots_booked"].sum()
    out = {f"playo_venues_{tag}": int(pl["venue_id"].nunique()),
           f"playo_turf_eq_{tag}": round(float(pl["turf_eq"].sum()), 1),
           f"playo_slots_listed_{tag}": float(L),
           f"playo_booked_share_{tag}": round(float(B / L), 3) if L > 0 else np.nan,
           f"osm_facilities_{tag}": int(os_["venue_id"].nunique()),
           f"osm_named_{tag}": int(os_.loc[os_["name"].notna(), "venue_id"].nunique()),
           f"playo_coverage_{tag}": round(scrape_coverage(geom, sites), 2)}
    for s in PLAYALL_SPORTS:
        out[f"venues_{SPORT_KEY[s]}_{tag}"] = int(inside.loc[inside["sport_group"] == s, "venue_id"].nunique())
    return out


def build(comp: pd.DataFrame) -> pd.DataFrame:
    from shapely.geometry import shape

    iso = json.loads((FEATURES / "isochrones.geojson").read_text(encoding="utf-8"))["features"]
    locs = read_feature("locations")
    sites = locs[locs["kind"] == "existing"]
    rows: dict[str, dict] = {}
    for f in iso:
        p = f["properties"]
        if (p["profile"], p["minutes"]) not in POLYGONS:
            continue
        tag = f"{p['profile']}{p['minutes']}"
        rows.setdefault(p["loc_id"], {"loc_id": p["loc_id"]}).update(
            summarise(shape(f["geometry"]), comp, sites, tag))
    return pd.DataFrame(rows.values())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pipelines competitors", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-query OpenStreetMap")
    a = ap.parse_args(argv)
    locs = read_feature("locations")
    log(f"Competitors: Playo scrape + OpenStreetMap for {locs['city'].nunique()} cities")
    playo = playo_venues()
    log(f"  Playo: {playo['venue_id'].nunique() if len(playo) else 0} venues")
    osm = osm_facilities(locs, a.refresh)
    comp = merge_sources(playo, osm)
    write_output(comp, "competitors", {"pipeline": "3 competitors", "sources": ["Playo scrape (team)",
                 "OpenStreetMap via Overpass (ODbL)"], "dedupe_m": DEDUPE_M})
    df = build(comp)
    write_output(df, "competition", {"pipeline": "3 competitors", "polygons": POLYGONS,
                                     "scrape_radius_km": SCRAPE_RADIUS_KM})
    write_scrape_centres(df, locs)


SCRAPE_CENTRES = FEATURES.parent / "pipelines" / "playo_scrape_centres.csv"
MIN_COVERAGE = 0.9


def write_scrape_centres(df: pd.DataFrame, locs: pd.DataFrame) -> None:
    """Locations whose 15-min catchment is < 90% inside the Playo scrape footprint: the list to
    hand the team's Playo scraper (same 5 km radius as before). OSM cannot replace Playo here:
    where both exist, OSM facility counts do not track Playo commercial supply (ρ ≈ 0.05)."""
    need = df[df["playo_coverage_car15"] < MIN_COVERAGE][["loc_id", "playo_coverage_car15"]]
    out = need.merge(locs[["loc_id", "name", "city", "lat", "lon"]], on="loc_id")
    out = out[["loc_id", "name", "city", "lat", "lon", "playo_coverage_car15"]].sort_values(["city", "name"])
    SCRAPE_CENTRES.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(SCRAPE_CENTRES, index=False)
    log(f"  wrote data/pipelines/{SCRAPE_CENTRES.name}: {len(out)} locations need a Playo scrape "
        f"(5 km radius). After scraping, append them to scraped_data/scrape_centres_extra.csv.")


if __name__ == "__main__":
    main()
