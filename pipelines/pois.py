"""Schools/colleges and offices inside each location's drive-time area, from OpenStreetMap.

The team's POI counts (pois_and_reviews.csv) exist only for the 32 PlayAll sites, so a demand model
cannot use them for rivals or candidate sites. This pipeline counts the same two Excel variables
(Schools and colleges, Medium; Offices and co-working, Medium) the same way for every location the
demand model touches: the 162 registry locations, the 222 Playo rivals and
the Hudle rivals (if pipelines rivals --source hudle has run).

  * One Overpass query per city (bounding box of that city's locations, padded), cached; the
    public servers are tried in turn, one request per second.
  * Schools: amenity = school | college | university.   Offices: any office=* or amenity=coworking_space.
  * Counted inside the car 10-min and 15-min isochrones (data/features/isochrones.geojson and
    rival_isochrones.geojson).

Output: data/features/pois.csv  (loc_id, osm_schools_car10/15, osm_offices_car10/15)

  python -m pipelines pois [--refresh]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import FEATURES, log, read_feature, write_output
from .competitors import _overpass

PAD_DEG = 0.12          # a 10/15-min drive area reaches ~0.1° from its centre
TILE_DEG = 0.25         # locations are grouped into tiles this size; one small query per tile and kind
TAGS = ("car10", "car15")
QUERIES = {
    "school": 'nwr["amenity"~"^(school|college|university)$"]{b};',
    "office": 'nwr["office"]{b};nwr["amenity"="coworking_space"]{b};',
}


def poi_query(kind: str, south: float, west: float, north: float, east: float) -> str:
    b = f"({south:.4f},{west:.4f},{north:.4f},{east:.4f})"
    return f'[out:json][timeout:120];({QUERIES[kind].format(b=b)});out center;'


def parse(res: dict, kind: str) -> pd.DataFrame:
    rows = []
    for e in res.get("elements", []):
        lat = e.get("lat", e.get("center", {}).get("lat"))
        lon = e.get("lon", e.get("center", {}).get("lon"))
        if lat is not None:
            rows.append({"osm_id": f"{e['type'][0]}{e['id']}", "kind": kind, "lat": lat, "lon": lon})
    return pd.DataFrame(rows, columns=["osm_id", "kind", "lat", "lon"])


def points(refresh: bool) -> pd.DataFrame:
    reg = read_feature("locations")[["loc_id", "lat", "lon"]]
    riv = [pd.read_csv(FEATURES / n)[["loc_id", "lat", "lon"]]
           for n in ("rival_locations.csv", "hudle_rival_locations.csv") if (FEATURES / n).exists()]
    locs = pd.concat([reg, *riv], ignore_index=True)
    locs["tile"] = list(zip((locs["lat"] // TILE_DEG).astype(int), (locs["lon"] // TILE_DEG).astype(int)))
    tiles = locs.groupby("tile")
    log(f"  {len(locs)} locations in {tiles.ngroups} tiles of {TILE_DEG}°")
    parts = []
    for i, (t, g) in enumerate(tiles, 1):
        box = (g["lat"].min() - PAD_DEG, g["lon"].min() - PAD_DEG, g["lat"].max() + PAD_DEG, g["lon"].max() + PAD_DEG)
        for kind in QUERIES:
            parts.append(parse(_overpass(poi_query(kind, *box), refresh), kind))
        if i % 5 == 0 or i == tiles.ngroups:
            log(f"  tiles {i}/{tiles.ngroups}")
    return pd.concat(parts, ignore_index=True).drop_duplicates(["osm_id", "kind"])


def counts(pts: pd.DataFrame) -> pd.DataFrame:
    from shapely import contains_xy
    from shapely.geometry import shape

    sch = pts[pts["kind"] == "school"]
    off = pts[pts["kind"] == "office"]
    rows: dict[str, dict] = {}
    for path in (FEATURES / "isochrones.geojson", FEATURES / "rival_isochrones.geojson",
                 FEATURES / "hudle_rival_isochrones.geojson"):
        if not path.exists():
            continue
        for f in json.loads(path.read_text(encoding="utf-8"))["features"]:
            p = f["properties"]
            tag = f"{p['profile']}{p['minutes']}"
            if tag not in TAGS:
                continue
            g = shape(f["geometry"])
            r = rows.setdefault(p["loc_id"], {"loc_id": p["loc_id"]})
            r[f"osm_schools_{tag}"] = int(contains_xy(g, sch["lon"].to_numpy(), sch["lat"].to_numpy()).sum())
            r[f"osm_offices_{tag}"] = int(contains_xy(g, off["lon"].to_numpy(), off["lat"].to_numpy()).sum())
    return pd.DataFrame(rows.values())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pipelines pois", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)
    log("POIs: schools/colleges and offices from OpenStreetMap (Overpass)")
    pts = points(a.refresh)
    df = counts(pts)
    write_output(df, "pois", {"pipeline": "pois", "points": len(pts),
                              "schools": "amenity=school|college|university",
                              "offices": "office=* or amenity=coworking_space", "areas": list(TAGS)})
    log(f"  median per car10 area: schools {np.median(df['osm_schools_car10']):.0f}, "
        f"offices {np.median(df['osm_offices_car10']):.0f}")
