"""Distance from every location to the nearest metro / light-rail station, from OpenStreetMap.

Used by demand_model.py for the "affluence x metro proximity" interaction term. The hand-entered
metro_stations.csv is empty, so this pipeline measures the same thing for every location the model
touches: the 162 registry locations, the 222 Playo rivals and the Hudle rivals.

  * One Overpass query per 0.25° tile of locations (padded 0.3°, so a station up to ~30 km away is
    found), cached; the public servers are tried in turn.
  * Stations: railway=station with station=subway|light_rail|monorail, or subway=yes, or a network
    whose name contains "Metro" (Delhi Metro, Rapid Metro Gurugram, Noida Aqua Line, Chennai, Jaipur).
  * Straight-line km to the nearest station, capped at 20 km (Coimbatore and Raipur have no metro).

Output: data/features/metro.csv  (loc_id, metro_km, metro_station)

  python -m pipelines metro [--refresh]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .common import FEATURES, haversine_km, log, read_feature, write_output
from .competitors import _overpass

PAD_DEG = 0.3
TILE_DEG = 0.25
CAP_KM = 20.0


def station_query(south: float, west: float, north: float, east: float) -> str:
    b = f"({south:.4f},{west:.4f},{north:.4f},{east:.4f})"
    return ('[out:json][timeout:120];('
            f'nwr["railway"="station"]["station"~"^(subway|light_rail|monorail)$"]{b};'
            f'nwr["railway"="station"]["subway"="yes"]{b};'
            f'nwr["railway"="station"]["network"~"Metro",i]{b};'
            ');out center tags;')


def stations(locs: pd.DataFrame, refresh: bool) -> pd.DataFrame:
    locs = locs.assign(tile=list(zip((locs["lat"] // TILE_DEG).astype(int), (locs["lon"] // TILE_DEG).astype(int))))
    tiles = locs.groupby("tile")
    log(f"  {len(locs)} locations in {tiles.ngroups} tiles of {TILE_DEG} deg")
    rows = []
    for i, (_, g) in enumerate(tiles, 1):
        box = (g["lat"].min() - PAD_DEG, g["lon"].min() - PAD_DEG, g["lat"].max() + PAD_DEG, g["lon"].max() + PAD_DEG)
        for e in _overpass(station_query(*box), refresh).get("elements", []):
            lat = e.get("lat", e.get("center", {}).get("lat"))
            lon = e.get("lon", e.get("center", {}).get("lon"))
            if lat is not None:
                rows.append({"osm_id": f"{e['type'][0]}{e['id']}", "name": e.get("tags", {}).get("name", ""),
                             "lat": lat, "lon": lon})
        if i % 10 == 0 or i == tiles.ngroups:
            log(f"  tiles {i}/{tiles.ngroups}")
    return pd.DataFrame(rows, columns=["osm_id", "name", "lat", "lon"]).drop_duplicates("osm_id")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pipelines metro", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)
    log("Metro: nearest metro / light-rail station from OpenStreetMap (Overpass)")
    reg = read_feature("locations")[["loc_id", "lat", "lon"]]
    riv = [pd.read_csv(FEATURES / n)[["loc_id", "lat", "lon"]]
           for n in ("rival_locations.csv", "hudle_rival_locations.csv") if (FEATURES / n).exists()]
    locs = pd.concat([reg, *riv], ignore_index=True).drop_duplicates("loc_id")
    st = stations(locs, a.refresh)
    log(f"  {len(st)} stations")
    slat, slon = st["lat"].to_numpy(), st["lon"].to_numpy()
    km, name = [], []
    for r in locs.itertuples():
        if len(st):
            d = haversine_km(r.lat, r.lon, slat, slon)
            j = int(np.argmin(d))
            km.append(min(float(d[j]), CAP_KM))
            name.append(st["name"].iat[j] if d[j] < CAP_KM else "")
        else:
            km.append(CAP_KM)
            name.append("")
    df = pd.DataFrame({"loc_id": locs["loc_id"], "metro_km": np.round(km, 3), "metro_station": name})
    write_output(df, "metro", {"pipeline": "metro", "stations": len(st), "cap_km": CAP_KM,
                               "tags": "railway=station + station=subway|light_rail|monorail, subway=yes, network~Metro"})
    log(f"  median distance {df['metro_km'].median():.1f} km; within 1 km: {(df['metro_km'] <= 1).mean():.0%}; "
        f"at the {CAP_KM:.0f} km cap: {(df['metro_km'] >= CAP_KM).sum()}")
