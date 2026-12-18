"""City-level OSM infrastructure & sports ecosystem audit for all 37 target cities.

Runs one fast, cached Overpass query per city (20x20 km urban core, timeout=25s) to count:
  - Schools & colleges (amenity=school|college|university)
  - Offices & co-working (office=* or amenity=coworking_space)
  - Metro / light-rail stations
  - Sports facilities (leisure=pitch|sports_centre|stadium)

Outputs:
    data/features/city_osm_37.csv
"""

from __future__ import annotations

import pandas as pd

from . import climate as cl
from . import competitors as cp
from .common import log, write_output

BOX_DEG = 0.09   # ~10 km half-width (20x20 km urban core)


def combined_query(south: float, west: float, north: float, east: float) -> str:
    b = f"({south:.4f},{west:.4f},{north:.4f},{east:.4f})"
    return (
        f"[out:json][timeout:25];("
        f'nwr["amenity"~"^(school|college|university)$"]{b};'
        f'nwr["office"]{b};nwr["amenity"="coworking_space"]{b};'
        f'nwr["railway"="station"]["station"~"^(subway|light_rail|monorail)$"]{b};'
        f'nwr["railway"="station"]["subway"="yes"]{b};'
        f'nwr["leisure"~"^(pitch|sports_centre|stadium)$"]{b};'
        f");out tags;"
    )


def main() -> None:
    cities = cl.target_37_cities()
    log(f"OSM 37-city audit: querying 20x20 km urban core for {len(cities)} cities")
    rows = []
    for i, r in enumerate(cities.itertuples(), 1):
        s, w, n, e = r.lat - BOX_DEG, r.lon - BOX_DEG, r.lat + BOX_DEG, r.lon + BOX_DEG
        res = cp._overpass(combined_query(s, w, n, e), False)
        els = res.get("elements", []) if isinstance(res, dict) else []
        ok = "_error" not in res and len(els) > 0
        sch = off = met = sp = badm = cri = soc = 0
        for el in els:
            t = el.get("tags") or {}
            am = str(t.get("amenity", ""))
            le = str(t.get("leisure", ""))
            rw = str(t.get("railway", ""))
            if am in ("school", "college", "university"):
                sch += 1
            if "office" in t or am == "coworking_space":
                off += 1
            if rw == "station" and (t.get("station") in ("subway", "light_rail", "monorail") or t.get("subway") == "yes"):
                met += 1
            if le in ("pitch", "sports_centre", "stadium"):
                sp += 1
                sp_tag = str(t.get("sport", "")).lower()
                if "badminton" in sp_tag:
                    badm += 1
                if "cricket" in sp_tag:
                    cri += 1
                if any(k in sp_tag for k in ("soccer", "football", "futsal")):
                    soc += 1
        rows.append({
            "city": r.city, "tier": r.tier, "lat": r.lat, "lon": r.lon,
            "status": "ok" if ok else str(res.get("_error", "empty")),
            "osm_schools_core": sch if ok else None,
            "osm_offices_core": off if ok else None,
            "osm_metro_stations_core": met if ok else None,
            "osm_sports_facilities_core": sp if ok else None,
            "osm_badminton_tagged": badm if ok else None,
            "osm_cricket_tagged": cri if ok else None,
            "osm_football_tagged": soc if ok else None,
            "source": "OpenStreetMap Overpass API (20x20 km city core, live 16 Dec 2026)",
        })
        log(f"  [{i:2d}/{len(cities)}] {r.city:20s} -> status={rows[-1]['status']} sch={sch} off={off} metro={met} sports={sp}")
    df = pd.DataFrame(rows)
    write_output(df, "city_osm_37", {
        "pipeline": "city_osm_37",
        "source": "OpenStreetMap Overpass API",
        "box_half_deg": BOX_DEG,
        "cities": len(df),
        "cities_ok": int((df["status"] == "ok").sum()),
    })


if __name__ == "__main__":
    main()
