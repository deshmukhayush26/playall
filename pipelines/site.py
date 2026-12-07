"""Pipeline 5a — site context (no API keys): land cover and access around a specific site.

For existing PlayAll venues and saved candidates (data/pipelines/candidates_extra.csv); add
--include-neighbourhoods to also run on neighbourhood centre points (less meaningful: those are
areas, not plots).

Sentinel-2 L2A (read at 20 m, free via Microsoft Planetary Computer, no key):
  least-cloudy scene of the last 12 months; per 10 m pixel within 150 m and 500 m:
    water       MNDWI > 0.1
    vegetation  NDVI > 0.35
    open ground BSI > 0.05 and NDVI < 0.25          (bare soil, unpaved open land)
    built       everything else with NDBI > −0.1   (roofs, paving)
  unbuilt_m2_150m = (vegetation + open ground) area within 150 m — a coarse proxy for space that
  could hold courts. A 600 m² turf is ~1.5 pixels at 20 m, so this flags candidates, it does not measure plots.
  An RGB thumbnail (1 km box) is saved to data/features/site_images/<loc_id>.png for the later
  vision-model step (5b), which needs an API key.

OpenStreetMap (Overpass, free):
  nearest road and its class, distance to the nearest main road (trunk / primary / secondary),
  parking within 300 m, and what the pin sits inside (school / college campus, park, sports
  ground, residential or commercial landuse).

Output: data/features/site_context.csv
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd

from .common import FEATURES, INPUTS, cached_request, haversine_km, log, read_feature, write_output

# Microsoft Planetary Computer: same Sentinel-2 L2A archive, anonymous access (a short-lived read token
# from its public token endpoint, no account). ~45× faster from India than the AWS us-west-2 copy.
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
BANDS = {"blue": "B02", "green": "B03", "red": "B04", "nir": "B08", "swir16": "B11"}   # role → asset key
_TOKEN: dict = {}


def _sas_token() -> str:
    import time as _t
    if not _TOKEN or _TOKEN["at"] < _t.time() - 1800:
        from .common import session
        _TOKEN.update(token=session().get(TOKEN, timeout=60).json()["token"], at=_t.time())
    return _TOKEN["token"]
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_USERAGENT="catchment-pipeline/0.1",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MULTIRANGE="YES",
                GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_INGESTED_BYTES_AT_OPEN="65536", VSI_CACHE="TRUE",
                GDAL_HTTP_TIMEOUT="45", GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2")
R_PLOT, R_AREA, THUMB_HALF = 150, 500, 500
RES_M = 20                 # read the COG's 20 m overview: 4× less data than 10 m, still ~175 px in 150 m
READ_TRIES = 3
MAX_CLOUD = 5
LOOKBACK = "2025-11-01T00:00:00Z/2026-11-27T23:59:59Z"
IMAGES = FEATURES / "site_images"
ROAD_RANK = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
             "living_street", "service", "track"]
MAJOR = {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link",
         "secondary_link"}


# ── Sentinel-2 ──────────────────────────────────────────────────────────────

def best_scene(lat: float, lon: float, refresh: bool = False) -> dict | None:
    q = {"collections": ["sentinel-2-l2a"], "intersects": {"type": "Point", "coordinates": [round(lon, 4), round(lat, 4)]},
         "datetime": LOOKBACK, "limit": 5, "query": {"eo:cloud_cover": {"lt": MAX_CLOUD}},
         "sortby": [{"field": "eo:cloud_cover", "direction": "asc"}]}
    res = cached_request("stac_pc", "POST", STAC, payload=q, refresh=refresh)
    feats = res.get("features") or []
    return feats[0] if feats else None


def tile_scenes(tile: str, refresh: bool = False) -> list[dict]:
    """Low-cloud scenes of one Sentinel-2 tile, least cloudy first. A scene often covers only part of
    its tile (swath edge), so callers must check each point lies inside the scene's footprint."""
    q = {"collections": ["sentinel-2-l2a"], "datetime": LOOKBACK, "limit": 20,
         "query": {"s2:mgrs_tile": {"eq": tile}, "eo:cloud_cover": {"lt": MAX_CLOUD}},
         "sortby": [{"field": "eo:cloud_cover", "direction": "asc"}]}
    return cached_request("stac_pc", "POST", STAC, payload=q, refresh=refresh).get("features") or []


def assign_scenes(pts: pd.DataFrame, tiles: dict, refresh: bool = False) -> dict[str, dict]:
    """Each point → the least-cloudy scene of its tile whose data footprint contains it."""
    from shapely.geometry import Point, shape
    out = {}
    for tile in {t for t in tiles.values() if t}:
        scenes = [(sc, shape(sc["geometry"])) for sc in tile_scenes(tile, refresh)]
        for r in pts[pts["loc_id"].map(tiles) == tile].itertuples():
            hit = next((sc for sc, g in scenes if g.contains(Point(r.lon, r.lat))), None)
            if hit is not None:
                out[r.loc_id] = hit
    return out


def _read_windows(scene: dict, pts: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Read a THUMB_HALF box of every band for every point, opening each band file once."""
    import rasterio
    from pyproj import Transformer
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    import time as _time

    out: dict[str, dict[str, np.ndarray]] = {lid: {} for lid in pts["loc_id"]}
    n_px = 2 * THUMB_HALF // RES_M
    with rasterio.Env(**GDAL_ENV):
        for key, band in BANDS.items():
            href = scene["assets"][band]["href"] + "?" + _sas_token()
            log(f"    {scene['id']} {band}: {len(pts)} windows")
            for r in pts.itertuples():
                for attempt in range(1, READ_TRIES + 1):
                    try:
                        with rasterio.open(href) as src:
                            tr = Transformer.from_crs(4326, src.crs, always_xy=True)
                            x, y = tr.transform(r.lon, r.lat)
                            w = from_bounds(x - THUMB_HALF, y - THUMB_HALF, x + THUMB_HALF, y + THUMB_HALF,
                                            src.transform)
                            a = src.read(1, window=w, out_shape=(n_px, n_px), resampling=Resampling.average,
                                         boundless=True, fill_value=0)
                        out[r.loc_id][key] = a.astype("float64")
                        break
                    except Exception as e:  # noqa: BLE001 — flaky remote reads: retry, then skip the site
                        if attempt == READ_TRIES:
                            log(f"      {r.loc_id} {band}: giving up ({str(e)[:80]})")
                        else:
                            _time.sleep(3 * attempt)
    return out


def land_cover(b: dict[str, np.ndarray]) -> dict:
    eps = 1e-6
    blue, green, red, nir, swir = (b[k] for k in ("blue", "green", "red", "nir", "swir16"))
    valid = (red > 0) & (nir > 0)
    ndvi = (nir - red) / (nir + red + eps)
    ndbi = (swir - nir) / (swir + nir + eps)
    mndwi = (green - swir) / (green + swir + eps)
    bsi = ((swir + red) - (nir + blue)) / ((swir + red) + (nir + blue) + eps)
    water = valid & (mndwi > 0.1)
    veg = valid & ~water & (ndvi > 0.35)
    bare = valid & ~water & ~veg & (bsi > 0.05) & (ndvi < 0.25)
    built = valid & ~water & ~veg & ~bare & (ndbi > -0.1)
    n = b["red"].shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    dist = np.hypot((xx + 0.5) * RES_M - THUMB_HALF, (yy + 0.5) * RES_M - THUMB_HALF)
    out = {}
    for r, tag in ((R_PLOT, "150m"), (R_AREA, "500m")):
        m = (dist <= r) & valid
        tot = max(int(m.sum()), 1)
        for name, cls in (("built", built), ("vegetation", veg), ("open_ground", bare), ("water", water)):
            out[f"frac_{name}_{tag}"] = round(float((cls & m).sum() / tot), 3)
        out[f"unbuilt_m2_{tag}"] = int(((veg | bare) & m).sum() * RES_M ** 2)
    out["valid_pixels"] = int(valid.sum())
    return out


def save_thumbnail(b: dict[str, np.ndarray], path) -> None:
    from PIL import Image
    rgb = np.stack([b["red"], b["green"], b["blue"]], axis=-1)
    rgb = np.clip(rgb / 3000.0, 0, 1) ** (1 / 1.6)          # simple stretch for L2A reflectance ×10⁴
    img = Image.fromarray((rgb * 255).astype("uint8")).resize((300, 300), Image.NEAREST)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


# ── OpenStreetMap context ───────────────────────────────────────────────────

def _osm_context_query(pts: pd.DataFrame) -> str:
    parts = []
    for r in pts.itertuples():
        a = f"{r.lat:.6f},{r.lon:.6f}"
        parts += [f'way(around:300,{a})["highway"];', f'way(around:1500,{a})["highway"~"^(motorway|trunk|primary|secondary)(_link)?$"];',
                  f'nwr(around:300,{a})["amenity"="parking"];',
                  f'way(around:80,{a})["landuse"];', f'way(around:80,{a})["amenity"~"^(school|college|university)$"];',
                  f'way(around:80,{a})["leisure"~"^(park|pitch|sports_centre|stadium)$"];']
    return "[out:json][timeout:180];(" + "".join(parts) + ");out tags geom;"


def osm_context(pts: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    from pyproj import Transformer
    from shapely.geometry import LineString, Point, Polygon
    from shapely.ops import transform

    from .common import utm_epsg
    from .competitors import _overpass

    rows = []
    for city, g in pts.groupby("city"):
        res = _overpass(_osm_context_query(g), refresh)
        els = res.get("elements", [])
        for r in g.itertuples():
            fwd = Transformer.from_crs(4326, utm_epsg(r.lon, r.lat), always_xy=True).transform
            p = transform(fwd, Point(r.lon, r.lat))
            best = {}
            parking, inside = 0, []
            for e in els:
                t = e.get("tags", {})
                geom = e.get("geometry")
                if e["type"] == "node":
                    if t.get("amenity") == "parking" and haversine_km(r.lat, r.lon, e["lat"], e["lon"]) <= 0.3:
                        parking += 1
                    continue
                if not geom:
                    continue
                coords = [(c["lon"], c["lat"]) for c in geom]
                if abs(coords[0][0] - r.lon) > 0.05 or abs(coords[0][1] - r.lat) > 0.05:
                    continue
                line = transform(fwd, LineString(coords)) if len(coords) > 1 else None
                if line is None:
                    continue
                d = line.distance(p)
                hw = t.get("highway")
                if hw:
                    if d <= 300 and (best.get("road_dist_m") is None or d < best["road_dist_m"]):
                        best.update(road_dist_m=round(d), road_class=hw, road_name=t.get("name"),
                                    road_lanes=t.get("lanes"))
                    if hw in MAJOR and (best.get("major_road_dist_m") is None or d < best["major_road_dist_m"]):
                        best.update(major_road_dist_m=round(d), major_road=t.get("name") or hw)
                    continue
                if t.get("amenity") == "parking" and d <= 300:
                    parking += 1
                    continue
                if len(coords) >= 4 and coords[0] == coords[-1]:
                    poly = transform(fwd, Polygon(coords))
                    if poly.is_valid and poly.contains(p):
                        kind = (t.get("amenity") or t.get("leisure") or ("landuse=" + t["landuse"] if "landuse" in t else ""))
                        inside.append((poly.area, kind, t.get("name")))
            inside.sort()
            rows.append({"loc_id": r.loc_id, **best, "parking_within_300m": parking,
                         "inside": inside[0][1] if inside else None,
                         "inside_name": inside[0][2] if inside else None,
                         "inside_area_m2": round(inside[0][0]) if inside else None})
        log(f"  OSM context {city}: {len(g)} sites")
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pipelines site", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--include-neighbourhoods", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)
    locs = read_feature("locations")
    keep = locs["kind"].eq("existing") | locs["source"].eq("candidates_extra.csv")
    if a.include_neighbourhoods:
        keep |= locs["kind"].eq("candidate")
    pts = locs[keep].reset_index(drop=True)
    log(f"Site context: {len(pts)} sites (Sentinel-2 land cover + OSM access)")

    # Group sites by scene so each band file is opened once per scene (opening a remote file is the
    # slow part). Each site gets the least-cloudy scene of its tile whose footprint covers it.
    tiles = {}
    for r in pts.itertuples():
        sc = best_scene(r.lat, r.lon, a.refresh)
        tiles[r.loc_id] = sc["properties"]["s2:mgrs_tile"] if sc else None
    pts["tile"] = pts["loc_id"].map(tiles)
    assigned = assign_scenes(pts, tiles, a.refresh)
    pts["scene"] = pts["loc_id"].map(lambda k: assigned[k]["id"] if k in assigned else None)
    missing = pts["scene"].isna().sum()
    if missing:
        log(f"  {missing} site(s) have no low-cloud scene covering them")
    rows = []
    for sid, g in pts.dropna(subset=["scene"]).groupby("scene"):
        sc = assigned[g["loc_id"].iat[0]]
        wins = _read_windows(sc, g)
        for lid in g["loc_id"]:
            if set(wins[lid]) != set(BANDS):
                continue                                   # a band failed to download: skip this site
            lc = land_cover(wins[lid])
            if lc["valid_pixels"] == 0:
                log(f"      {lid}: no valid pixels in the scene, skipped")
                continue
            save_thumbnail(wins[lid], IMAGES / f"{lid}.png")
            rows.append({"loc_id": lid, "s2_scene": sid, "s2_date": sc["properties"]["datetime"][:10],
                         "s2_cloud_pct": round(sc["properties"]["eo:cloud_cover"], 2), **lc,
                         "thumbnail": f"data/features/site_images/{lid}.png"})
        log(f"  Sentinel-2 {sid}: {len(g)} sites")
    s2 = pd.DataFrame(rows)
    osm = osm_context(pts, a.refresh)
    out = pts[["loc_id", "kind", "name", "city", "lat", "lon"]].merge(s2, on="loc_id", how="left").merge(
        osm, on="loc_id", how="left")
    write_output(out, "site_context", {
        "pipeline": "5a site context", "sentinel2": f"Planetary Computer sentinel-2-l2a, cloud < {MAX_CLOUD}%, {LOOKBACK}",
        "radii_m": [R_PLOT, R_AREA], "osm": "Overpass (ODbL)",
        "note": "10 m land cover flags open land; it does not measure a plot's buildable area"})


if __name__ == "__main__":
    main()
