"""Pipeline 0 — locations registry: every point the other pipelines compute features for.

  S01…S32          existing PlayAll venues (scraped site master)
  H-<city>-<name>  candidate neighbourhoods (the app's dataset: neighbourhoods.csv or the embedded set)
  X-…              extra candidates from data/pipelines/candidates_extra.csv (name, city, lat, lon[, loc_id])
  Z-<city>-<n>     opportunity zones from `python -m pipelines discovery`
  G-<city>-<i>-<j> optional grid over a city: --grid "<city>" <spacing_km>
"""

from __future__ import annotations

import argparse
import logging
import math

import numpy as np
import pandas as pd

from .common import INPUTS, log, slug, write_output

COLUMNS = ["loc_id", "kind", "name", "city", "state", "tier", "lat", "lon", "source"]
GRID_PAD_KM = 2.0
# Cities with PlayAll venues that are not in the app's CITY_META (state, tier)
EXTRA_CITY_META = {"Chennai": ("Tamil Nadu", "Tier 1"), "Raipur": ("Chhattisgarh", "Tier 2")}


def _existing() -> pd.DataFrame:
    import market as mk
    m = mk.load_market()
    if m is None:
        raise SystemExit("Scraped site master not found in data/pilot/scraped_data/.")
    s = m["sites"]
    return pd.DataFrame({
        "loc_id": [f"S{int(i):02d}" for i in s["site_id"]], "kind": "existing", "name": s["venue"],
        "city": s["city"], "lat": s["lat"], "lon": s["lon"], "source": "playall_sites_master"})


def _neighbourhoods() -> pd.DataFrame:
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    import app  # the dashboard owns the neighbourhood dataset; reuse its loader
    for name in list(logging.root.manager.loggerDict):
        if name.startswith("streamlit"):
            logging.getLogger(name).setLevel(logging.ERROR)
    df, source = app.load_data(True, app._file_mtime(app.NEIGHBOURHOODS_CSV))
    return pd.DataFrame({
        "loc_id": ["H-" + slug(c) + "-" + slug(h) for c, h in zip(df["city"], df["hub_name"])],
        "kind": "candidate", "name": df["hub_name"], "city": df["city"], "state": df["state"],
        "tier": df["tier"], "lat": df["lat"], "lon": df["lon"], "source": f"app neighbourhoods ({source})"})


def _extra() -> pd.DataFrame | None:
    path = INPUTS / "candidates_extra.csv"
    if not path.exists():
        return None
    x = pd.read_csv(path)
    missing = {"name", "city", "lat", "lon"} - set(x.columns)
    if missing:
        raise SystemExit(f"{path} is missing columns {sorted(missing)}")
    if "loc_id" not in x:
        x["loc_id"] = None
    x["loc_id"] = x["loc_id"].fillna(pd.Series("X-" + x["city"].map(slug) + "-" + x["name"].map(slug)))
    return x.assign(kind="candidate", source="candidates_extra.csv")


def _zones() -> pd.DataFrame | None:
    """Opportunity zones from `python -m pipelines discovery` (data/pipelines/discovery_zones.csv)."""
    path = INPUTS / "discovery_zones.csv"
    if not path.exists():
        return None
    z = pd.read_csv(path, encoding="utf-8-sig")
    return z.assign(kind="zone", source="discovery grid")


def city_grid(city: str, spacing_km: float, ref: pd.DataFrame) -> pd.DataFrame:
    """Square grid over the bounding box of the city's known locations (+2 km)."""
    pts = ref[ref["city"] == city]
    if pts.empty:
        raise SystemExit(f"No known locations in {city} to size a grid — add a few to candidates_extra.csv.")
    lat0 = pts["lat"].mean()
    dlat = spacing_km / 110.574
    dlon = spacing_km / (111.320 * math.cos(math.radians(lat0)))
    pad_lat, pad_lon = GRID_PAD_KM / 110.574, GRID_PAD_KM / (111.320 * math.cos(math.radians(lat0)))
    lats = np.arange(pts["lat"].min() - pad_lat, pts["lat"].max() + pad_lat + 1e-9, dlat)
    lons = np.arange(pts["lon"].min() - pad_lon, pts["lon"].max() + pad_lon + 1e-9, dlon)
    rows = [{"loc_id": f"G-{slug(city)}-{i:03d}-{j:03d}", "kind": "grid", "name": f"{city} grid {i},{j}",
             "city": city, "lat": round(la, 6), "lon": round(lo, 6), "source": f"grid {spacing_km} km"}
            for i, la in enumerate(lats) for j, lo in enumerate(lons)]
    return pd.DataFrame(rows)


def build(grids: list[tuple[str, float]] | None = None) -> pd.DataFrame:
    parts = [_existing(), _neighbourhoods()]
    for more in (_extra(), _zones()):
        if more is not None:
            parts.append(more)
    df = pd.concat(parts, ignore_index=True)
    for city, km in grids or []:
        df = pd.concat([df, city_grid(city, km, df)], ignore_index=True)

    # Fill state / tier for venues and extras from the app's city table where known
    import app
    meta = pd.DataFrame({**EXTRA_CITY_META, **app.CITY_META}, index=["state", "tier"]).T
    for col in ("state", "tier"):
        if col not in df:
            df[col] = None
        df[col] = df[col].fillna(df["city"].map(meta[col]))
    df = df[COLUMNS]
    dup = df["loc_id"].duplicated(keep="first")
    if dup.any():
        log(f"  dropping {dup.sum()} duplicate loc_id(s): {', '.join(df.loc[dup, 'loc_id'])}")
        df = df[~dup]
    return df.reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pipelines locations", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", nargs=2, action="append", metavar=("CITY", "SPACING_KM"),
                    help="add a square grid over a city (repeatable)")
    a = ap.parse_args(argv)
    grids = [(c, float(k)) for c, k in (a.grid or [])]
    df = build(grids)
    log(df.groupby(["kind"]).size().rename("locations").to_string())
    write_output(df, "locations", {"pipeline": "0 locations", "grids": grids})


if __name__ == "__main__":
    main()
