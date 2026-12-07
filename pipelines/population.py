"""Pipeline 2 — population: residents, age groups and households inside each catchment polygon.

Source: WorldPop Global2 R2025A, 2026 estimates, constrained to built-up areas (CC BY 4.0).
  * total residents at 100 m      ind_pop_2026_CN_100m_R2025A_v1.tif   (748 MB, downloaded once)
  * age-sex shares at 1 km        ind_{f,m}_{band}_2026_CN_1km_R2025A_UA_v1.tif (15 MB each)
Age shares are taken from the 1 km cell each 100 m cell falls in, so headcounts keep 100 m detail.

For every polygon in data/features/isochrones.geojson (car 5/10/15 min, walk 15 min):
  pop               residents
  young_14_30       the Excel schema's band (14 = 1/5 of 10–14, 30 = 1/5 of 30–34)
  young_12_20       the app's current band
  working_25_59     the Excel schema's working-age population (Medium importance)
  households        pop ÷ average household size of the state (data/pipelines/household_size.csv)
plus density per km² and a distance-weighted car population:
  pop_car_weighted = P(0–5 min) + 0.6·P(5–10 min) + 0.25·P(10–15 min)   (the app's ring decay)

Output: data/features/population.csv
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import FEATURES, INPUTS, RAW, download, log, read_feature, write_output

YEAR = 2026
BASE = "https://data.worldpop.org/GIS"
POP_100M = f"{BASE}/Population/Global_2015_2030/R2025A/{YEAR}/IND/v1/100m/constrained/ind_pop_{YEAR}_CN_100m_R2025A_v1.tif"
POP_1KM = f"{BASE}/Population/Global_2015_2030/R2025A/{YEAR}/IND/v1/1km_ua/constrained/ind_pop_{YEAR}_CN_1km_R2025A_UA_v1.tif"
AGE_1KM = (f"{BASE}/AgeSex_structures/Global_2015_2030/R2025A/{YEAR}/IND/v1/1km_ua/constrained/"
           "ind_{sex}_{band:02d}_" + f"{YEAR}_CN_1km_R2025A_UA_v1.tif")
BANDS = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55]   # 5-year bands needed for the groups below
DIR = RAW / "worldpop"

# Age group = Σ fraction × 5-year band (band b covers ages b … b+4)
GROUPS = {
    "young_14_30": {10: 0.2, 15: 1, 20: 1, 25: 1, 30: 0.2},
    "young_12_20": {10: 0.6, 15: 1, 20: 0.2},
    "working_25_59": {25: 1, 30: 1, 35: 1, 40: 1, 45: 1, 50: 1, 55: 1},
}
POLYGONS = [("car", 5), ("car", 10), ("car", 15), ("walk", 15)]
RING_WEIGHTS = {5: 1.0, 10: 0.6, 15: 0.25}
DEFAULT_HH_SIZE = 4.4   # national fallback; replace with state values in household_size.csv


def fetch(refresh: bool = False) -> dict[str, object]:
    paths = {"pop100": download(POP_100M, DIR / POP_100M.rsplit("/", 1)[1], refresh),
             "pop1k": download(POP_1KM, DIR / POP_1KM.rsplit("/", 1)[1], refresh)}
    for sex in ("f", "m"):
        for b in BANDS:
            url = AGE_1KM.format(sex=sex, band=b)
            paths[f"{sex}{b}"] = download(url, DIR / url.rsplit("/", 1)[1], refresh)
    return paths


def _household_sizes() -> pd.Series:
    path = INPUTS / "household_size.csv"
    if not path.exists():
        INPUTS.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"state": ["_default"], "avg_household_size": [DEFAULT_HH_SIZE],
                      "source": ["placeholder: national figure, to verify (NFHS-5 / Census)"]}).to_csv(path, index=False)
        log(f"  created {path.name}: fill in state-level household sizes")
    hh = pd.read_csv(path)
    return hh.set_index("state")["avg_household_size"]


class Rasters:
    """Open WorldPop rasters once; sum population and age groups inside polygons."""

    def __init__(self, paths: dict):
        import rasterio
        self.pop = rasterio.open(paths["pop100"])
        self.pop1k = rasterio.open(paths["pop1k"])
        self.age = {k: rasterio.open(v) for k, v in paths.items() if k[0] in "fm" and k[1:].isdigit()}

    def _group_shares(self, window_1k, shape_1k) -> dict[str, np.ndarray]:
        tot = self.pop1k.read(1, window=window_1k, boundless=True, fill_value=0, out_shape=shape_1k).astype("float64")
        tot = np.where(tot > 0, tot, np.nan)
        out = {}
        for g, parts in GROUPS.items():
            acc = np.zeros(shape_1k)
            for b, frac in parts.items():
                for sex in ("f", "m"):
                    src = self.age[f"{sex}{b}"]
                    a = src.read(1, window=window_1k, boundless=True, fill_value=0, out_shape=shape_1k).astype("float64")
                    a[a < 0] = 0
                    acc += frac * a
            out[g] = np.clip(acc / tot, 0, 1)
        return out

    def cells(self, geom) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Centre lon, lat and residents of every 100 m cell inside a lon/lat polygon."""
        from rasterio.features import geometry_mask
        from rasterio.windows import from_bounds

        minx, miny, maxx, maxy = geom.bounds
        win = from_bounds(minx, miny, maxx, maxy, self.pop.transform).round_offsets().round_lengths()
        win = win.__class__(win.col_off - 1, win.row_off - 1, win.width + 2, win.height + 2)
        pop = self.pop.read(1, window=win, boundless=True, fill_value=0).astype("float64")
        nod = self.pop.nodata
        if nod is not None:
            pop[pop == nod] = 0
        pop[pop < 0] = 0
        tr = self.pop.window_transform(win)
        inside = ~geometry_mask([geom], out_shape=pop.shape, transform=tr, all_touched=False)
        rows, cols = np.nonzero(inside)
        xs, ys = tr * (cols + 0.5, rows + 0.5)
        return np.asarray(xs), np.asarray(ys), pop[inside]

    def sums(self, geom) -> dict[str, float]:
        xs, ys, vals = self.cells(geom)
        res = {"pop": float(vals.sum())}
        if vals.size == 0 or res["pop"] == 0:
            return res | {g: 0.0 for g in GROUPS}

        # 1 km cell of every inside 100 m cell centre
        t1 = ~self.pop1k.transform
        c1, r1 = t1 * (np.asarray(xs), np.asarray(ys))
        c1, r1 = np.floor(c1).astype(int), np.floor(r1).astype(int)
        c0, r0 = c1.min(), r1.min()
        shape_1k = (r1.max() - r0 + 1, c1.max() - c0 + 1)
        from rasterio.windows import Window
        shares = self._group_shares(Window(c0, r0, shape_1k[1], shape_1k[0]), shape_1k)
        for g, sh in shares.items():
            s = sh[r1 - r0, c1 - c0]
            # Cells with no 1 km age data (rare edge cells) take the polygon's mean share
            mean = np.nanmean(s) if np.isfinite(s).any() else np.nan
            s = np.where(np.isfinite(s), s, mean)
            res[g] = float(np.nansum(vals * s))
        return res


def build(paths: dict) -> pd.DataFrame:
    from shapely.geometry import shape

    iso = json.loads((FEATURES / "isochrones.geojson").read_text(encoding="utf-8"))["features"]
    locs = read_feature("locations").set_index("loc_id")
    hh = _household_sizes()
    R = Rasters(paths)
    rows: dict[str, dict] = {}
    n = len(iso)
    for i, f in enumerate(iso, 1):
        p = f["properties"]
        key = (p["profile"], p["minutes"])
        if key not in POLYGONS:
            continue
        tag = f"{p['profile']}{p['minutes']}"
        s = R.sums(shape(f["geometry"]))
        row = rows.setdefault(p["loc_id"], {"loc_id": p["loc_id"]})
        for k, v in s.items():
            row[f"{k}_{tag}"] = round(v)
        row[f"area_km2_{tag}"] = p["area_km2"]
        if i % 100 == 0 or i == n:
            log(f"  polygons: {i}/{n}")
    df = pd.DataFrame(rows.values())

    state = df["loc_id"].map(locs["state"])
    size = state.map(hh).fillna(hh.get("_default", DEFAULT_HH_SIZE))
    df["avg_household_size"] = size
    for prof, m in POLYGONS:
        tag = f"{prof}{m}"
        if f"pop_{tag}" not in df:
            continue
        df[f"households_{tag}"] = (df[f"pop_{tag}"] / size).round()
        df[f"pop_density_{tag}"] = (df[f"pop_{tag}"] / df[f"area_km2_{tag}"]).round()
        df[f"hh_density_{tag}"] = (df[f"households_{tag}"] / df[f"area_km2_{tag}"]).round()
        df[f"young_14_30_share_{tag}"] = (df[f"young_14_30_{tag}"] / df[f"pop_{tag}"]).round(4)
    if {"pop_car5", "pop_car10", "pop_car15"} <= set(df.columns):
        p5, p10, p15 = df["pop_car5"], df["pop_car10"], df["pop_car15"]
        w = RING_WEIGHTS
        df["pop_car_weighted"] = (w[5] * p5 + w[10] * (p10 - p5).clip(lower=0)
                                  + w[15] * (p15 - p10).clip(lower=0)).round()
        y5, y10, y15 = df["young_14_30_car5"], df["young_14_30_car10"], df["young_14_30_car15"]
        df["young_14_30_car_weighted"] = (w[5] * y5 + w[10] * (y10 - y5).clip(lower=0)
                                          + w[15] * (y15 - y10).clip(lower=0)).round()
    front = ["loc_id"]
    return df[front + sorted(c for c in df.columns if c not in front)]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pipelines population", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch-only", action="store_true", help="download the rasters and stop")
    ap.add_argument("--refresh", action="store_true", help="re-download the rasters")
    a = ap.parse_args(argv)
    log(f"Population: WorldPop {YEAR} (100 m totals, 1 km age shares)")
    paths = fetch(a.refresh)
    if a.fetch_only:
        return
    df = build(paths)
    write_output(df, "population", {
        "pipeline": "2 population", "source": "WorldPop Global2 R2025A (CC BY 4.0), constrained",
        "year": YEAR, "files": {k: str(v.name) for k, v in paths.items()}, "groups": GROUPS,
        "ring_weights": RING_WEIGHTS, "household_size": "data/pipelines/household_size.csv"})


if __name__ == "__main__":
    main()
