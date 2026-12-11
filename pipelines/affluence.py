"""Pipeline 4 — affluence: how well-off the residents of each catchment are.

Two independent public signals, both summarised over the car 10 and 15-min isochrones:

  rwi              Meta Relative Wealth Index (2021, ~2.4 km tiles; HDX). An asset-wealth estimate
                   from satellite imagery and connectivity data, trained on DHS household surveys.
                   Population-weighted: each 100 m WorldPop cell takes its nearest RWI tile.
                   Licence: CC BY-NC 4.0 (non-commercial) — accepted for now, revisit before
                   commercial use.
  res_m3_per_cap   residential built volume per resident: GHSL GHS-BUILT-V 2025 (total minus
                   non-residential, 1 km, JRC, CC BY 4.0) ÷ WorldPop residents. Richer areas have
                   more floor space per person.

  property price   ₹/sq ft from data/pipelines/locality_prices.csv (portal averages or official
                   circle rates, entered by the team), log-standardised within each city and
                   measure, then interpolated to each location (inverse-distance, ≤ 2 km; nearest
                   point otherwise). The Excel schema's named affluence measure.

  affluence_index_*     national percentile of the satellite composite 0.5·z(rwi) + 0.5·z(log m³/cap).
                        Separates cities somewhat; does NOT rank neighbourhoods within a city
                        (RWI's own error ±0.5 is 3–15× its spread inside any city).
  affluence_city_pct_*  within-city percentile: property prices where the whole city has them,
                        else the satellite composite (see affluence_src).

Validation (printed): rank correlation with the median rival turf peak price (₹/hr) within 4 km
from the team's Playo scrape — an independent, revealed willingness-to-pay signal.

Output: data/features/affluence.csv
"""

from __future__ import annotations

import argparse
import json
import zipfile

import numpy as np
import pandas as pd

from .common import (FEATURES, INPUTS, RAW, cached_request, download, haversine_km, log, read_feature,
                     write_output)
from .population import Rasters, fetch as fetch_worldpop

RWI_URL = ("https://data.humdata.org/dataset/76f2a2ea-ba50-40f5-b79c-db95d668b843/resource/"
           "977923ab-c65a-4203-b216-e4b7483d56a5/download/ind_pak_relative_wealth_index.csv")
GHSL = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_V_GLOBE_R2023A"
GHSL_TOTAL = f"{GHSL}/GHS_BUILT_V_E2025_GLOBE_R2023A_4326_30ss/V1-0/GHS_BUILT_V_E2025_GLOBE_R2023A_4326_30ss_V1_0.zip"
GHSL_NRES = (f"{GHSL}/GHS_BUILT_V_NRES_E2025_GLOBE_R2023A_4326_30ss/V1-0/"
             "GHS_BUILT_V_NRES_E2025_GLOBE_R2023A_4326_30ss_V1_0.zip")
POLYGONS = [("car", 10), ("car", 15)]
RWI_SEARCH_DEG = 0.05          # RWI tiles considered around a polygon's bounding box
CELLS_PER_KM_CELL = 100        # a 30" GHSL cell holds 10 × 10 WorldPop 3" cells
PRICES = INPUTS / "locality_prices.csv"
PRICE_COLUMNS = ["locality", "city", "lat", "lon", "value", "unit", "measure", "source", "observed_date"]
PRICE_RADIUS_KM = 2.0          # inverse-distance interpolation radius (prices change within ~1 km)
PRICE_FALLBACK_KM = 2.0        # no borrowing beyond this: a venue locality 4–6 km away is a different market
PRICE_K = 5                    # at most this many points per location
SQM_PER_SQFT = 10.7639
WORKLIST = INPUTS / "price_worklist.csv"
# Delhi circle rates for residential land by colony category (Delhi Revenue Department notification,
# 2014; still in force at the time of writing). ₹ per sq m. Used only as relative levels: prices are
# log-standardised within each measure, so a category behaves like an official ordinal scale.
DELHI_CATEGORY_INR_SQM = {"A": 774000, "B": 245520, "C": 159840, "D": 127680,
                          "E": 70080, "F": 56640, "G": 46200, "H": 23280}
NOMINATIM = "https://nominatim.openstreetmap.org/search"


def fetch(refresh: bool = False) -> dict:
    d = RAW / "affluence"
    return {"rwi": download(RWI_URL, d / "ind_pak_relative_wealth_index.csv", refresh),
            "ghsl_total": download(GHSL_TOTAL, d / GHSL_TOTAL.rsplit("/", 1)[1], refresh),
            "ghsl_nres": download(GHSL_NRES, d / GHSL_NRES.rsplit("/", 1)[1], refresh)}


def _open_zipped_tif(path):
    import rasterio
    if str(path).lower().endswith(".tif"):          # a plain GeoTIFF (the lookup pack's cut-outs)
        return rasterio.open(path)
    inner = next(n for n in zipfile.ZipFile(path).namelist() if n.lower().endswith(".tif"))
    return rasterio.open(f"zip://{path.as_posix()}!/{inner}")


class Affluence:
    def __init__(self, paths: dict, wp_paths: dict):
        self.pop = Rasters(wp_paths)
        rwi = pd.read_csv(paths["rwi"])
        self.rwi = rwi[rwi["latitude"].between(6, 37) & rwi["longitude"].between(68, 98)].reset_index(drop=True)
        self.total = _open_zipped_tif(paths["ghsl_total"])
        self.nres = _open_zipped_tif(paths["ghsl_nres"])

    def _ghsl_at(self, src, xs, ys) -> np.ndarray:
        from rasterio.windows import Window
        inv = ~src.transform
        c, r = inv * (xs, ys)
        c, r = np.floor(c).astype(int), np.floor(r).astype(int)
        c0, r0 = c.min(), r.min()
        a = src.read(1, window=Window(c0, r0, c.max() - c0 + 1, r.max() - r0 + 1), boundless=True, fill_value=0)
        a = a.astype("float64")
        if src.nodata is not None:
            a[a == src.nodata] = 0
        a[a < 0] = 0
        return a[r - r0, c - c0]

    def summarise(self, geom) -> dict:
        xs, ys, pop = self.pop.cells(geom)
        out = {"rwi": np.nan, "rwi_error": np.nan, "res_m3": np.nan, "pop": float(pop.sum())}
        if xs.size == 0:
            return out
        # Residential volume: each 100 m cell carries 1/100 of its 1 km GHSL cell
        res = (self._ghsl_at(self.total, xs, ys) - self._ghsl_at(self.nres, xs, ys)).clip(min=0)
        out["res_m3"] = float(res.sum() / CELLS_PER_KM_CELL)

        minx, miny, maxx, maxy = geom.bounds
        r = self.rwi[self.rwi["longitude"].between(minx - RWI_SEARCH_DEG, maxx + RWI_SEARCH_DEG)
                     & self.rwi["latitude"].between(miny - RWI_SEARCH_DEG, maxy + RWI_SEARCH_DEG)]
        w = pop > 0
        if r.empty or not w.any():
            return out
        coslat = np.cos(np.radians(ys[w].mean()))
        d2 = ((xs[w, None] - r["longitude"].to_numpy()[None, :]) * coslat) ** 2 + \
             (ys[w, None] - r["latitude"].to_numpy()[None, :]) ** 2
        j = d2.argmin(axis=1)
        out["rwi"] = float(np.average(r["rwi"].to_numpy()[j], weights=pop[w]))
        out["rwi_error"] = float(np.average(r["error"].to_numpy()[j], weights=pop[w]))
        return out


# ── Property prices (team-entered) ──────────────────────────────────────────

def make_template() -> None:
    """Prefill a price sheet with every location, so the team only types in the ₹ values."""
    locs = read_feature("locations")
    t = pd.DataFrame({"locality": locs["name"].str.removeprefix("PlayAll "), "city": locs["city"],
                      "lat": locs["lat"], "lon": locs["lon"], "value": "", "unit": "inr_per_sqft",
                      "measure": "portal_avg_resale", "source": "", "observed_date": ""})
    INPUTS.mkdir(parents=True, exist_ok=True)
    path = INPUTS / "locality_prices_TEMPLATE.csv"
    t.to_csv(path, index=False)
    log(f"  wrote data/pipelines/{path.name} ({len(t)} rows): fill `value`, save as {PRICES.name}")


def make_worklist(cities: list[str] | None = None) -> None:
    """A price-collection sheet for the places that matter now: discovery zones and the pilot
    neighbourhoods. Each row has the locality, coordinates and a search link; fill `value`
    (₹/sq ft, residential sale average) and `source_url`. Delhi rows can instead (or also) get
    `delhi_category` A–H from the MCD property-tax colony list. The affluence pipeline reads this
    file directly; rows left blank are ignored."""
    from urllib.parse import quote_plus

    locs = read_feature("locations")
    cities = cities or ["Delhi", "Gurugram", "Noida", "Greater Noida", "Ghaziabad", "Faridabad"]
    pick = locs[locs["city"].isin(cities) & locs["kind"].isin(["zone", "candidate"])].copy()
    pick["locality"] = pick["name"].str.replace(r" \(zone \d+\)$", "", regex=True)
    old = pd.read_csv(WORKLIST, encoding="utf-8-sig") if WORKLIST.exists() else None
    w = pd.DataFrame({
        "loc_id": pick["loc_id"], "kind": pick["kind"], "locality": pick["locality"], "city": pick["city"],
        "lat": pick["lat"], "lon": pick["lon"], "value": "", "unit": "inr_per_sqft",
        "measure": "housing_com_avg_sale", "source_url": "", "observed_date": "", "delhi_category": "",
        "search_link": ["https://www.google.com/search?q=" + quote_plus(f"{l} {c} property rates per sq ft housing.com")
                        for l, c in zip(pick["locality"], pick["city"])]})
    if old is not None:      # keep anything already typed in
        keep = old.set_index("loc_id")
        for col in ("value", "source_url", "observed_date", "delhi_category"):
            if col in keep:
                w[col] = w["loc_id"].map(keep[col]).where(lambda x: x.notna(), w[col])
    w = w.sort_values(["city", "kind", "locality"])
    INPUTS.mkdir(parents=True, exist_ok=True)
    w.to_csv(WORKLIST, index=False)
    log(f"  wrote data/pipelines/{WORKLIST.name}: {len(w)} rows "
        f"({int((w['kind'] == 'zone').sum())} discovery zones, {int((w['kind'] == 'candidate').sum())} neighbourhoods)")


def _geocode(locality: str, city: str) -> tuple[float, float] | None:
    res = cached_request("nominatim", "GET", NOMINATIM, params={
        "q": f"{locality}, {city}, India", "format": "jsonv2", "countrycodes": "in", "limit": 1})
    if isinstance(res, list) and res:
        return float(res[0]["lat"]), float(res[0]["lon"])
    return None


def team_price_points() -> pd.DataFrame:
    """The team's Housing.com locality sale prices around the 32 existing venues
    (scraped_data/candidate_sites.csv), placed at each venue's pin."""
    import market as mk
    m = mk.load_market()
    if m is None or "sale_price_sqft" not in m["sites"]:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    s = m["sites"].dropna(subset=["sale_price_sqft"])
    return pd.DataFrame({"locality": s.get("affluence_locality", s["venue"]), "city": s["city"],
                         "lat": s["lat"], "lon": s["lon"], "value": s["sale_price_sqft"], "unit": "inr_per_sqft",
                         "measure": "housing_com_avg_sale", "source": "team research (candidate_sites.csv)",
                         "observed_date": "2026-11-27"})


def load_prices(path=None) -> pd.DataFrame | None:
    path = path or PRICES
    parts = [team_price_points()]
    if path.exists():
        parts.append(pd.read_csv(path, encoding="utf-8-sig"))
    if WORKLIST.exists():
        w = pd.read_csv(WORKLIST, encoding="utf-8-sig")
        if "delhi_category" in w:
            cat = w["delhi_category"].astype(str).str.strip().str.upper()
            d = w[cat.isin(list(DELHI_CATEGORY_INR_SQM))].copy()
            if len(d):
                d["value"] = cat[d.index].map(DELHI_CATEGORY_INR_SQM)
                d["unit"], d["measure"] = "inr_per_sqm", "delhi_circle_rate_2014"
                d["source"] = "Delhi colony category (MCD) → 2014 circle rate"
                parts.append(d)
        parts.append(w)
    p = pd.concat([x for x in parts if len(x)], ignore_index=True) if any(len(x) for x in parts) else pd.DataFrame()
    if p.empty:
        return None
    missing = {"locality", "city", "value"} - set(p.columns)
    if missing:
        raise SystemExit(f"{path.name} is missing columns {sorted(missing)}")
    for c in PRICE_COLUMNS:
        if c not in p:
            p[c] = np.nan
    p["value"] = pd.to_numeric(p["value"], errors="coerce")
    p = p[p["value"] > 0].copy()
    if p.empty:
        return None
    p["unit"] = p["unit"].fillna("inr_per_sqft")
    p["measure"] = p["measure"].fillna("unspecified")
    p["lat"] = pd.to_numeric(p["lat"], errors="coerce")
    p["lon"] = pd.to_numeric(p["lon"], errors="coerce")
    for i in p.index[p["lat"].isna() | p["lon"].isna()]:
        hit = _geocode(p.at[i, "locality"], p.at[i, "city"])
        if hit:
            p.at[i, "lat"], p.at[i, "lon"] = hit
    lost = int(p["lat"].isna().sum())
    if lost:
        log(f"  {lost} price rows could not be geocoded; add lat/lon by hand")
    p = p.dropna(subset=["lat", "lon"])
    p["inr_per_sqft"] = np.where(p["unit"] == "inr_per_sqm", p["value"] / SQM_PER_SQFT, p["value"])
    # Standardise log price within (measure, city); groups with < 3 points use the measure's spread
    lp = np.log(p["inr_per_sqft"])
    g = lp.groupby([p["measure"], p["city"]])
    gm = lp.groupby(p["measure"])
    big = g.transform("size") >= 3
    p["price_z"] = np.where(big, (lp - g.transform("mean")) / g.transform("std").replace(0, np.nan),
                            (lp - gm.transform("mean")) / gm.transform("std").replace(0, np.nan))
    return p


def interpolate_prices(locs: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    d = haversine_km(locs["lat"].to_numpy()[:, None], locs["lon"].to_numpy()[:, None],
                     p["lat"].to_numpy()[None, :], p["lon"].to_numpy()[None, :])
    # Prices are standardised per city, so a location only borrows its own city's points
    d = np.where(locs["city"].to_numpy()[:, None] == p["city"].to_numpy()[None, :], d, np.inf)
    rows = []
    for i, lid in enumerate(locs["loc_id"]):
        order = np.argsort(d[i])
        near = [j for j in order[:PRICE_K] if d[i, j] <= PRICE_RADIUS_KM]
        if not near and d[i, order[0]] <= PRICE_FALLBACK_KM:
            near = [order[0]]
        if not near:
            rows.append({"loc_id": lid, "price_points": 0})
            continue
        w = 1.0 / np.maximum(d[i, near], 0.2) ** 2
        z = p["price_z"].to_numpy()[near]
        v = p["inr_per_sqft"].to_numpy()[near]
        ok = np.isfinite(z)
        rows.append({"loc_id": lid, "price_points": len(near),
                     "price_nearest_km": round(float(d[i, near].min()), 2),
                     "property_inr_per_sqft": round(float(np.exp(np.average(np.log(v), weights=w)))),
                     "property_price_z": round(float(np.average(z[ok], weights=w[ok])), 3) if ok.any() else np.nan})
    return pd.DataFrame(rows)


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def build(paths: dict, wp_paths: dict) -> pd.DataFrame:
    from shapely.geometry import shape

    iso = json.loads((FEATURES / "isochrones.geojson").read_text(encoding="utf-8"))["features"]
    A = Affluence(paths, wp_paths)
    rows: dict[str, dict] = {}
    todo = [f for f in iso if (f["properties"]["profile"], f["properties"]["minutes"]) in POLYGONS]
    for i, f in enumerate(todo, 1):
        p = f["properties"]
        tag = f"{p['profile']}{p['minutes']}"
        s = A.summarise(shape(f["geometry"]))
        row = rows.setdefault(p["loc_id"], {"loc_id": p["loc_id"]})
        row[f"rwi_{tag}"] = round(s["rwi"], 3)
        row[f"rwi_error_{tag}"] = round(s["rwi_error"], 3)
        row[f"res_m3_per_cap_{tag}"] = round(s["res_m3"] / s["pop"], 1) if s["pop"] > 0 else np.nan
        if i % 100 == 0 or i == len(todo):
            log(f"  polygons: {i}/{len(todo)}")
    df = pd.DataFrame(rows.values())

    locs = read_feature("locations")
    df["city"] = df["loc_id"].map(locs.set_index("loc_id")["city"])
    prices = load_prices()
    if prices is not None:
        df = df.merge(interpolate_prices(locs, prices), on="loc_id", how="left")
        log(f"  property prices: {len(prices)} points; {int((df['price_points'] > 0).sum())} locations covered")
    else:
        df["price_points"] = 0
        df["property_inr_per_sqft"] = np.nan
        df["property_price_z"] = np.nan
    # Within a city, rank on prices only where every location in that city has one
    city_priced = df["property_price_z"].notna().groupby(df["city"]).transform("all")
    df["affluence_src"] = np.where(city_priced, "property prices", "satellite proxies (weak within a city)")
    for tag in ("car10", "car15"):
        sat = 0.5 * _z(df[f"rwi_{tag}"]) + 0.5 * _z(np.log(df[f"res_m3_per_cap_{tag}"]))
        df[f"affluence_index_{tag}"] = (sat.rank(pct=True) * 100).round(1)
        local = pd.Series(np.where(city_priced, df["property_price_z"], sat), index=df.index)
        df[f"affluence_city_pct_{tag}"] = (local.groupby(df["city"]).rank(pct=True) * 100).round(1)
    return df.drop(columns="city")


def validate(df: pd.DataFrame) -> dict:
    """Rank correlation with rival turf prices (where ≥ 3 priced rivals within 4 km)."""
    import market as mk
    import site_model as sm

    mkt = mk.load_market()
    if mkt is None:
        return {}
    locs = read_feature("locations")
    hm = mk.hub_market(locs, mkt)
    v = locs[["loc_id", "city"]].join(hm[["turf_rate", "turf_rate_n", "rate_badminton"]]).merge(df, on="loc_id")
    v = v[v["turf_rate_n"] >= 3]
    out = {"n_locations_with_prices": int(len(v))}
    log(f"\n  Validation against rival turf peak price (₹/hr, ≥3 priced rivals within 4 km): n = {len(v)}")
    cols = ["rwi_car15", "res_m3_per_cap_car15", "affluence_index_car15"]
    if v["property_price_z"].notna().sum() >= 5:
        cols.append("property_price_z")
    for col in cols:
        r_all = sm.spearman(v[col], v["turf_rate"])
        within = [sm.spearman(g[col], g["turf_rate"]) for _, g in v.groupby("city") if len(g) >= 5]
        r_in = float(np.mean(within)) if within else np.nan
        out[col] = {"spearman_all": round(r_all, 2), "spearman_within_city_mean": round(r_in, 2)}
        log(f"    {col:<24} all locations {r_all:+.2f}   within-city average {r_in:+.2f}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pipelines affluence", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-download the source files")
    ap.add_argument("--make-template", action="store_true",
                    help="write data/pipelines/locality_prices_TEMPLATE.csv prefilled with every location")
    ap.add_argument("--make-worklist", action="store_true",
                    help="write data/pipelines/price_worklist.csv for discovery zones + pilot neighbourhoods")
    a = ap.parse_args(argv)
    if a.make_template:
        make_template()
        return
    if a.make_worklist:
        make_worklist()
        return
    log("Affluence: Meta RWI (population-weighted) + GHSL residential volume per resident")
    paths = fetch(a.refresh)
    wp = fetch_worldpop()
    df = build(paths, wp)
    val = validate(df)
    write_output(df, "affluence", {
        "pipeline": "4 affluence",
        "sources": {"rwi": "Meta Relative Wealth Index 2021 via HDX (CC BY-NC 4.0)",
                    "ghsl": "JRC GHS-BUILT-V R2023A, epoch 2025, 30 arc-sec (CC BY 4.0)",
                    "population": "WorldPop 2026 100 m (CC BY 4.0)"},
        "composite": "national: 0.5·z(rwi) + 0.5·z(log residential m³ per resident), percentile; "
                     "within city: property prices where the whole city has them, else the composite",
        "prices": "team Housing.com sale prices (candidate_sites.csv)" + (f" + {PRICES.name}" if PRICES.exists() else ""),
        "validation": val})


if __name__ == "__main__":
    main()
