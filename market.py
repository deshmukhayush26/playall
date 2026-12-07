"""
Measured market layer — built from the team's scrape in data/pilot/scraped_data/.

What the scrape is (one row set per existing PlayAll site, 32 sites):
  * playall_sites_master        verified venue pins + court inventory per sport
  * competitor_supply           every Playo venue × sport within 5 km of a site (lat/lon)
  * competitor_supply_pricing   per rival venue × sport: courts, ₹/hr rate card and
                                slots listed / booked on 4 sampled dates
  * pois_and_reviews            schools, offices, housing, rival Google ratings inside
                                5 / 10 / 15-min drive isochrones of each site
  * catchment_polygons.geojson  those isochrones (Valhalla, free-flow car)
  * rival_google_reviews        Google match for each rival (rating, review count)
  * competitor_counts_by_site,  site-level aggregates of the above (used only as a
    pricing_scarcity_by_site    cross-check — everything here is recomputed from raw rows)

Because everything was collected *around existing PlayAll sites*, a candidate
neighbourhood is only measured where its catchment overlaps that 5 km footprint.
hub_market() therefore reports a coverage fraction and fills the unmeasured part
with the city's measured density (or a city-level prior for booking rates).

Pure pandas / numpy — no Streamlit import, so it can be tested on its own.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

SCRAPED_DIR = Path(__file__).parent / "data" / "pilot" / "scraped_data"

SPORTS = ["Box Cricket", "Futsal/Football", "Pickleball", "Badminton", "Basketball", "Table Tennis"]
TURF_SPORTS = ("Box Cricket", "Futsal/Football")
# Identifier-safe keys for per-sport columns (itertuples() mangles names with spaces or "/")
SPORT_KEY = {"Box Cricket": "box_cricket", "Futsal/Football": "futsal", "Pickleball": "pickleball",
             "Badminton": "badminton", "Basketball": "basketball", "Table Tennis": "table_tennis"}
# Footprint incl. run-off (PILOT_PLAN.md §4) — used for ₹ per 100 m² yields.
SPORT_FOOTPRINT_SQM = {"Box Cricket": 600, "Futsal/Football": 600, "Pickleball": 170,
                       "Badminton": 145, "Basketball": 600, "Table Tennis": 45}
MASTER_COURT_COLS = {"box_cricket_turfs": "Box Cricket", "futsal_turfs": "Futsal/Football",
                     "pickleball_courts": "Pickleball", "badminton_courts": "Badminton",
                     "basketball_courts": "Basketball", "table_tennis_tables": "Table Tennis"}

SCRAPE_RADIUS_KM = 5.0      # rivals were collected within this straight-line radius of each site
MARKET_RADIUS_KM = 4.0      # radius used for a neighbourhood's rival supply (matches competitor_courts)
PRIOR_SLOTS = 48.0          # strength of the city prior for booking rates, in weekday-evening slots
MIN_PRICED = 3              # fewer priced rivals than this → use the city median rate
PIN_MATCH_M = 300.0         # master pin within this of PlayAll's own Playo listing → verified
STRENGTH_REF_TURF_EQ = 4.0  # turf-equivalent courts of a full 4-sport venue (strength 1.0)
STRENGTH_FLOOR = 0.3


# ── File loading ────────────────────────────────────────────────────────────

def find_file(stem: str, ext: str = "csv", folder: Path = SCRAPED_DIR) -> Path | None:
    """Newest file named `stem.ext` or a browser-download copy like `stem (1).ext`."""
    pat = re.compile(rf"^{re.escape(stem)}( \(\d+\))?\.{ext}$", re.IGNORECASE)
    hits = [p for p in folder.glob(f"*.{ext}") if pat.match(p.name)] if folder.exists() else []
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def data_signature(folder: Path = SCRAPED_DIR) -> float:
    """Cache key: latest modification time of anything in the scrape folder."""
    if not folder.exists():
        return 0.0
    return max((p.stat().st_mtime for p in folder.iterdir() if p.is_file()), default=0.0)


def _read(stem: str) -> pd.DataFrame | None:
    path = find_file(stem)
    return pd.read_csv(path, encoding="utf-8-sig") if path else None   # some exports carry a BOM


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def _pooled(booked: pd.Series, listed: pd.Series) -> float:
    lst = float(listed.sum())
    return float(booked.sum()) / lst if lst > 0 else np.nan


# ── Build the market tables ─────────────────────────────────────────────────

def load_market() -> dict | None:
    """Everything the app needs from the scrape, or None if the core files are missing."""
    sites = _read("playall_sites_master")
    supply = _read("competitor_supply")
    pricing = _read("competitor_supply_pricing")
    if sites is None or supply is None or pricing is None:
        return None

    sites = sites.rename(columns={"lng": "lon"})

    # Rival venue × sport rows (PlayAll's own listings excluded)
    sup = supply[(supply["is_playall_network"] == "N") & supply["playall_sport_group"].isin(SPORTS)]
    loc = (sup.groupby("playo_venue_id")
              .agg(venue=("competitor_venue", "first"), area=("competitor_area", "first"),
                   lat=("competitor_lat", "first"), lon=("competitor_lng", "first"),
                   city=("site_city", lambda s: s.mode().iat[0]),
                   playo_rating=("playo_rating", "first"), playo_rating_count=("playo_rating_count", "first"))
              .reset_index())
    pairs = sup[["playo_venue_id", "playall_sport_group"]].drop_duplicates()

    # A venue listing both "Football" and "Futsal" maps to one sport group: keep the row with most slots.
    pr = pricing.rename(columns={
        "playall_sport_group": "sport_group", "courts_or_turfs": "courts",
        "peak_rate_weekday_6to10pm_inr_hr": "rate", "wkday_eve_slots_listed": "listed",
        "wkday_eve_slots_booked": "booked"})
    status = (pr.drop_duplicates(["playo_venue_id", "sport_group"])
                .set_index(["playo_venue_id", "sport_group"])["scrape_status"])
    ok = (pr[pr["scrape_status"] == "ok"]
          .sort_values("listed", ascending=False)
          .drop_duplicates(["playo_venue_id", "sport_group"])
          [["playo_venue_id", "sport_group", "courts", "rate", "listed", "booked", "venue_timings",
            "shares_court_with_other_sport"]])

    rv = (pairs.rename(columns={"playall_sport_group": "sport_group"})
               .merge(loc, on="playo_venue_id", how="left")
               .merge(ok, on=["playo_venue_id", "sport_group"], how="left"))
    rv["scrape_status"] = [status.get((v, s), "not_scraped") for v, s in zip(rv["playo_venue_id"], rv["sport_group"])]

    # Sport-level constants measured from the data
    sport = pd.DataFrame(index=SPORTS)
    sport["median_courts"] = rv.groupby("sport_group")["courts"].median().reindex(SPORTS).fillna(1.0)
    sport["median_rate"] = rv.groupby("sport_group")["rate"].median().reindex(SPORTS)
    turf_rate = float(rv.loc[rv["sport_group"].isin(TURF_SPORTS), "rate"].median())
    # Turf-equivalent weight = what one court of this sport earns per peak hour vs a turf
    sport["turf_eq_weight"] = (sport["median_rate"] / turf_rate).fillna(0.5).clip(0.1, 1.5).round(2)
    sport["booked_share"] = [_pooled(*(rv.loc[rv["sport_group"] == s, c] for c in ("booked", "listed")))
                             for s in SPORTS]
    sport["priced_rivals"] = rv.groupby("sport_group")["rate"].count().reindex(SPORTS).fillna(0).astype(int)
    sport["footprint_sqm"] = pd.Series(SPORT_FOOTPRINT_SQM)

    rv["courts_known"] = rv["courts"].notna()
    rv["courts_est"] = rv["courts"].fillna(rv["sport_group"].map(sport["median_courts"]))
    rv["turf_eq"] = rv["courts_est"] * rv["sport_group"].map(sport["turf_eq_weight"])

    # City priors (rival's city = the city of the site(s) it was found near)
    city_sport = (rv.groupby(["city", "sport_group"])
                    .agg(B=("booked", "sum"), L=("listed", "sum"), rate=("rate", "median")).reset_index())
    p_s = city_sport["sport_group"].map(sport["booked_share"].fillna(0.0))
    city_sport["booked_share"] = (city_sport["B"] + PRIOR_SLOTS * p_s) / (city_sport["L"] + PRIOR_SLOTS)
    city = (rv.groupby("city").agg(B=("booked", "sum"), L=("listed", "sum")).reset_index())
    overall_share = _pooled(rv["booked"], rv["listed"])
    city["booked_share"] = (city["B"] + PRIOR_SLOTS * overall_share) / (city["L"] + PRIOR_SLOTS)
    city["turf_rate"] = [float(rv.loc[(rv["city"] == c) & rv["sport_group"].isin(TURF_SPORTS), "rate"].median())
                         for c in city["city"]]

    # Rival density (turf-eq per km²) inside each site's 5 km scrape circle → city fill density
    d_site = haversine_km(sites["lat"].to_numpy()[:, None], sites["lon"].to_numpy()[:, None],
                          rv["lat"].to_numpy()[None, :], rv["lon"].to_numpy()[None, :])
    sites["rival_turf_eq_5km"] = (d_site <= SCRAPE_RADIUS_KM) @ rv["turf_eq"].to_numpy()
    sites["rival_density"] = sites["rival_turf_eq_5km"] / (math.pi * SCRAPE_RADIUS_KM ** 2)
    city["fill_density"] = city["city"].map(sites.groupby("city")["rival_density"].median())

    iso = None
    iso_path = find_file("catchment_polygons", "geojson")
    if iso_path:
        iso = json.loads(iso_path.read_text(encoding="utf-8"))

    # Scrape footprint = 5 km around every PlayAll site, plus any extra centres the team
    # scraped around (optional scrape_centres_extra.csv with lat, lon columns).
    footprint = sites[["lat", "lon"]]
    extra = _read("scrape_centres_extra")
    if extra is not None and {"lat", "lon"} <= set(extra.columns):
        footprint = pd.concat([footprint, extra[["lat", "lon"]].dropna()], ignore_index=True)

    leases = _read("playall_commercial_lease_observations")
    return dict(
        footprint=footprint,
        sites=_site_economics(_enrich_sites(sites, supply, rv, sport, iso)),
        leases=leases,
        rivals=rv,
        sport=sport,
        city=city.set_index("city"),
        city_sport=city_sport.set_index(["city", "sport_group"]),
        overall_share=overall_share,
        overall_density=float(sites["rival_density"].median()),
        turf_rate=turf_rate,
        iso=iso,
        pois=_read("pois_and_reviews"),
        unlisted_playall=_unlisted_playall(sites, supply),
    )


def _site_economics(s: pd.DataFrame) -> pd.DataFrame:
    """Add the team's affluence, rent and lease research for each existing site (Housing.com etc.).

    candidate_sites.csv (despite the name: the 32 existing sites) → residential sale ₹/sq ft and
    relative affluence = locality price ÷ city benchmark price; 2BHK / 3BHK asking rents.
    playall_model_features_v1.csv → the team's WorldPop radius populations (1 / 3 / 5 km).
    playall_lease_coverage_32.csv → commercial lease asking-rent observations per site."""
    s = s.copy()
    aff = _read("candidate_sites")
    if aff is not None and "site_id" in aff:
        a = aff.set_index("site_id")
        s["sale_price_sqft"] = s["site_id"].map(a.get("sale_price_primary_model_sqft"))
        s["relative_affluence"] = s["site_id"].map(a.get("relative_affluence_primary_model"))
        s["affluence_status"] = s["site_id"].map(a.get("affluence_status"))
        s["affluence_locality"] = s["site_id"].map(a.get("affluence_locality"))
        s["city_benchmark_sqft"] = s["site_id"].map(a.get("city_benchmark_price_sqft"))
        s["rent_2bhk_month"] = s["site_id"].map(a.get("reported_2bhk_rent_provisional"))
        s["rent_3bhk_month"] = s["site_id"].map(a.get("avg_3bhk_rent_month"))
    feats = _read("playall_model_features_v1")
    if feats is not None and "site_id" in feats:
        f = feats.set_index("site_id")
        for r in (1, 3, 5):
            if f"population_{r}km" in f:
                s[f"team_pop_{r}km"] = s["site_id"].map(f[f"population_{r}km"])
        if "youth_share_pct_3km" in f:
            s["team_youth_share_3km"] = s["site_id"].map(f["youth_share_pct_3km"]).round(2)
    lc = _read("playall_lease_coverage_32")
    if lc is not None and "site_id" in lc:
        c = lc.set_index("site_id")
        s["lease_observations"] = s["site_id"].map(c.get("observation_count")).fillna(0).astype(int)
        s["lease_min_sqft_month"] = s["site_id"].map(c.get("observed_min_rate"))
        s["lease_max_sqft_month"] = s["site_id"].map(c.get("observed_max_rate"))
        s["lease_status"] = s["site_id"].map(c.get("commercial_lease_status"))
    return s


def _site_turf_eq(sites: pd.DataFrame, sport: pd.DataFrame) -> pd.Series:
    """PlayAll venue capacity in turf-equivalent courts. Box cricket and futsal usually
    share one turf (time-sliced), so turfs = max(box, futsal), not the sum."""
    c = sites[list(MASTER_COURT_COLS)].fillna(0.0)
    turfs = c[["box_cricket_turfs", "futsal_turfs"]].max(axis=1)
    other = sum(c[col] * sport.loc[s, "turf_eq_weight"]
                for col, s in MASTER_COURT_COLS.items() if s not in TURF_SPORTS)
    return turfs + other


def _enrich_sites(sites: pd.DataFrame, supply: pd.DataFrame, rv: pd.DataFrame,
                  sport: pd.DataFrame, iso: dict | None) -> pd.DataFrame:
    s = sites.copy()
    s["turf_eq"] = _site_turf_eq(s, sport).round(2)
    s["strength_inventory"] = np.clip(np.sqrt(s["turf_eq"] / STRENGTH_REF_TURF_EQ), STRENGTH_FLOOR, 1.0).round(2)
    s["courts_total"] = s[list(MASTER_COURT_COLS)].fillna(0).sum(axis=1).astype(int)

    # Cross-check pins against PlayAll's own Playo listings
    pa = supply[supply["is_playall_network"] == "Y"].drop_duplicates("playo_venue_id")
    if len(pa):
        d = haversine_km(s["lat"].to_numpy()[:, None], s["lon"].to_numpy()[:, None],
                         pa["competitor_lat"].to_numpy()[None, :], pa["competitor_lng"].to_numpy()[None, :]) * 1000
        j = d.argmin(axis=1)
        hit = d.min(axis=1) <= PIN_MATCH_M
        s["playo_pin_gap_m"] = np.where(hit, d.min(axis=1).round(0), np.nan)
        s["own_playo_rating"] = np.where(hit, pa["playo_rating"].to_numpy()[j], np.nan)
        s["own_playo_rating_count"] = np.where(hit, pa["playo_rating_count"].to_numpy()[j], np.nan)
    else:
        s["playo_pin_gap_m"] = s["own_playo_rating"] = s["own_playo_rating_count"] = np.nan
    s["pin_status"] = np.where(s["playo_pin_gap_m"].notna(), "verified (Playo listing)", "team pin (not on Playo)")

    # Rivals within the 5 km scrape circle
    d = haversine_km(s["lat"].to_numpy()[:, None], s["lon"].to_numpy()[:, None],
                     rv["lat"].to_numpy()[None, :], rv["lon"].to_numpy()[None, :])
    for i, idx in enumerate(s.index):
        near = rv[d[i] <= SCRAPE_RADIUS_KM]
        turf = near[near["sport_group"].isin(TURF_SPORTS)]
        s.loc[idx, "rival_venues_5km"] = near["playo_venue_id"].nunique()
        s.loc[idx, "rival_venues_1km"] = rv.loc[d[i] <= 1.0, "playo_venue_id"].nunique()
        s.loc[idx, "rival_booked_share_5km"] = _pooled(near["booked"], near["listed"])
        s.loc[idx, "rival_turf_rate_5km"] = turf["rate"].median()

    if iso:
        areas = pd.DataFrame([f["properties"] for f in iso["features"]])
        a = areas.pivot_table(index="site_id", columns="drive_minutes", values="area_km2")
        for t in a.columns:
            s[f"iso_{int(t)}min_km2"] = s["site_id"].map(a[t])
    return s


def _unlisted_playall(sites: pd.DataFrame, supply: pd.DataFrame) -> list[str]:
    """PlayAll-branded Playo listings with no master site within PIN_MATCH_M."""
    pa = supply[supply["is_playall_network"] == "Y"].drop_duplicates("playo_venue_id")
    if pa.empty:
        return []
    d = haversine_km(pa["competitor_lat"].to_numpy()[:, None], pa["competitor_lng"].to_numpy()[:, None],
                     sites["lat"].to_numpy()[None, :], sites["lon"].to_numpy()[None, :]) * 1000
    return sorted(pa.loc[d.min(axis=1) > PIN_MATCH_M, "competitor_venue"].unique().tolist())


# ── Neighbourhood-level features ────────────────────────────────────────────

_N_RING, _N_ANG = 14, 36
_DISC_U = np.sqrt((np.arange(_N_RING) + 0.5) / _N_RING)            # equal-area radii in [0, 1]
_DISC_T = np.linspace(0.0, 2 * np.pi, _N_ANG, endpoint=False)


def coverage(lat: np.ndarray, lon: np.ndarray, sites: pd.DataFrame, radius_km: float) -> np.ndarray:
    """Fraction of each point's radius_km disc that lies inside the scrape footprint
    (union of SCRAPE_RADIUS_KM circles around `sites` lat/lon). Equal-area polar sample."""
    r = (radius_km * _DISC_U)[:, None] * np.ones_like(_DISC_T)[None, :]
    th = np.ones_like(_DISC_U)[:, None] * _DISC_T[None, :]
    r, th = r.ravel(), th.ravel()
    out = np.zeros(len(lat))
    s_lat, s_lon = sites["lat"].to_numpy(), sites["lon"].to_numpy()
    for i, (la, lo) in enumerate(zip(lat, lon)):
        plat = la + r * np.sin(th) / 110.574
        plon = lo + r * np.cos(th) / (111.320 * math.cos(math.radians(la)))
        d = haversine_km(plat[:, None], plon[:, None], s_lat[None, :], s_lon[None, :])
        out[i] = float((d.min(axis=1) <= SCRAPE_RADIUS_KM).mean())
    return out


def _source_label(cov: float, city_has_data: bool) -> str:
    if not city_has_data:
        return "no scrape in city"
    if cov >= 0.9:
        return "measured"
    if cov >= 0.3:
        return "partly measured"
    return "city average"


def hub_market(hubs: pd.DataFrame, mkt: dict, radius_km: float = MARKET_RADIUS_KM) -> pd.DataFrame:
    """Measured market features for each neighbourhood (index aligned with `hubs`).

    rival_turf_eq   = Σ turf-eq of rivals within radius (measured part)
                      + (1 − coverage) · π r² · city fill density   (unmeasured part)
    booked_share    = (Σ booked + K · city share) / (Σ listed + K)   K = PRIOR_SLOTS
    turf_rate       = median turf peak ₹/hr of rivals within radius (≥ MIN_PRICED), else city median
    Per sport (k = SPORT_KEY[s]): courts_k, booked_k, rate_k, yield_k (₹ per court-hour = rate × booked share).
    """
    rv, city, cs = mkt["rivals"], mkt["city"], mkt["city_sport"]
    lat, lon = hubs["lat"].to_numpy(float), hubs["lon"].to_numpy(float)
    cov = coverage(lat, lon, mkt["footprint"], radius_km)
    d = haversine_km(lat[:, None], lon[:, None], rv["lat"].to_numpy()[None, :], rv["lon"].to_numpy()[None, :])
    inside = d <= radius_km
    disc_km2 = math.pi * radius_km ** 2
    sg = rv["sport_group"].to_numpy()
    is_turf = np.isin(sg, TURF_SPORTS)

    rows = []
    for i, c in enumerate(hubs["city"].to_numpy()):
        m = inside[i]
        has = c in city.index
        dens = city.at[c, "fill_density"] if has and pd.notna(city.at[c, "fill_density"]) else mkt["overall_density"]
        prior = city.at[c, "booked_share"] if has else mkt["overall_share"]
        near = rv[m]
        meas = float(near["turf_eq"].sum())
        L, B = float(near["listed"].sum()), float(near["booked"].sum())
        rates = near.loc[is_turf[m], "rate"].dropna()
        city_rate = city.at[c, "turf_rate"] if has else np.nan
        row = dict(
            market_coverage=round(cov[i], 2),
            market_src=_source_label(cov[i], has),
            rival_venues=int(near["playo_venue_id"].nunique()),
            rival_turf_eq_measured=round(meas, 1),
            rival_turf_eq=round(meas + (1.0 - cov[i]) * disc_km2 * dens, 1) if has else np.nan,
            rival_slots_listed=L,
            booked_share=(B + PRIOR_SLOTS * prior) / (L + PRIOR_SLOTS),
            turf_rate=float(rates.median()) if len(rates) >= MIN_PRICED else city_rate,
            turf_rate_n=int(len(rates)),
        )
        for s in SPORTS:
            ns = near[near["sport_group"] == s]
            if has and (c, s) in cs.index:
                p_cs, r_cs = cs.at[(c, s), "booked_share"], cs.at[(c, s), "rate"]
            else:
                p_cs, r_cs = mkt["sport"].at[s, "booked_share"], mkt["sport"].at[s, "median_rate"]
            p_cs = 0.0 if pd.isna(p_cs) else p_cs
            ls, bs = float(ns["listed"].sum()), float(ns["booked"].sum())
            rs = ns["rate"].dropna()
            k = SPORT_KEY[s]
            row[f"courts_{k}"] = float(ns["courts_est"].sum())
            row[f"booked_{k}"] = (bs + PRIOR_SLOTS * p_cs) / (ls + PRIOR_SLOTS)
            row[f"rate_{k}"] = float(rs.median()) if len(rs) >= MIN_PRICED else r_cs
            row[f"yield_{k}"] = row[f"rate_{k}"] * row[f"booked_{k}"] if pd.notna(row[f"rate_{k}"]) else np.nan
        rows.append(row)
    return pd.DataFrame(rows, index=hubs.index)


def iso_reach_summary(iso: dict | None) -> pd.DataFrame:
    """Median isochrone area per drive time and the straight-line speed it implies
    (area-equivalent radius ÷ time) — compare with the app's circle reach."""
    if not iso:
        return pd.DataFrame()
    a = pd.DataFrame([f["properties"] for f in iso["features"]])
    g = a.groupby("drive_minutes")["area_km2"].median().rename("median_area_km2").to_frame()
    g["equiv_radius_km"] = np.sqrt(g["median_area_km2"] / math.pi)
    g["straight_line_kmh"] = g["equiv_radius_km"] / (g.index.to_numpy() / 60.0)
    return g.round(2)
