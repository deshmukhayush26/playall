"""
Site model — stage 1 of the two-stage prediction plan (see PREDICTION_PLAN.md).

  predict   Rank the existing PlayAll sites from the team's scrape alone, *before*
            seeing PlayAll's own results, and freeze that ranking to a dated CSV.
  validate  Once data/pilot/playall_actuals.csv is filled from PlayAll's books (or, if the
            figures stay private, data/pilot/ceo_ratings.csv with 1–5 tiers per venue), compare
            the frozen ranking with reality, measure which signals actually track
            performance, and fit calibrated weights (leave-one-out ridge) that stage 2
            reuses to score new Tier 1 / Tier 2 locations.

Every feature here is "portable": the team's pipeline (OSM POIs, Valhalla isochrones,
Playo scrape) can compute it for any point in any city, so weights learned on the
32 sites can be applied to candidate locations.

Usage:
  .venv\\Scripts\\python.exe site_model.py predict
  .venv\\Scripts\\python.exe site_model.py validate [path\\to\\frozen_predictions.csv]
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import market as mk

ROOT = Path(__file__).parent
PRED_DIR = ROOT / "data" / "pilot" / "predictions"
ACTUALS = ROOT / "data" / "pilot" / "playall_actuals.csv"
CEO_RATINGS = ROOT / "data" / "pilot" / "ceo_ratings.csv"   # 1–5 tiers instead of figures
WEIGHTS_OUT = ROOT / "data" / "pilot" / "predictions" / "calibrated_weights.json"

CATCH_MIN = 10            # isochrone used for catchment counts
MIN_MONTHS_OPEN = 6       # venues younger than this at period start are still ramping up
POI_MIN_SCHOOLS_15 = 5    # fewer schools+colleges than this within 15 min → OSM gap, not reality
ISO_MIN_KM2_15 = 4.0      # 15-min isochrone smaller than this → pin snapped inside a campus

# Prior weights for the location score (sum of |w| = 1). Set by judgement, not fitted:
# validate() reports how well each signal actually tracks results and refits them.
PRIOR_WEIGHTS = {
    "f_students": 0.20,         # schools + colleges within 10 min
    "f_offices": 0.10,          # offices + coworking within 10 min
    "f_housing": 0.20,          # apartment buildings + large residential complexes within 10 min
    "f_revealed": 0.30,         # rival evening booking rate within 5 km (shrunk)
    "f_rival_supply": -0.10,    # rival turf-equivalent courts within 5 km
    "f_sister": -0.10,          # other PlayAll capacity within 5 km
}
# Signals added after the freeze (27 Nov 2026). Weight 0 here so the frozen ranking still
# reproduces exactly; SCHEMA_WEIGHTS below gives them their schema weights.
EXTRA_SIGNALS = {
    "f_affluence": 0.0,         # locality sale ₹/sq ft ÷ city benchmark (team, Housing.com)
    "f_population": 0.0,        # residents within the drive-time area (WorldPop 2026, pipeline 2)
    "f_households": 0.0,        # household density in the 10-min drive area (pipeline 2)
    "f_young": 0.0,             # share of residents aged 14–30 in the 15-min drive area (pipeline 2)
    "f_working": 0.0,           # share aged 25–59 in the 15-min drive area (pipeline 2)
    "f_rival_venues": 0.0,      # rival venues within the radius (count, not courts)
}
ALL_WEIGHTS = {**PRIOR_WEIGHTS, **EXTRA_SIGNALS}

# Weights aligned with the Excel Master Data Schema (Dec 2026). The workbook gives importance tiers
# and confidence scores, not numbers, so each variable gets
#     tier points (Critical 4, High 3, Medium 2, Low 1) × confidence / 5,
# signed by the sheet's expected relationship and normalised to sum |w| = 1. The same rule sets the
# demand model's weights (demand_model.py), which also tests them out of sample.
#   Affluence: schema says "positive to price ceiling; not necessarily utilization" → 0 here (price).
#   Housing (OSM apartment blocks): superseded by the measured household density → 0.
_SCHEMA_RAW = {
    "f_population": +3 * 3.5 / 5,     # Catchment population            High, 3.5
    "f_households": +3 * 2.8 / 5,     # Household density               High, 2.8
    "f_young": +3 * 2.5 / 5,          # Young population share (14–30)  High, 2.5
    "f_working": +2 * 2.5 / 5,        # Working-age population          Medium, 2.5
    "f_students": +2 * 3.8 / 5,       # Schools and colleges            Medium, 3.8
    "f_offices": +2 * 2.8 / 5,        # Offices and co-working          Medium, 2.8
    "f_revealed": +3 * 2.0 / 5,       # Competitor peak-slot availability (unmet demand) High, 2.0
    "f_rival_venues": -3 * 3.3 / 5,   # Competitor venue count          High, 3.3
    "f_rival_supply": -3 * 2.0 / 5,   # Competitor court/turf capacity  High, 2.0
    "f_sister": -3 * 2.5 / 5,         # Existing PlayAll catchment overlap High, 2.5
    "f_housing": 0.0,
    "f_affluence": 0.0,
}
SCHEMA_WEIGHTS = {f: v / sum(abs(x) for x in _SCHEMA_RAW.values()) for f, v in _SCHEMA_RAW.items()}
FEATURE_LABELS = {
    "f_affluence": "Affluence (property price)",
    "f_population": "Residents (drive time)",
    "f_students": "Schools + colleges (10 min)",
    "f_offices": "Offices (10 min)",
    "f_housing": "Housing (10 min)",
    "f_revealed": "Rival booking rate (5 km)",
    "f_rival_supply": "Rival courts (5 km)",
    "f_sister": "Other PlayAll courts (5 km)",
    "f_households": "Household density (drive time)",
    "f_young": "Young 14–30 share (drive time)",
    "f_working": "Working-age share (drive time)",
    "f_rival_venues": "Rival venues (5 km)",
}


def _z(x: pd.Series) -> pd.Series:
    x = x.astype(float)
    sd = x.std(ddof=0)
    return (x - x.mean()) / sd if sd > 0 else x * 0.0


def site_features(mkt: dict | None = None, catch_min: int = CATCH_MIN, radius_km: float = mk.SCRAPE_RADIUS_KM,
                  ignore_suspect_poi: bool = True, booking_vs_city: bool = False) -> pd.DataFrame:
    """Raw and standardised features for every PlayAll site in the master file.

    catch_min          isochrone (5 / 10 / 15 min) for school, office and housing counts
    radius_km          radius for rival booking rate, rival courts and sister venues (≤ 5 km,
                       the scrape radius)
    ignore_suspect_poi treat implausible OSM counts as missing (average) instead of zero
    booking_vs_city    rival booking rate relative to the site's city average, which removes
                       differences in how much each city books through Playo
    Column names keep the frozen file's suffixes (students_10, rival_slots_5km …) whatever
    the settings, so predictions stay comparable."""
    mkt = mkt or mk.load_market()
    if mkt is None:
        raise SystemExit("Scraped data not found in data/pilot/scraped_data/")
    s = mkt["sites"].copy()
    rv = mkt["rivals"]

    p = mkt["pois"]
    p = p[p["drive_minutes"] == catch_min].set_index("site_id")
    s["students_10"] = s["site_id"].map(p["schools_and_colleges"])
    s["offices_10"] = s["site_id"].map(p["offices_and_coworking"])
    s["apartments_10"] = s["site_id"].map(p["apartment_buildings"])
    s["complex_ha_10"] = s["site_id"].map(p["large_residential_complexes_area_ha"])
    s["rival_google_reviews_10"] = s["site_id"].map(p["rival_total_google_reviews"]).fillna(0)

    # POI counts come from OpenStreetMap, whose coverage is uneven: several Noida / Greater
    # Noida sites show 0–4 schools even within a 15-min drive, which is not plausible. A
    # 15-min isochrone under 4 km² means the pin snapped inside a gated campus. In either
    # case treat the counts as missing (neutral) rather than as a real absence of demand.
    p15 = mkt["pois"]
    p15 = p15[p15["drive_minutes"] == 15].set_index("site_id")
    sch15 = s["site_id"].map(p15["schools_and_colleges"])
    iso15 = s["site_id"].map(p15["catchment_area_km2"])
    s["poi_suspect"] = (sch15 < POI_MIN_SCHOOLS_15) | (iso15 < ISO_MIN_KM2_15)
    how = "POIs treated as average" if ignore_suspect_poi else "POIs counted as zero"
    s["data_flags"] = [
        f"15-min isochrone only {a:.1f} km² (pin snapped inside campus?); {how}" if a < ISO_MIN_KM2_15
        else f"OSM shows {n:.0f} schools within 15 min (mapping gap); {how}" if n < POI_MIN_SCHOOLS_15
        else "" for a, n in zip(iso15, sch15)]

    # Rival booking rate within 5 km, shrunk toward the all-city rate. Small samples
    # (e.g. 16 slots at Orbit Mall) cannot dominate.
    d = mk.haversine_km(s["lat"].to_numpy()[:, None], s["lon"].to_numpy()[:, None],
                        rv["lat"].to_numpy()[None, :], rv["lon"].to_numpy()[None, :])
    radius_km = min(float(radius_km), mk.SCRAPE_RADIUS_KM)
    near = d <= radius_km
    L = near @ rv["listed"].fillna(0).to_numpy()
    B = near @ rv["booked"].fillna(0).to_numpy()
    s["rival_slots_5km"] = L
    s["rival_booked_shrunk"] = (B + mk.PRIOR_SLOTS * mkt["overall_share"]) / (L + mk.PRIOR_SLOTS)
    s["rival_turf_eq_5km"] = near @ rv["turf_eq"].to_numpy()
    s["rival_venues_5km"] = (near * (rv.groupby("playo_venue_id").cumcount() == 0).to_numpy()).sum(axis=1)
    if booking_vs_city:
        city_rate = s["city"].map(mkt["city"]["booked_share"]).fillna(mkt["overall_share"])
        s["rival_booked_rel"] = s["rival_booked_shrunk"] / city_rate

    # Sister venues: other PlayAll turf-equivalent capacity within 5 km
    dd = mk.haversine_km(s["lat"].to_numpy()[:, None], s["lon"].to_numpy()[:, None],
                         s["lat"].to_numpy()[None, :], s["lon"].to_numpy()[None, :])
    np.fill_diagonal(dd, np.inf)
    s["sister_turf_eq_5km"] = (dd <= radius_km) @ s["turf_eq"].to_numpy()
    s["sister_venues_5km"] = (dd <= radius_km).sum(axis=1)

    # Standardised features (log for counts: 0 → 40 schools is not linear in demand).
    # POI features are z-scored on the trustworthy sites only; suspect sites get 0 (= average).
    ok = ~s["poi_suspect"] if ignore_suspect_poi else pd.Series(True, index=s.index)

    def z_ok(x: pd.Series) -> pd.Series:
        z = (x - x[ok].mean()) / x[ok].std(ddof=0)
        return z.where(ok, 0.0)

    s["f_students"] = z_ok(np.log1p(s["students_10"]))
    s["f_offices"] = z_ok(np.log1p(s["offices_10"]))
    s["f_housing"] = z_ok(0.5 * z_ok(np.log1p(s["apartments_10"])) + 0.5 * z_ok(np.log1p(s["complex_ha_10"])))
    s["f_revealed"] = _z(np.log(s["rival_booked_rel"]) if booking_vs_city else s["rival_booked_shrunk"])
    s["f_rival_supply"] = _z(np.log1p(s["rival_turf_eq_5km"]))
    s["f_rival_venues"] = _z(np.log1p(s["rival_venues_5km"]))
    s["f_sister"] = _z(np.log1p(s["sister_turf_eq_5km"]))

    # Affluence: the team's locality sale price relative to its city (already city-relative, so it
    # compares Noida with Noida). Missing (5 sites) → 0 = average.
    if "relative_affluence" in s:
        s["f_affluence"] = _z(np.log(s["relative_affluence"])).fillna(0.0)
    else:
        s["f_affluence"] = 0.0
    # Population: WorldPop residents inside the same drive-time area used for the POI counts
    s["pop_catchment"] = np.nan
    pop_path = Path(__file__).parent / "data" / "features" / "population.csv"
    if pop_path.exists():
        pop = pd.read_csv(pop_path).set_index("loc_id")
        col = f"pop_car{catch_min}"
        if col in pop:
            ids = "S" + s["site_id"].astype(int).astype(str).str.zfill(2)
            s["pop_catchment"] = ids.map(pop[col]).to_numpy()
    if s["pop_catchment"].isna().all() and "team_pop_3km" in s:
        s["pop_catchment"] = s["team_pop_3km"]          # fallback: the team's 3 km radius count
    s["f_population"] = _z(np.log1p(s["pop_catchment"])).fillna(0.0)

    # Household density, young 14–30 share and working-age share (pipeline 2). The 15-min area is used
    # for shares (stable), the 10-min area for density, matching demand_model.py.
    s["hh_density_10"] = s["young_14_30_share"] = s["working_share"] = np.nan
    if pop_path.exists():
        pop = pd.read_csv(pop_path).set_index("loc_id")
        ids = "S" + s["site_id"].astype(int).astype(str).str.zfill(2)
        s["hh_density_10"] = ids.map(pop["hh_density_car10"]).to_numpy()
        s["young_14_30_share"] = ids.map(pop["young_14_30_share_car15"]).to_numpy()
        s["working_share"] = (ids.map(pop["working_25_59_car15"]) / ids.map(pop["pop_car15"])).to_numpy()
    s["f_households"] = _z(np.log1p(s["hh_density_10"])).fillna(0.0)
    s["f_young"] = _z(s["young_14_30_share"]).fillna(0.0)
    s["f_working"] = _z(s["working_share"]).fillna(0.0)
    return s


def score(s: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    s = s.copy()
    s["location_score"] = sum(w * s[f] for f, w in weights.items())
    # Expected volume = capacity × location multiplier (0.5× worst location … 1.5× best)
    pct = s["location_score"].rank(pct=True)
    spread = pct.max() - pct.min()
    s["location_multiplier"] = (0.5 + (pct - pct.min()) / spread).round(2) if spread > 0 else 1.0
    s["volume_index"] = (s["turf_eq"] * s["location_multiplier"]).round(2)
    s["rank_location"] = s["location_score"].rank(ascending=False, method="min").astype(int)
    s["rank_volume"] = s["volume_index"].rank(ascending=False, method="min").astype(int)
    return s


PRED_COLUMNS = ["rank_location", "rank_volume", "site_id", "city", "venue", "location_score",
                "location_multiplier", "turf_eq", "volume_index", "students_10", "offices_10",
                "apartments_10", "complex_ha_10", "rival_booked_shrunk", "rival_slots_5km",
                "rival_turf_eq_5km", "sister_venues_5km", "sister_turf_eq_5km",
                "rival_google_reviews_10", "own_playo_rating_count", "iso_10min_km2", "data_flags",
                "sale_price_sqft", "relative_affluence", "pop_catchment"]


def predict() -> Path:
    s = score(site_features(), PRIOR_WEIGHTS)
    out = s.sort_values("rank_location")[PRED_COLUMNS].copy()
    out["location_score"] = out["location_score"].round(3)
    out["rival_booked_shrunk"] = out["rival_booked_shrunk"].round(3)
    out["rival_turf_eq_5km"] = out["rival_turf_eq_5km"].round(1)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    path = PRED_DIR / f"site_predictions_{date.today():%Y-%m-%d}.csv"
    out.to_csv(path, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 12):
        print(out[["rank_location", "rank_volume", "city", "venue", "location_score",
                   "turf_eq", "rival_booked_shrunk", "students_10", "sister_venues_5km"]].to_string(index=False))
    print(f"\nFrozen to {path}")
    return path


# ── Validation against PlayAll's own results ────────────────────────────────

def spearman(a, b) -> float:
    """Rank correlation without scipy (pandas' method='spearman' imports scipy)."""
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    return float(a.rank().corr(b.rank()))


def _spearman(a: pd.Series, b: pd.Series) -> tuple[float, int]:
    m = a.notna() & b.notna()
    return (spearman(a[m], b[m]) if m.sum() >= 4 else np.nan), int(m.sum())


def _ridge_loo(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Leave-one-out predictions of a ridge fit (features already standardised)."""
    n, k = X.shape
    preds = np.empty(n)
    for i in range(n):
        m = np.arange(n) != i
        Xi, yi = X[m], y[m]
        mu = yi.mean()
        w = np.linalg.solve(Xi.T @ Xi + lam * np.eye(k), Xi.T @ (yi - mu))
        preds[i] = mu + X[i] @ w
    return preds


def load_actuals(path: Path | None = None) -> pd.DataFrame:
    """PlayAll outcomes, in either of two forms (both may be present):
      * figures:  revenue_inr + months_in_period (+ booked/available court hours)
      * ratings:  busy_tier and/or overall_tier, 1 (bottom fifth) … 5 (top fifth),
                  for a CEO who will not share figures (ceo_ratings.csv)."""
    path = path or (ACTUALS if ACTUALS.exists() else CEO_RATINGS)
    a = pd.read_csv(path)
    if "site_id" not in a:
        raise SystemExit(f"{path.name} needs a site_id column")
    if {"revenue_inr", "months_in_period"} <= set(a.columns):
        a["monthly_revenue"] = pd.to_numeric(a["revenue_inr"], errors="coerce") / \
            pd.to_numeric(a["months_in_period"], errors="coerce")
    if {"booked_court_hours", "available_court_hours"} <= set(a.columns):
        a["occupancy"] = pd.to_numeric(a["booked_court_hours"], errors="coerce") / \
            pd.to_numeric(a["available_court_hours"], errors="coerce")
    for c in ("busy_tier", "overall_tier"):
        if c in a:
            a[c] = pd.to_numeric(a[c], errors="coerce")
    if "opened_month" in a:
        opened = pd.to_datetime(a["opened_month"], errors="coerce")
        start = pd.to_datetime(a["period_start"], errors="coerce") if "period_start" in a \
            else pd.Timestamp(date.today())
        a["months_open_at_start"] = ((start - opened).dt.days / 30.4).round(1)
    a.attrs["source"] = path.name
    return a


def _first(df: pd.DataFrame, cols: list[str], min_n: int = 8) -> str | None:
    return next((c for c in cols if c in df and df[c].notna().sum() >= min_n), None)


def validate(pred_path: Path | None = None) -> None:
    if not ACTUALS.exists() and not CEO_RATINGS.exists():
        raise SystemExit(f"Fill {ACTUALS.name} (figures) or {CEO_RATINGS.name} (1–5 ratings) in "
                         f"{ACTUALS.parent} first — templates are next to them.")
    if pred_path is None:
        frozen = sorted(PRED_DIR.glob("site_predictions_*.csv"))
        if not frozen:
            raise SystemExit("No frozen predictions — run `predict` first.")
        pred_path = frozen[0]           # the OLDEST freeze = the genuinely blind one
    pred = pd.read_csv(pred_path)
    feats = site_features()
    a = load_actuals()
    keep = [c for c in a.columns if c not in pred.columns or c == "site_id"]
    df = pred.merge(a[keep], on="site_id", how="inner")
    df = df.merge(feats[["site_id", *ALL_WEIGHTS]], on="site_id", how="left")
    if "monthly_revenue" in df:
        df["revenue_per_turf_eq"] = df["monthly_revenue"] / df["turf_eq"]

    mature = df
    if "months_open_at_start" in df:
        young = df["months_open_at_start"] < MIN_MONTHS_OPEN
        if young.any():
            print(f"Excluding {young.sum()} venue(s) open < {MIN_MONTHS_OPEN} months: "
                  + ", ".join(df.loc[young, "venue"]))
        mature = df[~young]

    # Per-court target (tests the location rank) and total target (tests the volume rank)
    loc_t = _first(mature, ["occupancy", "revenue_per_turf_eq", "busy_tier"])
    vol_t = _first(mature, ["monthly_revenue", "overall_tier"])
    if loc_t is None and vol_t is None:
        raise SystemExit("Fewer than 8 venues have an outcome filled in — nothing to validate yet.")

    print(f"Blind predictions: {pred_path.name}   outcomes: {a.attrs['source']}   "
          f"matched venues: {len(df)}   mature: {len(mature)}\n")
    print("1. Did the frozen ranking work? (Spearman; 0 = no better than chance, 1 = perfect)")
    checks = []
    if loc_t:
        checks.append(("location_score", loc_t, f"location score vs {loc_t}"))
    if vol_t:
        checks += [("volume_index", vol_t, f"volume index vs {vol_t}"),
                   ("turf_eq", vol_t, f"  baseline: court count alone vs {vol_t}")]
    for p_col, a_col, label in checks:
        r, n = _spearman(mature[p_col], mature[a_col])
        print(f"   {label:<50} {r:+.2f}  (n={n})")
    if vol_t:
        top_t = mature[vol_t].dropna()
        k = min(10, len(top_t) // 3)
        if k >= 3 and vol_t != "overall_tier":
            top_pred = set(mature.nsmallest(k, "rank_volume")["site_id"])
            top_act = set(mature.nlargest(k, vol_t)["site_id"])
            print(f"   top-{k} by volume index that are also top-{k} actual: {len(top_pred & top_act)}/{k}")
        elif vol_t == "overall_tier":
            best = set(mature.loc[mature[vol_t] >= 4, "site_id"])
            top_pred = set(mature.nsmallest(len(best), "rank_volume")["site_id"]) if best else set()
            print(f"   venues rated 4–5 that the volume rank also put in its top {len(best)}: "
                  f"{len(best & top_pred)}/{len(best)}")
    target = loc_t or vol_t
    print(f"\n2. Which signals track performance? (Spearman with {target})")
    for f in ALL_WEIGHTS:
        r, n = _spearman(mature[f], mature[target])
        prior = ALL_WEIGHTS[f] or 1.0           # new signals: expected positive
        sign_ok = "" if np.isnan(r) or np.sign(r) == np.sign(prior) else "   ← opposite of prior"
        print(f"   {FEATURE_LABELS[f]:<32} {r:+.2f}{sign_ok}")

    print(f"\n3. Calibrated weights (ridge, leave-one-out, target = {target})")
    m = mature.dropna(subset=[target, *ALL_WEIGHTS])
    if len(m) < 12:
        print(f"   Only {len(m)} usable venues — too few to refit 6 weights. Keep the prior weights.")
        return
    X = m[list(ALL_WEIGHTS)].to_numpy(float)
    y = m[target].to_numpy(float)
    if not target.endswith("_tier"):
        y = np.log(y.clip(min=1e-6))        # figures are skewed; tiers are already ranks
    best = None
    for lam in (1.0, 3.0, 10.0, 30.0, 100.0):
        loo = _ridge_loo(X, y, lam)
        r = spearman(loo, y)
        if best is None or r > best[1]:
            best = (lam, r)
    lam, r_loo = best
    w = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ (y - y.mean()))
    prior_r, _ = _spearman(m["location_score"], m[target])
    print(f"   out-of-sample Spearman: refitted {r_loo:+.2f} vs frozen prior {prior_r:+.2f}  (λ={lam})")
    for f, wi in zip(ALL_WEIGHTS, w):
        print(f"   {FEATURE_LABELS[f]:<32} prior {ALL_WEIGHTS[f]:+.2f}   fitted {wi:+.3f}")
    use_fit = r_loo > prior_r + 0.05
    print("   → " + ("refitted weights generalise better; saved for stage 2." if use_fit else
                     "refit does not beat the prior out of sample; keeping prior weights."))
    WEIGHTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    WEIGHTS_OUT.write_text(json.dumps({
        "source": "fitted" if use_fit else "prior",
        "outcomes_file": a.attrs["source"],
        "target": target, "n_venues": int(len(m)), "lambda": lam,
        "loo_spearman_fitted": round(float(r_loo), 3), "spearman_prior": round(float(prior_r), 3),
        "weights": dict(zip(ALL_WEIGHTS, map(float, w))) if use_fit else ALL_WEIGHTS,
        "note": "weights apply to z-scored features from site_model.site_features()",
    }, indent=2))
    print(f"   saved {WEIGHTS_OUT}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "predict"
    if cmd == "predict":
        predict()
    elif cmd == "validate":
        validate(Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        raise SystemExit(__doc__)
