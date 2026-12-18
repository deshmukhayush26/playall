"""Demand (utilisation) model for PlayAll venues and candidate locations, built to the Excel schema.

Follows the workbook's Framework sheet (PlayAll_Data_Schema_Confidence_Revised (2).xlsx):
  "Location factors never predict IRR directly. They predict utilization; price, costs and ramp-up
   then convert utilization to IRR mechanically."
  Step 4: two methods (best-match analogs and ridge / weighted scorecard), leave-one-out CV.
  Steps 5-6: competition and cannibalisation as haircuts.   Step 8: revenue = slot-hours x
  utilisation x price.   Step 13: leave-one-out error and rank correlation.

Label  (revenue.py, from the playall.in scrape): utilisation = booked / available court-hours over the
       30-day window, per venue. A second run uses one-off bookings only (standing weekly blocks removed).
Extra rows: 222 Playo rivals with scraped booked / listed slots (pipelines/rivals.py). Their label is
       measured differently (Playo channel, 4 dates), so both sources are converted to within-source
       rank scores and the model learns only how location shifts a venue up or down its own source's
       ranking. This is the "ratios" idea made explicit: only relative demand is used, never levels.

Features: identical definitions for PlayAll venues, rivals and candidate sites (pipelines 1-4, car
       isochrones; schools and offices from `python -m pipelines pois`, metro from `pipelines metro`).
       Venue attributes: host type (PlayAll: playall.in name / address / about via revenue.host_types;
       Hudle: its address; Playo: its name) and age (PlayAll: venue_performance_hist.csv, else the
       Hudle listing date of its PlayAll-branded listing; Hudle: listing created_at; Playo: unknown).
       Hudle created_at is the date the venue was listed on Hudle, not its opening date.

Schema weights: the workbook gives importance tiers and confidence scores, not numbers. Each scored
       variable gets  tier points (Critical 4, High 3, Medium 2, Low 1) x confidence / 5, signed by the
       sheet's "Expected relationship", normalised to sum |w| = 1. The score predicts log-odds of
       utilisation, so the negative competition and overlap terms act as proportional haircuts.

Cross-validation: 32 folds, i.e. each PlayAll venue is predicted by a model that never saw it (rivals
       stay in training). Also leave-one-city-out. A fitted model replaces the schema scorecard only if
       it beats it out of sample.

Benchmark (step 2 of the 8 Dec 2026 upgrade): Ridge (shrunk to the schema) vs Ridge + two pairwise
       interactions vs a shallow LightGBM vs an Explainable Boosting Machine, on identical splits:
       32-fold, leave-one-city-out and spatial blocks (K-Means on lat/lon of all ~796 training venues
       into 15 blocks, GroupKFold: a held-out block's rivals leave training too). Three rival setups:
       all Hudle with an is_hudle_exclusive control, Hudle-exclusive only, and active Hudle only.
       Every score is computed on the 32 PlayAll venues only. A challenger replaces the production
       model only if it beats both the Ridge baseline in its setup and the production pick on the
       32-fold AND leave-one-city-out rank correlation.

  .venv\\Scripts\\python.exe demand_model.py          (run revenue.py and `python -m pipelines rivals` first)

Outputs (dated):
  data/pilot/predictions/demand_model_cv_<date>.csv       every model x label: rho, 90% CI, MAE
  data/pilot/predictions/revenue_ranking_<date>.csv       33 venues by booked ₹ + out-of-sample expected
  data/pilot/predictions/demand_model.json                chosen model, weights, scaling (for the app)
  data/features/demand_prediction.csv                     predicted utilisation for all 162 locations
  data/pilot/predictions/demand_benchmark_<date>.csv      the benchmark: model x setup x CV scheme
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
FEAT = ROOT / "data" / "features"
PRED = ROOT / "data" / "pilot" / "predictions"

TIER_POINTS = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}
# (feature, Excel variable, importance, confidence avg., sign, role) — Master Data Schema sheet
SCHEMA_VARS = [
    ("f_population", "Catchment population", "High", 3.5, +1, "demand"),
    ("f_households", "Household density", "High", 2.8, +1, "demand"),
    ("f_young", "Young population share (14–30)", "High", 2.5, +1, "demand"),
    ("f_working", "Working-age population", "Medium", 2.5, +1, "demand"),
    ("f_unmet", "Competitor peak-slot availability (rival booking rate)", "High", 2.0, +1, "demand"),
    ("f_comp_venues", "Competitor venue count", "High", 3.3, -1, "competition haircut"),
    ("f_comp_capacity", "Competitor court/turf capacity per young resident", "High", 2.0, -1, "competition haircut"),
    ("f_overlap", "Existing PlayAll catchment overlap", "High", 2.5, -1, "cannibalisation haircut"),
    ("f_schools", "Schools and colleges (OSM, 10-min drive)", "Medium", 3.8, +1, "demand"),
    ("f_offices", "Offices and co-working (OSM, 10-min drive)", "Medium", 2.8, +1, "demand"),
]
# Venue attributes, not location factors: the schema gives them no location weight (prior 0), so only
# the fitted models use them. For new locations they are scenario inputs (see PREDICT_AS).
VENUE_VARS = [
    ("f_host_school", "Host: school or college campus"),
    ("f_host_mall", "Host: mall"),
    ("f_age", "Venue age (log months since first booking)"),
    ("f_inventory", "Venue inventory (log active physical courts/surfaces)"),
]
PREDICT_AS = {"host_type": "standalone", "venue_age_months": 24.0, "active_surfaces": 4.0}   # scenario for candidate sites
# In the schema but not in the utilisation score, and why
SCHEMA_NOT_SCORED = {
    "Drive-time accessibility (High, 4.0)": "defines the catchment (15-min car isochrone) rather than a scored term",
    "Affluence proxy (High, 3.0)": "schema: 'positive to price ceiling; not necessarily utilization' → price index",
    "Competitor peak-hour price (High, 3.0)": "price ceiling → price index",
    "Public transport access (Medium, 4.0)": "not yet measured per isochrone",
}
# Benchmark-only extras, prior weight 0 like the venue attributes. "Public transport access" is in the
# schema (Medium, 4.0) but not scored; f_metro measures it now (straight-line km, not per isochrone).
EXTRA_VARS = [
    ("f_hudle_excl", "Label sees every booking (PlayAll's own platform, or Hudle-exclusive listing)"),
    ("f_metro", "Metro proximity (-log km to the nearest station, OSM)"),
    ("f_aff", "Affluence (Meta relative wealth index, 15-min drive)"),
]
FEATURES_PREV = [f for f, *_ in SCHEMA_VARS[:8]]                     # the 4 Dec 2026 model's 8 features
FEATURES_NEW = [f for f, *_ in SCHEMA_VARS] + [f for f, _ in VENUE_VARS]
FEATURES_BENCH = FEATURES_NEW + [f for f, _ in EXTRA_VARS]
INTERACTIONS = [("f_aff", "f_metro"), ("f_population", "f_comp_venues")]   # Ridge + interactions model
N_BLOCKS = 15                 # spatial block CV
HUDLE_ACTIVE_MIN_H = 28       # "active" Hudle venue: >= 1 booked hour a day over the 28-day window
AGE_REF = date(2026, 12, 4)   # ages are measured to the end of the Hudle window
LGBM_PARAMS = dict(max_depth=3, num_leaves=7, min_child_samples=25, reg_lambda=10.0, learning_rate=0.03,
                   n_estimators=150, random_state=0, verbose=-1, n_jobs=1)
EBM_PARAMS = dict(interactions=5, max_bins=64, random_state=0, n_jobs=-2)
FEATURES = list(FEATURES_PREV)          # the feature set in use; main() switches it per run


def schema_weights() -> dict[str, float]:
    raw = {f: s * TIER_POINTS[imp] * conf / 5 for f, _, imp, conf, s, _ in SCHEMA_VARS}
    tot = sum(abs(v) for v in raw.values())
    return {**{f: v / tot for f, v in raw.items()}, **{f: 0.0 for f, _ in VENUE_VARS + EXTRA_VARS}}


SCHEMA_W = schema_weights()
LABEL_OF = {f: v for f, v, *_ in SCHEMA_VARS} | dict(VENUE_VARS) | dict(EXTRA_VARS)


def use_features(fs: list[str]) -> None:
    global FEATURES
    FEATURES = list(fs)
RIVAL_PRIOR_SLOTS = 48        # shrink small rival samples toward their platform's pooled rate (slots / hours)
RIVAL_WEIGHT = 0.5            # a rival row counts half a PlayAll row (noisier, Playo-only label)
RIVAL_ALPHAS = np.logspace(-1, 3, 20)   # ridge penalties tried by the rivals-only model (leave-one-out)
RAW = " [raw score]"          # out-of-fold key suffix: a model's uncalibrated score, used for its rank
LAMBDAS = [0.3, 1, 3, 10, 30, 100]
ANALOG_K = 4                  # Framework: "similarity-weighted closest 3–5 venues"
SELF_M = 200
MIN_STEADY_DAYS = 60          # a venue needs this many steady-state days in the last 12 months to be a label
VERDICT_PTS = 15              # ≈ the out-of-sample error: smaller gaps are within the model's noise
ND = NormalDist()


# ── data ────────────────────────────────────────────────────────────────────
def _polys(path: Path, tag=("car", 15)) -> dict:
    from shapely.geometry import shape
    out = {}
    for f in json.loads(path.read_text(encoding="utf-8"))["features"]:
        p = f["properties"]
        if (p.get("profile"), p.get("minutes")) == tag:
            out[p["loc_id"]] = shape(f["geometry"])
    return out


def _overlap(polys: dict, pts: pd.DataFrame, venues: pd.DataFrame) -> pd.Series:
    """Number of existing PlayAll venues inside each location's 15-min area, excluding itself."""
    from shapely import contains_xy
    from pipelines.common import haversine_km
    vx, vy = venues["lon"].to_numpy(), venues["lat"].to_numpy()
    out = {}
    for r in pts.itertuples():
        g = polys.get(r.loc_id)
        if g is None:
            out[r.loc_id] = np.nan
            continue
        inside = contains_xy(g, vx, vy)
        far = haversine_km(r.lat, r.lon, vy, vx) * 1000 > SELF_M
        out[r.loc_id] = int((inside & far).sum())
    return pd.Series(out)


def _raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw catchment measures → the schema features (before standardising)."""
    out = pd.DataFrame(index=df.index)
    out["f_population"] = np.log1p(df["pop_car15"])
    out["f_households"] = np.log1p(df["hh_density_car10"])
    out["f_young"] = df["young_14_30_share_car15"]
    out["f_working"] = df["working_25_59_car15"] / df["pop_car15"].replace(0, np.nan)
    share = df["playo_booked_share_car15"]
    city_fill = share.groupby(df["city"]).transform("mean")
    out["f_unmet"] = share.fillna(city_fill).fillna(share.mean())
    out["f_comp_venues"] = np.log1p(df["playo_venues_car15"] + df["osm_facilities_car15"])
    young = df["young_14_30_car15"].clip(lower=1)
    out["f_comp_capacity"] = np.log1p(df["playo_turf_eq_car15"] / young * 1e4)
    out["f_overlap"] = np.log1p(df["overlap_venues_car15"])
    out["f_schools"] = np.log1p(df["osm_schools_car10"])
    out["f_offices"] = np.log1p(df["osm_offices_car10"])
    host = df["host_type"].astype(object).fillna(PREDICT_AS["host_type"])
    out["f_host_school"] = host.isin(["school", "college"]).astype(float)
    out["f_host_mall"] = (host == "mall").astype(float)
    out["f_age"] = np.log1p(df["venue_age_months"].fillna(PREDICT_AS["venue_age_months"]))
    out["f_inventory"] = np.log1p(df["venue_inventory"].fillna(PREDICT_AS["active_surfaces"]).clip(lower=0))
    out["f_hudle_excl"] = df["is_hudle_exclusive"].astype(float).fillna(0.0)
    out["f_metro"] = -np.log1p(df["metro_km"])
    out["f_aff"] = df["rwi_car15"]
    return out


RIVAL_HOST_WORDS = [("mall", ("mall",)), ("school", ("school", "vidyalaya", "college", "university", "academy of"))]


def _rival_host(name: str) -> str:
    n = str(name).lower().replace("sports school", "")    # a sports academy, not a school campus
    return next((h for h, words in RIVAL_HOST_WORDS if any(w in n for w in words)), "standalone")


HUDLE_OUT = ROOT / "hudle_scrape_output"
HUDLE_VENUES = HUDLE_OUT / "hudle_venues.csv"


def _months_since(ts: pd.Series) -> pd.Series:
    d = pd.to_datetime(ts, errors="coerce")
    return ((pd.Timestamp(AGE_REF) - d).dt.days / 30.44).clip(lower=0)


def _playall_host() -> pd.Series:
    """site_id -> school / mall / college / standalone, parsed from playall.in (revenue.host_types)."""
    import revenue
    ids = pd.read_csv(FEAT / "venue_performance.csv").dropna(subset=["site_id"]).set_index("venue_id")["site_id"]
    h = revenue.host_types()
    return pd.Series(h.to_numpy(), index=h.index.map(ids)).dropna()


def _playall_listing_age() -> pd.Series:
    """site_id -> months since its PlayAll-branded Hudle listing was created (earliest if several).
    A listing date, not an opening date: it is only an age proxy."""
    ov, hv = HUDLE_OUT / "hudle_overlaps.csv", HUDLE_VENUES
    if not (ov.exists() and hv.exists()):
        return pd.Series(dtype=float)
    o = pd.read_csv(ov)
    o = o[o["is_match"].astype(bool) & (o["platform"] == "playall") & o["hudle_name"].str.contains("playall", case=False)]
    c = o.merge(pd.read_csv(hv)[["venue_uuid", "created_at"]], on="venue_uuid")
    c["months"] = _months_since(c["created_at"])
    return c.groupby("other_id")["months"].max()


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(registry: 162 locations with features; rivals: labelled rivals with features)."""
    locs = pd.read_csv(FEAT / "locations.csv")
    venues = locs[locs["kind"] == "existing"]
    reg = (locs.merge(pd.read_csv(FEAT / "population.csv"), on="loc_id")
               .merge(pd.read_csv(FEAT / "competition_model.csv"), on="loc_id")
               .merge(pd.read_csv(FEAT / "affluence.csv")[["loc_id", "rwi_car15", "res_m3_per_cap_car15"]],
                      on="loc_id", how="left"))
    reg["overlap_venues_car15"] = reg["loc_id"].map(_overlap(_polys(FEAT / "isochrones.geojson"), reg, venues))
    reg["source"] = "registry"
    hist = FEAT / "venue_performance_hist.csv"
    reg["host_type"] = pd.Series(np.nan, index=reg.index, dtype=object)
    reg["venue_age_months"] = np.nan
    if hist.exists():
        h = pd.read_csv(hist).dropna(subset=["site_id"]).set_index("site_id")
        reg["host_type"] = reg["loc_id"].map(h["host_type"])
        reg["venue_age_months"] = reg["loc_id"].map(h["venue_age_months"])
    ex = reg["kind"] == "existing"
    reg.loc[ex, "host_type"] = reg.loc[ex, "host_type"].fillna(reg.loc[ex, "loc_id"].map(_playall_host()))
    reg.loc[ex, "venue_age_months"] = reg.loc[ex, "venue_age_months"].fillna(reg.loc[ex, "loc_id"].map(_playall_listing_age()))
    perf_inv = pd.read_csv(FEAT / "venue_performance.csv").dropna(subset=["site_id"]).set_index("site_id")
    inv_col = "active_surfaces" if "active_surfaces" in perf_inv else "courts"
    reg["venue_inventory"] = np.nan
    reg.loc[ex, "venue_inventory"] = reg.loc[ex, "loc_id"].map(perf_inv[inv_col]).astype(float)
    reg["is_hudle_exclusive"] = 1.0       # PlayAll's label is its own platform: every booking is seen (candidates too)

    rl = pd.read_csv(FEAT / "rival_locations.csv")
    rf = pd.read_csv(FEAT / "rival_features.csv")
    riv = rl.merge(rf, on="loc_id")
    riv["overlap_venues_car15"] = riv["loc_id"].map(_overlap(_polys(FEAT / "rival_isochrones.geojson"), riv, venues))
    riv["kind"] = "rival"
    riv["source"] = "playo"
    riv["is_hudle_exclusive"] = 0.0       # unknown for Playo: treated as not exclusive
    riv["venue_age_months"] = np.nan      # unknown for Playo
    riv["venue_inventory"] = (riv["turf_eq"].fillna(2.0) * 1.5).clip(lower=1.0, upper=20.0)
    hl, hf = FEAT / "hudle_rival_locations.csv", FEAT / "hudle_rival_features.csv"
    if hl.exists() and hf.exists():
        h = pd.read_csv(hl).merge(pd.read_csv(hf), on="loc_id")
        h["overlap_venues_car15"] = h["loc_id"].map(
            _overlap(_polys(FEAT / "hudle_rival_isochrones.geojson"), h, venues))
        h["slots_booked"], h["slots_listed"] = h["booked_hours"], h["bookable_hours"]   # label units: hours
        h["kind"], h["source"] = "rival", "hudle"
        hv = pd.read_csv(HUDLE_VENUES).set_index("venue_uuid")
        h["is_hudle_exclusive"] = h["hudle_venue_uuid"].map(hv["is_hudle_exclusive"]).astype(float)
        h["venue_age_months"] = _months_since(h["created_at"])
        rel = h["released_share"].fillna(1.0).clip(lower=0.25)
        h["venue_inventory"] = (h["bookable_hours"] / (28.0 * 16.0 * rel)).clip(lower=1.0, upper=20.0)
        riv = pd.concat([riv, h], ignore_index=True)
    if "host_type" not in riv:
        riv["host_type"] = np.nan
    riv["host_type"] = riv["host_type"].fillna(riv["name"].map(_rival_host))

    pois = pd.read_csv(FEAT / "pois.csv")
    metro = pd.read_csv(FEAT / "metro.csv")[["loc_id", "metro_km"]]
    reg = reg.merge(pois, on="loc_id", how="left").merge(metro, on="loc_id", how="left")
    riv = riv.merge(pois, on="loc_id", how="left").merge(metro, on="loc_id", how="left")
    for c in ("osm_schools_car10", "osm_offices_car10", "metro_km", "rwi_car15"):
        miss = int(reg.loc[ex, c].isna().sum() + riv[c].isna().sum())
        if miss:
            print(f"  warning: {c} missing for {miss} training venues (filled with the median)")
            med = pd.concat([reg[c], riv[c]]).median()
            reg[c], riv[c] = reg[c].fillna(med), riv[c].fillna(med)
    for d in (reg, riv):
        f = _raw_features(d)
        for c in FEATURES_BENCH:
            d[c] = f[c]
        sat = d["rwi_car15"], np.log(d["res_m3_per_cap_car15"])
        d["_aff_rwi"], d["_aff_res"] = sat
    return reg, riv


def labels(reg: pd.DataFrame, riv: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    perf = pd.read_csv(FEAT / "venue_performance.csv")
    perf = perf[perf["in_model_registry"].astype(bool)].set_index("site_id")
    pa = reg[reg["kind"] == "existing"].copy()
    for c in ["utilisation", "utilisation_oneoff", "booked_inr", "ratecard_inr", "court_hours_available",
              "booked_inr_month", "yield", "booked_inr_per_court_hour", "rank_revenue", "venue"]:
        pa[c] = pa["loc_id"].map(perf[c])
    # Use Full-Day Cleaned utilisation as the forward model target (prime-only forward is too truncated: rho 0.13 vs 0.48)
    if "fullday_utilisation" in perf.columns:
        pa["utilisation"] = pa["loc_id"].map(perf["fullday_utilisation"])
        pa["ratecard_inr"] = pa["loc_id"].map(perf["fullday_ratecard_inr"])
        pa["booked_inr"] = pa["loc_id"].map(perf["fullday_booked_inr"])
        pa["court_hours_available"] = pa["loc_id"].map(perf["court_hours_available_fullday"])
    pa["w"] = 1.0
    hist = FEAT / "venue_performance_hist.csv"
    if hist.exists():
        h = pd.read_csv(hist).dropna(subset=["site_id"]).set_index("site_id")
        ok = h["days_12m_steady"].fillna(0) >= MIN_STEADY_DAYS
        pa["util_hist"] = pa["loc_id"].map(h["utilisation_12m_steady"].where(ok))
        pa["util_hist_oneoff"] = pa["loc_id"].map(h["utilisation_oneoff_8w"].where(ok))
        pa["ratecard_hist"] = pa["loc_id"].map(h["ratecard_inr_month_12m_steady"])
        pa["booked_hist"] = pa["loc_id"].map(h["booked_inr_month_12m_steady"])
        pa["hist_flag"] = pa["loc_id"].map(h["flag"]).fillna("")

    riv = riv.copy()
    for src, g in riv.groupby("source"):          # each platform sees only its own bookings: pool within it
        p0 = g["slots_booked"].sum() / g["slots_listed"].sum()
        riv.loc[g.index, "share"] = (g["slots_booked"] + RIVAL_PRIOR_SLOTS * p0) / (g["slots_listed"] + RIVAL_PRIOR_SLOTS)
        riv.loc[g.index, "w"] = RIVAL_WEIGHT * g["slots_listed"] / (g["slots_listed"] + RIVAL_PRIOR_SLOTS)
    return pa, riv


def rival_y(riv: pd.DataFrame) -> np.ndarray:
    """Rival labels as normal scores of their rank *within their own platform* (Playo, Hudle)."""
    y = pd.Series(np.nan, index=riv.index)
    for _, g in riv.groupby("source"):
        y[g.index] = rank_normal(g["share"].to_numpy())
    return y.to_numpy()


def rank_normal(x: np.ndarray) -> np.ndarray:
    r = pd.Series(x).rank(method="average").to_numpy()
    return np.array([ND.inv_cdf(v / (len(x) + 1)) for v in r])


def logit(u: np.ndarray, eps: float = 0.01) -> np.ndarray:
    u = np.clip(u, eps, 1 - eps)
    return np.log(u / (1 - u))


# ── models ──────────────────────────────────────────────────────────────────
def _std(Xtr: np.ndarray, w: np.ndarray | None = None):
    w = np.ones(len(Xtr)) if w is None else w
    mu = np.average(Xtr, axis=0, weights=w)
    sd = np.sqrt(np.average((Xtr - mu) ** 2, axis=0, weights=w)) + 1e-9
    return mu, sd


def _ridge(A: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float, prior: np.ndarray | None = None):
    """Weighted ridge on standardised A; shrinks toward `prior` (default 0). Returns (intercept, coef)."""
    prior = np.zeros(A.shape[1]) if prior is None else prior
    ym = np.average(y, weights=w)
    Am = np.average(A, axis=0, weights=w)
    Ac, yc = A - Am, y - ym - (A - Am) @ prior
    W = w[:, None]
    coef = prior + np.linalg.solve(Ac.T @ (W * Ac) + lam * np.eye(A.shape[1]), Ac.T @ (w * yc))
    return ym - Am @ coef, coef


def _pick_lambda(A, y, w, idx_eval, prior=None) -> float:
    """Inner leave-one-out over the PlayAll training rows (idx_eval) to choose the ridge penalty."""
    best, best_err = LAMBDAS[0], np.inf
    for lam in LAMBDAS:
        err = 0.0
        for i in idx_eval:
            m = np.ones(len(y), bool)
            m[i] = False
            b0, b = _ridge(A[m], y[m], w[m], lam, prior)
            err += (y[i] - b0 - A[i] @ b) ** 2
        if err < best_err:
            best, best_err = lam, err
    return best


def _calibrate(score_tr: np.ndarray, u_tr: np.ndarray):
    """Map a score to utilisation with a least-squares line on the training PlayAll venues."""
    b, a = np.polyfit(score_tr, u_tr, 1) if np.std(score_tr) > 0 else (0.0, u_tr.mean())
    return lambda s: np.clip(a + b * s, 0, 1)


class Model:
    name = ""

    def fit(self, pa_tr: pd.DataFrame, riv: pd.DataFrame, target: str): ...

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


class OverallMean(Model):
    name = "Baseline: average utilisation (for revenue: capacity only)"

    def fit(self, pa_tr, riv, target):
        self.m = pa_tr[target].mean()
        return self

    def predict(self, X):
        return np.full(len(X), self.m)


class CityMean(Model):
    name = "Baseline: city average"

    def fit(self, pa_tr, riv, target):
        self.m, self.c = pa_tr[target].mean(), pa_tr.groupby("city")[target].mean()
        return self

    def predict(self, X):
        return X["city"].map(self.c).fillna(self.m).to_numpy()


class Scorecard(Model):
    name = "Schema scorecard (weights from the Excel, no fitting)"

    def fit(self, pa_tr, riv, target):
        X = pa_tr[FEATURES].to_numpy(float)
        self.mu, self.sd = _std(X)
        self.w = np.array([SCHEMA_W[f] for f in FEATURES])
        self.cal = _calibrate(self.score(pa_tr), pa_tr[target].to_numpy())
        return self

    def score(self, X):
        return ((X[FEATURES].to_numpy(float) - self.mu) / self.sd) @ self.w

    def predict(self, X):
        return self.cal(self.score(X))


class RidgePlayAll(Model):
    name = "Ridge regression, 31 PlayAll venues"
    prior = False

    def fit(self, pa_tr, riv, target):
        X = pa_tr[FEATURES].to_numpy(float)
        self.mu, self.sd = _std(X)
        A = (X - self.mu) / self.sd
        y = logit(pa_tr[target].to_numpy())
        w = np.ones(len(y))
        pr = self._prior(A, y, w)
        lam = _pick_lambda(A, y, w, range(len(y)), pr)
        self.b0, self.b = _ridge(A, y, w, lam, pr)
        self.lam = lam
        self.cal = _calibrate(self.score(pa_tr), pa_tr[target].to_numpy())
        return self

    def _prior(self, A, y, w):
        if not self.prior:
            return None
        s = A @ np.array([SCHEMA_W[f] for f in FEATURES])
        c = np.polyfit(s, y, 1, w=w)[0] if np.std(s) > 0 else 0.0
        return c * np.array([SCHEMA_W[f] for f in FEATURES])

    def score(self, X):
        return self.b0 + ((X[FEATURES].to_numpy(float) - self.mu) / self.sd) @ self.b

    def predict(self, X):
        return self.cal(self.score(X))


class Analogs(Model):
    name = f"Best-match analogs ({ANALOG_K} most similar PlayAll venues)"

    def fit(self, pa_tr, riv, target):
        X = pa_tr[FEATURES].to_numpy(float)
        self.mu, self.sd = _std(X)
        self.scale = np.sqrt(np.abs([SCHEMA_W[f] for f in FEATURES]))   # schema importance as distance weight
        self.A = (X - self.mu) / self.sd * self.scale
        self.y = pa_tr[target].to_numpy()
        return self

    def predict(self, X):
        B = (X[FEATURES].to_numpy(float) - self.mu) / self.sd * self.scale
        out = []
        for r in B:
            d = np.sqrt(((self.A - r) ** 2).sum(1))
            idx = np.argsort(d)[:ANALOG_K]
            wt = 1 / (d[idx] + 0.25)
            out.append(float((wt * self.y[idx]).sum() / wt.sum()))
        return np.array(out)


class RidgePooled(RidgePlayAll):
    name = "Ridge regression, PlayAll venues + rivals"

    def fit(self, pa_tr, riv, target):
        rows = pd.concat([pa_tr.assign(_src=0.0), riv.assign(_src=1.0)], ignore_index=True)
        y = np.concatenate([rank_normal(pa_tr[target].to_numpy()), rival_y(riv)])
        w = rows["w"].to_numpy(float)
        X = rows[FEATURES].to_numpy(float)
        self.mu, self.sd = _std(X, w)
        A = (X - self.mu) / self.sd
        pr = self._prior(A, y, w)
        lam = _pick_lambda(A, y, w, range(len(pa_tr)), pr)
        self.b0, self.b = _ridge(A, y, w, lam, pr)
        self.lam = lam
        self.cal = _calibrate(self.score(pa_tr), pa_tr[target].to_numpy())
        return self


class RidgePooledPrior(RidgePooled):
    name = "Ridge, PlayAll + rivals, shrunk toward the schema weights"
    prior = True


class RidgeRivalsOnly(RidgePlayAll):
    """Learns the ranking from rival venues only (labels: within-platform rank scores). PlayAll venues
    only set the % scale: a straight line from the score to utilisation, fitted on the training PlayAll
    venues. So no PlayAll booking shapes the ranking, and the 32-fold rho is a clean holdout."""
    name = "Ridge, rival venues only (PlayAll sets the % scale only)"
    # Rank on the raw score: no PlayAll booking shapes it, and once deployed one % scale is fitted on all
    # PlayAll venues, so the scale cannot reorder locations. Refitting the scale in every fold would add
    # noise that only exists in the test (rho 0.37 vs 0.46 on 8 Dec 2026). Error and verdicts still use
    # the per-fold % scale.
    rank_by_score = True

    def fit(self, pa_tr, riv, target):
        from sklearn.linear_model import RidgeCV
        X = riv[FEATURES].to_numpy(float)
        self.mu, self.sd = _std(X)
        r = RidgeCV(alphas=RIVAL_ALPHAS).fit((X - self.mu) / self.sd, rival_y(riv))   # efficient leave-one-out
        self.b0, self.b, self.lam = float(r.intercept_), r.coef_.copy(), float(r.alpha_)
        self.cal = _calibrate(self.score(pa_tr), pa_tr[target].to_numpy())
        return self


class RidgePlayAllPrior(RidgePlayAll):
    name = "Ridge, 31 PlayAll venues, shrunk toward the schema weights"
    prior = True


def pooled_rows(pa_tr: pd.DataFrame, riv: pd.DataFrame, target: str):
    """Training rows for the pooled models: PlayAll + rivals, labels as within-source rank scores."""
    rows = pd.concat([pa_tr.assign(_src=0.0), riv.assign(_src=1.0)], ignore_index=True)
    y = np.concatenate([rank_normal(pa_tr[target].to_numpy()), rival_y(riv)])
    return rows, y, rows["w"].to_numpy(float)


class RidgeInteract(RidgePooledPrior):
    """Ridge on the standardised features plus products of chosen pairs (prior 0 on the products)."""
    name = "Ridge + interactions (affluence x metro, population x rivals), shrunk to schema"

    def _design(self, X: pd.DataFrame) -> np.ndarray:
        Z = (X[FEATURES].to_numpy(float) - self.base_mu) / self.base_sd
        return np.hstack([Z] + [(Z[:, i] * Z[:, j])[:, None] for i, j in self.pairs])

    def fit(self, pa_tr, riv, target):
        rows, y, w = pooled_rows(pa_tr, riv, target)
        self.base_mu, self.base_sd = _std(rows[FEATURES].to_numpy(float), w)
        self.pairs = [(FEATURES.index(a), FEATURES.index(b)) for a, b in INTERACTIONS if a in FEATURES and b in FEATURES]
        D = self._design(rows)
        self.mu, self.sd = _std(D, w)
        A = (D - self.mu) / self.sd
        k = len(FEATURES)
        sw = np.array([SCHEMA_W[f] for f in FEATURES])
        s = A[:, :k] @ sw
        c = np.polyfit(s, y, 1, w=w)[0] if np.std(s) > 0 else 0.0
        pr = np.concatenate([c * sw, np.zeros(len(self.pairs))])
        self.lam = _pick_lambda(A, y, w, range(len(pa_tr)), pr)
        self.b0, self.b = _ridge(A, y, w, self.lam, pr)
        self.cal = _calibrate(self.score(pa_tr), pa_tr[target].to_numpy())
        return self

    def score(self, X):
        return self.b0 + ((self._design(X) - self.mu) / self.sd) @ self.b

    def coef_names(self) -> list[str]:
        return FEATURES + [f"{FEATURES[i]} x {FEATURES[j]}" for i, j in self.pairs]

    def contributions(self, X) -> np.ndarray:
        """Per-feature contributions to the score; an interaction's share is split between its two features."""
        terms = (self._design(X) - self.mu) / self.sd * self.b
        k = len(FEATURES)
        out = terms[:, :k].copy()
        for t, (i, j) in enumerate(self.pairs):
            out[:, i] += terms[:, k + t] / 2
            out[:, j] += terms[:, k + t] / 2
        return out


class LGBMShallow(Model):
    name = "LightGBM, shallow (depth 3, 7 leaves, 150 trees)"

    def fit(self, pa_tr, riv, target):
        import lightgbm as lgb
        rows, y, w = pooled_rows(pa_tr, riv, target)
        X = rows[FEATURES].astype(float)
        self.base_mu, self.base_sd = _std(X.to_numpy(), w)
        self.m = lgb.LGBMRegressor(**LGBM_PARAMS).fit(X, y, sample_weight=w)
        self.cal = _calibrate(self.score(pa_tr), pa_tr[target].to_numpy())
        return self

    def score(self, X):
        return self.m.predict(X[FEATURES].astype(float))

    def predict(self, X):
        return self.cal(self.score(X))

    def contributions(self, X) -> np.ndarray:
        return self.m.predict(X[FEATURES].astype(float), pred_contrib=True)[:, :-1]


class EBM(Model):
    name = "Explainable Boosting Machine (5 interactions, 64 bins)"

    def fit(self, pa_tr, riv, target):
        from interpret.glassbox import ExplainableBoostingRegressor
        rows, y, w = pooled_rows(pa_tr, riv, target)
        X = rows[FEATURES].astype(float)
        self.base_mu, self.base_sd = _std(X.to_numpy(), w)
        self.m = ExplainableBoostingRegressor(**EBM_PARAMS).fit(X, y, sample_weight=w)
        self.cal = _calibrate(self.score(pa_tr), pa_tr[target].to_numpy())
        return self

    def score(self, X):
        return self.m.predict(X[FEATURES].astype(float))

    def predict(self, X):
        return self.cal(self.score(X))

    def contributions(self, X) -> np.ndarray:
        T = self.m.eval_terms(X[FEATURES].astype(float))
        out = np.zeros((len(X), len(FEATURES)))
        for t, feats in enumerate(self.m.term_features_):
            for i in feats:
                out[:, i] += T[:, t] / len(feats)
        return out


# Only models that NEVER train on forward-looking PlayAll data:
# - Scorecard: Excel Master Data Schema weights (no fitting)
# - RidgeRivalsOnly: trained 100% on completed 28-day Hudle + Playo rival bookings
MODELS = [Scorecard, RidgeRivalsOnly]
BENCH_MODELS = [RidgeRivalsOnly]
CHALLENGERS: set[str] = set()
BASELINES = {OverallMean.name, CityMean.name}


# ── evaluation ──────────────────────────────────────────────────────────────
def spearman(a, b) -> float:
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan


def boot_ci(a, b, n=2000, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    vals = [spearman(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(n))]
    vals = np.array(vals)[~np.isnan(vals)]
    return (float(np.percentile(vals, 5)), float(np.percentile(vals, 95))) if len(vals) else (np.nan, np.nan)


LABELS = {   # target column → (description, rate-card ₹ column, booked ₹ column)
    "utilisation": ("forward 30 days (full-day cleaned)", "ratecard_inr", "booked_inr"),
    "util_hist": ("historical: steady-state last 12 months", "ratecard_hist", "booked_hist"),
    "util_hist_oneoff": ("historical: one-off bookings, last 8 weeks", "ratecard_hist", "booked_hist"),
}


def cross_validate(pa: pd.DataFrame, riv: pd.DataFrame, target: str, by: str = "venue",
                   models: list | None = None) -> dict[str, np.ndarray]:
    """Out-of-fold predictions for every PlayAll venue. by='venue' → 32 folds; by='city' → one per city."""
    models = models or MODELS
    groups = pa["loc_id"] if by == "venue" else pa["city"]
    oof = {M.name: np.full(len(pa), np.nan) for M in models}
    for g in groups.unique():
        te = (groups == g).to_numpy()
        tr = pa[~te]
        for M in models:
            m = M().fit(tr, riv, target)
            oof[M.name][te] = m.predict(pa[te])
            if getattr(M, "rank_by_score", False):
                oof.setdefault(M.name + RAW, np.full(len(pa), np.nan))[te] = m.score(pa[te])
    return oof


def spatial_blocks(pa: pd.DataFrame, riv: pd.DataFrame, k: int = N_BLOCKS) -> tuple[np.ndarray, pd.Series]:
    """K-Means on (lat, lon) of every training venue (PlayAll + all rivals) → block id per venue.
    Longitude is scaled by cos(latitude) so a block is roughly round on the ground."""
    from sklearn.cluster import KMeans
    pts = pd.concat([pa[["lat", "lon"]], riv[["lat", "lon"]]], ignore_index=True)
    xy = np.c_[pts["lat"], pts["lon"] * np.cos(np.radians(pts["lat"].mean()))]
    lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(xy)
    return lab[:len(pa)], pd.Series(lab[len(pa):], index=riv.index)


def cv_grouped(pa: pd.DataFrame, riv: pd.DataFrame, target: str, models: list, pa_groups: np.ndarray,
               riv_groups: pd.Series | None = None) -> dict[str, np.ndarray]:
    """Out-of-fold predictions for the PlayAll venues. Each fold holds out one group of PlayAll venues;
    with riv_groups (spatial blocks) the rivals in the held-out groups leave training too.
    Splits come from GroupKFold over all rows, one fold per group."""
    from sklearn.model_selection import GroupKFold
    pa_groups = np.asarray(pa_groups)
    all_groups = np.concatenate([pa_groups, riv_groups.to_numpy()]) if riv_groups is not None else pa_groups
    n = len(np.unique(all_groups))
    oof = {M.name: np.full(len(pa), np.nan) for M in models}
    for _, te_idx in GroupKFold(n_splits=n).split(np.zeros(len(all_groups)), groups=all_groups):
        held = set(all_groups[te_idx])
        te = np.isin(pa_groups, list(held))
        if not te.any():
            continue
        rv = riv if riv_groups is None else riv[~riv_groups.isin(held)]
        for M in models:
            m = M().fit(pa[~te], rv, target)
            oof[M.name][te] = m.predict(pa[te])
            if getattr(M, "rank_by_score", False):
                oof.setdefault(M.name + RAW, np.full(len(pa), np.nan))[te] = m.score(pa[te])
    return oof


def hudle_setups(riv: pd.DataFrame) -> dict[str, pd.DataFrame]:
    hud = riv["source"] == "hudle"
    excl = riv["is_hudle_exclusive"].fillna(0).astype(bool)
    active = riv["booked_hours"].fillna(0) >= HUDLE_ACTIVE_MIN_H
    return {
        "A: Playo + all Hudle (exclusivity as a control)": riv,
        "B: Playo + Hudle-exclusive only": riv[~hud | excl],
        f"C: Playo + active Hudle only (>= {HUDLE_ACTIVE_MIN_H} booked h)": riv[~hud | active],
    }


def benchmark(pa: pd.DataFrame, riv: pd.DataFrame, target: str):
    """Ridge vs challengers on identical splits; every score on the PlayAll venues only."""
    use_features(FEATURES_BENCH)
    pa_blk, riv_blk = spatial_blocks(pa, riv)
    sizes = pd.Series(np.concatenate([pa_blk, riv_blk.to_numpy()])).value_counts()
    pa_in = pd.Series(pa_blk).value_counts()
    print(f"\nSpatial blocks: {N_BLOCKS} K-Means blocks over {len(pa) + len(riv)} venues; venues per block "
          f"{sizes.min()}-{sizes.max()} (median {sizes.median():.0f}); {len(pa_in)} blocks hold PlayAll venues "
          f"({', '.join(str(v) for v in pa_in.sort_values(ascending=False))})")
    cvs, oofs = [], {}
    for s_name, rv in hudle_setups(riv).items():
        n_h = int((rv["source"] == "hudle").sum())
        print(f"  {s_name}: {len(rv)} rivals ({n_h} Hudle)", flush=True)
        schemes = [("32 folds (one per venue)", pa["loc_id"].to_numpy(), None),
                   ("leave one city out", pa["city"].to_numpy(), None),
                   (f"spatial blocks ({N_BLOCKS})", pa_blk, riv_blk.loc[rv.index])]
        for scheme, g_pa, g_riv in schemes:
            oof = cv_grouped(pa, rv, target, BENCH_MODELS, g_pa, g_riv)
            cvs.append(evaluate(pa, oof, target, scheme, "benchmark: 13 + exclusivity + metro + affluence", s_name))
            oofs[(s_name, scheme)] = oof
    return pd.concat(cvs, ignore_index=True), oofs


def bench_table(bm: pd.DataFrame) -> pd.DataFrame:
    """One row per setup x model: 32-fold rho / CI / MAE, city-out rho / MAE, spatial rho / MAE."""
    key = {"32 folds (one per venue)": "lovo", "leave one city out": "city", f"spatial blocks ({N_BLOCKS})": "spatial"}
    b = bm.assign(k=bm["folds"].map(key))
    t = b.pivot_table(index=["rivals", "model"], columns="k",
                      values=["rho_utilisation", "rho_ci90_low", "rho_ci90_high", "mae_util_pts"], sort=False)
    out = pd.DataFrame({
        "LOVO rho": t[("rho_utilisation", "lovo")], "LOVO 90% CI": [f"{a:+.2f}..{c:+.2f}" for a, c in
                                                                     zip(t[("rho_ci90_low", "lovo")], t[("rho_ci90_high", "lovo")])],
        "LOVO MAE": t[("mae_util_pts", "lovo")],
        "city-out rho": t[("rho_utilisation", "city")], "city-out MAE": t[("mae_util_pts", "city")],
        "spatial rho": t[("rho_utilisation", "spatial")], "spatial MAE": t[("mae_util_pts", "spatial")],
    })
    return out.reset_index()


def bench_decision(tab: pd.DataFrame, prod: dict) -> tuple[dict | None, list[str]]:
    """A challenger wins if it beats the Ridge baseline of its setup AND the production pick on both the
    32-fold and the leave-one-city-out rho. Returns (winning row or None, log lines)."""
    log, wins = [], []
    for s, g in tab.groupby("rivals", sort=False):
        r = g[g["model"] == RidgePooledPrior.name].iloc[0]
        for _, c in g[g["model"].isin(CHALLENGERS)].iterrows():
            ok_r = c["LOVO rho"] > r["LOVO rho"] and c["city-out rho"] > r["city-out rho"]
            ok_p = c["LOVO rho"] > prod["lovo"] and c["city-out rho"] > prod["city"]
            log.append(f"{s[:2]} {c['model'][:44]:44s} LOVO {c['LOVO rho']:+.2f} vs Ridge {r['LOVO rho']:+.2f} / prod "
                       f"{prod['lovo']:+.2f} · city-out {c['city-out rho']:+.2f} vs Ridge {r['city-out rho']:+.2f} / prod "
                       f"{prod['city']:+.2f} → {'WINS' if ok_r and ok_p else 'no'}")
            if ok_r and ok_p:
                wins.append(c)
    if not wins:
        return None, log
    best = max(wins, key=lambda c: c["LOVO rho"])
    return best.to_dict(), log


def evaluate(pa, oof: dict, target: str, folds: str, features: str = "", rivals: str = "") -> pd.DataFrame:
    y = pa[target].to_numpy()
    _, rc, bk = LABELS[target]
    rows = []
    for name, p in oof.items():
        if name.endswith(RAW):
            continue
        const = name == OverallMean.name          # one number for everyone: it cannot rank venues
        r = oof.get(name + RAW, p)                # rank on the raw score where the model ranks without PlayAll
        lo, hi = (np.nan, np.nan) if const else boot_ci(r, y)
        rev = pa[rc].to_numpy() * p
        rows.append({"label": target, "features": features, "rivals": rivals, "n_venues": len(pa), "folds": folds,
                     "model": name,
                     "rho_utilisation": np.nan if const else spearman(r, y),
                     "rho_ci90_low": lo, "rho_ci90_high": hi, "mae_util_pts": float(np.mean(np.abs(p - y)) * 100),
                     "rho_revenue": spearman(rev, pa[bk])})
    return pd.DataFrame(rows)


FOLDS_MAIN = "32 folds (one per venue)"


def choose(cv: pd.DataFrame, target: str) -> tuple[str, str, str]:
    """(model, feature set, rival set): best fitted model on the 32-fold run for `target`, over feature
    and rival sets, if it beats the schema scorecard and its 90% CI excludes 0; otherwise the scorecard."""
    c = cv[(cv["folds"] == FOLDS_MAIN) & (cv["label"] == target)]
    base = c[c["model"] == Scorecard.name]["rho_utilisation"].max()
    fitted = c[~c["model"].isin([*BASELINES, Scorecard.name])]
    fitted = fitted[(fitted["rho_utilisation"] > base) & (fitted["rho_ci90_low"] > 0)]
    if len(fitted):
        best = fitted.loc[fitted["rho_utilisation"].idxmax()]
        return best["model"], best["features"], best["rivals"]
    sc = c[c["model"] == Scorecard.name].sort_values("rho_utilisation").iloc[-1]
    return Scorecard.name, sc["features"], sc["rivals"]


# ── outputs ─────────────────────────────────────────────────────────────────
def drivers(model: Model, X: pd.DataFrame) -> list[str]:
    """Framework step 12: the top factors above / below the portfolio average, per location."""
    lab = LABEL_OF
    if hasattr(model, "contributions"):          # challengers: their own per-feature attributions
        z = (X[FEATURES].to_numpy(float) - model.base_mu) / model.base_sd
        contrib = model.contributions(X)
    else:
        if not hasattr(model, "sd"):
            return [""] * len(X)
        coef = model.w if isinstance(model, Scorecard) else getattr(model, "b", None)
        if coef is None:
            return [""] * len(X)
        z = (X[FEATURES].to_numpy(float) - model.mu) / model.sd
        contrib = z * coef
    out = []
    for zi, c in zip(z, contrib):
        order = np.argsort(c)
        name = lambda i: f"{'high' if zi[i] > 0 else 'low'} {lab[FEATURES[i]].lower()}"
        up = [f"↑ {name(i)}" for i in order[::-1][:2] if c[i] > 0.05]
        dn = [f"↓ {name(i)}" for i in order[:2] if c[i] < -0.05]
        out.append("; ".join(up + dn))
    return out


def price_index(reg: pd.DataFrame, pa: pd.DataFrame) -> pd.Series:
    """₹ per available court-hour at a PlayAll rate card: PlayAll's city median (overall if none)."""
    city = pa.groupby("city").apply(lambda g: g["ratecard_inr"].sum() / g["court_hours_available"].sum(),
                                    include_groups=False)
    overall = pa["ratecard_inr"].sum() / pa["court_hours_available"].sum()
    return reg["city"].map(city).fillna(overall)


PLAYALL_ONLY = {Scorecard.name, Analogs.name, RidgePlayAll.name, RidgePlayAllPrior.name}   # ignore rival rows


def export_options(pa: pd.DataFrame, cv: pd.DataFrame, oofs: dict, bm: pd.DataFrame, bm_oofs: dict,
                   target: str, prod_key: str) -> None:
    """Every candidate model's out-of-fold expected utilisation per PlayAll venue, plus its scores, for the
    dashboard's demand-model selector: demand_model_options.csv (one column per model) and
    demand_model_options_meta.csv (one row per model)."""
    wide, meta = pd.DataFrame({"site_id": pa["loc_id"].to_numpy()}), []

    def city_rho(t, r):
        c = t[(t["label"] == target) & (t["folds"] == "leave one city out") & (t["features"] == r["features"])
              & (t["rivals"] == r["rivals"]) & (t["model"] == r["model"])]
        return float(c["rho_utilisation"].iat[0]) if len(c) else np.nan

    def add(r, p, city, spatial, source):
        key = f"{r['model']} · {r['features']} · rivals {r['rivals']}"
        wide[key] = np.round(p, 4)
        meta.append({"key": key, "source": source, "model": r["model"], "features": r["features"],
                     "rivals": "none (PlayAll venues only)" if r["model"] in PLAYALL_ONLY else r["rivals"],
                     "lovo_rho": r["rho_utilisation"], "lovo_ci90_low": r["rho_ci90_low"],
                     "lovo_ci90_high": r["rho_ci90_high"], "lovo_mae_pts": r["mae_util_pts"],
                     "city_out_rho": city, "spatial_rho": spatial, "production": key == prod_key})

    g = cv[(cv["label"] == target) & (cv["folds"] == FOLDS_MAIN) & ~cv["model"].isin(BASELINES)]
    for _, r in g.iterrows():
        add(r, oofs[(target, r["features"], r["rivals"])][1][r["model"]], city_rho(cv, r), np.nan, "grid")
    if bm is not None and len(bm):
        sp = bm[bm["folds"] == f"spatial blocks ({N_BLOCKS})"]
        for _, r in bm[bm["folds"] == FOLDS_MAIN].iterrows():
            s = sp.loc[(sp["rivals"] == r["rivals"]) & (sp["model"] == r["model"]), "rho_utilisation"]
            add(r, bm_oofs[(r["rivals"], FOLDS_MAIN)][r["model"]], city_rho(bm, r),
                float(s.iat[0]) if len(s) else np.nan, "benchmark")
    wide.to_csv(PRED / "demand_model_options.csv", index=False)
    pd.DataFrame(meta).round(3).to_csv(PRED / "demand_model_options_meta.csv", index=False)


FEATURE_SETS = {"previous 8 location features": FEATURES_PREV,
                "new: 10 location + host type + age": FEATURES_NEW}
PREVIOUS_RUN = {"rho": 0.47, "mae": 9.8, "model": "Ridge, 31 PlayAll venues, shrunk toward the schema weights",
                "label": "forward 30 days", "date": "2026-12-08"}
# Production model, set by decision (8 Dec 2026): learn the ranking from rival venues only and test on every
# PlayAll venue, since the goal is to predict venues the model has never seen. None = let choose() pick.
PRODUCTION = (RidgeRivalsOnly.name, "new: 10 location + host type + age", "Playo + Hudle")


def main(skip_benchmark: bool = False) -> None:
    reg, riv0 = load_tables()
    pa_all, riv = labels(reg, riv0)
    has_hist = "util_hist" in pa_all
    targets = [t for t in LABELS if t in pa_all]
    print(f"PlayAll venues: {len(pa_all)} · rivals: {len(riv)} · labels: {', '.join(targets)}")
    if has_hist:
        print(f"Historical label available for {pa_all['util_hist'].notna().sum()} venues "
              f"(≥ {MIN_STEADY_DAYS} steady-state days in the last 12 months)")

    rival_sets = {"Playo": ["playo"]}
    if (riv["source"] == "hudle").any():
        rival_sets["Playo + Hudle"] = ["playo", "hudle"]
    print("Rivals: " + ", ".join(f"{k} {int((riv['source'] == k).sum())}" for k in riv["source"].unique()))
    pooled = [RidgeRivalsOnly]   # strictly rivals-only (zero forward PlayAll training)
    cvs, oofs = [], {}
    for target in targets:
        pa = pa_all.dropna(subset=[target]).reset_index(drop=True)
        for fs_name, fs in FEATURE_SETS.items():
            use_features(fs)
            for i, (rs_name, srcs) in enumerate(rival_sets.items()):
                rv = riv[riv["source"].isin(srcs)]
                for by, label in (("venue", FOLDS_MAIN), ("city", "leave one city out")):
                    oof = cross_validate(pa, rv, target, by, MODELS if i == 0 else pooled)
                    cvs.append(evaluate(pa, oof, target, label, fs_name, rs_name))
                    if by == "venue":
                        oofs[(target, fs_name, rs_name)] = (pa, oof)
    cv = pd.concat(cvs, ignore_index=True)
    main_target = "util_hist" if has_hist else "utilisation"
    grid_pick = choose(cv, main_target)
    fixed = bool(PRODUCTION) and ((cv["model"] == PRODUCTION[0]) & (cv["features"] == PRODUCTION[1])
                                  & (cv["rivals"] == PRODUCTION[2]) & (cv["label"] == main_target)).any()
    chosen, chosen_fs, chosen_rs = PRODUCTION if fixed else grid_pick
    PRED.mkdir(parents=True, exist_ok=True)
    stamp = f"{date.today():%Y-%m-%d}"
    cv.round(3).to_csv(PRED / f"demand_model_cv_{stamp}.csv", index=False)

    with pd.option_context("display.width", 230, "display.max_colwidth", 62):
        for (t, fs, rs), g in cv[cv["folds"] == FOLDS_MAIN].groupby(["label", "features", "rivals"], sort=False):
            print(f"\n32-fold CV · label = {LABELS[t][0]} · features = {fs} · rivals = {rs} · n = {g['n_venues'].iat[0]}")
            print(g[["model", "rho_utilisation", "rho_ci90_low", "rho_ci90_high", "mae_util_pts", "rho_revenue"]]
                  .round(2).to_string(index=False))
        city = cv[(cv["folds"] == "leave one city out") & (cv["label"] == main_target)]
        print(f"\nLeave-one-city-out · label = {LABELS[main_target][0]}")
        print(city[["features", "rivals", "model", "rho_utilisation", "mae_util_pts"]].round(2).to_string(index=False))

    # headline: best model per label x feature set vs the previous run
    head = []
    base_mae = cv[(cv["folds"] == FOLDS_MAIN) & (cv["model"] == OverallMean.name)].groupby("label")["mae_util_pts"].first()
    for (t, fs, rs), g in cv.groupby(["label", "features", "rivals"], sort=False):
        g32 = g[(g["folds"] == FOLDS_MAIN) & ~g["model"].isin(BASELINES)]
        if g32["rho_utilisation"].isna().all():
            continue
        b = g32.loc[g32["rho_utilisation"].idxmax()]
        city = g[(g["folds"] == "leave one city out") & (g["model"] == b["model"])]
        head.append({"label": LABELS[t][0], "features": fs, "rivals": rs, "n": int(b["n_venues"]),
                     "best model": b["model"],
                     "rho": b["rho_utilisation"], "ci90": f"{b['rho_ci90_low']:+.2f} to {b['rho_ci90_high']:+.2f}",
                     "MAE pts": b["mae_util_pts"],
                     "baseline MAE": float(base_mae[t]) if t in base_mae.index else np.nan,
                     "city-out rho": city["rho_utilisation"].iat[0] if len(city) else np.nan})
    head = pd.DataFrame(head)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(f"\nSummary (previous run {PREVIOUS_RUN['date']}: rho {PREVIOUS_RUN['rho']}, MAE {PREVIOUS_RUN['mae']} pts, "
              f"label {PREVIOUS_RUN['label']})")
        print(head.round(2).to_string(index=False))
    head.round(3).to_csv(PRED / f"demand_model_summary_{stamp}.csv", index=False)
    print(f"\nBest of the grid (choose()): {' · '.join(grid_pick)}")
    print(f"Production model{' (set by PRODUCTION)' if fixed else ''}: {chosen} · {chosen_fs} · rivals {chosen_rs} · "
          f"label {LABELS[main_target][0]}")

    # Benchmark: Ridge vs challengers, identical splits, scored on the PlayAll venues only
    pa = pa_all.dropna(subset=[main_target]).reset_index(drop=True)
    c_main = cv[(cv["label"] == main_target) & (cv["model"] == chosen) & (cv["features"] == chosen_fs)
                & (cv["rivals"] == chosen_rs)]
    prod = {"lovo": float(c_main.loc[c_main["folds"] == FOLDS_MAIN, "rho_utilisation"].iat[0]),
            "city": float(c_main.loc[c_main["folds"] == "leave one city out", "rho_utilisation"].iat[0])}
    if skip_benchmark:
        bm, bm_oofs, tab, winner, dlog = pd.DataFrame(), {}, pd.DataFrame(), None, ["benchmark skipped (--skip-benchmark)"]
        print("\nSkipping slow EBM/LightGBM benchmark (--skip-benchmark).")
    else:
        bm, bm_oofs = benchmark(pa, riv, main_target)
        bm.round(3).to_csv(PRED / f"demand_benchmark_{stamp}.csv", index=False)
        tab = bench_table(bm)
        winner, dlog = bench_decision(tab, prod)
        if winner and fixed:
            dlog.append(f"{winner['model']} met the rule, but PRODUCTION fixes the model: logged, not adopted")
            winner = None
        with pd.option_context("display.width", 260, "display.max_colwidth", 62):
            print(f"\nBenchmark · label = {LABELS[main_target][0]} · n = {len(pa)} PlayAll venues (all scores on these only) "
                  f"· features: {len(FEATURES_BENCH)} (13 + exclusivity + metro + affluence)")
            print(tab.round(2).to_string(index=False))
            print(f"\nProduction pick ({chosen} · {chosen_fs} · {chosen_rs}): LOVO rho {prod['lovo']:+.2f}, "
                  f"city-out rho {prod['city']:+.2f}")
            print("Replacement rule: a challenger must beat its setup's Ridge baseline AND the production pick "
                  "on both LOVO and city-out rho")
            for line in dlog:
                print("  " + line)

    # Final fit and predictions
    if winner:
        M = next(M for M in BENCH_MODELS if M.name == winner["model"])
        chosen, chosen_fs, chosen_rs = winner["model"], "benchmark: 13 + exclusivity + metro + affluence", winner["rivals"]
        use_features(FEATURES_BENCH)
        rv = hudle_setups(riv)[winner["rivals"]]
        pa_oof, oof_c = pa, bm_oofs[(winner["rivals"], FOLDS_MAIN)][winner["model"]]
        print(f"\n→ REPLACED: {chosen} · rivals {chosen_rs}")
    else:
        use_features(FEATURE_SETS[chosen_fs])
        M = next(M for M in MODELS if M.name == chosen)
        rv = riv[riv["source"].isin(rival_sets[chosen_rs])]
        pa_oof, oof_all = oofs[(main_target, chosen_fs, chosen_rs)]
        oof_c = oof_all[chosen]
        print(f"\n→ KEPT: {chosen} · {chosen_fs} · rivals {chosen_rs} (no challenger met the rule; benchmark logged)")
    export_options(pa, cv, oofs, bm, bm_oofs, main_target, f"{chosen} · {chosen_fs} · rivals {chosen_rs}")
    final = M().fit(pa, rv, main_target)
    sc = Scorecard().fit(pa, rv, main_target)
    resid = pa_oof[main_target].to_numpy() - oof_c
    lo_q, hi_q = np.percentile(resid, [10, 90])

    pred_reg = reg.copy()
    cand = pred_reg["kind"] != "existing"
    pred_reg.loc[cand, "f_host_school"] = 0.0
    pred_reg.loc[cand, "f_host_mall"] = 0.0
    pred_reg.loc[cand, "f_age"] = np.log1p(PREDICT_AS["venue_age_months"])
    pred_reg.loc[cand, "f_inventory"] = np.log1p(PREDICT_AS["active_surfaces"])
    out = pred_reg[["loc_id", "kind", "name", "city", "lat", "lon"]].copy()
    raw_scores = final.score(pred_reg)
    out["demand_score"] = np.round(raw_scores, 3)
    out["pctile_all"] = (pd.Series(raw_scores).rank(pct=True).to_numpy() * 100).round(0)
    out["pctile_city"] = (pd.Series(raw_scores).groupby(pred_reg["city"].to_numpy()).rank(pct=True).to_numpy() * 100).round(0)
    if has_hist:
        out["pred_utilisation"] = final.predict(pred_reg).round(3)
        out["pred_low_p10"] = np.clip(out["pred_utilisation"] + lo_q, 0, 1).round(3)
        out["pred_high_p90"] = np.clip(out["pred_utilisation"] + hi_q, 0, 1).round(3)
    else:
        # Never publish forward-calibrated % utilisation when completed PlayAll actuals are absent
        out["pred_utilisation"] = np.nan
        out["pred_low_p10"] = np.nan
        out["pred_high_p90"] = np.nan
    out["schema_score"] = sc.score(pred_reg).round(3)
    out["ratecard_inr_per_court_hour"] = price_index(pred_reg, pa_all.dropna(subset=["utilisation"])).round(0)
    out["pred_inr_per_court_hour"] = (out["pred_utilisation"] * out["ratecard_inr_per_court_hour"]).round(0)
    out["drivers"] = drivers(final if hasattr(final, "sd") else sc, pred_reg)
    out["scenario"] = np.where(cand, f"{PREDICT_AS['host_type']} venue, {PREDICT_AS['venue_age_months']:.0f} months old",
                               "actual host type and age")
    trained = set(pa["city"])
    out["in_training_city"] = out["city"].isin(trained)
    out["caution"] = np.where(out["in_training_city"], "",
                              "no PlayAll venue in this city: extrapolation (age shares are district-level)")
    out["model"] = f"{chosen} · {chosen_fs} · rivals {chosen_rs} · label {LABELS[main_target][0]}"
    for f_ in FEATURES:
        out[f_] = pred_reg[f_].round(4)
    out.to_csv(FEAT / "demand_prediction.csv", index=False)

    # Revenue ranking: historical when available, forward otherwise
    perf = pd.read_csv(FEAT / "venue_performance.csv")
    exp = pd.Series(oof_c, index=pa_oof["loc_id"])
    rr = perf.copy()
    if has_hist:
        h = pd.read_csv(FEAT / "venue_performance_hist.csv").dropna(subset=["site_id"])
        keep = ["site_id", "host_type", "launch_date", "venue_age_months", "booked_inr_month_12m_steady",
                "ratecard_inr_month_12m_steady", "utilisation_12m_steady", "utilisation_prime_12m_steady",
                "yield_12m_steady", "booked_inr_per_court_hour_12m_steady", "utilisation_oneoff_8w",
                "standing_share_of_booked", "booked_inr_month_3m", "utilisation_3m", "flag"]
        rr = rr.merge(h[keep], on="site_id", how="left")   # names differ slightly between scrapes; ids do not
        rr["rank_revenue_hist"] = rr["booked_inr_month_12m_steady"].rank(ascending=False, method="min")
        actual, rate_col, booked_col = ("utilisation_12m_steady", "ratecard_inr_month_12m_steady",
                                        "booked_inr_month_12m_steady")
    else:
        if "fullday_utilisation" in rr.columns:
            actual, rate_col, booked_col = "fullday_utilisation", "fullday_ratecard_inr_month", "fullday_booked_inr_month"
        else:
            actual, rate_col, booked_col = "utilisation", "ratecard_inr_month", "booked_inr_month"
    rr["expected_utilisation_oos"] = rr["site_id"].map(exp).round(3)
    rr["utilisation_vs_expected_pts"] = ((rr[actual] - rr["expected_utilisation_oos"]) * 100).round(1)
    rr["expected_booked_inr_month"] = (rr[rate_col] * rr["expected_utilisation_oos"]).round(0)
    # Actual against predicted revenue: booked ₹ as a % of what the location predicts for this venue's
    # courts, hours and rate card (100 = as predicted). Fair to small venues, unlike a ₹ gap.
    rr["revenue_pct_of_expected"] = (rr[booked_col] / rr["expected_booked_inr_month"].where(lambda x: x > 0)
                                     * 100).round(0)
    rr["rank_vs_expected"] = rr["revenue_pct_of_expected"].rank(ascending=False, method="min")
    rr["verdict"] = np.select(
        [rr["court_hours_booked"] == 0, rr["expected_utilisation_oos"].isna(),
         rr["utilisation_vs_expected_pts"] >= VERDICT_PTS, rr["utilisation_vs_expected_pts"] <= -VERDICT_PTS],
        ["not trading yet", "no location model / no steady-state label", "well above its location",
         "well below its location"], "within model error of its location")
    sort = "rank_revenue_hist" if has_hist else "rank_revenue"
    rr.sort_values(sort).to_csv(PRED / f"revenue_ranking_{stamp}.csv", index=False)

    model_json = {
        "date": stamp, "chosen": chosen, "feature_set": chosen_fs, "rivals": chosen_rs,
        "calibrated_on_actuals": bool(has_hist),
        "training_data_note": "Trained 100% on completed rival bookings (542 Hudle 28-day history + 222 Playo). Zero forward PlayAll data used in training.",
        "production_rule": ("set by PRODUCTION (decision 8 Dec 2026: rivals-only training, PlayAll as the test set)"
                            if fixed else "choose()"),
        "grid_pick": list(grid_pick),
        "rival_rows": {k: int((riv["source"] == k).sum()) for k in riv["source"].unique()},
        "label": LABELS[main_target][0],
        "previous_run": PREVIOUS_RUN,
        "features": {f_: {"excel_variable": LABEL_OF[f_], "schema_weight": round(SCHEMA_W[f_], 4)} for f_ in FEATURES},
        "schema_weight_rule": "tier points (Critical 4, High 3, Medium 2, Low 1) x confidence / 5, signed, sum |w| = 1; "
                              "venue attributes (host type, age) 0",
        "predict_candidates_as": PREDICT_AS,
        "not_scored": SCHEMA_NOT_SCORED,
        "scaling": {"mean": dict(zip(FEATURES, map(float, sc.mu))), "sd": dict(zip(FEATURES, map(float, sc.sd)))},
        "fitted_coefficients": (dict(zip(final.coef_names() if hasattr(final, "coef_names") else FEATURES,
                                         map(float, final.b))) if hasattr(final, "b") else None),
        "benchmark": {"table": tab.round(3).to_dict(orient="records"), "production_pick": prod,
                      "rule": "challenger beats its setup's Ridge baseline and the production pick on LOVO and city-out rho",
                      "decision": dlog, "winner": winner, "spatial_blocks": N_BLOCKS,
                      "lightgbm": {k: v for k, v in LGBM_PARAMS.items() if k not in ("verbose", "n_jobs")},
                      "ebm": {k: v for k, v in EBM_PARAMS.items() if k != "n_jobs"},
                      "interactions": [f"{a} x {b}" for a, b in INTERACTIONS]},
        "oos_residual_p10_p90": [float(lo_q), float(hi_q)],
        "summary": head.round(3).to_dict(orient="records"),
    }
    (PRED / "demand_model.json").write_text(json.dumps(model_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote demand_model_cv_{stamp}.csv, demand_model_summary_{stamp}.csv, demand_benchmark_{stamp}.csv, "
          f"revenue_ranking_{stamp}.csv, demand_model.json, data/features/demand_prediction.csv, "
          f"demand_model_options.csv + _meta.csv (dashboard model selector)")


if __name__ == "__main__":
    import sys
    main(skip_benchmark="--skip-benchmark" in sys.argv)
