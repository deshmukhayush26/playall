"""Benchmark and compute 3 location evaluation methods (zero forward PlayAll data, zero synthetic data).

Methods compared:
  1. Current (RidgeRivalsOnly): 14-feature completed-rivals demand model (542 Hudle 28d + 222 Playo).
  2. Keshav's Method (Affluence / Cost Ratio): Meta RWI / city rent guardrail, indexed to Noida 73 = 1.00x.
  3. Combined Build (Break-Even Occupancy % + Rivals-Only Demand, building on Keshav's insight):
       - Price ceiling from local/venue full-day list ratecard (zero forward bookings)
       - Monthly cost = (active_surfaces * 2200 sq.ft * effective_rent) + INR 75,000 fixed opex
       - Break-Even Occupancy % = Est. Monthly Cost / Full-Day List Ratecard
       - Viability Margin (pts) = Hudle Active Expected Occupancy % - Break-Even Occupancy %

Outputs:
  data/features/venue_economics_methods.csv
  data/features/economics_benchmark.json

Run:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/Scripts/python.exe economics_methods.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

import demand_model as dm
import demand_model_sport as dms

ROOT = Path(__file__).resolve().parent
FEAT = ROOT / "data" / "features"
PIPE = ROOT / "data" / "pipelines"

OUT_CSV = FEAT / "venue_economics_methods.csv"
OUT_JSON = FEAT / "economics_benchmark.json"

SQFT_PER_SURFACE = 2200.0
FIXED_OPEX_INR_MO = 75_000.0
SCHOOL_RENT_FACTOR = 0.35   # effective rent equivalent for school/college institutional tie-ups

NOIDA73_LOC_ID = "S30"
NOIDA73_ACTUAL_365D_PCT = 40.8
NOIDA73_SPORT_ACTUALS = {
    "overall_365d": 40.8,
    "badminton_365d": 70.2,
    "box_cricket_365d": 44.3,
    "pickleball_242d": 9.4,
}

TIER1_RENT_CITIES = {
    "delhi", "new delhi", "gurugram", "gurgaon", "noida", "greater noida",
    "faridabad", "ghaziabad", "mumbai", "bengaluru", "bangalore",
    "hyderabad", "chennai", "pune", "kolkata", "ahmedabad",
}


def _load_rent_map() -> tuple[dict[str, float], float]:
    df = pd.read_csv(PIPE / "commercial_rents.csv")
    tier2 = 40.0
    rmap: dict[str, float] = {}
    for _, row in df.iterrows():
        c = str(row["city"]).strip()
        val = float(row["default_rent_inr_sqft_mo"])
        if c == "_tier2_default":
            tier2 = val
        else:
            rmap[c.lower()] = val
    # Common aliases in NCR / metros
    if "gurugram" in rmap:
        rmap.setdefault("gurgaon", rmap["gurugram"])
    if "delhi" in rmap:
        rmap.setdefault("new delhi", rmap["delhi"])
    if "bengaluru" in rmap:
        rmap.setdefault("bangalore", rmap["bengaluru"])
    return rmap, tier2


def _city_rent(city: object, rmap: dict[str, float], tier2: float) -> float:
    c = str(city or "").strip().lower()
    if c in rmap:
        return rmap[c]
    # Bahadurgah / Sonipat / Tier-2 / NCR satellite fallback
    for k, v in rmap.items():
        if k in c:
            return v
    return tier2


def _effective_rent(market_rent: float, host_type: object) -> float:
    ht = str(host_type or "").strip().lower()
    if ht in ("school", "college"):
        return market_rent * SCHOOL_RENT_FACTOR
    return market_rent


def _est_sport_hourly_rate(sports: object, city: object) -> float:
    """Estimate hourly rate purely from city tier + sport label (used for Hudle benchmark ratecard)."""
    is_t1 = any(t in str(city or "").strip().lower() for t in TIER1_RENT_CITIES)
    sp = str(sports or "").lower()
    rates = []
    if "badminton" in sp:
        rates.append(400.0 if is_t1 else 325.0)
    if any(k in sp for k in ("cricket", "futsal", "football", "turf")):
        rates.append(1300.0 if is_t1 else 900.0)
    if "pickleball" in sp:
        rates.append(600.0 if is_t1 else 400.0)
    if "tennis" in sp or "basketball" in sp:
        rates.append(700.0 if is_t1 else 500.0)
    if not rates:
        return 750.0 if is_t1 else 500.0
    return float(np.mean(rates))


def _fit_hudle_scale(raw_scores: np.ndarray, hudle_utils: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(raw_scores) & np.isfinite(hudle_utils)
    slope, intercept = np.polyfit(raw_scores[mask], hudle_utils[mask], 1)
    return float(slope), float(intercept)


def _spearman_safe(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5 or np.std(x[mask]) == 0 or np.std(y[mask]) == 0:
        return None, None
    rho, p = spearmanr(x[mask], y[mask])
    return round(float(rho), 3), float(p)


def main() -> None:
    rmap, tier2_rent = _load_rent_map()

    dm.use_features(dm.FEATURES_NEW)
    reg, riv0 = dm.load_tables()
    pa_all, riv_all = dm.labels(reg, riv0)

    vp = pd.read_csv(FEAT / "venue_performance.csv")
    aff = pd.read_csv(FEAT / "affluence.csv")
    dp = pd.read_csv(FEAT / "demand_prediction.csv")

    hud = riv_all[riv_all["source"] == "hudle"].copy().reset_index(drop=True)
    playo = riv_all[riv_all["source"] != "hudle"].copy().reset_index(drop=True)
    hud["util_28d"] = hud["slots_booked"] / hud["slots_listed"].replace(0, np.nan)
    hud = hud.dropna(subset=["util_28d"]).reset_index(drop=True)

    # ── 1. 5-Fold Out-of-Sample Benchmark on 542 Completed 28d Hudle Venues ──
    hud["affluence_val"] = hud["rwi_car15"].astype(float).clip(lower=0.05) * 100.0
    hud["rent_sqft"] = hud["city"].map(lambda c: _city_rent(c, rmap, tier2_rent))
    hud["effective_rent_sqft"] = [
        _effective_rent(r, h) for r, h in zip(hud["rent_sqft"], hud["host_type"])
    ]
    hud["aff_rent_mkt"] = hud["affluence_val"] / hud["rent_sqft"]
    hud["aff_rent_eff"] = hud["affluence_val"] / hud["effective_rent_sqft"]

    hud["est_surfaces"] = pd.to_numeric(hud["venue_inventory"], errors="coerce").fillna(2.0).clip(lower=1.0)
    hud["est_sqft"] = hud["est_surfaces"] * SQFT_PER_SURFACE
    hud["est_monthly_cost_inr"] = hud["est_sqft"] * hud["effective_rent_sqft"] + FIXED_OPEX_INR_MO
    hud["est_hourly_rate"] = [_est_sport_hourly_rate(s, c) for s, c in zip(hud["sports"], hud["city"])]
    hud["est_ratecard_inr_mo"] = (
        pd.to_numeric(hud["slots_listed"], errors="coerce").fillna(1000.0) / 28.0 * 30.0
    ) * hud["est_hourly_rate"]
    hud["breakeven_util_pct"] = (
        hud["est_monthly_cost_inr"] / hud["est_ratecard_inr_mo"].replace(0, np.nan) * 100.0
    ).clip(0.0, 100.0)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_raw = np.full(len(hud), np.nan)
    oof_raw_hudle_only = np.full(len(hud), np.nan)
    oof_hudle_active_exp_pct = np.full(len(hud), np.nan)

    for tr_idx, va_idx in kf.split(hud):
        tr_hud = hud.iloc[tr_idx]
        va_hud = hud.iloc[va_idx]
        tr_riv = pd.concat([tr_hud, playo], ignore_index=True)

        model = dm.RidgeRivalsOnly().fit(pa_all, tr_riv, "utilisation")
        tr_act = tr_hud[tr_hud["slots_booked"] >= 28]
        sl_a, ic_a = _fit_hudle_scale(model.score(tr_act), tr_act["util_28d"].to_numpy())

        va_raw = model.score(va_hud)
        oof_raw[va_idx] = va_raw
        oof_hudle_active_exp_pct[va_idx] = np.clip(sl_a * va_raw + ic_a, 0.0, 1.0) * 100.0

        # Pure completed-Hudle-only training check (zero Playo, zero PlayAll)
        m_hud_only = dm.RidgeRivalsOnly().fit(pa_all, tr_hud, "utilisation")
        oof_raw_hudle_only[va_idx] = m_hud_only.score(va_hud)

    hud["oof_raw"] = oof_raw
    hud["oof_hudle_active_exp_pct"] = oof_hudle_active_exp_pct
    hud["oof_viability_margin_pts"] = hud["oof_hudle_active_exp_pct"] - hud["breakeven_util_pct"]

    y_all = hud["util_28d"].to_numpy()
    act_mask = (hud["slots_booked"] >= 28).to_numpy()

    m1_rho_all, m1_p_all = _spearman_safe(hud["oof_raw"].to_numpy(), y_all)
    m1_rho_act, m1_p_act = _spearman_safe(hud["oof_raw"].to_numpy()[act_mask], y_all[act_mask])
    m1_ho_all, m1_ho_p = _spearman_safe(oof_raw_hudle_only, y_all)
    m1_ho_act, _ = _spearman_safe(oof_raw_hudle_only[act_mask], y_all[act_mask])

    # Sport-specific 5-fold OOS CV strictly on completed 28-day Hudle venues
    sport_cv_rows = []
    for sp_key, spec in dms.SPORT_SPECS.items():
        rv_sp = riv_all[dms._has_kw(riv_all["sports"], spec["rival_keywords"])].copy()
        for _, g in rv_sp.groupby("source"):
            prior = g["slots_booked"].sum() / g["slots_listed"].sum() if g["slots_listed"].sum() > 0 else 0.1
            shrunk = (g["slots_booked"] + dm.RIVAL_PRIOR_SLOTS * prior) / (g["slots_listed"] + dm.RIVAL_PRIOR_SLOTS)
            rv_sp.loc[g.index, "z_label"] = ((shrunk.rank(method="average") - 0.5) / len(g)).map(dm.ND.inv_cdf)
        hud_sp = rv_sp[rv_sp["source"] == "hudle"].copy().reset_index(drop=True)
        playo_sp = rv_sp[rv_sp["source"] != "hudle"].copy().reset_index(drop=True)
        hud_sp["util_28d"] = hud_sp["slots_booked"] / hud_sp["slots_listed"].replace(0, np.nan)
        hud_sp = hud_sp.dropna(subset=["util_28d"]).reset_index(drop=True)
        oof_sp = np.full(len(hud_sp), np.nan)
        oof_sp_pred = np.full(len(hud_sp), np.nan)
        for tr_i, va_i in kf.split(hud_sp):
            tr_h, va_h = hud_sp.iloc[tr_i], hud_sp.iloc[va_i]
            m_sp = dm.RidgeRivalsOnly().fit(pa_all, pd.concat([tr_h, playo_sp], ignore_index=True), "utilisation")
            sl_s, ic_s = _fit_hudle_scale(m_sp.score(tr_h), tr_h["util_28d"].to_numpy())
            sc_va = m_sp.score(va_h)
            oof_sp[va_i] = sc_va
            oof_sp_pred[va_i] = np.clip(sl_s * sc_va + ic_s, 0.0, 1.0)
        y_sp = hud_sp["util_28d"].to_numpy()
        act_sp = (hud_sp["slots_booked"] >= 28).to_numpy()
        r_sp_all, p_sp_all = _spearman_safe(oof_sp, y_sp)
        r_sp_act, _ = _spearman_safe(oof_sp[act_sp], y_sp[act_sp])
        mae_sp = round(float(np.mean(np.abs(oof_sp_pred - y_sp)) * 100.0), 1)
        sport_cv_rows.append({
            "sport_key": sp_key,
            "label": spec["label"],
            "n_hudle": int(len(hud_sp)),
            "n_playo": int(len(playo_sp)),
            "n_hudle_active": int(act_sp.sum()),
            "oos_rho_all": r_sp_all,
            "p_value_all": p_sp_all,
            "oos_rho_active": r_sp_act,
            "mae_pts": mae_sp,
        })

    m2_rho_all, m2_p_all = _spearman_safe(hud["aff_rent_eff"].to_numpy(), y_all)
    m2_rho_act, m2_p_act = _spearman_safe(hud["aff_rent_eff"].to_numpy()[act_mask], y_all[act_mask])
    m2_mkt_all, m2_mkt_p = _spearman_safe(hud["aff_rent_mkt"].to_numpy(), y_all)
    m2_mkt_act, _ = _spearman_safe(hud["aff_rent_mkt"].to_numpy()[act_mask], y_all[act_mask])

    m3_be_rho_all, _ = _spearman_safe((-hud["breakeven_util_pct"]).to_numpy(), y_all)
    m3_be_rho_act, _ = _spearman_safe((-hud["breakeven_util_pct"]).to_numpy()[act_mask], y_all[act_mask])
    m3_margin_rho_all, m3_margin_p_all = _spearman_safe(hud["oof_viability_margin_pts"].to_numpy(), y_all)
    m3_margin_rho_act, m3_margin_p_act = _spearman_safe(hud["oof_viability_margin_pts"].to_numpy()[act_mask], y_all[act_mask])

    # Fit full model strictly on completed rivals for PlayAll venue scoring
    full_model = dm.RidgeRivalsOnly().fit(pa_all, riv_all, "utilisation")
    hud_act_full = hud[hud["slots_booked"] >= 28]
    sl_full, ic_full = _fit_hudle_scale(full_model.score(hud_act_full), hud_act_full["util_28d"].to_numpy())

    # ── 2. Score Existing PlayAll Venues across All 3 Methods ───────────────
    vp_clean = vp[
        vp["site_id"].notna() & vp["site_id"].astype(str).str.startswith("S")
    ].copy()
    vp_clean["loc_id"] = vp_clean["site_id"].astype(str)
    vp_clean["site_id_int"] = vp_clean["loc_id"].str[1:].astype(int)

    # Merge registry features (for full_model.score and RWI) and affluence_index
    pa_idx = pa_all.set_index("loc_id")
    aff_idx = aff.set_index("loc_id")
    dp_idx = dp.set_index("loc_id")

    # Filter to venues in model registry (32 existing venues)
    rows = []
    for _, vr in vp_clean.iterrows():
        lid = vr["loc_id"]
        sid_int = int(vr["site_id_int"])
        city = str(vr["city"])
        ht = str(vr.get("host_type") or "standalone")
        surfaces = float(vr.get("active_surfaces") or 1.0)
        rc_mo = float(vr.get("fullday_ratecard_inr_month") or vr.get("fullday_ratecard_inr") or 0.0)
        if not np.isfinite(rc_mo) or rc_mo <= 0:
            is_t1 = any(t in city.lower() for t in TIER1_RENT_CITIES)
            rc_mo = surfaces * 12.0 * 30.0 * (700.0 if is_t1 else 450.0)

        rwi = float(pa_idx.loc[lid, "rwi_car15"]) if lid in pa_idx.index and pd.notna(pa_idx.loc[lid, "rwi_car15"]) else (
            float(aff_idx.loc[lid, "rwi_car15"]) if lid in aff_idx.index and pd.notna(aff_idx.loc[lid, "rwi_car15"]) else 1.0
        )
        aff_val = max(rwi, 0.05) * 100.0
        aff_idx_15 = float(aff_idx.loc[lid, "affluence_index_car15"]) if lid in aff_idx.index else np.nan

        mkt_rent = _city_rent(city, rmap, tier2_rent)
        eff_rent = _effective_rent(mkt_rent, ht)
        aff_rent_mkt = aff_val / mkt_rent
        aff_rent_eff = aff_val / eff_rent

        est_sqft = surfaces * SQFT_PER_SURFACE
        est_cost_mo = est_sqft * eff_rent + FIXED_OPEX_INR_MO
        be_pct = float(np.clip(est_cost_mo / rc_mo * 100.0, 0.0, 100.0))

        if lid in dp_idx.index and pd.notna(dp_idx.loc[lid, "demand_score"]):
            raw_sc = float(dp_idx.loc[lid, "demand_score"])
            pctile = float(dp_idx.loc[lid, "pctile_all"])
        elif lid in pa_idx.index:
            raw_sc = float(full_model.score(pa_idx.loc[[lid]])[0])
            pctile = np.nan
        else:
            raw_sc = np.nan
            pctile = np.nan

        hudle_floor_pct = float(np.clip(sl_full * raw_sc + ic_full, 0.0, 1.0) * 100.0) if np.isfinite(raw_sc) else np.nan
        margin_pts = (hudle_floor_pct - be_pct) if np.isfinite(hudle_floor_pct) else np.nan

        rows.append({
            "site_id": sid_int,
            "loc_id": lid,
            "venue": vr["venue"],
            "city": city,
            "host_type": ht,
            "active_surfaces": int(surfaces),
            "rwi_car15": round(rwi, 3),
            "affluence_val": round(aff_val, 1),
            "affluence_index_car15": round(aff_idx_15, 1) if np.isfinite(aff_idx_15) else np.nan,
            "rent_sqft": round(mkt_rent, 1),
            "effective_rent_sqft": round(eff_rent, 1),
            "affluence_rent_ratio_mkt": round(aff_rent_mkt, 3),
            "affluence_rent_ratio": round(aff_rent_eff, 3),
            "est_sqft": round(est_sqft, 0),
            "est_monthly_cost_inr": round(est_cost_mo, 0),
            "est_ratecard_inr_mo": round(rc_mo, 0),
            "breakeven_util_pct": round(be_pct, 1),
            "demand_raw_score": round(raw_sc, 3) if np.isfinite(raw_sc) else np.nan,
            "demand_pctile": round(pctile, 1) if np.isfinite(pctile) else np.nan,
            "hudle_floor_util_pct": round(hudle_floor_pct, 1) if np.isfinite(hudle_floor_pct) else np.nan,
            "viability_margin_pts": round(margin_pts, 1) if np.isfinite(margin_pts) else np.nan,
        })

    out = pd.DataFrame(rows)

    # Index Method 2 strictly against Noida 73 (S30 = 1.00x)
    n73 = out[out["loc_id"] == NOIDA73_LOC_ID]
    n73_ratio = float(n73["affluence_rent_ratio"].iloc[0])
    n73_ratio_mkt = float(n73["affluence_rent_ratio_mkt"].iloc[0])
    out["affluence_rent_vs_noida73"] = (out["affluence_rent_ratio"] / n73_ratio).round(2)
    out["affluence_rent_mkt_vs_noida73"] = (out["affluence_rent_ratio_mkt"] / n73_ratio_mkt).round(2)

    out["rank_current_demand"] = out["demand_raw_score"].rank(ascending=False, method="min", na_option="bottom").astype(int)
    out["rank_affluence_rent"] = out["affluence_rent_ratio"].rank(ascending=False, method="min", na_option="bottom").astype(int)
    out["rank_breakeven"] = out["viability_margin_pts"].rank(ascending=False, method="min", na_option="bottom").astype(int)
    out = out.sort_values("site_id").reset_index(drop=True)
    out.to_csv(OUT_CSV, index=False)

    # Rank correlations among methods across registry venues
    reg_mask = out["demand_raw_score"].notna()
    out_reg = out[reg_mask].copy()
    rho_m1_m2, _ = _spearman_safe(out_reg["demand_raw_score"].to_numpy(), out_reg["affluence_rent_ratio"].to_numpy())
    rho_m1_m2_mkt, _ = _spearman_safe(out_reg["demand_raw_score"].to_numpy(), out_reg["affluence_rent_ratio_mkt"].to_numpy())
    rho_m1_m3, _ = _spearman_safe(out_reg["demand_raw_score"].to_numpy(), out_reg["viability_margin_pts"].to_numpy())
    rho_m2_m3, _ = _spearman_safe(out_reg["affluence_rent_ratio"].to_numpy(), out_reg["viability_margin_pts"].to_numpy())

    n73_row = out[out["loc_id"] == NOIDA73_LOC_ID].iloc[0]

    benchmark = {
        "generated_date": date.today().isoformat(),
        "zero_forward_playall_used": True,
        "assumptions": {
            "sqft_per_surface": SQFT_PER_SURFACE,
            "fixed_opex_inr_mo": FIXED_OPEX_INR_MO,
            "school_rent_factor": SCHOOL_RENT_FACTOR,
            "affluence_metric": "Meta RWI (rwi_car15) * 100 — 0% missing across 542 Hudle + 33 PlayAll venues",
        },
        "hudle_542_cv_benchmark": {
            "n_hudle_all": int(len(hud)),
            "n_hudle_active": int(act_mask.sum()),
            "n_playo": int(len(playo)),
            "methods": [
                {
                    "id": "current_demand",
                    "name": "Current: RidgeRivalsOnly (14 features)",
                    "oos_rho_all": m1_rho_all,
                    "p_value_all": m1_p_all,
                    "oos_rho_active": m1_rho_act,
                    "p_value_active": m1_p_act,
                    "hudle_only_train_rho_all": m1_ho_all,
                    "hudle_only_train_p_all": m1_ho_p,
                    "hudle_only_train_rho_active": m1_ho_act,
                    "role": "Predicts location demand / slot occupancy from catchment + rival supply",
                },
                {
                    "id": "teammate_affluence_rent",
                    "name": "Keshav's Method: Affluence / Cost Ratio (vs. Noida 73)",
                    "oos_rho_all": m2_rho_all,
                    "p_value_all": m2_p_all,
                    "oos_rho_active": m2_rho_act,
                    "p_value_active": m2_p_act,
                    "market_rent_only_rho_all": m2_mkt_all,
                    "market_rent_only_rho_active": m2_mkt_act,
                    "role": "Measures pricing-power vs. site cost; captures unit-economics angle but needs catchment & competition controls",
                },
                {
                    "id": "improved_breakeven_demand",
                    "name": "Combined Build: Break-Even Occupancy + Rivals Demand (building on Keshav's insight)",
                    "demand_oos_rho_all": m1_rho_all,
                    "demand_oos_rho_active": m1_rho_act,
                    "breakeven_only_rho_all": m3_be_rho_all,
                    "breakeven_only_rho_active": m3_be_rho_act,
                    "oos_rho_all": m3_margin_rho_all,
                    "p_value_all": m3_margin_p_all,
                    "oos_rho_active": m3_margin_rho_act,
                    "p_value_active": m3_margin_p_act,
                    "role": "Separates Layer 1 (Demand rho) from Layer 2 (Exact Break-Even % safety margin)",
                },
            ],
        },
        "sport_cv_benchmark": sport_cv_rows,
        "playall_noida73_check": {
            "loc_id": NOIDA73_LOC_ID,
            "venue": str(n73_row["venue"]),
            "active_surfaces": int(n73_row["active_surfaces"]),
            "actual_365d_util_pct": NOIDA73_ACTUAL_365D_PCT,
            "sport_actuals_pct": NOIDA73_SPORT_ACTUALS,
            "method_1_demand_pctile": float(n73_row["demand_pctile"]),
            "method_1_rank_of_32": int(n73_row["rank_current_demand"]),
            "method_1_hudle_active_exp_pct": float(n73_row["hudle_floor_util_pct"]),
            "method_2_rwi_car15": float(n73_row["rwi_car15"]),
            "method_2_rent_sqft": float(n73_row["rent_sqft"]),
            "method_2_affluence_rent_ratio": float(n73_row["affluence_rent_ratio"]),
            "method_2_vs_noida73": float(n73_row["affluence_rent_vs_noida73"]),
            "method_2_rank_of_33": int(n73_row["rank_affluence_rent"]),
            "method_3_est_monthly_cost_inr": float(n73_row["est_monthly_cost_inr"]),
            "method_3_fullday_ratecard_inr_mo": float(n73_row["est_ratecard_inr_mo"]),
            "method_3_breakeven_util_pct": float(n73_row["breakeven_util_pct"]),
            "method_3_actual_minus_breakeven_pts": round(NOIDA73_ACTUAL_365D_PCT - float(n73_row["breakeven_util_pct"]), 1),
            "method_3_margin_vs_hudle_floor_pts": float(n73_row["viability_margin_pts"]),
            "method_3_rank_of_32": int(n73_row["rank_breakeven"]),
        },
        "playall_rank_correlations": {
            "n_registry_venues": int(len(out_reg)),
            "rho_current_vs_teammate_eff": rho_m1_m2,
            "rho_current_vs_teammate_mkt": rho_m1_m2_mkt,
            "rho_current_vs_improved_margin": rho_m1_m3,
            "rho_teammate_vs_improved_margin": rho_m2_m3,
        },
        "top5_by_method": {
            "current_demand": out_reg.sort_values("rank_current_demand")[["venue", "city", "demand_pctile"]].head(5).to_dict("records"),
            "teammate_affluence_rent": out_reg.sort_values("rank_affluence_rent")[["venue", "city", "host_type", "affluence_rent_vs_noida73"]].head(5).to_dict("records"),
            "improved_breakeven": out_reg.sort_values("rank_breakeven")[["venue", "city", "host_type", "breakeven_util_pct", "viability_margin_pts"]].head(5).to_dict("records"),
        },
    }
    OUT_JSON.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")

    print("=== 3-METHOD BENCHMARK ON 542 COMPLETED 28d HUDLE VENUES ===")
    for m in benchmark["hudle_542_cv_benchmark"]["methods"]:
        print(f"  {m['name']}:")
        print(f"    All 542 rho = {m['oos_rho_all']} | Active 285 rho = {m['oos_rho_active']}")
        if "market_rent_only_rho_all" in m:
            print(f"    (Market-rent-only rho_all = {m['market_rent_only_rho_all']}, rho_active = {m['market_rent_only_rho_active']})")

    print("\n=== PLAYALL NOIDA 73 (S30) GROUND-TRUTH CHECK ===")
    print(json.dumps(benchmark["playall_noida73_check"], indent=2))
    print("\n=== TOP 5 VENUES PER METHOD ===")
    for k, v in benchmark["top5_by_method"].items():
        print(f"  [{k}] -> {[r['venue'] + ' (' + r['city'] + ')' for r in v]}")
    print(f"\nSaved {OUT_CSV} ({len(out)} rows) and {OUT_JSON}")


if __name__ == "__main__":
    main()
