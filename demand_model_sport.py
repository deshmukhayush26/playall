"""Sport-specific demand (utilisation) models: Badminton, Turfs (Box Cricket / Futsal), and Pickleball.

Reuses demand_model.py's unified feature matrix and Rivals-Only Ridge architecture,
splitting training rivals and PlayAll test/calibration venues by sport:
  - badminton  : Playo + Hudle Badminton rivals -> tested on PlayAll Badminton venues (n ~ 12)
  - turf       : Playo + Hudle Box Cricket / Futsal / Football rivals -> tested on PlayAll Turf venues (n ~ 28)
  - pickleball : Playo + Hudle Pickleball rivals -> outputs 0-100 demand percentile (PlayAll active n too small for % scale)

Outputs:
  data/pilot/predictions/demand_model_sport.json
  data/features/demand_prediction_sport.csv
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import demand_model as dm

ROOT = Path(__file__).resolve().parent
FEAT = ROOT / "data" / "features"
PRED = ROOT / "data" / "pilot" / "predictions"

SPORT_SPECS = {
    "badminton": {
        "label": "Badminton",
        "rival_keywords": ("badminton",),
        "playall_keywords": ("badminton",),
        "calibrate_pct": False,   # pure rivals-only demand score & percentile (no forward PlayAll % calibration)
    },
    "turf": {
        "label": "Turfs (Box Cricket / Futsal)",
        "rival_keywords": ("box cricket", "futsal", "football", "cricket"),
        "playall_keywords": ("box cricket", "futsal"),
        "calibrate_pct": False,   # pure rivals-only demand score & percentile (no forward PlayAll % calibration)
    },
    "pickleball": {
        "label": "Pickleball",
        "rival_keywords": ("pickleball",),
        "playall_keywords": ("pickleball",),
        "calibrate_pct": False,   # pure rivals-only demand score & percentile
    },
}


def _has_kw(series: pd.Series, kws: tuple[str, ...]) -> pd.Series:
    s = series.fillna("").astype(str).str.lower()
    mask = pd.Series(False, index=s.index)
    for kw in kws:
        mask |= s.str.contains(kw, regex=False)
    return mask


def _playall_sport_labels(vs: pd.DataFrame, kws: tuple[str, ...]) -> pd.DataFrame:
    """Aggregate venue_sport_performance.csv to one row per site_id for a sport group (Full-Day Cleaned)."""
    sub = vs[vs["site_id"].notna() & (vs["site_id"] != "") & _has_kw(vs["sport"], kws)].copy()
    if not len(sub):
        return pd.DataFrame(columns=["site_id", "sport_util", "sport_booked_inr", "sport_ratecard_inr"])
    sub["fd_avail"] = sub["court_hours_available_fullday"].fillna(sub["court_hours_available"])
    sub["fd_booked"] = sub["fd_avail"] * sub["fullday_utilisation"].fillna(sub["utilisation"])
    g = sub.groupby("site_id").agg(
        fd_avail=("fd_avail", "sum"),
        fd_booked=("fd_booked", "sum"),
        sport_booked_inr=("fullday_booked_inr", "sum"),
        sport_ratecard_inr=("fullday_ratecard_inr", "sum"),
    ).reset_index()
    g["sport_util"] = g["fd_booked"] / g["fd_avail"].replace(0, np.nan)
    return g[g["sport_util"].notna() & (g["fd_avail"] > 0)].copy()


def main() -> None:
    dm.use_features(dm.FEATURES_NEW)
    reg, riv0 = dm.load_tables()
    pa_all, riv_all = dm.labels(reg, riv0)
    vs = pd.read_csv(FEAT / "venue_sport_performance.csv")

    pred_reg = reg.copy()
    cand = pred_reg["kind"] != "existing"
    pred_reg.loc[cand, "f_host_school"] = 0.0
    pred_reg.loc[cand, "f_host_mall"] = 0.0
    pred_reg.loc[cand, "f_age"] = np.log1p(dm.PREDICT_AS["venue_age_months"])
    pred_reg.loc[cand, "f_inventory"] = np.log1p(dm.PREDICT_AS["active_surfaces"])

    out_df = pred_reg[["loc_id", "kind", "name", "city", "lat", "lon"]].copy()
    summary_json: dict = {
        "date": date.today().isoformat(),
        "model": dm.RidgeRivalsOnly.name,
        "features": list(dm.FEATURES_NEW),
        "target": "fullday_utilisation (sport-level, from venue_sport_performance.csv)",
        "sports": {},
    }

    print(f"Sport-specific Rivals-Only Ridge models ({len(dm.FEATURES_NEW)} features)\n")
    for key, spec in SPORT_SPECS.items():
        rv_sp = riv_all[_has_kw(riv_all["sports"], spec["rival_keywords"])].copy()
        # Re-rank within each rival platform for this specific sport
        for src, g in rv_sp.groupby("source"):
            prior = g["slots_booked"].sum() / g["slots_listed"].sum() if g["slots_listed"].sum() > 0 else 0.1
            shrunk = (g["slots_booked"] + dm.RIVAL_PRIOR_SLOTS * prior) / (g["slots_listed"] + dm.RIVAL_PRIOR_SLOTS)
            n = len(g)
            rv_sp.loc[g.index, "z_label"] = (shrunk.rank(method="average") - 0.5) / n
            rv_sp.loc[g.index, "z_label"] = rv_sp.loc[g.index, "z_label"].map(dm.ND.inv_cdf)

        pa_lab = _playall_sport_labels(vs, spec["playall_keywords"]).set_index("site_id")
        pa_sp = pa_all[pa_all["loc_id"].isin(pa_lab.index)].copy()
        pa_sp["sport_util"] = pa_sp["loc_id"].map(pa_lab["sport_util"])
        pa_sp["sport_booked_inr"] = pa_sp["loc_id"].map(pa_lab["sport_booked_inr"])
        pa_sp["sport_ratecard_inr"] = pa_sp["loc_id"].map(pa_lab["sport_ratecard_inr"])
        pa_sp = pa_sp.dropna(subset=["sport_util"]).reset_index(drop=True)

        # Fit Rivals-Only Ridge on this sport's rivals, using PlayAll sport rows only for % scale
        model = dm.RidgeRivalsOnly().fit(pa_sp, rv_sp, "sport_util")
        raw_pa = model.score(pa_sp)
        raw_reg = model.score(pred_reg)
        pctile_reg = pd.Series(raw_reg).rank(pct=True).to_numpy() * 100.0

        # Leave-one-venue-out evaluation on PlayAll sport venues
        oof_pred = np.full(len(pa_sp), np.nan)
        for i in range(len(pa_sp)):
            tr = pa_sp.drop(index=i)
            m_i = dm.RidgeRivalsOnly().fit(tr, rv_sp, "sport_util")
            oof_pred[i] = m_i.predict(pa_sp.iloc[[i]])[0]

        y = pa_sp["sport_util"].to_numpy()
        rho = dm.spearman(raw_pa, y)
        lo, hi = dm.boot_ci(raw_pa, y) if len(y) >= 5 else (np.nan, np.nan)
        mae = float(np.mean(np.abs(oof_pred - y)) * 100.0) if len(y) else np.nan
        base_mae = float(np.mean(np.abs(y - np.mean(y))) * 100.0) if len(y) else np.nan
        rev_rho = dm.spearman(pa_sp["sport_ratecard_inr"].to_numpy() * oof_pred, pa_sp["sport_booked_inr"].to_numpy())

        pred_u = model.predict(pred_reg) if spec["calibrate_pct"] else np.full(len(pred_reg), np.nan)
        out_df[f"{key}_raw_score"] = np.round(raw_reg, 3)
        out_df[f"{key}_pctile"] = np.round(pctile_reg, 0)
        if spec["calibrate_pct"]:
            out_df[f"{key}_pred_util"] = np.round(pred_u, 3)

        # Calibration line (raw_score -> pred_util) for live lookup.py evaluation
        slope, intercept = (float(model.a), float(model.c)) if hasattr(model, "a") and hasattr(model, "c") else (0.0, float(np.mean(y)))
        if not (hasattr(model, "a") and hasattr(model, "c")) and spec["calibrate_pct"] and len(raw_reg) > 2:
            slope, intercept = map(float, np.polyfit(raw_reg, pred_u, 1))

        summary_json["sports"][key] = {
            "label": spec["label"],
            "n_rivals_playo": int((rv_sp["source"] == "playo").sum()),
            "n_rivals_hudle": int((rv_sp["source"] == "hudle").sum()),
            "n_playall_venues": int(len(pa_sp)),
            "calibrate_pct": spec["calibrate_pct"],
            "lovo_rho": round(float(rho), 3) if np.isfinite(rho) else None,
            "lovo_ci90": [round(float(lo), 3), round(float(hi), 3)] if np.isfinite(lo) else None,
            "lovo_mae_pts": round(mae, 2) if np.isfinite(mae) else None,
            "baseline_mae_pts": round(base_mae, 2) if np.isfinite(base_mae) else None,
            "revenue_rho": round(float(rev_rho), 3) if np.isfinite(rev_rho) else None,
            "scaling": {"mean": dict(zip(dm.FEATURES_NEW, map(float, model.mu))),
                        "sd": dict(zip(dm.FEATURES_NEW, map(float, model.sd)))},
            "fitted_coefficients": dict(zip(dm.FEATURES_NEW, map(float, model.b))),
            "calibration_line": {"slope": slope, "intercept": intercept},
            "registry_score_quantiles": {
                "p10": float(np.percentile(raw_reg, 10)),
                "p50": float(np.percentile(raw_reg, 50)),
                "p90": float(np.percentile(raw_reg, 90)),
            },
        }
        print(
            f"  {spec['label']:30s} | rivals={len(rv_sp):3d} (Playo {(rv_sp['source']=='playo').sum():3d}, "
            f"Hudle {(rv_sp['source']=='hudle').sum():3d}) | PlayAll n={len(pa_sp):2d} | "
            f"LOVO rho={rho:+.2f} (CI {lo:+.2f}..{hi:+.2f}) | MAE={mae:.1f} vs base {base_mae:.1f} | Rev rho={rev_rho:+.2f}"
        )

    out_df.to_csv(FEAT / "demand_prediction_sport.csv", index=False)
    (PRED / "demand_model_sport.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"\nWrote {PRED / 'demand_model_sport.json'} and {FEAT / 'demand_prediction_sport.csv'}")


if __name__ == "__main__":
    main()
