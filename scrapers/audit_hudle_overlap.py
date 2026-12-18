"""Audit: do Hudle's "booked" flags track PlayAll's own bookings?

The 34 Hudle listings that scrape_hudle.py matched to a PlayAll venue (hudle_overlaps.csv) are the
only places where the same courts are seen through both platforms. For each listing x sport this
compares Hudle utilisation (booked / hours offered on Hudle) with PlayAll's utilisation from the
playall.in scrape, two ways:

  * same dates: 3-4 Dec 2026, the only days both scrapes cover (Hudle realised; playall.in as booked
    by the evening of 3 Dec, so 4 Dec may still have filled up later). Small but like for like.
  * full windows: Hudle 7 Nov - 4 Dec (realised) vs playall.in 3 Dec - 1 Jan (forward book). Larger,
    but different dates and a forward vs realised book.

PlayAll is also split into standing weekly blocks and one-off bookings: if Hudle only sees bookings
made through Hudle, it should track PlayAll's one-off share rather than the total.

Listings are tagged "PlayAll-branded" (name contains PlayAll) or "other name at the site" (e.g. a
pickleball operator on the same school campus): the second kind may be a different operator.

  .venv\\Scripts\\python.exe audit_hudle_overlap.py
Output: data/pilot/predictions/hudle_playall_overlap_audit_<date>.csv
"""

from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import revenue as rv

HUD = ROOT / "hudle_scrape_output"
FEAT = ROOT / "data" / "features"
PRED = ROOT / "data" / "pilot" / "predictions"
SAME_DATES = ["2026-12-03", "2026-12-04"]
SPORT_ALIAS = {"football": "futsal", "futsal9v9": "futsal"}


def _sport(s: str) -> str:
    k = re.sub(r"[^a-z0-9]", "", str(s).lower())
    return SPORT_ALIAS.get(k, k)


def spearman(a, b) -> float:
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else np.nan


def hudle_side() -> pd.DataFrame:
    ov = pd.read_csv(HUD / "hudle_overlaps.csv")
    ov = ov[ov["is_match"].astype(bool) & (ov["platform"] == "playall")]
    vs = pd.read_csv(HUD / "hudle_venue_summary.csv")[["venue_uuid", "is_hudle_exclusive", "released_share", "created_at"]]
    d = pd.read_csv(HUD / "hudle_daily_summary.csv")
    d = d[d["venue_uuid"].isin(ov["venue_uuid"])].assign(sport=lambda x: x["sport_name"].map(_sport))

    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series({"hudle_offered_h": g["bookable_hours"].sum(), "hudle_booked_h": g["booked_hours"].sum()})

    full = d.groupby(["venue_uuid", "sport"]).apply(agg, include_groups=False)
    same = d[d["booking_date"].isin(SAME_DATES)].groupby(["venue_uuid", "sport"]).apply(agg, include_groups=False)
    h = full.join(same.add_suffix("_same"), how="left").reset_index()
    h["hudle_util"] = h["hudle_booked_h"] / h["hudle_offered_h"].replace(0, np.nan)
    h["hudle_util_same"] = h["hudle_booked_h_same"] / h["hudle_offered_h_same"].replace(0, np.nan)
    h = h.merge(ov[["venue_uuid", "hudle_name", "other_id", "other_name", "distance_m", "name_sim", "rule"]], on="venue_uuid")
    h = h.merge(vs, on="venue_uuid", how="left")
    h["listing"] = np.where(h["hudle_name"].str.contains("playall", case=False), "PlayAll-branded", "other name at the site")
    return h.rename(columns={"other_id": "site_id", "other_name": "playall_venue"})


def playall_side() -> pd.DataFrame:
    p = rv.load_slots()
    p["site_id"] = p["venue_name"].map(rv.site_ids())
    p["sport_k"] = p["sport"].map(_sport)
    p["bh"] = p["slot_hours"] * p["booked"]
    p["oh"] = p["slot_hours"] * p["oneoff"]
    p["sh"] = p["slot_hours"] * p["standing"]

    def agg(g: pd.DataFrame, sfx: str = "") -> pd.Series:
        a = g["slot_hours"].sum()
        return pd.Series({f"playall_util{sfx}": g["bh"].sum() / a if a else np.nan,
                          f"playall_util_oneoff{sfx}": g["oh"].sum() / a if a else np.nan,
                          f"playall_util_standing{sfx}": g["sh"].sum() / a if a else np.nan,
                          f"playall_hours{sfx}": a})

    full = p.groupby(["site_id", "sport_k"]).apply(agg, include_groups=False)
    same = p[p["booking_date"].isin(SAME_DATES)].groupby(["site_id", "sport_k"]).apply(
        lambda g: agg(g, "_same"), include_groups=False)
    return full.join(same, how="left").reset_index().rename(columns={"sport_k": "sport"})


def summary(df: pd.DataFrame, label: str) -> dict:
    s = df.dropna(subset=["hudle_util_same", "playall_util_same"])
    f = df.dropna(subset=["hudle_util", "playall_util"])
    return {
        "pairs": label, "n_listing_sports": len(f), "n_playall_venues": f["site_id"].nunique(),
        "rho_same_dates": spearman(s["hudle_util_same"], s["playall_util_same"]),
        "mean_hudle_same_pct": s["hudle_util_same"].mean() * 100, "mean_playall_same_pct": s["playall_util_same"].mean() * 100,
        "rho_full_total": spearman(f["hudle_util"], f["playall_util"]),
        "rho_full_oneoff": spearman(f["hudle_util"], f["playall_util_oneoff"]),
        "mean_hudle_full_pct": f["hudle_util"].mean() * 100, "mean_playall_full_pct": f["playall_util"].mean() * 100,
        "mean_playall_oneoff_pct": f["playall_util_oneoff"].mean() * 100,
        "hudle_zero_while_playall_10pct+": int(((f["hudle_util"] == 0) & (f["playall_util"] >= 0.10)).sum()),
    }


def coverage() -> pd.DataFrame:
    """Which matched listings expose slot history on Hudle at all."""
    ov = pd.read_csv(HUD / "hudle_overlaps.csv")
    ov = ov[ov["is_match"].astype(bool) & (ov["platform"] == "playall")]
    vs = pd.read_csv(HUD / "hudle_venue_summary.csv")
    c = ov.merge(vs[["venue_uuid", "is_hudle_exclusive", "bookable_hours", "label_note"]], on="venue_uuid", how="left")
    c["listing"] = np.where(c["hudle_name"].str.contains("playall", case=False), "PlayAll-branded", "other name at the site")
    c["has_history"] = c["bookable_hours"].fillna(0) > 0
    return c


def main() -> None:
    c = coverage()
    print("Coverage of the matched listings (Hudle slot history in the 7 Nov - 4 Dec window):")
    print(c.groupby("listing").agg(listings=("venue_uuid", "size"), playall_sites=("other_id", "nunique"),
                                   with_history=("has_history", "sum"),
                                   hudle_exclusive=("is_hudle_exclusive", "sum")).to_string())
    hidden = c[~c["has_history"]]["label_note"].value_counts()
    print("  no history because: " + "; ".join(f"{k} ({v})" for k, v in hidden.items()))
    if not c.loc[c["listing"] == "PlayAll-branded", "has_history"].any():
        print("  => Hudle hides past dates for every PlayAll-branded listing, so their booked flags cannot be\n"
              "     compared with playall.in from this scrape. Only other operators' listings at PlayAll sites remain.\n")
    h, p = hudle_side(), playall_side()
    df = h.merge(p, on=["site_id", "sport"], how="left")
    df["diff_full_pts"] = (df["hudle_util"] - df["playall_util"]) * 100
    df["diff_same_pts"] = (df["hudle_util_same"] - df["playall_util_same"]) * 100
    unmatched = df["playall_util"].isna()
    print(f"Hudle listings matched to PlayAll: {h['venue_uuid'].nunique()} · listing x sport rows: {len(df)} "
          f"· with the same sport on playall.in: {int((~unmatched).sum())}")
    if unmatched.any():
        print("  no playall.in sport to compare: " + ", ".join(sorted(set(df.loc[unmatched, 'hudle_name'] + ' / ' + df.loc[unmatched, 'sport']))))
    df = df[~unmatched]

    rows = [summary(df, "all matched listings"), summary(df[df["listing"] == "PlayAll-branded"], "PlayAll-branded only"),
            summary(df[df["listing"] == "other name at the site"], "other name at the site")]
    for excl, g in df.groupby("is_hudle_exclusive"):
        rows.append(summary(g, f"is_hudle_exclusive = {excl}"))
    sm = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 40):
        cols = ["hudle_name", "playall_venue", "sport", "listing", "is_hudle_exclusive", "hudle_util_same", "playall_util_same",
                "hudle_util", "playall_util", "playall_util_oneoff", "released_share"]
        print("\nPer listing x sport (utilisation, 0-1):")
        print(df.sort_values(["playall_venue", "sport"])[cols].round(2).to_string(index=False))
        print("\nSummary (rho = Spearman rank correlation; *_pct = mean utilisation in %):")
        print(sm.round(2).T.to_string(header=False))
    PRED.mkdir(parents=True, exist_ok=True)
    out = PRED / f"hudle_playall_overlap_audit_{date.today():%Y-%m-%d}.csv"
    df.round(4).to_csv(out, index=False)
    sm.round(4).to_csv(out.with_name(out.stem + "_summary.csv"), index=False)
    print(f"\nWrote {out.relative_to(ROOT)} and {out.stem}_summary.csv")


if __name__ == "__main__":
    main()
