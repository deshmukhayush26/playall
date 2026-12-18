"""Revenue and utilisation of every PlayAll venue, from the playall.in slot scrape.

Input:  playall_scrape_output/price_points_all.csv (one row per court x slot x day, 30 days ahead,
        written by playall_scraper.py). Every row is kept; nothing is filtered out.

Outputs:
  data/features/venue_performance.csv        one row per venue (33): hours, utilisation, ₹, yield
  data/features/venue_sport_performance.csv  the same per venue x sport (101)
  data/pilot/playall_actuals_scraped.csv     the 32 registry venues in the actuals-template format,
                                             so site_model.py validate can use them

Definitions (Excel schema, Demand & utilization / Pricing & revenue):
  available court-hours   every listed court-slot, in hours (30-min slots count 0.5)
  booked court-hours      court-slots the API marks "booked": true
  utilisation             booked / available court-hours
  standing blocks         a court-slot booked on *every* occurrence of that weekday in the window
                          (academies, memberships, inventory sold elsewhere, closures)
  one-off bookings        booked, but not a standing block
  rate-card ₹             Σ listed price of every slot (the venue's capacity in ₹)
  booked ₹                Σ listed price of booked slots (list price: discounts are not visible)
  yield                   booked ₹ / rate-card ₹

Two facts checked against the site:
  * price_inr is the price of that slot. A 1-hour booking on playall.in costs exactly the sum of its
    two 30-min API slots (Noida 73 futsal 9 PM: ₹1,800 = 2 x ₹900).
  * Box cricket and futsal on a shared turf list the same physical court-slot under both sports.
    Those are counted once (booked if either listing is booked); the raw double-counted ₹ is kept
    in booked_inr_raw for reference.

  .venv\\Scripts\\python.exe revenue.py
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
SCRAPE = ROOT / "playall_scrape_output" / "price_points_all.csv"
FEATURES = ROOT / "data" / "features"
ACTUALS_OUT = ROOT / "data" / "pilot" / "playall_actuals_scraped.csv"

NAME_FIX = {"Playall BSIC Noida 46": "PlayAll BSIC Noida 46"}
SPORT_FIX = {"Basket Ball": "Basketball", "Box-Cricket": "Box Cricket", "Pickel Ball": "Pickleball",
             "Pickle Ball": "Pickleball", "Futsal 9v9": "Futsal (9v9)"}
PEAK_HOURS = range(18, 22)          # 6–10 PM starts: the schema's peak band and the rival scrape's
MIN_WEEKDAY_OCCURRENCES = 4         # a standing block must be seen on at least this many same weekdays
MAJOR_SPORTS = {"Box Cricket", "Futsal", "Basketball", "Badminton"}
DEAD_SURFACE_THRESH = 0.90          # >= 90% booked across the 30-day window = permanently locked / dead court
CLOSURE_CONTIG_SLOTS = 6            # >= 3 hours (6 x 30-min slots) of all-venue lock = closure / event block
AUDIT_OUT = FEATURES / "surface_dedup_audit.csv"


def _minutes(t: str) -> int:
    m = re.match(r"\s*(\d{1,2}):(\d{2})\s*([AP]M)", t)
    h = int(m.group(1)) % 12 + (12 if m.group(3) == "PM" else 0)
    return h * 60 + int(m.group(2))


def load_slots(path: Path = SCRAPE) -> pd.DataFrame:
    p = pd.read_csv(path)
    p["venue_name"] = p["venue_name"].replace(NAME_FIX)
    p["sport"] = p["sport_name"].map(lambda s: SPORT_FIX.get(s, s))
    start_end = p["slot_time"].str.split(" - ", n=1, expand=True)
    smin = start_end[0].map(_minutes)
    emin = start_end[1].map(_minutes)
    p["slot_hours"] = ((emin - smin) % (24 * 60)) / 60.0
    p["start_hour"] = smin // 60
    p["weekend"] = p["day_of_week"].isin(["Sat", "Sun"])
    p["is_sunday"] = p["day_of_week"] == "Sun"
    p["peak"] = p["start_hour"].isin(PEAK_HOURS)
    p["prime_window"] = p["is_sunday"] | ((p["start_hour"] >= 18) & (p["start_hour"] < 24))
    p["day1_partial"] = p["booking_date"] == p["booking_date"].min()   # flagged, not dropped

    occ = p.groupby(["venue_id", "sport_id", "court_id", "time_id", "day_of_week"])["booked"]
    p["standing"] = occ.transform("min").astype(bool) & (occ.transform("size") >= MIN_WEEKDAY_OCCURRENCES)
    p["oneoff"] = p["booked"] & ~p["standing"]
    return p


def physical_slots(p: pd.DataFrame, ht: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per physical court-slot with pattern-based deduplication and 3-tier block classification.

    1. Excludes composite turf listings (e.g. Futsal 9v9) that span already-counted sub-turfs.
    2. Merges cross-sport listings sharing a physical surface via:
       - API `shared_ground` flag + matching `court_id`, OR
       - Overall booked agreement >= 98% AND one-off booked Jaccard >= 85% (>= 5 one-off slots), OR
       - Exact booked Jaccard >= 99% + matching `court_id` (when < 5 one-offs).
       Guarded so two courts of the same major sport (Box Cricket, Futsal, Basketball, Badminton) never merge.
    3. Classifies non-customer blocks (`is_blocked`):
       - Tier 1 (`block_dead`): physical surface booked >= 90% of all slots in window.
       - Tier 2 (`block_venue_closure`): multi-sport venue (>= 2 sports, >= 3 active surfaces) where every
         active surface is simultaneously booked AND (standing OR >= 3 contiguous hours).
       - Tier 3 (`block_school_day`): school-campus weekday 05:00-15:59 standing blocks.
    """
    if ht is None:
        ht = host_types() if VENUES_RAW.exists() else pd.Series(dtype=str)
    p = p.copy()
    p["host_type"] = p["venue_id"].map(ht).fillna("standalone")

    audit_rows: list[dict] = []
    frames: list[pd.DataFrame] = []

    for vid, vdf in p.groupby("venue_id", sort=False):
        vname = vdf["venue_name"].iloc[0]
        vdf = vdf.copy()
        vdf["listing_key"] = vdf["sport_id"].astype(str) + "|" + vdf["court_id"].astype(str)
        listings = vdf.groupby("listing_key").agg(
            sport_id=("sport_id", "first"), sport=("sport", "first"), court_id=("court_id", "first"),
            shared_ground=("shared_ground", "any"), booked_pct=("booked", "mean"),
            med_price=("price_inr", "median"),
        )
        keys = list(listings.index)
        piv_b = vdf.pivot_table(index=["booking_date", "slot_time"], columns="listing_key", values="booked", aggfunc="first")
        piv_o = vdf.pivot_table(index=["booking_date", "slot_time"], columns="listing_key", values="oneoff", aggfunc="first")

        # 1. Exclude composite listings (e.g. Futsal 9v9)
        composite_keys = {k for k in keys if "9v9" in str(listings.loc[k, "sport"]).lower()}
        for ck in sorted(composite_keys):
            audit_rows.append({
                "venue_id": vid, "venue": vname, "surface_id": ck, "action": "composite_excluded",
                "listings": listings.loc[ck, "sport"], "n_listings": 1,
                "booked_pct": round(float(listings.loc[ck, "booked_pct"]), 3),
                "min_price_inr": float(listings.loc[ck, "med_price"]),
                "max_price_inr": float(listings.loc[ck, "med_price"]),
                "note": "composite 9v9 turf spanning sub-turfs",
            })

        active_keys = [k for k in keys if k not in composite_keys]

        # 2. Candidate cross-sport merge edges, ranked strongest first
        edges: list[tuple[float, str, str, str]] = []
        for i in range(len(active_keys)):
            for j in range(i + 1, len(active_keys)):
                u, v = active_keys[i], active_keys[j]
                if listings.loc[u, "sport"] == listings.loc[v, "sport"]:
                    continue
                if (listings.loc[u, "shared_ground"] and listings.loc[v, "shared_ground"]
                        and listings.loc[u, "court_id"] == listings.loc[v, "court_id"]):
                    edges.append((2.0, u, v, "api_shared_flag"))
                    continue
                ab = piv_b[u].notna() & piv_b[v].notna()
                if int(ab.sum()) < 100:
                    continue
                bu, bv = piv_b[u][ab].astype(bool), piv_b[v][ab].astype(bool)
                agr = float((bu == bv).mean())
                if agr < 0.98:
                    continue
                ou, ov = piv_o[u][ab].astype(bool), piv_o[v][ab].astype(bool)
                o_inter = int((ou & ov).sum())
                o_uni = int((ou | ov).sum())
                if o_uni >= 5:
                    o_jac = o_inter / o_uni
                    if o_jac >= 0.85:
                        edges.append((o_jac + agr * 0.01, u, v, f"oneoff_jac={o_jac:.2f},agr={agr:.3f}"))
                elif listings.loc[u, "booked_pct"] >= 0.10 and listings.loc[v, "booked_pct"] >= 0.10:
                    b_inter = int((bu & bv).sum())
                    b_uni = int((bu | bv).sum())
                    if b_uni > 0 and b_inter / b_uni >= 0.99 and listings.loc[u, "court_id"] == listings.loc[v, "court_id"]:
                        edges.append((1.0, u, v, f"exact_same_cid,agr={agr:.3f}"))

        edges.sort(key=lambda x: x[0], reverse=True)
        parent = {k: k for k in active_keys}
        comp_members = {k: {k} for k in active_keys}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for _score, u, v, _reason in edges:
            ru, rv = find(u), find(v)
            if ru == rv:
                continue
            merged = comp_members[ru] | comp_members[rv]
            major_counts: dict[str, int] = {}
            ok = True
            for m in merged:
                sp = listings.loc[m, "sport"]
                if sp in MAJOR_SPORTS:
                    major_counts[sp] = major_counts.get(sp, 0) + 1
                    if major_counts[sp] > 1:
                        ok = False
                        break
            if ok:
                parent[rv] = ru
                comp_members[ru] = merged
                del comp_members[rv]

        surf_map: dict[str, str] = {}
        for idx, (_r, members) in enumerate(sorted(comp_members.items()), 1):
            sid = f"S{idx:02d}"
            for m in members:
                surf_map[m] = sid
            if len(members) > 1:
                desc = " + ".join(sorted(f"{listings.loc[m, 'sport']}({listings.loc[m, 'court_id']})" for m in members))
                audit_rows.append({
                    "venue_id": vid, "venue": vname, "surface_id": sid, "action": "merged_surface",
                    "listings": desc, "n_listings": len(members),
                    "booked_pct": round(float(np.mean([listings.loc[m, "booked_pct"] for m in members])), 3),
                    "min_price_inr": float(np.min([listings.loc[m, "med_price"] for m in members])),
                    "max_price_inr": float(np.max([listings.loc[m, "med_price"] for m in members])),
                    "note": "pattern-verified shared surface",
                })

        sub = vdf[~vdf["listing_key"].isin(composite_keys)].copy()
        sub["surface_id"] = sub["listing_key"].map(surf_map)
        sub["booked_price"] = sub["price_inr"].where(sub["booked"])

        agg = sub.groupby(["venue_id", "surface_id", "booking_date", "slot_time"], sort=False).agg(
            venue_name=("venue_name", "first"), city=("city", "first"), host_type=("host_type", "first"),
            sport=("sport", lambda s: " / ".join(sorted(set(s)))),
            listings=("sport", "size"),
            slot_hours=("slot_hours", "first"), start_hour=("start_hour", "first"),
            weekend=("weekend", "first"), is_sunday=("is_sunday", "first"),
            peak=("peak", "first"), prime_window=("prime_window", "first"),
            booked=("booked", "any"), standing=("standing", "any"), oneoff=("oneoff", "any"),
            price_min=("price_inr", "min"), price_inr=("price_inr", "mean"),
            booked_price_min=("booked_price", "min"), booked_price=("booked_price", "mean"),
            day1_partial=("day1_partial", "first"),
        ).reset_index()
        agg["standing"] &= agg["booked"]
        agg["oneoff"] = agg["booked"] & ~agg["standing"]
        agg["booked_price_min"] = agg["booked_price_min"].fillna(agg["price_min"])
        agg["booked_price"] = agg["booked_price"].fillna(agg["price_inr"])

        # 3. Three-tier block classification
        surf_util = agg.groupby("surface_id")["booked"].transform("mean")
        agg["block_dead"] = surf_util >= DEAD_SURFACE_THRESH
        for sid, sgrp in agg[agg["block_dead"]].groupby("surface_id"):
            audit_rows.append({
                "venue_id": vid, "venue": vname, "surface_id": sid, "action": "dead_surface_blocked",
                "listings": sgrp["sport"].iloc[0], "n_listings": int(sgrp["listings"].iloc[0]),
                "booked_pct": round(float(sgrp["booked"].mean()), 3),
                "min_price_inr": float(sgrp["price_min"].median()),
                "max_price_inr": float(sgrp["price_inr"].median()),
                "note": f">= {DEAD_SURFACE_THRESH:.0%} booked across window (locked inventory)",
            })

        # Tier 2: venue-wide simultaneous block (only on multi-sport venues with >= 3 active surfaces)
        active_sub = agg[~agg["block_dead"]]
        n_active_surfs = int(active_sub["surface_id"].nunique())
        n_active_sports = int(sub.loc[sub["surface_id"].isin(active_sub["surface_id"].unique()), "sport"].nunique())
        agg["block_venue_closure"] = False
        if n_active_surfs >= 3 and n_active_sports >= 2:
            ts_all = active_sub.groupby(["booking_date", "slot_time"]).agg(
                all_b=("booked", "all"), any_st=("standing", "any"), n_s=("surface_id", "nunique")
            ).reset_index()
            ts_all["all_booked"] = ts_all["all_b"] & (ts_all["n_s"] >= n_active_surfs)
            ts_all["smin"] = ts_all["slot_time"].str.split(" - ", n=1).str[0].map(_minutes)
            ts_all = ts_all.sort_values(["booking_date", "smin"])
            long_run = np.zeros(len(ts_all), dtype=bool)
            for _bdate, grp in ts_all.groupby("booking_date", sort=False):
                ab = grp["all_booked"].to_numpy()
                idx_arr = grp.index.to_numpy()
                run = 0
                for k_i, val in enumerate(ab):
                    if val:
                        run += 1
                    else:
                        if run >= CLOSURE_CONTIG_SLOTS:
                            long_run[idx_arr[k_i - run:k_i]] = True
                        run = 0
                if run >= CLOSURE_CONTIG_SLOTS:
                    long_run[idx_arr[len(ab) - run:]] = True
            ts_all["is_vc"] = ts_all["all_booked"] & (ts_all["any_st"] | long_run)
            vc_set = set(zip(ts_all.loc[ts_all["is_vc"], "booking_date"], ts_all.loc[ts_all["is_vc"], "slot_time"]))
            agg["block_venue_closure"] = (
                np.array([((d, t) in vc_set) for d, t in zip(agg["booking_date"], agg["slot_time"])], dtype=bool)
                & (~agg["block_dead"])
            )

        # Tier 3: school & college weekday daytime standing blocks (05:00-15:59 Mon-Fri)
        agg["block_school_day"] = (
            agg["host_type"].isin(["school", "college"]) & (~agg["weekend"])
            & (agg["start_hour"] >= 5) & (agg["start_hour"] < 16)
            & agg["standing"] & (~agg["block_dead"])
        )

        agg["is_blocked"] = agg["block_dead"] | agg["block_venue_closure"] | agg["block_school_day"]
        agg["booked_clean"] = agg["booked"] & (~agg["is_blocked"])
        agg["standing_clean"] = agg["standing"] & (~agg["is_blocked"])
        agg["oneoff_clean"] = agg["oneoff"] & (~agg["is_blocked"])
        # Prime-revenue window (Mon-Sat 6 PM-12 AM + Sun All Day), excluding dead surfaces & venue closures
        agg["in_prime_clean"] = agg["prime_window"] & (~agg["block_dead"]) & (~agg["block_venue_closure"])
        agg["booked_prime"] = agg["booked"] & agg["in_prime_clean"]
        agg["standing_prime"] = agg["standing"] & agg["in_prime_clean"]
        agg["oneoff_prime"] = agg["oneoff"] & agg["in_prime_clean"]
        frames.append(agg)

    phys = pd.concat(frames, ignore_index=True)
    phys["days_ahead"] = (pd.to_datetime(phys["booking_date"]) - pd.to_datetime(phys["booking_date"]).min()).dt.days
    audit_df = pd.DataFrame(audit_rows)
    return phys, audit_df


def _summarise(g: pd.DataFrame) -> pd.Series:
    h = g["slot_hours"]
    # Primary metric: Prime revenue-generating window (Mon-Sat 6 PM-12 AM + Sun All Day), non-dead & non-closure
    pm = g["in_prime_clean"]
    avail_p = h[pm].sum()
    booked_p = (h * g["booked_prime"]).sum()
    stand_p = (h * g["standing_prime"]).sum()
    oneoff_p = (h * g["oneoff_prime"]).sum()
    rate_p = g.loc[pm, "price_inr"].sum()
    booked_inr_p = (g["booked_price"] * g["booked_prime"]).sum()
    booked_inr_floor_p = (g["booked_price_min"] * g["oneoff_prime"]).sum()

    # Full-day cleaned comparison (excluding dead courts, venue closures, and school/college weekday daytime blocks)
    cm = ~g["is_blocked"]
    avail_total = h.sum()
    avail_fd = h[cm].sum()
    blocked_h = h[g["is_blocked"]].sum()
    booked_fd = (h * g["booked_clean"]).sum()
    rate_fd = g.loc[cm, "price_inr"].sum()
    booked_inr_fd = (g["booked_price"] * g["booked_clean"]).sum()
    booked_inr_floor_fd = (g["booked_price_min"] * g["oneoff_clean"]).sum()
    blocked_inr = (g["booked_price"] * (g["booked"] & g["is_blocked"])).sum()

    def util_p(mask):
        m = mask & pm
        a = h[m].sum()
        return (h[m] * g.loc[m, "booked_prime"]).sum() / a if a else np.nan

    d13 = g[(g["days_ahead"] >= 1) & (g["days_ahead"] <= 3)]
    d13_days = d13["booking_date"].nunique()
    d13_oo_runrate = ((d13["booked_price"] * d13["oneoff_prime"]).sum() / d13_days * 30.0) if d13_days else np.nan

    return pd.Series({
        "court_hours_available": avail_p,
        "court_hours_available_fullday": avail_fd,
        "court_hours_available_total": avail_total,
        "court_hours_blocked": blocked_h,
        "blocked_hours_share": blocked_h / avail_total if avail_total else np.nan,
        "court_hours_booked": booked_p,
        "utilisation": booked_p / avail_p if avail_p else np.nan,
        "utilisation_standing": stand_p / avail_p if avail_p else np.nan,
        "utilisation_oneoff": oneoff_p / avail_p if avail_p else np.nan,
        "fullday_utilisation": booked_fd / avail_fd if avail_fd else np.nan,
        "utilisation_raw_phys": (h * g["booked"]).sum() / avail_total if avail_total else np.nan,
        "utilisation_peak": util_p(g["peak"]),
        "utilisation_offpeak": util_p(~g["peak"]),
        "utilisation_weekday": util_p(~g["is_sunday"]),
        "utilisation_weekend": util_p(g["is_sunday"]),
        "ratecard_inr": rate_p,
        "fullday_ratecard_inr": rate_fd,
        "booked_inr": booked_inr_p,
        "booked_inr_floor": booked_inr_floor_p,
        "booked_inr_oneoff": (g["booked_price"] * g["oneoff_prime"]).sum(),
        "booked_inr_standing": (g["booked_price"] * g["standing_prime"]).sum(),
        "fullday_booked_inr": booked_inr_fd,
        "fullday_booked_inr_floor": booked_inr_floor_fd,
        "blocked_inr_removed": blocked_inr,
        "days_1_3_oneoff_runrate_month": d13_oo_runrate,
        "yield": booked_inr_p / rate_p if rate_p else np.nan,
        "ratecard_inr_per_court_hour": rate_p / avail_p if avail_p else np.nan,
        "booked_inr_per_booked_hour": booked_inr_p / booked_p if booked_p else np.nan,
        "booked_inr_per_court_hour": booked_inr_p / avail_p if avail_p else np.nan,
    })


def site_ids() -> pd.Series:
    """Venue name → registry loc_id (S01…S32)."""
    locs = pd.read_csv(FEATURES / "locations.csv")
    ex = locs[locs["kind"] == "existing"]
    return pd.Series(ex["loc_id"].to_numpy(), index=ex["name"].to_numpy())


def build(p: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    p = load_slots() if p is None else p
    phys, audit_df = physical_slots(p)
    days = p["booking_date"].nunique()
    month = 30.0 / days

    raw = p.assign(v=p["price_inr"] * p["booked"]).groupby("venue_name")["v"].sum()
    v = phys.groupby("venue_name").apply(_summarise, include_groups=False)
    info = p.groupby("venue_name").agg(
        venue_id=("venue_id", "first"), city=("city", "first"), sports=("sport", lambda s: ", ".join(sorted(set(s)))),
        n_sports=("sport", "nunique"), courts=("court_id", lambda s: s.groupby(p.loc[s.index, "sport_id"]).nunique().sum()),
        shared_listings=("shared_ground", "sum"))
    surf_info = phys.groupby("venue_name").agg(
        host_type=("host_type", "first"),
        physical_surfaces=("surface_id", "nunique"),
        dead_surfaces=("surface_id", lambda s: s[phys.loc[s.index, "block_dead"]].nunique()),
    )
    v = info.join(surf_info).join(v)
    v["active_surfaces"] = (v["physical_surfaces"] - v["dead_surfaces"]).clip(lower=0)
    v["booked_inr_raw"] = raw
    v["booked_inr_raw_month"] = v["booked_inr_raw"] * month
    v["booked_inr_month"] = v["booked_inr"] * month
    v["booked_inr_ceiling_month"] = v["booked_inr_month"]
    v["booked_inr_floor_month"] = v["booked_inr_floor"] * month
    v["booked_inr_per_surface_month"] = v["booked_inr_month"] / v["active_surfaces"].replace(0, np.nan)
    v["fullday_booked_inr_month"] = v["fullday_booked_inr"] * month
    v["fullday_booked_inr_floor_month"] = v["fullday_booked_inr_floor"] * month
    v["ratecard_inr_month"] = v["ratecard_inr"] * month
    v["fullday_ratecard_inr_month"] = v["fullday_ratecard_inr"] * month
    ids = site_ids()
    v.insert(0, "site_id", [ids.get(n, "") for n in v.index])
    v["in_model_registry"] = v["site_id"] != ""
    v["status"] = np.where(v["court_hours_booked"] == 0, "no bookings in window: likely not trading yet",
                           np.where(v["in_model_registry"], "", "not in the location registry (no catchment features)"))
    v["window_days"] = days
    v["window"] = f"{p['booking_date'].min()} to {p['booking_date'].max()}"
    v["scraped_at_utc"] = p["scraped_at_utc"].iloc[0]
    v = v.sort_values("booked_inr", ascending=False)
    v.insert(1, "rank_revenue", np.arange(1, len(v) + 1))
    v["rank_utilisation"] = v["utilisation"].rank(ascending=False, method="min").astype(int)
    v["rank_inr_per_court_hour"] = v["booked_inr_per_court_hour"].rank(ascending=False, method="min").astype(int)
    v = v.reset_index().rename(columns={"venue_name": "venue"})

    vs = phys.assign(sport_key=phys["sport"]).groupby(["venue_name", "sport_key"]).apply(
        _summarise, include_groups=False).reset_index().rename(columns={"venue_name": "venue", "sport_key": "sport"})
    vs.insert(0, "site_id", [ids.get(n, "") for n in vs["venue"]])
    return v, vs, audit_df


def actuals_template(v: pd.DataFrame) -> pd.DataFrame:
    """The registry venues in data/pilot/playall_actuals_TEMPLATE.csv's columns."""
    r = v[v["in_model_registry"]].copy()
    start, end = r["window"].iat[0].split(" to ")
    return pd.DataFrame({
        "site_id": r["site_id"].str[1:].astype(int), "venue": r["venue"], "city": r["city"],
        "period_start": start, "period_end": end, "months_in_period": round(r["window_days"].iat[0] / 30.0, 2),
        "revenue_inr": r["booked_inr"].round(0), "bookings": np.nan,
        "booked_court_hours": r["court_hours_booked"].round(1),
        "available_court_hours": r["court_hours_available"].round(1),
        "opened_month": np.nan, "operating_hours_per_day": np.nan, "host_type": np.nan,
        "notes": "scraped forward book at list price (playall.in, booked flag incl. standing blocks)",
    }).sort_values("site_id")


# ── Historical (scrape_historical_full.py) ──────────────────────────────────
OUT_DIR = ROOT / "playall_scrape_output"
HIST_COURT_DAYS = OUT_DIR / "historical_court_days.csv.gz"
HIST_DAILY = OUT_DIR / "historical_daily_summary.csv"
LAUNCH = OUT_DIR / "venue_launch_dates.csv"
VENUES_RAW = OUT_DIR / "venues_raw.json"
STEADY_AFTER_DAYS = 91          # the first 3 months after launch are ramp-up, outside the steady-state window
TRAILING_DAYS = 365
BLOCK_WEEKS = 8                 # standing block = booked on this many consecutive same weekdays
YOUNG_MONTHS = 3

HOST_RULES = [   # (host type, words in name / address / about) — first match wins
    ("mall", ("mall",)),
    ("college", ("hindusthan college", "university")),
    ("school", ("school", "inter college", "vidyalaya", "vidya mandir", "bal mandir")),
]


def host_types(path: Path = VENUES_RAW) -> pd.Series:
    """venue_id → school / mall / college / standalone, parsed from the venue's name, address and about."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for v in raw:
        text = " ".join(str(v.get(k) or "") for k in ("name", "address", "about")).lower()
        out[v["id"]] = next((h for h, words in HOST_RULES if any(w in text for w in words)), "standalone")
    return pd.Series(out, name="host_type")


def _merge_shared(g: pd.DataFrame) -> pd.Series:
    """Shared-ground listings of one court on one day → one physical court-day (booked if either is)."""
    first = g.iloc[0]
    if len(g) == 1:
        return first
    same = g["starts"].nunique() == 1
    if not same:
        return g.loc[g["booked"].str.len().idxmax()]
    bits = np.array([[c == "1" for c in b] for b in g["booked"]])
    prices = np.array([[float(x) for x in p.split("|")] for p in g["prices"]])
    union = bits.any(axis=0)
    # price of a booked slot: the listing(s) it was booked under; unbooked: the average listing price
    bp = np.where(bits, prices, np.nan)
    price = np.where(union, np.nanmean(np.where(bits.any(0), bp, prices), axis=0), prices.mean(axis=0))
    out = first.copy()
    out["booked"] = "".join("1" if x else "0" for x in union)
    out["prices"] = "|".join(f"{x:g}" for x in price)
    return out


def physical_court_days(cd: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    cd = cd.merge(pairs[["venue_id", "sport_id", "shared_ground"]], on=["venue_id", "sport_id"], how="left")
    cd["shared_ground"] = cd["shared_ground"].fillna(False).astype(bool)
    cd = cd[cd["booked"].notna() & (cd["booked"] != "")]
    single = cd[~cd["shared_ground"]]
    sh = cd[cd["shared_ground"]]
    dup = sh.duplicated(["venue_id", "court_id", "booking_date"], keep=False)
    merged = (sh[dup].groupby(["venue_id", "court_id", "booking_date"], group_keys=False)
                     .apply(_merge_shared).reset_index(drop=True)) if dup.any() else sh.iloc[:0]
    return pd.concat([single, sh[~dup], merged], ignore_index=True)


def court_day_numbers(pc: pd.DataFrame) -> pd.DataFrame:
    """Hours and ₹ per physical court-day (prime = slots starting 6–10 PM)."""
    recs = []
    for r in pc.itertuples(index=False):
        st = np.array(str(r.starts).split("|"), dtype=int)
        du = np.array(str(r.durs).split("|"), dtype=float) / 60
        pr = np.array(str(r.prices).split("|"), dtype=float)
        b = np.frombuffer(r.booked.encode(), dtype=np.uint8) == ord("1")
        pk = (st >= 18 * 60) & (st < 22 * 60)
        recs.append((r.venue_id, r.booking_date, du.sum(), du[b].sum(), pr[b].sum(), pr.sum(),
                     du[pk].sum(), du[pk & b].sum()))
    return pd.DataFrame(recs, columns=["venue_id", "booking_date", "hours_available", "hours_booked",
                                       "booked_inr", "ratecard_inr", "prime_hours_available", "prime_hours_booked"])


def standing_share(pc: pd.DataFrame, end: pd.Timestamp) -> pd.Series:
    """Share of booked court-hours in the last BLOCK_WEEKS weeks that are standing weekly blocks."""
    start = end - pd.Timedelta(days=7 * BLOCK_WEEKS - 1)
    d = pc[(pd.to_datetime(pc["booking_date"]) >= start) & (pd.to_datetime(pc["booking_date"]) <= end)]
    recs = []
    for r in d.itertuples(index=False):
        st = str(r.starts).split("|")
        du = np.array(str(r.durs).split("|"), dtype=float) / 60
        dow = pd.Timestamp(r.booking_date).dayofweek
        for s_, h, b in zip(st, du, r.booked):
            recs.append((r.venue_id, r.sport_id, r.court_id, dow, s_, h, b == "1"))
    s = pd.DataFrame(recs, columns=["venue_id", "sport_id", "court_id", "dow", "start", "hours", "booked"])
    g = s.groupby(["venue_id", "sport_id", "court_id", "dow", "start"])["booked"]
    s["standing"] = g.transform("all") & (g.transform("size") >= BLOCK_WEEKS)
    s["bh"] = s["hours"] * s["booked"]
    s["sh"] = s["hours"] * s["standing"]
    v = s.groupby("venue_id")[["bh", "sh", "hours"]].sum()
    return pd.DataFrame({"standing_share_of_booked": v["sh"] / v["bh"].replace(0, np.nan),
                         "utilisation_oneoff_8w": (v["bh"] - v["sh"]) / v["hours"],
                         "utilisation_8w": v["bh"] / v["hours"]})


def build_historical() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(venue summary, venue x month) from the historical court-days."""
    cd = pd.read_csv(HIST_COURT_DAYS, dtype=str)
    pairs = pd.read_csv(OUT_DIR / "venue_sports.csv")
    pc = physical_court_days(cd, pairs)
    n = court_day_numbers(pc)
    n["date"] = pd.to_datetime(n["booking_date"])
    end = n["date"].max()

    launch = pd.read_csv(LAUNCH).set_index("venue_id")
    names = pairs.groupby("venue_id")[["venue_name", "city"]].first()
    n = n.join(launch["launch_date"], on="venue_id")
    n["steady"] = n["date"] >= pd.to_datetime(n["launch_date"]) + pd.Timedelta(days=STEADY_AFTER_DAYS)
    n["after_launch"] = n["date"] >= pd.to_datetime(n["launch_date"])
    n = n[n["after_launch"]]                       # days before the first booking are pre-launch, not demand

    n["month"] = n["date"].dt.to_period("M").astype(str)
    m = n.groupby(["venue_id", "month"]).agg(days=("date", "nunique"), hours_available=("hours_available", "sum"),
                                             hours_booked=("hours_booked", "sum"), booked_inr=("booked_inr", "sum"),
                                             ratecard_inr=("ratecard_inr", "sum"),
                                             prime_hours_available=("prime_hours_available", "sum"),
                                             prime_hours_booked=("prime_hours_booked", "sum"),
                                             steady=("steady", "all")).reset_index()
    m["utilisation"] = m["hours_booked"] / m["hours_available"]
    m["booked_inr_month_equiv"] = m["booked_inr"] / m["days"] * 30.44
    m = names.join(m.set_index("venue_id"), how="right").reset_index()
    first = pd.to_datetime(m["venue_id"].map(launch["launch_date"])).dt.to_period("M")
    m["months_since_launch"] = (pd.PeriodIndex(m["month"], freq="M") - first.values).map(lambda x: x.n)

    def window(mask, tag):
        w = n[mask].groupby("venue_id").agg(
            days=("date", "nunique"), ha=("hours_available", "sum"), hb=("hours_booked", "sum"),
            inr=("booked_inr", "sum"), rc=("ratecard_inr", "sum"), pa=("prime_hours_available", "sum"),
            pb=("prime_hours_booked", "sum"))
        return pd.DataFrame({f"utilisation_{tag}": w["hb"] / w["ha"],
                             f"utilisation_prime_{tag}": w["pb"] / w["pa"],
                             f"booked_inr_month_{tag}": w["inr"] / w["days"] * 30.44,
                             f"ratecard_inr_month_{tag}": w["rc"] / w["days"] * 30.44,
                             f"yield_{tag}": w["inr"] / w["rc"],
                             f"booked_inr_per_court_hour_{tag}": w["inr"] / w["ha"],
                             f"days_{tag}": w["days"]})

    last12 = n["date"] > end - pd.Timedelta(days=TRAILING_DAYS)
    last3 = n["date"] > end - pd.Timedelta(days=91)
    v = (names.join(launch[["launch_date", "venue_age_months", "launch_censored"]], how="left")
              .join(host_types())
              .join(window(last12 & n["steady"], "12m_steady"))
              .join(window(last12, "12m"))
              .join(window(last3, "3m"))
              .join(window(n["after_launch"], "since_launch"))
              .join(standing_share(pc, end)))
    v["young_venue"] = v["venue_age_months"] < YOUNG_MONTHS
    v["flag"] = np.select(
        [v["launch_date"].isna(), v["young_venue"], v["days_12m_steady"].fillna(0) < 60],
        ["no bookings in the 2-year window", f"opened < {YOUNG_MONTHS} months ago: ramp-up, no steady state",
         "< 60 steady-state days in the last 12 months"], "")
    ids = site_ids()
    v.insert(0, "site_id", [ids.get(NAME_FIX.get(nm, nm), "") for nm in v["venue_name"]])
    v["venue_name"] = v["venue_name"].replace(NAME_FIX)
    v = v.sort_values("booked_inr_month_12m_steady", ascending=False)
    v.insert(1, "rank_revenue_hist", np.arange(1, len(v) + 1))
    v["history_end"] = end.date().isoformat()
    return v.reset_index(), m


def actuals_template_hist(v: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """The registry venues in the actuals-template format, from the steady-state last 12 months."""
    r = v[v["site_id"] != ""].copy()
    end = pd.Timestamp(r["history_end"].iat[0])
    return pd.DataFrame({
        "site_id": r["site_id"].str[1:].astype(int), "venue": r["venue_name"], "city": r["city"],
        "period_start": (end - pd.Timedelta(days=TRAILING_DAYS - 1)).date().isoformat(),
        "period_end": end.date().isoformat(), "months_in_period": (r["days_12m_steady"] / 30.44).round(1),
        "revenue_inr": (r["booked_inr_month_12m_steady"] * r["days_12m_steady"] / 30.44).round(0),
        "bookings": np.nan,
        "booked_court_hours": np.nan, "available_court_hours": np.nan,
        "opened_month": pd.to_datetime(r["launch_date"]).dt.strftime("%Y-%m"),
        "operating_hours_per_day": np.nan, "host_type": r["host_type"],
        "notes": "playall.in historical slot scrape, steady-state days of the last 12 months, list price, "
                 "booked flag incl. standing blocks",
    }).sort_values("site_id")


def main_historical() -> None:
    v, m = build_historical()
    v.to_csv(FEATURES / "venue_performance_hist.csv", index=False)
    m.to_csv(FEATURES / "venue_month_performance.csv", index=False)
    actuals_template_hist(v, m).to_csv(ACTUALS_OUT, index=False)
    (FEATURES / "venue_performance_hist.meta.json").write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": HIST_COURT_DAYS.name, "history_end": v["history_end"].iat[0],
        "steady_state": f"days from launch + {STEADY_AFTER_DAYS} days; trailing {TRAILING_DAYS} days",
        "launch": "first date with any booked slot (venue_launch_dates.csv); earlier days are excluded",
        "shared_grounds": "listings of the same court on the same day merged (booked if either is)",
        "standing_block": f"booked on all of the last {BLOCK_WEEKS} same weekdays at that court and start time",
        "host_type": "parsed from name / address / about (venues_raw.json)"}, indent=2), encoding="utf-8")
    cols = ["rank_revenue_hist", "venue_name", "host_type", "venue_age_months", "booked_inr_month_12m_steady",
            "utilisation_12m_steady", "utilisation_prime_12m_steady", "standing_share_of_booked", "flag"]
    with pd.option_context("display.width", 220, "display.float_format", "{:,.2f}".format):
        print(v[cols].to_string(index=False))
    print(f"\nWrote venue_performance_hist.csv, venue_month_performance.csv and {ACTUALS_OUT.name} (historical)")


def main() -> None:
    v, vs, audit_df = build()
    FEATURES.mkdir(parents=True, exist_ok=True)
    v.to_csv(FEATURES / "venue_performance.csv", index=False)
    vs.to_csv(FEATURES / "venue_sport_performance.csv", index=False)
    audit_df.to_csv(AUDIT_OUT, index=False)
    meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": str(SCRAPE.name),
        "rows": len(v),
        "window": v["window"].iat[0],
        "price_unit": "price of the slot (30-min or 60-min)",
        "surface_deduplication": (
            "pattern-aware cross-sport deduplication (API shared_ground flag OR >=98% booked agreement & >=85% "
            "one-off Jaccard; guarded against merging same major sport; 9v9 composite turfs excluded). "
            f"Audit log: {AUDIT_OUT.name}"
        ),
        "prime_window": "Mon-Sat 6:00 PM - 12:00 AM + Sunday All Day (primary metric across all venues)",
        "block_removal": (
            f"3-tier non-customer block removal: (1) dead surfaces >= {DEAD_SURFACE_THRESH:.0%} booked; "
            f"(2) multi-sport venue-wide simultaneous blocks (>=3 active surfaces, >=2 sports, standing or "
            f">={CLOSURE_CONTIG_SLOTS} contiguous 30-min slots); (3) school & college weekday 05:00-15:59 standing blocks "
            "(used in full-day cleaned comparison). Primary metrics use the prime window excluding dead/closure blocks."
        ),
        "revenue_series": (
            "booked_inr_month / booked_inr_ceiling_month (prime-window cleaned ceiling), "
            "booked_inr_floor_month (prime-window one-off at cheapest listing price), "
            "booked_inr_per_surface_month (prime ceiling / active surfaces), "
            "fullday_booked_inr_month (full-day cleaned ceiling), "
            "booked_inr_raw_month (uncleaned raw sum), days_1_3_oneoff_runrate_month (prime Days 1-3 one-off scaled to 30d)."
        ),
        "standing_block": f"booked on every same weekday in the window (>= {MIN_WEEKDAY_OCCURRENCES} occurrences)",
        "day1": "partly elapsed at scrape time; kept (flag day1_partial in the slot table)",
    }
    (FEATURES / "venue_performance.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    actuals_template(v).to_csv(ACTUALS_OUT, index=False)
    cols = ["rank_revenue", "venue", "city", "host_type", "active_surfaces",
            "booked_inr_floor_month", "booked_inr_month", "booked_inr_per_surface_month",
            "fullday_booked_inr_month", "utilisation", "fullday_utilisation"]
    with pd.option_context("display.width", 220, "display.float_format", "{:,.2f}".format):
        print(v[cols].to_string(index=False))
    print(f"\nWrote {FEATURES / 'venue_performance.csv'}, venue_sport_performance.csv, {AUDIT_OUT.name} and {ACTUALS_OUT.name}")
    if HIST_COURT_DAYS.exists() and LAUNCH.exists():
        print("\n── Historical (scrape_historical_full.py) ──")
        main_historical()


if __name__ == "__main__":
    main()
