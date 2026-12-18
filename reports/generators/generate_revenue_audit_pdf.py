"""Build PlayAll_Revenue_Data_Audit_2026-12-16.pdf from local scrape & model outputs.

Produces a critical, data-verified audit of:
  1. Errors in the previous (2026-12-08) revenue dataset
  2. Before vs. after venue-level impact (all 33 venues)
  3. Critical assessment of the current cleaned dataset (2026-12-16), including
     ground-truth validation against Noida 73's 2-year historical actuals
  4. An explicit register of known mistakes & unresolved blind spots (including
     known imperfections in the current cleaned pipeline itself)
  5. Concrete calibration roadmap

    .venv/Scripts/python.exe generate_revenue_audit_pdf.py
"""

from __future__ import annotations

import html
from datetime import date
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright

import revenue

PRED = ROOT / "data" / "pilot" / "predictions"
FEAT = ROOT / "data" / "features"
OUT_PDF = ROOT / "reports" / "pdf" / "PlayAll_Revenue_Data_Audit_2026-12-16.pdf"
OUT_HTML = ROOT / "playall_scrape_output" / "revenue_audit_report.html"

NAVY, BLUE, GOLD = "#162453", "#2C50C9", "#E4BF50"
RED, AMBER, GREEN = "#B91C1C", "#B45309", "#15803D"
SLATE = "#475569"


def fmt_lakh(v: float) -> str:
    if pd.isna(v):
        return "—"
    if v == 0:
        return "₹0"
    if abs(v) >= 1e7:
        return f"₹{v / 1e7:.2f} Cr"
    return f"₹{v / 1e5:.2f}L"


def fmt_inr(v: float) -> str:
    if pd.isna(v):
        return "—"
    return f"₹{v:,.0f}"


def compute_audit_data() -> dict:
    old = pd.read_csv(PRED / "revenue_ranking_2026-12-08.csv")
    new = pd.read_csv(PRED / "revenue_ranking_2026-12-16.csv")
    audit = pd.read_csv(FEAT / "surface_dedup_audit.csv")
    p = revenue.load_slots(ROOT / "playall_scrape_output" / "price_points_all.csv")
    ht = revenue.host_types(ROOT / "playall_scrape_output" / "venues_raw.json")
    p["host_type"] = p["venue_id"].map(ht).fillna("standalone")

    old_act = old[old["booked_inr_month"] > 0]
    new_act = new[new["booked_inr_month"] > 0]

    # Dead courts (>=90% booked)
    cg = p.groupby(["venue_name", "sport", "court_id"]).agg(
        booked_pct=("booked", "mean"),
        stand_pct=("standing", "mean"),
        med_price=("price_inr", "median"),
        booked_inr=("price_inr", lambda s: (s * p.loc[s.index, "booked"]).sum()),
    ).reset_index()
    dead_courts = cg[cg["booked_pct"] >= 0.90].sort_values("booked_inr", ascending=False)

    # DIS Dwarka breakdown
    dw = p[p["venue_id"] == "play0016"]
    dw_grp = dw.groupby(["sport", "court_id"]).agg(
        booked_pct=("booked", "mean"),
        stand_pct=("standing", "mean"),
        med_price=("price_inr", "median"),
        booked_inr=("price_inr", lambda s: (s * dw.loc[s.index, "booked"]).sum()),
        oneoff_inr=("price_inr", lambda s: (s * dw.loc[s.index, "oneoff"]).sum()),
        shared=("shared_ground", "first"),
    ).reset_index().sort_values("booked_inr", ascending=False)

    # School weekday daytime 05-16 vs total old booked
    phys_old_school = p[p["host_type"] == "school"]
    # Use deduplicated physical slots? Compute from old logic:
    sch_wk_day = phys_old_school[(~phys_old_school["weekend"]) & (phys_old_school["start_hour"] >= 5) & (phys_old_school["start_hour"] < 16)]

    # College daytime 09-16 check (Hindusthan College Coimbatore)
    col = p[p["host_type"] == "college"]
    col_day = col[(col["start_hour"] >= 9) & (col["start_hour"] < 16)]
    col_day_util = (col_day["slot_hours"] * col_day["booked"]).sum() / col_day["slot_hours"].sum()
    col_day_stand = (col_day["slot_hours"] * col_day["standing"]).sum() / col_day["slot_hours"].sum()

    # Merge old & new per venue
    m = old[["venue", "city", "rank_revenue", "courts", "booked_inr_month", "utilisation",
             "revenue_pct_of_expected", "verdict"]].rename(columns={
        "rank_revenue": "old_rk", "booked_inr_month": "old_inr", "utilisation": "old_u",
        "revenue_pct_of_expected": "old_pct", "verdict": "old_verdict"
    }).merge(
        new[["venue", "host_type", "rank_revenue", "active_surfaces", "physical_surfaces", "dead_surfaces",
             "blocked_hours_share", "booked_inr_floor_month", "booked_inr_month",
             "booked_inr_per_surface_month", "fullday_booked_inr_month",
             "booked_inr_raw_month", "days_1_3_oneoff_runrate_month", "utilisation",
             "fullday_utilisation", "utilisation_oneoff", "revenue_pct_of_expected", "verdict"]].rename(columns={
            "rank_revenue": "new_rk", "booked_inr_month": "prime_inr", "booked_inr_floor_month": "floor_inr",
            "booked_inr_per_surface_month": "per_surf_inr", "fullday_booked_inr_month": "ceil_inr",
            "booked_inr_raw_month": "raw_inr", "days_1_3_oneoff_runrate_month": "d13_inr",
            "utilisation": "prime_u", "fullday_utilisation": "new_u", "utilisation_oneoff": "new_oo_u",
            "revenue_pct_of_expected": "new_pct", "verdict": "new_verdict"
        }),
        on="venue", how="outer"
    ).sort_values("new_rk")
    m["inflation_x"] = m["old_inr"] / m["ceil_inr"].replace(0, np.nan)

    # Noida 73 historical actuals vs forward
    cp_dir = ROOT / "playall_scrape_output" / "historical_checkpoints"
    n73_hist = []
    sport_map = {"SP001": "Badminton", "SP003": "Box Cricket", "SP012": "Pickleball"}
    n73_fwd = p[p["venue_id"] == "play0001"]
    for sp_id, sp_name in sport_map.items():
        fp = cp_dir / f"play0001__{sp_id}.csv.gz"
        df = pd.read_csv(fp, dtype=str)
        df = df[df["booked"].notna() & (df["booked"] != "")]
        recs = []
        for r in df.itertuples(index=False):
            st = np.array(str(r.starts).split("|"), dtype=int)
            du = np.array(str(r.durs).split("|"), dtype=float) / 60.0
            pr = np.array(str(r.prices).split("|"), dtype=float)
            b = np.frombuffer(r.booked.encode(), dtype=np.uint8) == ord("1")
            pk = (st >= 18 * 60) & (st < 22 * 60)
            recs.append((r.booking_date, du.sum(), du[b].sum(), pr[b].sum(), du[pk].sum(), du[pk & b].sum()))
        h = pd.DataFrame(recs, columns=["date", "av", "bk", "inr", "pk_av", "pk_bk"])
        h["date"] = pd.to_datetime(h["date"])
        l12 = h[h["date"] > h["date"].max() - pd.Timedelta(days=365)]
        fsub = n73_fwd[n73_fwd["sport"] == sp_name]
        f_av = fsub["slot_hours"].sum()
        f_bk = (fsub["slot_hours"] * fsub["booked"]).sum()
        f_pk_av = fsub.loc[fsub["peak"], "slot_hours"].sum()
        f_pk_bk = (fsub.loc[fsub["peak"], "slot_hours"] * fsub.loc[fsub["peak"], "booked"]).sum()
        f_inr = (fsub["price_inr"] * fsub["booked"]).sum()
        h_inr_mo = l12["inr"].sum() / l12["date"].nunique() * 30.44
        n73_hist.append({
            "sport": sp_name,
            "hist_days": int(l12["date"].nunique()),
            "fwd_util": f_bk / f_av if f_av else 0.0,
            "fwd_pk": f_pk_bk / f_pk_av if f_pk_av else 0.0,
            "fwd_inr": f_inr,
            "hist_util": l12["bk"].sum() / l12["av"].sum(),
            "hist_pk": l12["pk_bk"].sum() / l12["pk_av"].sum(),
            "hist_inr_mo": h_inr_mo,
            "ratio": h_inr_mo / f_inr if f_inr else np.nan,
        })

    rank_rho = old_act.set_index("venue")["booked_inr_month"].corr(
        new_act.set_index("venue")["booked_inr_month"], method="spearman"
    )

    return {
        "rows_scraped": len(p),
        "old_total": old_act["booked_inr_month"].sum(),
        "prime_total": new[new["booked_inr_month"] > 0]["booked_inr_month"].sum(),
        "ceil_total": new[new["fullday_booked_inr_month"] > 0]["fullday_booked_inr_month"].sum(),
        "floor_total": new[new["booked_inr_floor_month"] > 0]["booked_inr_floor_month"].sum(),
        "d13_total": new[new["days_1_3_oneoff_runrate_month"] > 0]["days_1_3_oneoff_runrate_month"].sum(),
        "rank_rho": old_act.set_index("venue")["booked_inr_month"].corr(
            new.set_index("venue").reindex(old_act["venue"])["booked_inr_month"], method="spearman"
        ),
        "dead_courts": dead_courts,
        "dead_total_inr": dead_courts["booked_inr"].sum(),
        "dw_grp": dw_grp,
        "merged_count": int((audit["action"] == "merged_surface").sum()),
        "merged_venues": int(audit.loc[audit["action"] == "merged_surface", "venue"].nunique()),
        "comp_count": int((audit["action"] == "composite_excluded").sum()),
        "venues_df": m,
        "n73_hist": pd.DataFrame(n73_hist),
        "col_day_util": col_day_util,
        "col_day_stand": col_day_stand,
        "old_verdicts": old["verdict"].value_counts().to_dict(),
        "new_verdicts": new["verdict"].value_counts().to_dict(),
    }


def build_inflation_svg(m: pd.DataFrame) -> str:
    top = m[m["old_inr"] > 0].nlargest(12, "old_inr").copy()
    max_v = top["old_inr"].max()
    w, row_h, left, right = 680, 22, 185, 95
    bar_w = w - left - right
    h = 28 + len(top) * row_h + 18
    lines = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="font-family:Segoe UI,Arial,sans-serif;font-size:8.5px;">',
        f'<text x="{left}" y="12" fill="{SLATE}" font-weight="600">Old Reported ₹/mo (light red) vs. Cleaned Ceiling ₹/mo (navy)</text>',
    ]
    for i, r in enumerate(top.itertuples()):
        y = 22 + i * row_h
        w_old = max(2, r.old_inr / max_v * bar_w)
        w_new = max(2, r.ceil_inr / max_v * bar_w)
        short_name = r.venue.replace("PlayAll ", "")
        lines.append(f'<text x="{left - 6}" y="{y + 11}" text-anchor="end" fill="#1e293b" font-weight="500">{html.escape(short_name)}</text>')
        lines.append(f'<rect x="{left}" y="{y + 1}" width="{w_old:.1f}" height="14" rx="2" fill="#FECACA"/>')
        lines.append(f'<rect x="{left}" y="{y + 3}" width="{w_new:.1f}" height="10" rx="2" fill="{NAVY}"/>')
        ratio_txt = f"{r.inflation_x:.1f}×" if pd.notna(r.inflation_x) else "—"
        lbl = f"{fmt_lakh(r.old_inr)} → {fmt_lakh(r.ceil_inr)} ({ratio_txt})"
        lines.append(f'<text x="{left + w_old + 5:.1f}" y="{y + 11}" fill="#334155" font-size="7.8px">{lbl}</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def build_html(d: dict) -> str:
    m = d["venues_df"]
    dead_rows = "\n".join(
        f"<tr><td>{html.escape(r.venue_name.replace('PlayAll ', ''))}</td><td>{html.escape(r.sport)}</td>"
        f"<td class='num'>{r.court_id}</td><td class='num'>{r.booked_pct:.1%}</td>"
        f"<td class='num'>{r.stand_pct:.1%}</td><td class='num'>{fmt_inr(r.med_price)}</td>"
        f"<td class='num bold red'>{fmt_lakh(r.booked_inr)}</td></tr>"
        for r in d["dead_courts"].itertuples()
    )

    dw_rows = "\n".join(
        f"<tr><td>{html.escape(r.sport)}</td><td class='num'>{r.court_id}</td>"
        f"<td class='num'>{'Yes' if r.shared else 'No'}</td><td class='num'>{r.booked_pct:.1%}</td>"
        f"<td class='num'>{r.stand_pct:.1%}</td><td class='num'>{fmt_inr(r.med_price)}</td>"
        f"<td class='num'>{fmt_lakh(r.booked_inr)}</td><td class='num'>{fmt_lakh(r.oneoff_inr)}</td></tr>"
        for r in d["dw_grp"].itertuples()
    )

    venue_rows = "\n".join(
        f"<tr class='{'muted' if r.old_inr == 0 else ''}'>"
        f"<td class='num'>{int(r.old_rk)} → <b>{int(r.new_rk)}</b></td>"
        f"<td>{html.escape(r.venue.replace('PlayAll ', ''))}</td>"
        f"<td><span class='pill pill-{r.host_type}'>{r.host_type}</span></td>"
        f"<td class='num'>{int(r.courts)} → {int(r.active_surfaces)}</td>"
        f"<td class='num'>{fmt_lakh(r.old_inr)}</td>"
        f"<td class='num bold'>{fmt_lakh(r.prime_inr)}</td>"
        f"<td class='num'>{fmt_lakh(r.per_surf_inr)}</td>"
        f"<td class='num'>{fmt_lakh(r.ceil_inr)}</td>"
        f"<td class='num'>{r.prime_u:.0%} / {r.new_u:.0%}</td>"
        f"<td class='num {'red bold' if pd.notna(r.inflation_x) and r.inflation_x >= 3 else ''}'>"
        f"{f'{r.inflation_x:.1f}×' if pd.notna(r.inflation_x) else '—'}</td></tr>"
        for r in m.itertuples()
    )

    n73_rows = "\n".join(
        f"<tr><td><b>{r.sport}</b></td><td class='num'>{r.hist_days}d</td>"
        f"<td class='num'>{r.fwd_util:.1%} ({r.fwd_pk:.1%})</td><td class='num'>{fmt_lakh(r.fwd_inr)}</td>"
        f"<td class='num bold'>{r.hist_util:.1%} ({r.hist_pk:.1%})</td><td class='num bold green'>{fmt_lakh(r.hist_inr_mo)}</td>"
        f"<td class='num bold red'>{r.ratio:.2f}×</td></tr>"
        for r in d["n73_hist"].itertuples()
    )
    n73_hist_sum = d["n73_hist"]["hist_inr_mo"].sum()
    n73_fwd_sum = d["n73_hist"]["fwd_inr"].sum()

    svg_chart = build_inflation_svg(m)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>PlayAll Revenue Data Audit — Critical Review (16 Dec 2026)</title>
<style>
  @page {{ size: A4; margin: 15mm 13mm 15mm 13mm; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1e293b; font-size: 8.8pt; line-height: 1.42; margin: 0; }}
  .hero {{ background: {NAVY}; color: #fff; padding: 16px 20px; border-radius: 6px; border-bottom: 4px solid {GOLD}; margin-bottom: 12px; }}
  .hero h1 {{ margin: 0 0 4px 0; font-size: 16pt; letter-spacing: -0.2px; }}
  .hero .sub {{ color: #cbd5e1; font-size: 9pt; margin: 0; }}
  .hero .meta {{ color: {GOLD}; font-size: 7.8pt; margin-top: 6px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 12px; }}
  .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-top: 3px solid {BLUE}; border-radius: 4px; padding: 8px 10px; }}
  .kpi.warn {{ border-top-color: {RED}; background: #fef2f2; }}
  .kpi .lbl {{ font-size: 7.2pt; color: {SLATE}; text-transform: uppercase; font-weight: 600; }}
  .kpi .val {{ font-size: 13pt; font-weight: 700; color: {NAVY}; margin: 2px 0; }}
  .kpi.warn .val {{ color: {RED}; }}
  .kpi .note {{ font-size: 7.2pt; color: #64748b; }}
  h2 {{ color: {NAVY}; font-size: 11.5pt; border-bottom: 2px solid #e2e8f0; padding-bottom: 3px; margin: 14px 0 7px 0; page-break-after: avoid; }}
  h3 {{ color: {BLUE}; font-size: 9.6pt; margin: 10px 0 4px 0; page-break-after: avoid; }}
  p {{ margin: 0 0 6px 0; }}
  ul {{ margin: 3px 0 8px 0; padding-left: 17px; }}
  li {{ margin-bottom: 3px; }}
  .callout {{ padding: 9px 12px; border-radius: 4px; margin: 8px 0 10px 0; page-break-inside: avoid; }}
  .callout.danger {{ background: #fef2f2; border-left: 4px solid {RED}; }}
  .callout.amber {{ background: #fffbeb; border-left: 4px solid {AMBER}; }}
  .callout.info {{ background: #eff6ff; border-left: 4px solid {BLUE}; }}
  .callout b.title {{ display: block; margin-bottom: 2px; font-size: 9pt; }}
  table {{ width: 100%; border-collapse: collapse; margin: 6px 0 10px 0; font-size: 7.8pt; }}
  th {{ background: {NAVY}; color: #fff; text-align: left; padding: 4.5px 5px; font-weight: 600; }}
  td {{ padding: 3.5px 5px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  tr.muted td {{ color: #94a3b8; }}
  th.num, td.num {{ text-align: right; white-space: nowrap; }}
  .bold {{ font-weight: 700; }}
  .red {{ color: {RED}; }}
  .green {{ color: {GREEN}; }}
  .amber {{ color: {AMBER}; }}
  .small {{ font-size: 7.1pt; }}
  .pill {{ display: inline-block; padding: 1px 5px; border-radius: 8px; font-size: 6.8pt; font-weight: 600; text-transform: uppercase; }}
  .pill-school {{ background: #dbeafe; color: #1e40af; }}
  .pill-standalone {{ background: #dcfce7; color: #166534; }}
  .pill-mall {{ background: #fef3c7; color: #92400e; }}
  .pill-college {{ background: #f3e8ff; color: #6b21a8; }}
  .sev {{ display: inline-block; padding: 1px 6px; border-radius: 3px; font-size: 7pt; font-weight: 700; color: #fff; }}
  .sev-crit {{ background: {RED}; }}
  .sev-high {{ background: {AMBER}; }}
  .sev-med {{ background: {BLUE}; }}
  .pb {{ page-break-before: always; }}
  .compact td, .compact th {{ padding: 2.5px 4px; font-size: 7.2pt; }}
  .chart-box {{ border: 1px solid #e2e8f0; border-radius: 4px; padding: 8px 10px; background: #fff; margin: 8px 0; page-break-inside: avoid; }}
</style>
</head>
<body>

<div class="hero">
  <div class="meta">PlayAll Sports · Internal Data Integrity Audit · 16 December 2026</div>
  <h1>Revenue Data Audit: Errors in Previous Figures &amp; Critical Review of Current Dataset</h1>
  <p class="sub">Forensic audit of the playall.in slot-scrape revenue pipeline ({d['rows_scraped']:,} court-slot rows across 33 venues), comparison of 8 Dec vs. 16 Dec numbers, and an explicit register of known mistakes that still exist today.</p>
</div>

<div class="kpis">
  <div class="kpi warn">
    <div class="lbl">Previous Reported (8 Dec)</div>
    <div class="val">{fmt_lakh(d['old_total'])}/mo</div>
    <div class="note">Inflated ~3.6× by blocks &amp; dupes</div>
  </div>
  <div class="kpi">
    <div class="lbl">Prime-Hours Cleaned (16 Dec)</div>
    <div class="val">{fmt_lakh(d['prime_total'])}/mo</div>
    <div class="note">Mon–Sat 6 PM–12 AM + Sun All Day</div>
  </div>
  <div class="kpi">
    <div class="lbl">Full-Day Cleaned (16 Dec)</div>
    <div class="val">{fmt_lakh(d['ceil_total'])}/mo</div>
    <div class="note">Deduped; school/college day removed</div>
  </div>
  <div class="kpi">
    <div class="lbl">Prime Floor (One-Off)</div>
    <div class="val">{fmt_lakh(d['floor_total'])}/mo</div>
    <div class="note">Old vs. Prime rank corr: ρ = {d['rank_rho']:.3f}</div>
  </div>
</div>

<div class="callout danger">
  <b class="title">Executive Verdict — Do Not Present Either Dataset as Actual Financial Revenue</b>
  The previous 8 Dec revenue dataset (<b>{fmt_lakh(d['old_total'])}/mo</b>, ₹41.7 Cr annualised) was severely flawed—inflated <b>2× to 25.8×</b> across multi-sport and school-campus venues by treating blocked school hours, permanently locked courts, and duplicate cross-sport listings as paid revenue. The 16 Dec refinement adds the <b>Prime-Hours filter (Mon–Sat 6 PM–12 AM + Sun All Day = {fmt_lakh(d['prime_total'])}/mo)</b>, <b>Full-Day Cleaned ({fmt_lakh(d['ceil_total'])}/mo)</b>, and <b>active surface inventory</b> (resolving DIS vs. SVIS Dwarka: both now 2% prime util). <b>However, the current forward-scrape dataset is still NOT reliable as actual P&amp;L revenue:</b> Noida 73's 2-year history proves forward scrapes undercount real standalone revenue by <b>~2.2×</b>—and prime evening hours suffer the steepest forward truncation (dropping model LOVO ρ from <b>0.48</b> on Full-Day Cleaned to <b>0.13</b> on Prime-Only Forward), confirming why PlayAll's 1-week completed booking export for 10 venues is essential.
</div>

<h2>1. Errors in the Previous Revenue Data (8 Dec 2026 Pipeline)</h2>
<p>The flaw was not in the scraper (<code>playall_scraper.py</code> accurately captured 223,506 slot rows for 3 Dec 2026 – 1 Jan 2027), but in how <code>revenue.py</code> converted the API's boolean <code>booked</code> flag into rupees and utilisation.</p>

<h3>Error 1 — Unflagged Shared Surfaces Counted Multiple Times ({d['merged_count']} surface groups across {d['merged_venues']} venues)</h3>
<p>The previous <code>revenue.py</code> only merged cross-sport listings when playall.in explicitly set <code>shared_ground = True</code>. In reality, <b>23 of 32 active venues</b> had cross-sport listings with ≥95% identical booked/free timestamps where the API flag was <code>False</code>—most commonly Box Cricket + Futsal on the same turf, and 2–4 Pickleball courts painted onto Basketball courts. Every booking on one surface was counted 2× to 5×.</p>

<h3>Error 2 — Composite 9v9 Turf Listings Double-Counted ({d['comp_count']} venues: ₹36.48L/mo phantom revenue)</h3>
<p><code>Futsal (9v9)</code> is not a separate turf; it is the union of existing 5v5/7v7 turfs combined, locking automatically whenever either sub-turf is occupied. Previously it was summed at ₹1,900–₹2,500 per 30-min slot <i>on top of</i> the underlying turfs: <b>₹23.11L/mo</b> at DIS Dwarka and <b>₹13.37L/mo</b> at MGR Mogappair East.</p>

<h3>Error 3 — Permanently Locked / Dead Courts Counted as 97% Sold ({len(d['dead_courts'])} courts = {fmt_lakh(d['dead_total_inr'])}/mo)</h3>
<p>Because playall.in's API has no separate <code>blocked</code> status, offline or locked courts show <code>booked = true</code> from 6 AM to midnight every day (96.4%–96.6% across the 30-day window). Nine such courts generated <b>{fmt_lakh(d['dead_total_inr'])}/mo</b> of pure phantom revenue—including <b>83% of Orbit Mall Jaipur's entire reported revenue</b>:</p>

<table class="compact">
  <thead><tr><th>Venue</th><th>Sport</th><th class="num">Court</th><th class="num">Booked %</th><th class="num">Standing %</th><th class="num">Median 30m ₹</th><th class="num">Phantom ₹/mo</th></tr></thead>
  <tbody>{dead_rows}</tbody>
</table>

<h3>Error 4 — School-Campus Weekday Daytime Blocks Counted as Paid Customers (₹1.69 Cr/mo = 48.7% of Portfolio)</h3>
<p>At the 21 school-campus venues, <b>weekday 05:00–16:00 slots were 75.1% booked</b> (almost entirely recurring standing blocks), contributing <b>₹1.69 Cr/mo (57.7% of school revenue; 48.7% of total company revenue)</b>. Meanwhile, actual peak-evening (18:00–22:00) utilisation at school venues was only <b>12.5%</b>—<i>lower</i> than at standalone venues (15.3%). Treating school-hours locks as full-price revenue made school venues look 4.3× larger than standalones (₹13.98L vs ₹3.23L/venue) and caused 5 of the 6 "underperforming" model verdicts on 8 Dec to fall on standalone sites.</p>

<h3>Case Study — PlayAll DIS Dwarka (₹52.96L/mo Reported → ₹2.05L Ceiling / ₹0.97L Floor: 25.8× Inflation)</h3>
<table class="compact">
  <thead><tr><th>Sport</th><th class="num">Court</th><th class="num">API Shared?</th><th class="num">Booked %</th><th class="num">Standing %</th><th class="num">Med 30m ₹</th><th class="num">Old Booked ₹</th><th class="num">Old One-Off ₹</th></tr></thead>
  <tbody>{dw_rows}</tbody>
</table>
<p class="small"><b>Forensic note:</b> At DIS Dwarka, Box Cricket c1 == Futsal c1 (100%); Basketball c1 == Pickleball c1 (100%); Basketball c2 == Pickleball c2 == Pickleball c3 (100%); Box Cricket c2 &amp; c3 are 96.4%–96.6% permanently locked and equal Futsal (9v9) c1 (100% on c2 OR c3). Removing the 9v9 composite, 2 dead turfs, 5 duplicate listings, and school daytime blocks collapses DIS Dwarka from #1 (₹52.96L) to #19 (₹2.05L ceiling).</p>

<div class="pb"></div>
<h2>2. Before vs. After Impact Across All 33 Venues</h2>
<div class="chart-box">{svg_chart}</div>

<table class="compact">
  <thead>
    <tr>
      <th class="num">Rank (Old→Prime)</th><th>Venue</th><th>Host</th><th class="num">Courts→Active</th>
      <th class="num">Old ₹/mo</th><th class="num">Prime ₹/mo</th><th class="num">₹/Surface</th>
      <th class="num">Full-Day ₹/mo</th><th class="num">Prime / FD Util</th><th class="num">Old/FD</th>
    </tr>
  </thead>
  <tbody>{venue_rows}</tbody>
</table>

<p class="small"><b>Model Validation Finding (Prime-Only Forward vs. Full-Day Cleaned):</b> On <b>Full-Day Cleaned</b> utilisation (deduped + dead courts + school/college weekday daytime removed), Rivals-Only Ridge improved LOVO ρ to <b>0.48</b> (MAE <b>8.20 pts</b>, Revenue ρ <b>0.81</b>). On <b>Prime-Only Forward 30d</b> (Mon–Sat 6 PM–12 AM + Sun), LOVO utilisation ρ drops to <b>0.13</b> (Revenue ρ <b>0.63</b>) because 12 venues show 0%–7% forward prime utilisation—proving prime evening hours are heavily short-lead (booked 1–3 days ahead) and require PlayAll's completed 1-week actuals.</p>

<div class="pb"></div>
<h2>3. Critical Review of the Current Cleaned Dataset (16 Dec 2026)</h2>
<p>Fixing upward inflation (double-counting and blocks) solves only <b>half</b> of the measurement error. Our current cleaned dataset still suffers from severe <b>downward truncation bias</b>, <b>pricing blindness</b>, and <b>heuristic imperfections</b>.</p>

<h3>Ground-Truth Proof of Forward-Book Truncation: PlayAll Noida 73 (2-Year History vs. Forward Scrape)</h3>
<p>Before PlayAll closed its historical availability endpoint on 4 Dec 2026, <code>scrape_historical_full.py</code> captured <b>730 days (Dec 2024 – Dec 2026)</b> of actual completed bookings for <b>PlayAll Noida 73</b> (standalone). Comparing its last 12 months of ground-truth actuals against the 30-day forward scrape reveals a massive <b>~2.2× undercount</b>:</p>

<table>
  <thead>
    <tr><th>Sport (Noida 73)</th><th class="num">Hist Days</th><th class="num">Forward Util (Peak)</th><th class="num">Forward ₹/mo</th>
    <th class="num">Actual 12m Util (Peak)</th><th class="num">Actual 12m ₹/mo</th><th class="num">Actual / Forward</th></tr>
  </thead>
  <tbody>
    {n73_rows}
    <tr class="bold"><td colspan="3">Total (3 sports with history; excludes shared Futsal)</td><td class="num">{fmt_lakh(n73_fwd_sum)}</td><td></td><td class="num green">{fmt_lakh(n73_hist_sum)}</td><td class="num red">{n73_hist_sum / n73_fwd_sum:.2f}×</td></tr>
  </tbody>
</table>

<div class="callout amber">
  <b class="title">Why This Matters for Every Standalone Venue</b>
  In Indian pay-and-play sports, customers typically book <b>1–3 days ahead</b>, not 2–4 weeks ahead. Across all 8 standalone venues, forward booked ₹ drops from ₹1.28L–₹1.41L/day on Days 1–2 down to ₹0.79L/day on Days 15–29. As a result, Noida 73 looks like <b>₹4.82L/mo</b> in the current cleaned dataset when its true run-rate is <b>₹10.45L+/mo</b>—almost identical to the demand model's original ₹11.46L expectation. Every standalone venue in our current dataset is similarly understated.
</div>

<h2>4. Explicit Register of Known Mistakes &amp; Unresolved Flaws</h2>
<p>Below is a transparent inventory of <b>every known mistake and blind spot</b>—both in our <b>current cleaned pipeline (16 Dec)</b> and in earlier analyses—so no stakeholder misuses these numbers.</p>

<table class="compact">
  <thead><tr><th style="width:9%">Severity</th><th style="width:24%">Known Mistake / Flaw</th><th style="width:67%">Evidence, Impact &amp; Where It Exists Today</th></tr></thead>
  <tbody>
    <tr>
      <td><span class="sev sev-crit">CRITICAL</span></td>
      <td><b>1. Forward-book truncation (~2×–2.5× undercount)</b></td>
      <td>Exists in <b>current 16 Dec dataset</b>. 30-day forward window misses short-lead bookings on Days 4–30. Proven on Noida 73 (₹4.82L forward vs ₹10.45L+ actual). Makes <code>booked_inr_floor_month</code> (₹0.35 Cr total) an artificial forward-book floor, not a true revenue floor.</td>
    </tr>
    <tr>
      <td><span class="sev sev-crit">CRITICAL</span></td>
      <td><b>2. Paid academies vs. unpaid blocks indistinguishable</b></td>
      <td>Exists in <b>current 16 Dec dataset</b>. Non-school standing blocks (evening/weekend recurring slots) are kept in <code>booked_inr_ceiling_month</code>, but the API cannot distinguish a paid coaching academy/membership from an unpaid venue lock, maintenance block, or off-platform hold.</td>
    </tr>
    <tr>
      <td><span class="sev sev-crit">CRITICAL</span></td>
      <td><b>3. List price ≠ net realised revenue</b></td>
      <td>Exists in <b>current 16 Dec dataset</b>. All ₹ figures sum gross API list price. Coupons, PlayAll Pass, corporate discounts, GST, cancellations/refunds, and host revenue-share splits (e.g., 50/50 school partnerships vs 100% standalone) are completely invisible.</td>
    </tr>
    <tr>
      <td><span class="sev sev-crit">CRITICAL</span></td>
      <td><b>4. Prime-hours filter amplifies forward truncation</b></td>
      <td><b>Key empirical finding (16 Dec):</b> Filtering a <i>forward</i> 30-day scrape to Mon–Sat 6 PM–12 AM + Sun All Day removes daytime blocks cleanly, but prime evening slots are the exact slots booked 1–3 days ahead. 12 venues show 0%–7% prime forward util (including SWS Greater Noida at 0%), dropping CV utilisation ρ from <b>0.48 → 0.13</b>. Prime-hours filtering must be paired with <b>completed actuals</b> (PlayAll's 1-week export for 10 venues). Note: college daytime blocks at Coimbatore (#1 → #5) have now been fixed in Full-Day Cleaned.</td>
    </tr>
    <tr>
      <td><span class="sev sev-high">HIGH</span></td>
      <td><b>5. Weekend bias in Days 1–3 run-rate proxy</b></td>
      <td><b>Known flaw in current <code>days_1_3_oneoff_runrate_month</code>:</b> Because the scrape ran on Thursday 3 Dec 2026, Days 1–3 are <b>Fri, Sat, Sun (4–6 Dec)</b>. Scaling those 3 high-demand days to 30 days overweights weekends and inflates the ₹1.13 Cr run-rate proxy.</td>
    </tr>
    <tr>
      <td><span class="sev sev-high">HIGH</span></td>
      <td><b>6. Shared-surface pricing ambiguity (up to 2.6× band)</b></td>
      <td>Exists in <b>current 16 Dec dataset</b>. Where Basketball (₹500) and Pickleball (₹190) share a surface with 100% identical locks, the API does not reveal which sport was booked. Floor uses <code>min</code> (underprices Basketball); Ceiling uses <code>mean</code> (overprices Pickleball).</td>
    </tr>
    <tr>
      <td><span class="sev sev-high">HIGH</span></td>
      <td><b>7. Single December snapshot (NCR winter/AQI trough)</b></td>
      <td>Exists in <b>current 16 Dec dataset</b>. Scraped once for Dec 2026. Noida 73's 2-year history proves Nov–Dec badminton revenue (₹5.3L–6.2L/mo) is <b>20%–25% lower</b> than Jan–Jul peak (₹7.0L–7.3L/mo); Box Cricket also shows strong summer/monsoon swings.</td>
    </tr>
    <tr>
      <td><span class="sev sev-med">MEDIUM</span></td>
      <td><b>8. Day 0 partial-day contamination</b></td>
      <td>Exists in <b>current 16 Dec dataset</b>. Scrape ran on 3 Dec at <code>15:50 UTC</code> (9:20 PM IST), so most of Day 0 had already passed; keeping Day 0 in the 30-day denominator slightly depresses total utilisation and booked ₹ (~2–3%).</td>
    </tr>
    <tr>
      <td><span class="sev sev-med">MEDIUM</span></td>
      <td><b>9. Missing venue age &amp; ramp-up dates (31/32 venues)</b></td>
      <td>PlayAll closed the historical API on 4 Dec 2026. Only Noida 73 has 2-year history. <code>demand_model.py</code> falls back to Hudle <code>created_at</code> dates for venue age—which measure platform listing date, not actual opening date—and cannot filter out newly launched venues in ramp-up.</td>
    </tr>
    <tr>
      <td><span class="sev sev-med">MEDIUM</span></td>
      <td><b>10. Multi-channel &amp; walk-in blindness</b></td>
      <td>Walk-in cash bookings, phone reservations, and third-party channels (Playo/Hudle) only appear if synced back to playall.in. Hudle overlap audit currently covers only 313/790 Delhi NCR venues and matched just 1 venue-sport pair.</td>
    </tr>
    <tr>
      <td><span class="sev sev-med">MEDIUM</span></td>
      <td><b>11. Factual errors in earlier audit memo (corrected)</b></td>
      <td>Documented for record: (a) earlier memo stated DIS Dwarka Futsal c1–c3 all matched Box Cricket c1–c3 (only c1 matched; BC c2–c3 were dead courts matching 9v9); (b) mislabelled Bisrakh, Gaurcity, Noida 73 &amp; Gurgaon 62 as "badminton-only" (none are); (c) proposed an unguarded "all courts unavailable = blocked" rule that would have wiped out 6 single-turf venues and 2 badminton academies.</td>
    </tr>
  </tbody>
</table>

<h2>5. Remediation &amp; Calibration Roadmap</h2>
<div class="callout info">
  <b class="title">The Only Real Fix: Internal Actuals Calibration (Minimum Viable Ask)</b>
  No scrape heuristic can separate paid academies from unpaid locks, recover missing Days 4–30 walk-ins, or observe net realised prices after discounts and school revenue shares. To retire scrape-based revenue estimation:
  <ul>
    <li><b>Immediate Ask (1–2 weeks):</b> Populate <code>data/pilot/playall_actuals_TEMPLATE.csv</code> with <b>3 months of actual net realised revenue</b> (split into pay-and-play vs. academies/memberships, plus actual operating hours) for a stratified sample of <b>6–8 venues</b> (e.g., DIS Dwarka, MGR Mogappair East, Maurya Palam Vihar, Hindusthan College, Noida 73, Gurgaon 62, Orbit Mall, Bisrakh).</li>
    <li><b>Quick Code Fix (if continuing with scrapes):</b> Extend Tier-3 daytime block removal to <code>college</code> hosts (fixing Coimbatore), drop partial Day 0 from the 30-day scaling denominator, and replace single-snapshot scrapes with a <b>7-day rolling next-day (Day +1) scrape</b> to eliminate forward-book truncation.</li>
    <li><b>Decision Guardrail:</b> Use the demand model's <b>relative location ranking</b> (which is trained purely on 764 Playo/Hudle rivals and validated at ρ = 0.48) for site-selection prioritization, and treat all scraped ₹ figures strictly as directional bands—never as financial forecasts.</li>
  </ul>
</div>

</body>
</html>"""


FOOTER = f"""
<div style="width:100%;font-family:'Segoe UI',Arial,sans-serif;font-size:7.3pt;color:#64748b;
            padding:0 13mm;display:flex;justify-content:space-between;">
  <span><b style="color:{NAVY}">PlayAll</b> · Revenue Data Audit &amp; Known Mistakes Register · 16 Dec 2026</span>
  <span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span>
</div>"""


def main() -> None:
    d = compute_audit_data()
    html_doc = build_html(d)
    OUT_HTML.write_text(html_doc, encoding="utf-8")
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.set_content(html_doc, wait_until="load")
        page.emulate_media(media="print")
        page.pdf(
            path=str(OUT_PDF),
            format="A4",
            print_background=True,
            margin={"top": "14mm", "bottom": "14mm", "left": "13mm", "right": "13mm"},
            display_header_footer=True,
            header_template="<span></span>",
            footer_template=FOOTER,
        )
        browser.close()
    print(f"Wrote {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
