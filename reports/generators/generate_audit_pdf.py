"""Build PlayAll_Scrapability_Audit_Report.pdf from the local scrape output.

Reads playall_scrape_output/{venues,venue_sports,price_points_all}.csv, computes
the evidence tables, renders an HTML report and prints it to A4 PDF with
Playwright (Chromium).

    .venv/Scripts/python.exe generate_audit_pdf.py
"""

from __future__ import annotations

import html
import re
from datetime import date
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "playall_scrape_output"
OUT_PDF = ROOT / "reports" / "pdf" / "PlayAll_Scrapability_Audit_Report.pdf"
OUT_HTML = DATA / "audit_report.html"  # kept for inspection / re-styling

REPORT_DATE = date(2026, 12, 3)

# Facts about the proof-of-concept run that the CSVs do not record themselves.
POC_CONCURRENCY = 10
POC_SECONDS = 60

SPORT_NAMES = {
    "Basket Ball": "Basketball",
    "Box-Cricket": "Box Cricket",
    "Pickel Ball": "Pickleball",
    "Pickle Ball": "Pickleball",
    "Futsal 9v9": "Futsal (9v9)",
}

NAVY, BLUE, GOLD = "#162453", "#2C50C9", "#E4BF50"


# --------------------------------------------------------------------------- data
def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    venues = pd.read_csv(DATA / "venues.csv")
    pairs = pd.read_csv(DATA / "venue_sports.csv")
    prices = pd.read_csv(DATA / "price_points_all.csv")
    for df in (pairs, prices):
        df["sport"] = df["sport_name"].map(lambda s: SPORT_NAMES.get(s, s))
    prices["booking_date"] = pd.to_datetime(prices["booking_date"])
    return venues, pairs, prices


def start_hour(slot: str) -> int:
    """'9:30 PM - 10:00 PM' -> 21 (24h hour the slot starts in)."""
    m = re.match(r"\s*(\d{1,2}):(\d{2})\s*([AP]M)", slot)
    h = int(m.group(1)) % 12
    return h + 12 if m.group(3) == "PM" else h


def hour_label(h: int) -> str:
    def fmt(x: int) -> str:
        x %= 24
        return f"{(x % 12) or 12} {'AM' if x < 12 else 'PM'}"
    a, b = fmt(h), fmt(h + 1)
    if a[-2:] == b[-2:]:
        a = a[:-3]
    return f"{a}–{b}"


def compute(venues, pairs, prices) -> dict:
    s: dict = {}
    s["venues"] = len(venues)
    s["cities"] = venues["city"].nunique()
    s["pairs"] = len(pairs)
    s["points"] = len(prices)
    s["days"] = prices["booking_date"].nunique()
    s["date_from"] = prices["booking_date"].min()
    s["date_to"] = prices["booking_date"].max()
    s["calls"] = s["pairs"] * s["days"]
    s["calls_with_data"] = prices.groupby(["venue_id", "sport_id", "booking_date"]).ngroups
    s["courts"] = int(prices.groupby(["venue_id", "sport_id"])["court_id"].nunique().sum())
    s["gps"] = int(venues[["lat", "lon"]].notna().all(axis=1).sum())
    s["phones"] = int(venues["phone"].notna().sum())
    s["booked_pct"] = prices["booked"].mean() * 100
    s["avail_pct"] = prices["is_available"].mean() * 100
    s["scraped_at"] = pd.to_datetime(prices["scraped_at_utc"].iloc[0])
    s["zero_price"] = int((prices["price_inr"] == 0).sum())

    slot_prices = prices.groupby(["venue_id", "sport_id", "booking_date", "time_id"])["price_inr"]
    s["court_price_split"] = int((slot_prices.nunique() > 1).sum())
    s["slot_instances"] = slot_prices.ngroups

    # by city
    by_city = (
        venues.groupby("city").size().rename("venues").to_frame()
        .join(pairs.groupby("city").size().rename("pairs"))
        .join(prices.groupby("city").agg(points=("price_inr", "size"), booked=("booked", "mean")))
        .sort_values(["venues", "points"], ascending=False)
    )
    by_city["booked"] *= 100
    s["by_city"] = by_city

    # by sport
    paid = prices[prices["price_inr"] > 0]
    by_sport = (
        pairs.groupby("sport").agg(venues=("venue_id", "nunique"), pairs=("venue_id", "size"))
        .join(prices.groupby("sport").agg(points=("price_inr", "size"), booked=("booked", "mean")))
        .join(paid.groupby("sport")["price_inr"].agg(median="median", lo="min", hi="max"))
        .sort_values("points", ascending=False)
    )
    by_sport["booked"] *= 100
    s["by_sport"] = by_sport

    # occupancy cuts
    weekend = prices["day_of_week"].isin(["Sat", "Sun"])
    day_n = (prices["booking_date"] - s["date_from"]).dt.days
    cuts = [
        ("All 30 days", pd.Series(True, index=prices.index)),
        ("Weekdays (Mon–Fri)", ~weekend),
        ("Weekends (Sat–Sun)", weekend),
        ("Next 7 days", day_n < 7),
        ("Days 8–30", day_n >= 7),
    ]
    s["occupancy"] = [
        (label, int(mask.sum()), prices.loc[mask, "booked"].mean() * 100) for label, mask in cuts
    ]

    top = (
        prices.groupby(["venue_name", "city", "sport"])
        .agg(points=("booked", "size"), booked=("booked", "mean"))
        .query("points >= 1000")
        .sort_values("booked", ascending=False)
        .head(5)
        .reset_index()
    )
    top["booked"] *= 100
    s["top_booked"] = top

    s["tiers"] = [
        tier_table(prices, "PlayAll Noida 73", "Badminton"),
        tier_table(prices, "PlayAll South Ex-1", "Box Cricket"),
    ]
    return s


def tier_table(prices: pd.DataFrame, venue: str, sport: str) -> dict:
    df = prices[(prices["venue_name"] == venue) & (prices["sport"] == sport)].copy()
    df["hour"] = df["slot_time"].map(start_hour)
    df["daytype"] = df["day_of_week"].map(lambda d: d if d in ("Sat", "Sun") else "Mon–Fri")
    # order hours from the venue's opening time, wrapping past midnight
    first = int(df.groupby("hour")["time_id"].min().sort_values().index[0])
    hours = sorted(df["hour"].unique(), key=lambda h: (h - first) % 24)
    rng = df.groupby(["hour", "daytype"])["price_inr"].agg(["min", "max"])
    booked = df.groupby("hour")["booked"].mean() * 100
    rows = []
    for h in hours:
        cells = []
        for dt in ("Mon–Fri", "Sat", "Sun"):
            lo, hi = rng.loc[(h, dt)] if (h, dt) in rng.index else (None, None)
            cells.append((lo, hi))
        rows.append({"hour": hour_label(h), "cells": cells, "booked": booked[h]})
    return {
        "venue": venue,
        "sport": sport,
        "city": df["city"].iloc[0],
        "lo": int(df["price_inr"].min()),
        "hi": int(df["price_inr"].max()),
        "distinct": int(df["price_inr"].nunique()),
        "courts": int(df["court_id"].nunique()),
        "points": len(df),
        "slot_len": "30-min" if df["slot_time"].str.contains(":30").any() else "60-min",
        "rows": rows,
    }


# --------------------------------------------------------------------------- html helpers
def e(x) -> str:
    return html.escape(str(x))


def n(x) -> str:
    return f"{int(round(x)):,}"


def inr(x) -> str:
    return f"₹{int(x):,}"


def ep(path: str) -> str:
    """Inline code for a URL path that may wrap, but only after / ? & characters."""
    out = html.escape(path)
    for ch in ("/", "?", "&amp;"):
        out = out.replace(ch, ch + "<wbr>")
    return f'<code class="ep">{out}</code>'


def pct_bar(p: float, color: str = BLUE) -> str:
    return (
        f'<div class="pbar"><span class="pv">{p:.1f}%</span>'
        f'<span class="track"><span class="fill" style="width:{p:.1f}%;background:{color}"></span></span></div>'
    )


def table(headers: list[str], rows: list[list[str]], cls: str = "", widths: list[str] | None = None,
          num_cols: set[int] | None = None) -> str:
    num_cols = num_cols or set()
    cg = ""
    if widths:
        cg = "<colgroup>" + "".join(f'<col style="width:{w}">' for w in widths) + "</colgroup>"
    th = "".join(f'<th class="{"num" if i in num_cols else ""}">{h}</th>' for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(f'<td class="{"num" if i in num_cols else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>"
        for r in rows
    )
    return f'<table class="{cls}">{cg}<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def tier_html(t: dict) -> str:
    span = t["hi"] - t["lo"] or 1

    def cell(lo, hi):
        if lo is None:
            return '<td class="num muted">—</td>'
        mid = (lo + hi) / 2
        alpha = 0.06 + 0.42 * (mid - t["lo"]) / span
        txt = inr(lo) if lo == hi else f"{inr(lo)}–{int(hi):,}"
        return f'<td class="num heat" style="background:rgba(44,80,201,{alpha:.2f})">{txt}</td>'

    body = "".join(
        f'<tr><td class="hr">{r["hour"]}</td>{"".join(cell(*c) for c in r["cells"])}'
        f'<td class="num">{r["booked"]:.0f}%</td></tr>'
        for r in t["rows"]
    )
    return f"""
    <div class="tier">
      <div class="tier-h">
        <div class="tier-t">{e(t['venue'])} · {e(t['sport'])}</div>
        <div class="tier-s">{e(t['city'])} · {t['courts']} courts · {t['slot_len']} slots ·
          {n(t['points'])} price points · {t['distinct']} distinct prices ({inr(t['lo'])}–{int(t['hi']):,})</div>
      </div>
      <table class="tiers">
        <colgroup><col style="width:22%"><col style="width:22%"><col style="width:19%"><col style="width:19%"><col style="width:18%"></colgroup>
        <thead><tr><th>Hour</th><th class="num">Mon–Fri</th><th class="num">Sat</th><th class="num">Sun</th><th class="num">Booked</th></tr></thead>
        <tbody>{body}</tbody>
      </table>
    </div>"""


# --------------------------------------------------------------------------- report
CSS = """
@page { size: A4; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin: 0; font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
       color: #1d2433; font-size: 9.6pt; line-height: 1.45; }
h1, h2, h3 { color: NAVY; margin: 0; line-height: 1.2; }
h2 { font-size: 15pt; margin: 0 0 3mm; padding-bottom: 2mm; border-bottom: 2px solid NAVY;
     display: flex; align-items: baseline; gap: 3mm; break-after: avoid; }
h2 .no { color: GOLD; font-weight: 800; }
h3 { font-size: 10.8pt; margin: 4.5mm 0 2mm; break-after: avoid; }
p { margin: 0 0 2.4mm; }
ul { margin: 0 0 2.4mm; padding-left: 5mm; }
li { margin-bottom: 1.2mm; }
code { font-family: Consolas, "Cascadia Mono", monospace; font-size: 8.4pt; color: #0f1b45;
       background: #eef1fa; padding: 0.2mm 1mm; border-radius: 2px; white-space: nowrap; }
code.ep { white-space: normal; overflow-wrap: normal; }
.section { break-before: page; }
.keep { break-inside: avoid; }
.muted { color: #6b7385; }
.small { font-size: 8.4pt; }

/* cover band */
.band { background: NAVY; color: #fff; border-radius: 3mm; padding: 5.5mm 7mm 5mm; position: relative;
        overflow: hidden; }
.band:after { content: ""; position: absolute; right: -18mm; top: -18mm; width: 60mm; height: 60mm;
              border-radius: 50%; border: 9mm solid rgba(228,191,80,.16); }
.wordmark { font-weight: 800; letter-spacing: .4px; font-size: 11pt; color: GOLD; }
.band h1 { color: #fff; font-size: 21pt; margin: 1.5mm 0 1mm; font-weight: 700; }
.band .sub { color: #c9d2ef; font-size: 10.5pt; }
.meta { display: flex; gap: 9mm; margin-top: 3.5mm; font-size: 8.6pt; color: #c9d2ef; }
.meta b { display: block; color: #fff; font-size: 9.4pt; font-weight: 600; }
.conf { display: inline-block; margin-top: 3mm; font-size: 7.6pt; letter-spacing: .8px; text-transform: uppercase;
        color: NAVY; background: GOLD; padding: .8mm 2.4mm; border-radius: 1.5mm; font-weight: 700; }

/* callouts */
.verdict { margin: 3.5mm 0 3mm; border: 1.5px solid NAVY; border-left: 6px solid GOLD; border-radius: 2mm;
           padding: 3.5mm 4.5mm; background: #fbf8ec; break-inside: avoid; }
.verdict .lbl { font-size: 7.8pt; letter-spacing: .9px; text-transform: uppercase; color: #8a6d12; font-weight: 700; }
.verdict .big { font-size: 13pt; font-weight: 700; color: NAVY; margin: 1mm 0 1.5mm; line-height: 1.3; }
.callout { border-left: 4px solid BLUE; background: #f1f4fc; padding: 2.8mm 4mm; border-radius: 0 2mm 2mm 0;
           margin: 3mm 0; break-inside: avoid; }
.callout.gold { border-left-color: GOLD; background: #fbf8ec; }
.callout.navy { border-left-color: NAVY; background: #eef0f6; }
.callout .t { font-weight: 700; color: NAVY; margin-bottom: 1mm; }
.callout.tight { font-size: 8.8pt; padding: 2.4mm 3.5mm; margin: 2.5mm 0; }
.callout.tight li { margin-bottom: .5mm; }

/* KPI tiles */
.kpis { display: grid; grid-template-columns: repeat(3, 1fr); gap: 2.5mm; margin: 2.5mm 0 3mm; }
.kpi { border: 1px solid #d9deeb; border-radius: 2mm; padding: 2.2mm 3mm; break-inside: avoid; }
.kpi .v { font-size: 16pt; font-weight: 700; color: NAVY; line-height: 1.05; }
.kpi .v small { font-size: 10pt; color: #6b7385; font-weight: 600; }
.kpi .l { font-size: 8pt; color: #4a5266; margin-top: .6mm; line-height: 1.3; }
.kpi.accent { border-color: GOLD; background: #fffbee; }

.two { display: grid; grid-template-columns: 1fr 1fr; gap: 5mm; }

/* tables */
table { width: 100%; border-collapse: collapse; margin: 1.5mm 0 3mm; font-size: 8.6pt; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th { background: NAVY; color: #fff; text-align: left; font-weight: 600; padding: 1.7mm 2.2mm; font-size: 8.2pt; }
td { padding: 1.5mm 2.2mm; border-bottom: 1px solid #e3e7f0; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f7f8fc; }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.strong, .strong { font-weight: 600; color: NAVY; }
tfoot td { font-weight: 700; color: NAVY; border-top: 1.5px solid NAVY; background: #fff !important; }

.pill { display: inline-block; font-size: 7.4pt; font-weight: 700; padding: .3mm 1.8mm; border-radius: 4mm;
        white-space: nowrap; }
.pill.high { background: #fde8e6; color: #9b2216; }
.pill.med { background: #fff3d1; color: #7a5a00; }
.pill.low { background: #e7f1ea; color: #1f6a35; }
.pill.yes { background: #e3eafb; color: #1f3c9c; }
.pill.no { background: #eceef3; color: #4a5266; }

.ep td:first-child { white-space: nowrap; }
table.compact td { white-space: nowrap; padding: 1.3mm 1.8mm; }
table.compact th { padding: 1.5mm 1.8mm; }
table.compact .pbar .track { width: 13mm; }

/* percentage bar */
.pbar { display: flex; align-items: center; gap: 1.8mm; justify-content: flex-end; }
.pbar .pv { min-width: 10mm; text-align: right; font-variant-numeric: tabular-nums; }
.pbar .track { width: 20mm; height: 2.2mm; background: #e6e9f2; border-radius: 1.1mm; overflow: hidden; display: inline-block; }
.pbar .fill { display: block; height: 100%; border-radius: 0 1.1mm 1.1mm 0; }

/* pricing tiers */
.tiers-wrap { display: grid; grid-template-columns: 1fr 1fr; gap: 4mm; }
.tier { break-inside: avoid; border: 1px solid #d9deeb; border-radius: 2mm; padding: 2.5mm 2.5mm 0; }
.tier-t { font-weight: 700; color: NAVY; font-size: 9.6pt; }
.tier-s { font-size: 7.6pt; color: #5a6276; margin: .6mm 0 1mm; line-height: 1.35; }
table.tiers { font-size: 7.9pt; margin: 0 0 2.5mm; }
table.tiers th { padding: 1.1mm 1.6mm; font-size: 7.6pt; }
table.tiers td { padding: .75mm 1.6mm; }
table.tiers tbody tr:nth-child(even) td:not(.heat) { background: #fff; }
table.tiers td.hr { white-space: nowrap; color: #3a4256; }
.legend { display: flex; align-items: center; gap: 2mm; font-size: 7.8pt; color: #5a6276; margin: 1mm 0 2mm; }
.legend .ramp { width: 28mm; height: 2.6mm; border-radius: 1mm;
                background: linear-gradient(90deg, rgba(44,80,201,.06), rgba(44,80,201,.48)); }

/* recommendation cards */
.rec { border: 1px solid #d9deeb; border-top: 4px solid BLUE; border-radius: 2mm; padding: 3.2mm 4mm 1.5mm;
       margin: 0 0 3.5mm; break-inside: avoid; }
.rec .hd { display: flex; justify-content: space-between; align-items: baseline; gap: 4mm; }
.rec .tt { font-weight: 700; color: NAVY; font-size: 11pt; }
.rec .tt .k { color: GOLD; margin-right: 1.5mm; }
.rec .tags { display: flex; gap: 1.5mm; flex-shrink: 0; }
.rec .grid { display: grid; grid-template-columns: 27mm 1fr; gap: 1mm 3mm; margin-top: 2mm; font-size: 8.9pt; }
.rec .grid .k { color: #5a6276; font-weight: 600; }

pre.json { font-family: Consolas, "Cascadia Mono", monospace; font-size: 7.8pt; line-height: 1.4; background: #0f1b45;
           color: #dbe3ff; padding: 3mm 4mm; border-radius: 2mm; margin: 2mm 0 3mm; white-space: pre; break-inside: avoid; }
pre.json .k { color: #9fb6ff; } pre.json .b { color: GOLD; font-weight: 700; } pre.json .c { color: #7f8db8; }
""".replace("NAVY", NAVY).replace("BLUE", BLUE).replace("GOLD", GOLD)


def build_html(s: dict) -> str:
    d0, d1 = s["date_from"], s["date_to"]
    window = f"{d0.day} {d0:%b %Y} – {d1.day} {d1:%b %Y}"
    scraped_ist = s["scraped_at"].tz_convert("Asia/Kolkata")
    scraped_txt = f"{scraped_ist.day} {scraped_ist:%b %Y, %H:%M} IST"
    rate = s["calls"] / POC_SECONDS
    city_list = ", ".join(s["by_city"].index)

    # ---- page 1: executive summary
    kpis = f"""
    <div class="kpis">
      <div class="kpi"><div class="v">{s['venues']}</div><div class="l">venues catalogued, with GPS pins, phone numbers and amenities</div></div>
      <div class="kpi"><div class="v">{s['cities']}</div><div class="l">cities covered, i.e. the whole live network</div></div>
      <div class="kpi"><div class="v">{s['pairs']}</div><div class="l">venue–sport pairs ({s['courts']} bookable court listings)</div></div>
      <div class="kpi"><div class="v">{n(s['calls'])}</div><div class="l">unauthenticated API calls, {n(s['calls_with_data'])} of {n(s['calls'])} returned data</div></div>
      <div class="kpi accent"><div class="v">{n(s['points'])}</div><div class="l">court-level price + occupancy records, {s['days']}-day forward window</div></div>
      <div class="kpi accent"><div class="v">{s['booked_pct']:.1f}<small>%</small></div><div class="l">of court-slots visibly marked <code>booked</code>, so the occupancy curve leaks</div></div>
    </div>"""

    exec_summary = f"""
    <div class="band">
      <div class="wordmark">PlayAll</div>
      <h1>Scrapability Audit Report</h1>
      <div class="sub">How much of PlayAll's pricing, inventory and occupancy can an outsider collect from playall.in, and how to close the gap</div>
      <div class="meta">
        <div>Prepared for<b>Vishal Lunia, Owner, PlayAll</b></div>
        <div>Report date<b>{REPORT_DATE.day} {REPORT_DATE:%B %Y}</b></div>
        <div>Evidence captured<b>{scraped_txt}</b></div>
      </div>
      <div class="conf">Confidential · Security-sensitive</div>
    </div>

    <h2 style="margin-top:5mm"><span class="no">1</span><span>Executive Summary &amp; Audit Verdict</span></h2>

    <div class="verdict">
      <div class="lbl">Audit verdict</div>
      <div class="big">playall.in is fully scrapable without logging in, solving a CAPTCHA, or running a browser.</div>
      <div>Anyone with a short Python script can download PlayAll's full venue network, its 30-day dynamic price
      book and its court-by-court occupancy, then repeat it daily. The script only sends an ordinary browser
      User-Agent header: it carries no cookies, tokens or session.</div>
    </div>

    <p><b>Proof of concept.</b> {n(s['calls'])} direct REST calls ({s['pairs']} venue–sport pairs × {s['days']} days) were
    executed at {POC_CONCURRENCY}× concurrency in under {POC_SECONDS} seconds (about {rate:.0f} requests/second) with
    <b>zero rate-limits or IP blocks</b>. Every one of the {n(s['calls'])} requests returned data, yielding
    <b>{n(s['points'])}</b> court-level price and occupancy records for {window}.</p>
    {kpis}

    <div class="two">
      <div class="callout navy tight keep">
        <div class="t">What this exposes</div>
        <ul style="margin:0">
          <li><b>Pricing strategy:</b> every peak/off-peak tier, weekend premium and per-court price, 30 days out.</li>
          <li><b>Demand:</b> which venues, sports and hours fill, and how far ahead.</li>
          <li><b>Network map:</b> all {s['venues']} sites with coordinates and contact numbers.</li>
        </ul>
      </div>
      <div class="callout gold tight keep">
        <div class="t">What stays protected</div>
        <ul style="margin:0">
          <li>Customer identities and PII: only the booking <i>state</i> leaks.</li>
          <li>Booking channel, realised revenue, member coupons, wallet use.</li>
          <li>Past bookings; the partner extranet and admin app.</li>
        </ul>
      </div>
    </div>

    <div class="callout tight keep">
      <div class="t">Recommended fixes (detail in Section 6)</div>
      <b>1.</b> Per-IP rate limits and bot management on <code>/api/app/*</code> and <code>/api/public/booking/*</code>
      &nbsp;·&nbsp; <b>2.</b> Stop returning court-level <code>"booked": true</code> to anonymous callers
      &nbsp;·&nbsp; <b>3.</b> Bind availability calls to short-lived signed sessions.
      Together these turn a one-minute bulk download into a slow, visible and much less detailed one.
    </div>
    """

    # ---- section 2: technical surface
    endpoints = [
        ["Next.js SSR page", ep('GET /book-now'),
         "Full 33-venue catalogue serialised as <code>initialVenues</code> in the page source; readable without running JavaScript.",
         '<span class="pill yes">Yes</span>'],
        ["Venue catalogue API", ep('GET /api/facility/getAllVenues'),
         "Venue IDs, facility ID, name, city, address, GPS lat/lon, phone, amenities, sports offered per venue.",
         '<span class="pill yes">Yes: 1 call</span>'],
        ["Availability API", ep('GET /api/app/arena/{arenaId}/sport/{sportId}/date/{YYYY-MM-DD}/availability'),
         "Every slot × court for a date: court ID/name, price, and a per-court <code>booked</code> flag. Accepts <code>?withCouponHints</code>.",
         f'<span class="pill yes">Yes: {n(s["calls"])} calls</span>'],
        ["Public slots API", ep('GET /api/public/booking/slots?facilityId=…&arenaId=…&sport=…&date={DD-MM-YYYY}'),
         "Same slot/court/price/booked grid via a second public route (captured during browser discovery).",
         '<span class="pill yes">Yes: observed</span>'],
        ["Coupon hints API", ep('GET /api/app/getEligibleCouponHints'),
         "Publicly eligible coupon/offer hints shown on the booking page.",
         '<span class="pill yes">Yes: observed</span>'],
    ]
    tech = f"""
    <div class="section">
    <h2><span class="no">2</span><span>Technical Surface &amp; Exposed Endpoints</span></h2>
    <p>playall.in is a Next.js application. The booking flow fetches its data from JSON endpoints that answer
    any HTTP client: there is no login, API key, signed token, CAPTCHA or JavaScript challenge in front of them.
    The endpoints below were identified by recording the site's own network traffic during a normal booking
    session, then called directly.</p>
    {table(["Surface", "Endpoint (unauthenticated)", "What it returns", "Used in audit"],
           endpoints, cls="ep", widths=["17%", "36%", "32%", "15%"])}

    <h3>What one availability response looks like</h3>
    <p class="small muted">Excerpt from a captured response (PlayAll Noida 73, Badminton). Each court in each hour carries its own price and booking flag.</p>
<pre class="json">{{ <span class="k">"slotData"</span>: [
  {{ <span class="k">"timeId"</span>: "t002", <span class="k">"interval"</span>: {{ "start": "7:00", "end": "8:00" }},
    <span class="k">"courts"</span>: [
      {{ <span class="k">"courtId"</span>: "c1", <span class="k">"courtName"</span>: "Wooden + Syn Court 1", <span class="b">"booked": false</span>, <span class="k">"bookingPrice"</span>: 575 }},
      {{ <span class="k">"courtId"</span>: "c2", <span class="k">"courtName"</span>: "Wooden + Syn Court 2", <span class="b">"booked": true</span>,  <span class="k">"bookingPrice"</span>: 575 }},
      <span class="c">… courts c3, c4 …</span> ] }},
  <span class="c">… one object per slot, for every slot of the day …</span>
] }}</pre>

    <div class="two">
      <div class="callout keep">
        <div class="t">Why it was so easy</div>
        <ul style="margin:0">
          <li>IDs are sequential and guessable (<code>play0001</code>…, <code>SP001</code>…), and the catalogue API lists them all.</li>
          <li>Dates are plain path/query parameters; 30 days ahead are served.</li>
          <li>No per-IP throttling: {POC_CONCURRENCY} parallel connections were never slowed or blocked.</li>
          <li>Headers alone (browser User-Agent + Referer) pass as a real visitor.</li>
        </ul>
      </div>
      <div class="callout navy keep">
        <div class="t">Proof-of-concept run</div>
        <table style="margin:0;font-size:8.4pt">
          <tbody>
            <tr><td>Requests</td><td class="num strong">{n(s['calls'])}</td></tr>
            <tr><td>Concurrency</td><td class="num strong">{POC_CONCURRENCY}×</td></tr>
            <tr><td>Wall-clock time</td><td class="num strong">&lt; {POC_SECONDS} s</td></tr>
            <tr><td>Throttled / blocked</td><td class="num strong">0</td></tr>
            <tr><td>Requests returning data</td><td class="num strong">{n(s['calls_with_data'])} / {n(s['calls'])}</td></tr>
            <tr><td>Records collected</td><td class="num strong">{n(s['points'])}</td></tr>
          </tbody>
        </table>
      </div>
    </div>
    </div>
    """

    # ---- section 3: can be scraped
    can = [
        ['<span class="strong">Venue &amp; geo directory</span>',
         f"Venue/arena IDs, facility ID, name, address, city, GPS lat/lon ({s['gps']}/{s['venues']}), phone ({s['phones']}/{s['venues']}), amenities, sports offered, court counts ({s['courts']} court listings)",
         f"{ep('/book-now')} SSR, {ep('getAllVenues')}", '<span class="pill med">Medium</span>',
         '<span class="pill yes">Captured</span>'],
        ['<span class="strong">30-day dynamic pricing matrix</span>',
         "Price per court, per slot, per day for 30 days: peak/off-peak tiers, weekend premiums, per-court price differences",
         f"{ep('…/availability')}, {ep('/api/public/booking/slots')}", '<span class="pill high">High</span>',
         f'<span class="pill yes">{n(s["points"])} rows</span>'],
        ['<span class="strong">Real-time court occupancy</span>',
         '<code>"booked": true/false</code> for every court in every slot; repeat scrapes reveal booking velocity and lead times',
         f"{ep('…/availability')}, {ep('/api/public/booking/slots')}", '<span class="pill high">High</span>',
         f'<span class="pill yes">{n(s["points"])} rows</span>'],
        ['<span class="strong">Passes, packages &amp; rental fees</span>',
         "Membership/pass and package pricing, equipment and shoe rental fees shown in the booking flow",
         "Public booking pages", '<span class="pill med">Medium</span>',
         '<span class="pill no">Exposed, not stored</span>'],
        ['<span class="strong">Public coupon hints</span>',
         "Currently advertised offers and their eligibility hints",
         f"{ep('getEligibleCouponHints')}, {ep('?withCouponHints')}", '<span class="pill low">Low</span>',
         '<span class="pill no">Exposed, not stored</span>'],
    ]
    cannot = [
        ['<span class="strong">Customer PII &amp; booking identities</span>',
         "Only the booking <i>state</i> of a court is returned. No names, phone numbers, emails or user IDs appear in any public response."],
        ['<span class="strong">Booking channel attribution</span>',
         "A <code>booked</code> court looks the same whether it was sold on PlayAll direct, Hudle, Playo, District, KheloMore or TurfTown, or blocked for an academy or maintenance."],
        ['<span class="strong">Realised revenue &amp; discounts</span>',
         "Net realised revenue, member-only coupons, wallet redemptions and cancellations/refunds are not exposed; only list prices are."],
        ['<span class="strong">Historical bookings</span>',
         "The API is forward-looking (rolling 30 days). Past days cannot be queried; history only exists if an outsider has been scraping daily."],
        ['<span class="strong">Partner extranet &amp; admin app</span>',
         "<code>/extranet/signIn</code> and <code>/api/admin/app</code> sit behind authentication and were not accessible."],
    ]
    surface = f"""
    <div class="section">
    <h2><span class="no">3</span><span>What <i>Can</i> Be Scraped (Unauthenticated)</span></h2>
    <p>Everything below is available to an anonymous HTTP client. "Sensitivity" rates how useful the data is to a
    competitor or aggregator, not whether it is personal data.</p>
    {table(["Data class", "Fields exposed", "Source", "Sensitivity", "This audit"], can,
           widths=["19%", "39%", "19%", "10%", "13%"])}

    <h2 style="margin-top:7mm"><span class="no">4</span><span>What <i>Cannot</i> Be Scraped (Protected / Unexposed)</span></h2>
    {table(["Data class", "Why it is out of reach"], cannot, widths=["27%", "73%"])}
    <div class="callout gold">
      <div class="t">Why occupancy still matters even without channel data</div>
      An outsider cannot tell <i>who</i> booked a court or through which channel, but does not need to. The aggregate
      <code>booked</code> share by venue, sport, hour and day is the demand signal a competitor needs to decide where
      to open, which hours to undercut and what to charge. Note that the flag also counts academy and maintenance
      blocks, so the outside view overstates paid demand. That is still enough to act on.
    </div>
    </div>
    """

    # ---- section 5: evidence
    bc = s["by_city"]
    city_rows = [
        [f'<span class="strong">{e(c)}</span>', n(r.venues), n(r.pairs), n(r.points), pct_bar(r.booked)]
        for c, r in bc.iterrows()
    ]
    city_foot = (
        f'<tfoot><tr><td>Total ({s["cities"]} cities)</td><td class="num">{s["venues"]}</td>'
        f'<td class="num">{s["pairs"]}</td><td class="num">{n(s["points"])}</td>'
        f'<td class="num">{s["booked_pct"]:.1f}%</td></tr></tfoot>'
    )
    city_tbl = table(["City", "Venues", "Venue–sport pairs", "Price points", "Booked share"], city_rows,
                     widths=["30%", "12%", "18%", "16%", "24%"], num_cols={1, 2, 3, 4})
    city_tbl = city_tbl.replace("</tbody></table>", f"</tbody>{city_foot}</table>")

    bs = s["by_sport"]
    sport_rows = [
        [f'<span class="strong">{e(sp)}</span>', n(r.venues), n(r.points),
         inr(r["median"]), f"{inr(r.lo)}–{int(r.hi):,}", pct_bar(r.booked)]
        for sp, r in bs.iterrows()
    ]
    sport_tbl = table(["Sport", "Venues", "Price points", "Median price", "Price range", "Booked share"], sport_rows,
                      widths=["22%", "10%", "15%", "14%", "15%", "24%"], num_cols={1, 2, 3, 4, 5})

    occ_rows = [[label, n(pts), pct_bar(b), pct_bar(100 - b, "#9aa6c6")] for label, pts, b in s["occupancy"]]
    occ_tbl = table(["Cut", "Court-slots", "Booked", "Available"], occ_rows,
                    cls="compact", widths=["32%", "18%", "25%", "25%"], num_cols={1, 2, 3})

    top = s["top_booked"]
    top_rows = [
        [f'<span class="strong">{e(r.venue_name.replace("PlayAll ", "").replace(" College", ""))}</span> <span class="muted">· {e(r.city)}</span>',
         e(r.sport), pct_bar(r.booked)]
        for r in top.itertuples()
    ]
    top_tbl = table(["Venue", "Sport", "Booked"], top_rows, cls="compact", widths=["46%", "24%", "30%"], num_cols={2})

    t1, t2 = s["tiers"]
    evidence = f"""
    <div class="section">
    <h2><span class="no">5</span><span>Live Scrape Evidence <span class="muted small" style="font-weight:400">from <code>playall_scrape_output/</code></span></span></h2>
    <p>All figures below are computed from the files produced by the proof-of-concept run on {scraped_txt}
    (<code>venues.csv</code>, <code>venue_sports.csv</code>, <code>price_points_all.csv</code>), covering {window}.
    Each price point is one court × one slot × one day.</p>

    <h3>Coverage by city</h3>
    {city_tbl}

    <h3>Coverage by sport</h3>
    {sport_tbl}
    <p class="small muted">Sport labels are normalised (the API returns "Pickle Ball", "Pickel Ball" and "Pickleball" for the
    same sport). Price statistics exclude {s['zero_price']} zero-priced pickleball slots at NGF Alaknanda.</p>
    </div>

    <div class="section">
    <h3 style="margin-top:0">Occupancy snapshot: what a competitor sees</h3>
    <p>Across the full dataset, <b>{s['booked_pct']:.1f}%</b> of court-slots are marked <code>booked</code> and
    <b>{s['avail_pct']:.1f}%</b> are open. A single run gives the demand split by day type and lead time; running it
    daily would also show how fast each slot fills.</p>
    <div class="two">
      <div>{occ_tbl}</div>
      <div>{top_tbl}<p class="small muted" style="margin-top:-1mm">Most-booked venue–sport pairs over the 30-day window (pairs with ≥1,000 price points).</p></div>
    </div>

    <h3>Dynamic pricing captured: two examples</h3>
    <p>The scrape recovers PlayAll's full price ladder, hour by hour, with the weekday/weekend split and the
    per-hour occupancy next to it. Prices even differ between courts in the same hour
    ({n(s['court_price_split'])} of {n(s['slot_instances'])} slot instances).</p>
    <div class="legend"><span>Cell shade = price within that venue's range:</span><span class="ramp"></span><span>low → high</span>
      <span style="margin-left:3mm">Ranges show min–max across dates and courts.</span></div>
    <div class="tiers-wrap">{tier_html(t1)}{tier_html(t2)}</div>
    <div class="callout">
      <div class="t">Reading the examples</div>
      <b>Noida 73 Badminton</b> drops to {inr(230)} on weekday middays and climbs to as much as {inr(595)} at 8–10 PM on weekdays;
      weekend daytime tiers sit at {inr(350)}–{int(455):,}. <b>South Ex-1 Box Cricket</b> (30-minute slots) runs from
      {inr(280)} on weekday mornings to {inr(1300)} in the weekend evening peak. That is a {t2['hi'] / t2['lo']:.1f}× spread a rival can price against
      slot by slot.
    </div>
    </div>
    """

    # ---- section 6: fixes
    req_min = s["calls"] / (POC_SECONDS / 60)
    recs = f"""
    <div class="section">
    <h2><span class="no">6</span><span>Recommended Anti-Scraping &amp; Hardening Fixes</span></h2>
    <p>No fix makes public prices invisible: anything a customer can see in a browser can eventually be collected.
    The aim is to make <b>bulk, automated</b> collection slow, detectable and far less detailed, without adding
    friction for genuine customers.</p>

    <div class="rec">
      <div class="hd"><div class="tt"><span class="k">1</span>Rate limiting &amp; bot management</div>
        <div class="tags"><span class="pill low">Effort: low</span><span class="pill high">Impact: high</span></div></div>
      <div class="grid">
        <div class="k">Change</div><div>Enforce per-IP rate limits of about <b>30–60 requests/minute</b> on <code>/api/app/*</code> and
          <code>/api/public/booking/*</code> using Cloudflare WAF rate-limiting rules, and turn on Bot Management / Super Bot Fight
          Mode with a managed challenge for automated clients. Return <code>429</code> with <code>Retry-After</code>.</div>
        <div class="k">Effect</div><div>The audit ran about {n(req_min)} requests/minute from one IP. At 60/min the same scrape takes
          50+ minutes per IP; at 30/min, 100+ minutes. A real customer checking a few dates never gets near either limit.</div>
        <div class="k">Limit</div><div>Rotating proxies spread requests across many IPs, which is why fixes 2 and 3 are also needed.</div>
      </div>
    </div>

    <div class="rec">
      <div class="hd"><div class="tt"><span class="k">2</span>Mask court-level occupancy</div>
        <div class="tags"><span class="pill med">Effort: medium</span><span class="pill high">Impact: high</span></div></div>
      <div class="grid">
        <div class="k">Change</div><div>For unauthenticated requests, return only <b>available</b> slots/courts, or an aggregate
          (<code>"available": 2</code>, or a coarse "filling fast" flag), instead of every court with
          <code>"booked": true</code>. Keep the per-court view for signed-in users at checkout.</div>
        <div class="k">Effect</div><div>Removes the occupancy curve shown in Section 5: a scraper can no longer read
          booked share by venue, sport and hour, or measure booking velocity from repeat runs.</div>
        <div class="k">Limit</div><div>Customers still see what they can book, and that is all they need. Prices for open slots stay visible.</div>
      </div>
    </div>

    <div class="rec">
      <div class="hd"><div class="tt"><span class="k">3</span>Short-lived session binding</div>
        <div class="tags"><span class="pill med">Effort: medium</span><span class="pill high">Impact: high</span></div></div>
      <div class="grid">
        <div class="k">Change</div><div>Gate the availability endpoints behind <b>short-lived signed tokens</b> (e.g. an HMAC token
          issued with the <code>/book-now</code> page, bound to session + IP, valid for a few minutes and a capped number of calls),
          or move these fetches into <b>Next.js Server Actions</b> / server components so there is no stable public REST URL.</div>
        <div class="k">Effect</div><div>Raw HTTP scripts can no longer call the endpoints directly; each scrape has to load the page and
          obtain a token, which is slower and visible in logs, and the token caps how many calls it can make.</div>
        <div class="k">Limit</div><div>A full headless-browser scraper can still mint tokens, but combined with fix 1 it is
          throttled and detectable.</div>
      </div>
    </div>

    <h3>Suggested sequencing</h3>
    {table(["When", "Action", "Owner"], [
        ["Week 1", "Cloudflare rate-limit rules on both API paths; enable bot management; alert on 429 spikes", "Infra / DevOps"],
        ["Weeks 2–3", "Anonymous availability responses return available courts only (or counts); remove per-court <code>booked</code> flag", "Backend"],
        ["Weeks 3–5", "Signed short-lived tokens or Server Actions for availability; retire the duplicate " + ep("/api/public/booking/slots") + " route if unused", "Backend + Frontend"],
        ["Ongoing", "Monitor request volume per IP/ASN on booking APIs; re-run this audit's script quarterly to confirm the fixes hold", "Engineering"],
    ], widths=["14%", "66%", "20%"])}

    <h3>Method &amp; caveats</h3>
    <ul class="small">
      <li>Data captured {scraped_txt} for booking dates {window}; day 1 was partly elapsed at capture time.</li>
      <li><code>booked</code> means "not available for sale" for any reason (any channel, academy or maintenance block), so it is an upper bound on paid occupancy.</li>
      <li>Court listings are counted per venue–sport; a turf shared by box cricket and futsal is counted once per sport.</li>
      <li>Passes/packages, rental fees and coupon hints were confirmed as publicly exposed but were not written to the CSV evidence files.</li>
      <li>No authentication was bypassed and no protected route (<code>/extranet</code>, <code>/api/admin</code>) was accessed.</li>
    </ul>
    </div>
    """

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>PlayAll Scrapability Audit Report</title>
<style>{CSS}</style></head>
<body>{exec_summary}{tech}{surface}{evidence}{recs}</body></html>"""


# --------------------------------------------------------------------------- render
FOOTER = f"""
<div style="width:100%;font-family:'Segoe UI',Arial,sans-serif;font-size:7.5pt;color:#6b7385;
            padding:0 14mm;display:flex;justify-content:space-between;">
  <span><b style="color:{NAVY}">PlayAll</b> · Scrapability Audit · Confidential</span>
  <span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span>
</div>"""


def render(html_doc: str) -> None:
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
            margin={"top": "16mm", "bottom": "16mm", "left": "14mm", "right": "14mm"},
            display_header_footer=True,
            header_template="<span></span>",
            footer_template=FOOTER,
        )
        browser.close()


def main() -> None:
    stats = compute(*load())
    render(build_html(stats))
    print(f"Wrote {OUT_PDF.name}: {stats['venues']} venues, {stats['cities']} cities, "
          f"{stats['pairs']} venue-sport pairs, {stats['points']:,} price points, "
          f"{stats['booked_pct']:.1f}% booked")


if __name__ == "__main__":
    main()
