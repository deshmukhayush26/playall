"""Build the client-ready 7-Day Data Request PDF and Excel Template for Vishal (10 PlayAll Venues).

Outputs:
  PlayAll_Data_Request_Vishal_10_Venues.pdf       (also copied to revenue_proofread_pack/)
  PlayAll_Vishal_7Day_Data_Template.xlsx          (also copied to revenue_proofread_pack/)

    .venv/Scripts/python.exe generate_vishal_request.py
"""

from __future__ import annotations

import html
import shutil
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "revenue_proofread_pack"
OUT_PDF = ROOT / "reports" / "pdf" / "PlayAll_Data_Request_Vishal_10_Venues.pdf"
OUT_XLSX = ROOT / "reports" / "templates" / "PlayAll_Vishal_7Day_Data_Template.xlsx"
OUT_HTML = ROOT / "playall_scrape_output" / "vishal_data_request.html"

NAVY, BLUE, GOLD = "#162453", "#2C50C9", "#E4BF50"

TEN_VENUES = [
    ("PlayAll DIS Dwarka", "Delhi", "School", "12 listed (5 active?)", "Confirm shared Box Cricket/Futsal/9v9 & Pickleball-on-Basketball inventory; verify locked turfs"),
    ("PlayAll SVIS Dwarka", "Delhi", "School", "2 listed (2 active)", "Direct Dwarka benchmark vs. DIS Dwarka to isolate inventory vs. catchment demand"),
    ("PlayAll MGR Mogappair East", "Chennai", "School", "18 listed (11 active)", "Flagship Tier-1 South India multi-sport centre; calibrate 9v9 + Badminton + Turf split"),
    ("PlayAll Maurya Palam Vihar", "Gurugram", "School", "10 listed (6 active)", "Top NCR prime-hours school venue; verify paid academy vs. school-use hours"),
    ("PlayAll South Ex-1", "Delhi", "Standalone", "2 listed (2 active)", "High-rate standalone South Delhi turf; calibrate short-lead walk-in multiplier"),
    ("PlayAll Noida 73", "Noida", "Standalone", "9 listed (9 active)", "Anchor calibration site (Badminton + Box Cricket + Pickleball) for gross-to-net discount %"),
    ("PlayAll Faridabad 86", "Faridabad", "Standalone", "13 listed (13 active)", "Large multi-sport standalone (5 sports); verify afternoon academy revenue share"),
    ("PlayAll Hindusthan College Coimbatore", "Coimbatore", "College", "13 listed (8 active)", "Tier-2 college campus benchmark; separate college timetable hours from paid bookings"),
    ("PlayAll Orbit Mall", "Jaipur", "Mall", "8 listed (4 active?)", "Tier-2 mall venue; confirm whether Pickleball courts c1–c4 are offline or academy-booked"),
    ("PlayAll Modern School Greater Noida", "Greater Noida", "School", "9 listed (6 active)", "Verify actual evening & Sunday walk-in volume vs. low advance online bookings"),
]


def build_excel() -> None:
    # Tab 1: Venue Inventory & Operating Schedule
    t1 = pd.DataFrame([
        {
            "Venue": v, "City": c, "Host_Type": h,
            "Current_Scraped_Courts_Note": sc,
            "Confirmed_Physical_Badminton_Courts": "",
            "Confirmed_Physical_Turfs_Count": "",
            "Confirmed_Standalone_Pickleball_Courts": "",
            "Confirmed_Shared_Surfaces_Description": "",
            "Any_Offline_Maintenance_Courts": "",
            "Commercial_Open_Hours_MonSat": "",
            "Commercial_Open_Hours_Sun": "",
            "Non_Revenue_School_College_Hours_Per_Week": "",
            "PlayAll_Revenue_Share_Pct": "",
            "Notes": "",
        }
        for v, c, h, sc, _ in TEN_VENUES
    ])

    # Tab 2: 7-Day Completed Bookings by Venue x Sport
    vs = pd.read_csv(ROOT / "data/features/venue_sport_performance.csv")
    t2_rows = []
    for v, c, h, _, _ in TEN_VENUES:
        sub = vs[vs["venue"] == v]
        # Extract distinct base sports
        base_sports = sorted({s.strip() for sp in sub["sport"].dropna() for s in str(sp).split("/") if "9v9" not in s.lower()})
        if not base_sports:
            base_sports = ["Badminton", "Box Cricket / Futsal"]
        for sp in base_sports:
            t2_rows.append({
                "Venue": v,
                "City": c,
                "Sport": sp,
                "Week_Start_Date_Mon": "",
                "Week_End_Date_Sun": "",
                "PayAndPlay_Booked_Hours_7d": "",
                "Academy_Membership_Paid_Hours_7d": "",
                "Prime_Hours_Booked_MonSat6to12_SunAll": "",
                "Total_Bookable_Commercial_Hours_7d": "",
                "Gross_List_Revenue_INR_7d": "",
                "Net_Realised_Revenue_INR_7d_After_Discounts": "",
                "WalkIn_Cash_Or_Offline_Revenue_INR_7d": "",
                "Cancelled_Or_NoShow_Hours_7d": "",
                "Notes": "",
            })
    t2 = pd.DataFrame(t2_rows)

    # Tab 3: Quick Instructions
    t3 = pd.DataFrame([
        ("1. What week to pick", "Any single recent normal 7-day week (Monday to Sunday) with no major public holiday or venue closure. Please enter the exact start/end dates."),
        ("2. Separate Paid vs. Blocked", "Please exclude unpaid school/college timetable blocks and maintenance locks from Booked Hours. Include paid coaching academies and memberships in the 'Academy_Membership_Paid_Hours_7d' column."),
        ("3. Physical Surfaces (Tab 1)", "Count each physical playing surface ONCE (e.g., if 1 turf is used for both Box Cricket and Futsal, enter 1 turf and note 'shared BC/Futsal' in the shared surfaces column)."),
        ("4. Gross vs. Net Revenue (Tab 2)", "Gross = list price before coupons/PlayAll Pass. Net = actual realised cash/online revenue received (excluding GST if possible, or note 'incl. GST')."),
        ("5. Raw Booking Export Alternative", "If it is faster, you can simply email the raw 7-day CSV/Excel booking dump from PlayAll's backend for these 10 venues—our team will aggregate it automatically."),
    ], columns=["Step", "Guidance"])

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        t1.to_excel(writer, sheet_name="1_Venue_Inventory_Summary", index=False)
        t2.to_excel(writer, sheet_name="2_7Day_Sport_Actuals", index=False)
        t3.to_excel(writer, sheet_name="3_Instructions", index=False)

        from openpyxl.styles import Alignment, Font, PatternFill
        wb = writer.book
        hdr_fill = PatternFill("solid", fgColor="162453")
        hdr_font = Font(color="FFFFFF", bold=True, size=10)
        input_fill = PatternFill("solid", fgColor="FEF9C3")

        for sname, input_start_col in [("1_Venue_Inventory_Summary", 5), ("2_7Day_Sport_Actuals", 4)]:
            ws = wb[sname]
            for cell in ws[1]:
                cell.fill = hdr_fill
                cell.font = hdr_font
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            ws.freeze_panes = "D2"
            for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=input_start_col, max_col=ws.max_column):
                for cell in row:
                    cell.fill = input_fill
        for sheet in wb.worksheets:
            for col in sheet.columns:
                mx = max(len(str(c.value or "")) for c in col[:40])
                sheet.column_dimensions[col[0].column_letter].width = min(max(mx + 3, 14), 40)

    print(f"Wrote Excel template -> {OUT_XLSX}")


def build_pdf() -> None:
    venue_rows = "\n".join(
        f"<tr><td class='num bold'>{i}</td><td><b>{html.escape(v)}</b></td><td>{html.escape(c)}</td>"
        f"<td>{html.escape(h)}</td><td class='small'>{html.escape(sc)}</td><td class='small'>{html.escape(why)}</td></tr>"
        for i, (v, c, h, sc, why) in enumerate(TEN_VENUES, 1)
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>PlayAll — 7-Day Calibration Data Request (10 Venues)</title>
<style>
  @page {{ size: A4; margin: 10mm 11mm 10mm 11mm; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1e293b; font-size: 8.1pt; line-height: 1.32; margin: 0; }}
  .hero {{ background: {NAVY}; color: #fff; padding: 11px 15px; border-radius: 5px; border-bottom: 3px solid {GOLD}; margin-bottom: 8px; }}
  .hero h1 {{ margin: 0 0 3px 0; font-size: 13.5pt; }}
  .hero .sub {{ color: #cbd5e1; font-size: 8.2pt; margin: 0; }}
  .hero .meta {{ color: {GOLD}; font-size: 7.2pt; margin-top: 2px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }}
  h2 {{ color: {NAVY}; font-size: 10pt; border-bottom: 1.5px solid #e2e8f0; padding-bottom: 2px; margin: 8px 0 4px 0; page-break-after: avoid; }}
  p {{ margin: 0 0 4px 0; }}
  ul, ol {{ margin: 2px 0 5px 0; padding-left: 16px; }}
  li {{ margin-bottom: 2px; }}
  .box {{ background: #eff6ff; border-left: 4px solid {BLUE}; padding: 6px 10px; border-radius: 4px; margin: 5px 0 7px 0; }}
  .box b.t {{ display: block; color: {NAVY}; margin-bottom: 1px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 4px 0 7px 0; font-size: 7.4pt; }}
  th {{ background: {NAVY}; color: #fff; text-align: left; padding: 3.5px 4.5px; font-weight: 600; }}
  td {{ padding: 2.8px 4.5px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .num {{ text-align: right; white-space: nowrap; }}
  .bold {{ font-weight: 700; }}
  .small {{ font-size: 7.3pt; }}
</style>
</head>
<body>

<div class="hero">
  <div class="meta">PlayAll Expansion &amp; IRR Model · Calibration Data Request · 17 December 2026</div>
  <h1>Data Request for Vishal: 7-Day Actual Bookings &amp; Inventory (10 Venues)</h1>
  <p class="sub">Minimum viable dataset required to calibrate PlayAll's location-ranking, sport-mix, and IRR models from public forward-book scrapes to actual realised utilisation and net revenue.</p>
</div>

<div class="box">
  <b class="t">Why We Need This (1-Minute Context)</b>
  Our location-demand models now rank sites accurately out-of-sample using external market data (<b>ρ = +0.78 for Turfs</b>, <b>ρ = +0.50 for Badminton</b>), but converting relative rankings into exact <b>₹ revenue and IRR</b> requires calibrating against real completed bookings. Public online slot snapshots miss same-day walk-ins (roughly 50–60% of standalone volume), cannot separate paid academies from unpaid school/maintenance locks, and show gross list prices rather than net realised revenue. Just <b>one normal completed week (Mon–Sun) across 10 representative venues</b> solves all three gaps.
</div>

<h2>1. The 10 Requested Venues (Stratified Sample)</h2>
<table>
  <thead>
    <tr><th class="num">#</th><th>Venue</th><th>City</th><th>Host</th><th>Current Scrape Inventory</th><th>Why Included in Calibration Sample</th></tr>
  </thead>
  <tbody>{venue_rows}</tbody>
</table>

<h2>2. Exact Fields Requested (Pre-Formatted in Attached Excel Template)</h2>
<p>Please fill the yellow cells in <code>PlayAll_Vishal_7Day_Data_Template.xlsx</code> (or simply share the raw 7-day backend booking CSV export for these 10 venues and we will aggregate it for you):</p>

<table>
  <thead><tr><th style="width:24%">Tab / Data Block</th><th style="width:36%">Exact Fields Needed</th><th style="width:40%">How It Calibrates the Model</th></tr></thead>
  <tbody>
    <tr>
      <td><b>Tab 1: Confirmed Physical Inventory</b><br/>(10 rows — one per venue)</td>
      <td>Physical court/turf count by sport (counting shared surfaces once), any offline courts, commercial open hours (Mon–Sat &amp; Sun), unpaid school/college hours/week, and PlayAll's revenue-share %.</td>
      <td>Fixes court-count discrepancies (e.g., DIS vs. SVIS Dwarka), removes offline courts from capacity, and converts gross venue revenue into PlayAll's net share.</td>
    </tr>
    <tr>
      <td><b>Tab 2: 7-Day Completed Actuals</b><br/>(One normal Mon–Sun week, by venue × sport)</td>
      <td>Pay-and-play booked hours, paid academy/membership hours, prime-hours booked (Mon–Sat 6 PM–12 AM + Sun all day), gross list ₹, net realised ₹ (after discounts/coupons), offline/walk-in ₹, and cancelled/no-show hours.</td>
      <td>Measures the exact forward-to-actual walk-in multiplier, separates paid academies from unpaid school blocks, and calibrates gross-to-net realised ₹/hour by sport for the IRR engine.</td>
    </tr>
  </tbody>
</table>

<h2>3. Timeline &amp; Easiest Way to Share</h2>
<ul>
  <li><b>Fastest option (~10 minutes):</b> Export the raw 7-day completed booking log (CSV/Excel) from PlayAll's booking backend for these 10 venues + confirm the physical court counts in Tab 1.</li>
  <li><b>Structured option (~30 minutes):</b> Fill the yellow summary columns in <code>PlayAll_Vishal_7Day_Data_Template.xlsx</code> directly.</li>
  <li><b>Confidentiality:</b> Used strictly internally for PlayAll's site-selection and IRR calibration model; never exposed externally.</li>
</ul>

</body>
</html>"""

    OUT_HTML.write_text(html_doc, encoding="utf-8")
    footer = f"""
    <div style="width:100%;font-family:'Segoe UI',Arial,sans-serif;font-size:7.3pt;color:#64748b;
                padding:0 13mm;display:flex;justify-content:space-between;">
      <span><b style="color:{NAVY}">PlayAll</b> · 7-Day Calibration Data Request (Vishal) · Confidential</span>
      <span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span>
    </div>"""
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.set_content(html_doc, wait_until="load")
        page.emulate_media(media="print")
        page.pdf(
            path=str(OUT_PDF), format="A4", print_background=True,
            margin={"top": "14mm", "bottom": "14mm", "left": "13mm", "right": "13mm"},
            display_header_footer=True, header_template="<span></span>", footer_template=footer,
        )
        browser.close()
    print(f"Wrote PDF -> {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


def main() -> None:
    build_excel()
    build_pdf()
    if PACK.exists():
        shutil.copy2(OUT_PDF, PACK / OUT_PDF.name)
        shutil.copy2(OUT_XLSX, PACK / OUT_XLSX.name)
        print(f"Copied both files into {PACK}")


if __name__ == "__main__":
    main()
