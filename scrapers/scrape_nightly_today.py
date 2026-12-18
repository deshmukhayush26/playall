"""Nightly PlayAll same-day booking scraper — captures REAL completed bookings without past-date blocks.

Why this works:
  PlayAll closed its past-date endpoint on 4 Dec 2026 ("400 Date is in the past"), but TODAY (D+0)
  remains open. Running this script at 11:30 PM IST every night captures every walk-in, same-day,
  and prime-evening booking for all 33 venues (~100 API calls, finishes in ~15 seconds) — completely
  eliminating 30-day forward-book truncation.

Usage:
  .\\.venv\\Scripts\\python.exe scrape_nightly_today.py            # tonight's completed day (D+0)
  .\\.venv\\Scripts\\python.exe scrape_nightly_today.py --days 3   # today + next 2 days (D+0..D+2)

Schedule nightly at 11:30 PM IST on Windows Task Scheduler (run once in PowerShell):
  schtasks /Create /TN "PlayAllNightlyScrape" /SC DAILY /ST 23:30 /F ^
    /TR "\\"E:\\playall v1\\.venv\\Scripts\\python.exe\\" \\"E:\\playall v1\\scrape_nightly_today.py\\""

Outputs:
  playall_scrape_output/nightly_snapshots/YYYY-MM-DD.csv.gz   (raw slot snapshot per target date)
  playall_scrape_output/nightly_daily_summary.csv             (cumulative venue x date actuals rollup)
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (str(Path(__file__).resolve().parent), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import httpx
import pandas as pd

import playall_scraper as ps
import revenue

SNAP_DIR = ROOT / "playall_scrape_output" / "nightly_snapshots"
SUMMARY_CSV = ROOT / "playall_scrape_output" / "nightly_daily_summary.csv"
IST = timezone(timedelta(hours=5, minutes=30))


async def scrape_dates(days: int = 1, concurrency: int = 4, delay: float = 0.25) -> list[Path]:
    """Scrape today (D+0) through D+(days-1) politely and save one gzipped CSV per booking date."""
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    now_ist = datetime.now(IST)
    scraped_at_utc = datetime.now(timezone.utc).isoformat()
    target_dates = [now_ist.date() + timedelta(days=i) for i in range(days)]
    print(f"[{now_ist.strftime('%Y-%m-%d %H:%M IST')}] Scraping {days} day(s): {[d.isoformat() for d in target_dates]}")

    async with httpx.AsyncClient(follow_redirects=True) as client:
        venues, targets = await ps.fetch_venues_and_sports(client)
        print(f"  Loaded {len(venues)} venues, {len(targets)} venue-sport pairs ({len(targets) * days} API calls)")

        sem = asyncio.Semaphore(concurrency)
        by_date: dict[str, list[dict[str, Any]]] = {d.isoformat(): [] for d in target_dates}
        errors = 0

        async def fetch_one(target: dict[str, Any], d):
            nonlocal errors
            iso_date = d.isoformat()
            dow = d.strftime("%a")
            url = (
                f"{ps.BASE_URL}/api/app/arena/{target['venue_id']}"
                f"/sport/{target['sport_id']}/date/{iso_date}/availability"
            )
            async with sem:
                status, payload = await ps.get_json_with_retry(client, url)
                await asyncio.sleep(delay)
            if status == 200 and isinstance(payload, dict):
                by_date[iso_date].extend(ps.parse_availability(payload, target, iso_date, dow, scraped_at_utc))
            else:
                errors += 1

        await asyncio.gather(*(fetch_one(t, d) for t in targets for d in target_dates))

    written: list[Path] = []
    for iso_date, rows in by_date.items():
        if not rows:
            print(f"  WARN: 0 rows returned for {iso_date} (errors={errors})")
            continue
        df = pd.DataFrame(rows)
        df["lead_days"] = (pd.to_datetime(iso_date).date() - now_ist.date()).days
        out_path = SNAP_DIR / f"{iso_date}.csv.gz"
        df.to_csv(out_path, index=False, compression="gzip")
        written.append(out_path)
        print(f"  Saved {out_path.name}: {len(df):,} slot rows across {df['venue_id'].nunique()} venues (errors={errors})")
    return written


def rebuild_daily_summary() -> pd.DataFrame:
    """Roll up all saved nightly snapshots into playall_scrape_output/nightly_daily_summary.csv."""
    snaps = sorted(SNAP_DIR.glob("*.csv.gz"))
    if not snaps:
        return pd.DataFrame()
    ht = revenue.host_types()
    all_rows = []
    for fp in snaps:
        df = pd.read_csv(fp)
        if not len(df):
            continue
        df["venue_name"] = df["venue_name"].replace(revenue.NAME_FIX)
        df["sport"] = df["sport_name"].map(lambda s: revenue.SPORT_FIX.get(s, s))
        start_end = df["slot_time"].str.split(" - ", n=1, expand=True)
        smin = start_end[0].map(revenue._minutes)
        emin = start_end[1].map(revenue._minutes)
        df["slot_hours"] = ((emin - smin) % (24 * 60)) / 60.0
        df["start_hour"] = smin // 60
        df["is_sunday"] = df["day_of_week"] == "Sun"
        df["prime_window"] = df["is_sunday"] | ((df["start_hour"] >= 18) & (df["start_hour"] < 24))
        df["host_type"] = df["venue_id"].map(ht).fillna("standalone")
        # Exclude 9v9 composites & deduplicate API shared_ground
        df = df[~df["sport"].str.contains("9v9", case=False, na=False)].copy()
        df["phys_key"] = df["sport_id"].where(~df["shared_ground"], "shared")
        g = df.groupby(["venue_id", "venue_name", "city", "host_type", "booking_date", "day_of_week",
                        "phys_key", "court_id", "slot_time"], sort=False).agg(
            slot_hours=("slot_hours", "first"),
            prime_window=("prime_window", "first"),
            booked=("booked", "any"),
            price_inr=("price_inr", "mean"),
            lead_days=("lead_days", "first"),
            scraped_at_utc=("scraped_at_utc", "first"),
        ).reset_index()
        for (vid, vname, city, htype, bdate, dow), vg in g.groupby(
            ["venue_id", "venue_name", "city", "host_type", "booking_date", "day_of_week"]
        ):
            pm = vg["prime_window"]
            h = vg["slot_hours"]
            av_all, bk_all = h.sum(), (h * vg["booked"]).sum()
            av_p, bk_p = h[pm].sum(), (h[pm] * vg.loc[pm, "booked"]).sum()
            all_rows.append({
                "booking_date": bdate,
                "day_of_week": dow,
                "lead_days": int(vg["lead_days"].iloc[0]),
                "scraped_at_utc": vg["scraped_at_utc"].iloc[0],
                "venue_id": vid,
                "venue": vname,
                "city": city,
                "host_type": htype,
                "prime_avail_h": round(av_p, 1),
                "prime_booked_h": round(bk_p, 1),
                "prime_util": round(bk_p / av_p, 4) if av_p else 0.0,
                "prime_booked_inr": round((vg.loc[pm, "price_inr"] * vg.loc[pm, "booked"]).sum(), 0),
                "fullday_avail_h": round(av_all, 1),
                "fullday_booked_h": round(bk_all, 1),
                "fullday_util": round(bk_all / av_all, 4) if av_all else 0.0,
                "fullday_booked_inr": round((vg["price_inr"] * vg["booked"]).sum(), 0),
            })
    out = pd.DataFrame(all_rows).sort_values(["booking_date", "prime_booked_inr"], ascending=[False, False])
    out.to_csv(SUMMARY_CSV, index=False)
    print(f"Updated {SUMMARY_CSV} ({len(out):,} venue-day rows across {out['booking_date'].nunique()} date(s))")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=1, help="Number of days starting from today (default: 1 = tonight D+0)")
    ap.add_argument("--concurrency", type=int, default=4, help="Max concurrent requests (default: 4, polite)")
    ap.add_argument("--delay", type=float, default=0.25, help="Delay between requests in seconds (default: 0.25)")
    a = ap.parse_args()
    asyncio.run(scrape_dates(days=a.days, concurrency=a.concurrency, delay=a.delay))
    rebuild_daily_summary()


if __name__ == "__main__":
    main()
