import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://www.playall.in"
OUT_DIR = ROOT / "playall_scrape_output"
DAYS_AHEAD = 30
MAX_CONCURRENCY = 10
REQUEST_DELAY = 0.05

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
    "Referer": f"{BASE_URL}/book-now",
}


async def get_json_with_retry(
    client: httpx.AsyncClient, url: str, retries: int = 3
) -> tuple[int, Any]:
    for attempt in range(retries):
        try:
            resp = await client.get(url, headers=HEADERS, timeout=25.0)
            if resp.status_code == 200:
                return 200, resp.json()
            if resp.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            return resp.status_code, None
        except Exception:
            await asyncio.sleep(1.5 * (attempt + 1))
    return 0, None


async def fetch_venues_and_sports(
    client: httpx.AsyncClient,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    status, data = await get_json_with_retry(client, f"{BASE_URL}/api/facility/getAllVenues")
    if status != 200 or not data:
        raise RuntimeError(f"Failed to fetch venues API (status={status}).")

    raw_venues = (
        data if isinstance(data, list)
        else data.get("data") or data.get("venues") or []
    )

    venues_rows, targets = [], []
    for v in raw_venues:
        arena_id = v.get("id") or v.get("arenaId")
        facility_id = v.get("facilityId", "PLAY_3nYRpAqBDbcORd7x")
        venues_rows.append({
            "venue_id": arena_id,
            "facility_id": facility_id,
            "name": v.get("name"),
            "city": v.get("city"),
            "address": v.get("address"),
            "lat": (v.get("location") or {}).get("lat"),
            "lon": (v.get("location") or {}).get("long"),
            "phone": v.get("phone"),
            "amenities": json.dumps(v.get("amenities", [])),
        })
        for sp in v.get("sports", []):
            targets.append({
                "venue_id": arena_id,
                "facility_id": facility_id,
                "venue_name": v.get("name"),
                "city": v.get("city"),
                "sport_id": sp.get("sportId"),
                "sport_name": sp.get("sportName"),
                "shared_ground": bool(sp.get("sharedGround", False)),
            })

    return venues_rows, targets


def parse_availability(
    payload: dict[str, Any], target: dict[str, Any], iso_date: str, dow: str, scraped_at: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for slot in payload.get("slotData", []):
        time_id = slot.get("timeId")
        slot_time = slot.get("slotTime")
        for court in slot.get("courts", []):
            booked = bool(court.get("booked", False))
            rows.append({
                "scraped_at_utc": scraped_at,
                "venue_id": target["venue_id"],
                "venue_name": target["venue_name"],
                "city": target["city"],
                "sport_id": target["sport_id"],
                "sport_name": target["sport_name"],
                "shared_ground": target["shared_ground"],
                "booking_date": iso_date,
                "day_of_week": dow,
                "time_id": time_id,
                "slot_time": slot_time,
                "court_id": court.get("courtId"),
                "court_name": court.get("courtName"),
                "price_inr": court.get("price"),
                "booked": booked,
                "is_available": not booked,
            })
    return rows


async def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scraped_at = datetime.now(timezone.utc).isoformat()
    today = datetime.now().date()
    dates = [today + timedelta(days=i) for i in range(DAYS_AHEAD)]

    async with httpx.AsyncClient(follow_redirects=True) as client:
        venues, targets = await fetch_venues_and_sports(client)
        pd.DataFrame(venues).to_csv(OUT_DIR / "venues.csv", index=False)
        pd.DataFrame(targets).to_csv(OUT_DIR / "venue_sports.csv", index=False)
        print(f"Loaded {len(venues)} venues and {len(targets)} venue-sport pairs.")

        sem = asyncio.Semaphore(MAX_CONCURRENCY)
        all_rows: list[dict[str, Any]] = []
        completed = 0
        total_calls = len(targets) * len(dates)

        async def fetch_one(target: dict[str, Any], d: datetime.date):
            nonlocal completed
            iso_date = d.strftime("%Y-%m-%d")
            dow = d.strftime("%a")
            url = (
                f"{BASE_URL}/api/app/arena/{target['venue_id']}"
                f"/sport/{target['sport_id']}/date/{iso_date}/availability"
            )
            async with sem:
                status, payload = await get_json_with_retry(client, url)
                await asyncio.sleep(REQUEST_DELAY)

            completed += 1
            if status == 200 and isinstance(payload, dict):
                all_rows.extend(parse_availability(payload, target, iso_date, dow, scraped_at))

            if completed % 100 == 0 or completed == total_calls:
                print(f"Progress: {completed}/{total_calls} calls | {len(all_rows):,} price points collected")

        await asyncio.gather(*(fetch_one(t, d) for t in targets for d in dates))

    df = pd.DataFrame(all_rows)
    out_csv = OUT_DIR / "price_points_all.csv"
    df.to_csv(out_csv, index=False)
    print(f"Done! Saved {len(df):,} price points across {df['venue_id'].nunique()} venues to {out_csv}.")


if __name__ == "__main__":
    asyncio.run(main())