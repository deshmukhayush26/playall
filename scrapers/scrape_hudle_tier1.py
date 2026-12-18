"""Wave 2: Fast, respectful Hudle venue & pricing discovery across Tier-1 Indian metros.

Uses Hudle's paginated /api/v1/venue-search endpoint (50 venues/page, paced at >=1s/req,
checkpointed in hudle_scrape_output/checkpoints/tier1_search/) for:
  Mumbai, Bengaluru, Hyderabad, Pune, Kolkata, Ahmedabad, Chennai, and Delhi NCR.

Outputs:
  data/features/tier1_hudle_venues.csv   (every discovered commercial venue with lat/lon, sports, price_onwards, rating)
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(Path(__file__).resolve().parent), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import httpx
import pandas as pd

import scrape_hudle as sh

FEAT = ROOT / "data" / "features"
CKPT = ROOT / "hudle_scrape_output" / "checkpoints" / "tier1_search"

TARGET_CLUSTERS_OR_CITIES = {
    "mumbai", "navi mumbai", "thane",
    "bengaluru", "bangalore",
    "hyderabad", "secunderabad",
    "pune", "pimpri chinchwad", "pimpri-chinchwad",
    "kolkata",
    "ahmedabad", "gandhinagar",
    "chennai",
    "delhi", "new delhi", "gurugram", "gurgaon", "noida", "greater noida", "faridabad", "ghaziabad",
}

CANONICAL_METRO = {
    "mumbai": "Mumbai", "navi mumbai": "Mumbai", "thane": "Mumbai",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad", "secunderabad": "Hyderabad",
    "pune": "Pune", "pimpri chinchwad": "Pune", "pimpri-chinchwad": "Pune",
    "kolkata": "Kolkata",
    "ahmedabad": "Ahmedabad", "gandhinagar": "Ahmedabad",
    "chennai": "Chennai",
    "delhi ncr": "Delhi NCR", "delhi": "Delhi NCR", "new delhi": "Delhi NCR",
    "south delhi": "Delhi NCR", "north delhi": "Delhi NCR", "east delhi": "Delhi NCR",
    "west delhi": "Delhi NCR", "dwarka": "Delhi NCR", "gurugram": "Delhi NCR",
    "gurgaon": "Delhi NCR", "noida": "Delhi NCR", "greater noida": "Delhi NCR",
    "noida extension": "Delhi NCR", "faridabad": "Delhi NCR", "ghaziabad": "Delhi NCR",
    "bahadurgarh": "Delhi NCR", "sohna": "Delhi NCR",
}


async def run() -> None:
    CKPT.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=30.0) as client:
        f = sh.Fetcher(client)
        cities_path = sh.CKPT / "cities.json"
        data = sh._load(cities_path) or await f.get(f"{sh.API}/api/v1/cities")
        if not data:
            raise SystemExit("Hudle cities endpoint failed")
        sh._save(cities_path, data)
        items = data if isinstance(data, list) else data.get("data", [])

        matched = []
        for c in items:
            nm = str(c.get("name") or "").strip().lower()
            cl_nm = str((c.get("cluster") or {}).get("name") or "").strip().lower()
            if nm in TARGET_CLUSTERS_OR_CITIES or cl_nm in {"mumbai", "bengaluru", "bangalore", "hyderabad", "pune", "kolkata", "ahmedabad", "chennai", "delhi ncr"}:
                metro = CANONICAL_METRO.get(nm) or CANONICAL_METRO.get(cl_nm) or c.get("name")
                matched.append({"city_id": c["id"], "city": c["name"], "metro": metro})

        print(f"Matched {len(matched)} Hudle city IDs across Tier-1 metros: {sorted({m['metro'] for m in matched})}")
        all_rows = []
        seen_uuids = set()

        for c in matched:
            cp = CKPT / f"{c['city_id']}.json"
            venues = sh._load(cp)
            if venues is None:
                venues, page, pages = [], 1, 1
                while page <= pages:
                    j = await f.get(
                        f"{sh.API}/api/v1/venue-search",
                        {"page": page, "per_page": sh.PER_PAGE, "cityId": c["city_id"],
                         "venueName": "", "preferred_sports": ""},
                    )
                    if not j:
                        print(f"  WARN: search failed for {c['city']} p.{page}")
                        break
                    pg = j.get("meta", {}).get("pagination", {})
                    pages = int(pg.get("total_pages", 1))
                    venues += j.get("data", [])
                    page += 1
                sh._save(cp, venues)

            for v in venues:
                uid = v.get("id")
                if not uid or uid in seen_uuids:
                    continue
                seen_uuids.add(uid)
                sports_list = [s.get("name", "") for s in (v.get("sports") or []) if isinstance(s, dict)]
                c_obj = v.get("city") if isinstance(v.get("city"), dict) else {}
                c_lat, c_lon = c_obj.get("latitude"), c_obj.get("longitude")
                all_rows.append({
                    "venue_uuid": uid,
                    "name": v.get("name", ""),
                    "metro": c["metro"],
                    "city": c_obj.get("name") or c["city"],
                    "share_url": v.get("share_url", ""),
                    "lat": v.get("latitude") or c_lat,
                    "lon": v.get("longitude") or c_lon,
                    "coord_level": "venue_gps" if v.get("latitude") else "city_centre",
                    "price_onwards_inr": v.get("price_onwards"),
                    "rating": v.get("rating"),
                    "offer_text": v.get("offer_text") or "",
                    "is_hudle_exclusive": v.get("is_hudle_exclusive"),
                    "created_at": v.get("created_at"),
                    "sports": ", ".join(sorted(set(sports_list))),
                    "n_sports": len(set(sports_list)),
                    "source": "Hudle /api/v1/venue-search (live 16 Dec 2026)",
                })

        df = pd.DataFrame(all_rows)
        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
        df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
        df["price_onwards_inr"] = pd.to_numeric(df["price_onwards_inr"], errors="coerce")
        df = df.reset_index(drop=True)
        out = FEAT / "tier1_hudle_venues.csv"
        df.to_csv(out, index=False)
        print(f"\nWrote {out} ({len(df):,} unique Tier-1 commercial venues)")
        summ = df.groupby("metro").agg(
            venues=("venue_uuid", "count"),
            median_price_onwards=("price_onwards_inr", "median"),
            p75_price_onwards=("price_onwards_inr", lambda s: s.quantile(0.75)),
            hudle_exclusive=("is_hudle_exclusive", lambda s: int(s.fillna(False).astype(bool).sum())),
        ).sort_values("venues", ascending=False)
        print(summ.round(0).to_string())


if __name__ == "__main__":
    asyncio.run(run())
