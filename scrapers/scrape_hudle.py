"""Delhi NCR venues on Hudle and their last 28 completed days of slot occupancy.

Hudle's slot API answers for past dates with each slot's price and whether it was booked, so a
venue's recent occupancy can be read directly. Steps:

  1. /api/v1/cities → the cities whose cluster is "Delhi NCR".
  2. /api/v1/venue-search for each of them, every page (50 per page; follows total_pages).
  3. Each venue's page (hudle.in/venues/{slug}/{id}) embeds the venue and its facilities in
     __NEXT_DATA__ (props.pageProps.venueDetails): coordinates, address, rating, created_at, and
     per facility its uuid, sport, slot length, opening hours and base price.
  4. /api/v1/web/venues/{venue}/facilities/{facility}/slots for the window, one request per facility
     (28 days per request; the API returns them all. If it ever returns fewer days, 7-day chunks).

Some venues refuse past dates ("403 Start date cannot be earlier than the current date"): their
facilities are recorded as no_history and skipped; any other 403 still stops the run.

Occupancy (per slot): a slot with is_available == false is not offered on Hudle that day (closed,
blocked, or sold elsewhere): it is left out. Bookable = is_available; booked = is_available and
(is_booked or available_count < total_count); booked ₹ = Σ price of booked slots. Many venues
release only part of their day on Hudle, so released_share (bookable ÷ all grid slots) is kept too:
Hudle utilisation is "share of the hours offered on Hudle that were booked", not the venue's.

Server load: the slots endpoint is throttled at 5 requests per minute (x-ratelimit-limit: 5), so
requests are paced per endpoint from Hudle's own x-ratelimit-limit / -remaining headers (one every
~13 s for slots); a 429 waits Retry-After (or 60 s). At most 2 requests in flight, retries with
backoff on 5xx / timeouts. A circuit breaker stops the whole run on a Cloudflare block or 403, on 3
429s in a row on one endpoint, or after 12 failed requests in a row (the PlayAll history scrape kept
going after the server started refusing it; this one does not).

Scope, to keep within that limit: only PlayAll's sports (SPORTS) and at most MAX_PER_SPORT
facilities per sport per venue (courts of one sport at one venue are released and fill alike);
hudle_venues.csv records facilities listed vs sampled. Checkpoints
(hudle_scrape_output/checkpoints/): city searches, venue details and each facility's slots are
saved as they arrive, so a re-run only requests what is missing.

Outputs (hudle_scrape_output/):
  hudle_venues.csv          one row per venue (coordinates, rating, created_at, host type…)
  hudle_facilities.csv      one row per facility (sport, slot length, hours, base price)
  hudle_daily_summary.csv   one row per facility per day
  hudle_venue_summary.csv   one row per venue over the window (utilisation, released share, ₹/month)
  hudle_slots.csv.gz        every slot, for re-analysis
  hudle_overlaps.csv        Hudle venues near PlayAll venues or Playo rivals (GPS + fuzzy name)

  .venv\\Scripts\\python.exe scrape_hudle.py --limit 5     # test on 5 venues
  .venv\\Scripts\\python.exe scrape_hudle.py               # all of Delhi NCR
  .venv\\Scripts\\python.exe scrape_hudle.py --match-only  # redo the overlap matching
"""

from __future__ import annotations

import argparse
import sys
import asyncio
import gzip
import json
import re
import time
from collections import Counter
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

API = "https://api.hudle.in"
WEB = "https://hudle.in"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0.0.0 Safari/537.36")
HEADERS = {"User-Agent": UA, "Accept": "application/json, text/plain, */*", "api-secret": "hudle-api1798@prod",
           "Origin": WEB, "Referer": f"{WEB}/"}
PAGE_HEADERS = {"User-Agent": UA, "Accept": "text/html,application/xhtml+xml"}
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hudle_scrape_output"
CKPT = OUT / "checkpoints"
CLUSTER = "Delhi NCR"
PER_PAGE = 50
DAYS = 28
CHUNK_DAYS = 7                                 # fallback if a 28-day request comes back short
CONCURRENCY = 2
DELAY_S = 0.3
TIMEOUT_S = 30.0
RETRIES = 3
BREAKER = 12                                    # failed requests in a row (HTTP replies) that stop the run
NET_WAIT_S = 60.0                               # no reply at all (this machine offline?): wait, then retry
NET_BREAKER = 10                                # ~30 min of requests without any reply: stop
RETRY_STATUS = {429, 500, 502, 503, 504}
PRIME_START_MIN, PRIME_END_MIN = 18 * 60, 22 * 60
STATUS_NAME = {-1: "timeout", -2: "bad json", -3: "network"}
MATCH_GPS_M, MATCH_NAME = 100, 0.5              # brief: < 100 m and a fuzzy name match
NEAR_LOG_M = 500                                # log every pair this close, matched or not
SPORTS = {"badminton", "box cricket", "cricket", "football", "futsal", "pickleball", "basketball"}
MAX_PER_SPORT = 3
NO_HISTORY = "cannot be earlier than the current date"   # 403 body for venues that hide past dates
RATE_WINDOW_S = 60.0                            # Laravel throttle window
DEFAULT_INTERVAL = {"slots": 13.0, "api": 1.0, "web": 1.0}
HOST_WORDS = [("mall", ("mall",)), ("school", ("school", "vidyalaya", "college", "university"))]


class CircuitOpen(Exception):
    pass


# ── HTTP ────────────────────────────────────────────────────────────────────
def _key(url: str, page: bool) -> str:
    return "web" if page else ("slots" if "/slots" in url else "api")


class Fetcher:
    def __init__(self, client: httpx.AsyncClient):
        self.client = client
        self.sem = asyncio.Semaphore(CONCURRENCY)
        self.calls = self.retries = self.failures = self.fail_streak = self.net_streak = 0
        self.status: Counter = Counter()
        self.interval = dict(DEFAULT_INTERVAL)       # seconds between requests, per endpoint
        self.next_ok = {k: 0.0 for k in DEFAULT_INTERVAL}
        self.locks = {k: asyncio.Lock() for k in DEFAULT_INTERVAL}
        self.streak_429 = Counter()
        self.pause_until = 0.0                       # shared cool-down after a 5xx / timeout

    def codes(self) -> str:
        return " ".join(f"{STATUS_NAME.get(k, k)}:{v:,}" for k, v in sorted(self.status.items()))

    async def _slot(self, key: str) -> None:
        async with self.locks[key]:
            now = time.monotonic()
            wait = max(self.next_ok[key], self.pause_until) - now
            if wait > 0:
                await asyncio.sleep(wait)
            self.next_ok[key] = time.monotonic() + self.interval[key]

    def _learn(self, key: str, h: httpx.Headers) -> None:
        lim, rem = h.get("x-ratelimit-limit"), h.get("x-ratelimit-remaining")
        if lim and lim.isdigit() and int(lim) > 0:
            self.interval[key] = max(self.interval[key], RATE_WINDOW_S / int(lim) * 1.05)
        if rem == "0":
            self.next_ok[key] = max(self.next_ok[key], time.monotonic() + self.interval[key])

    async def get(self, url: str, params: dict | None = None, page: bool = False) -> Any | None:
        """JSON (or page HTML if page=True), or None after retries. Raises CircuitOpen on a block."""
        key = _key(url, page)
        for attempt in range(RETRIES + 1):
            body, hdr = "", httpx.Headers()
            await self._slot(key)
            async with self.sem:
                try:
                    self.calls += 1
                    r = await self.client.get(url, params=params, timeout=TIMEOUT_S,
                                              headers=PAGE_HEADERS if page else HEADERS)
                    status, body, hdr = r.status_code, r.text, r.headers
                    self._learn(key, hdr)
                except httpx.TimeoutException:
                    status = -1
                except httpx.TransportError:
                    status = -3
                finally:
                    await asyncio.sleep(DELAY_S)
            if status == 200:
                try:
                    data = body if page else json.loads(body)
                    self.status[200] += 1
                    self.fail_streak = self.net_streak = 0
                    self.streak_429[key] = 0
                    return data
                except ValueError:
                    status = -2
            self.status[status] += 1
            if status == 403 and NO_HISTORY in body:   # a venue setting, not a block: no past dates here
                self.fail_streak = 0
                return {"_no_history": True}
            if status == 403 or (status == 429 and ("1015" in body or "cloudflare" in body.lower())):
                raise CircuitOpen(f"HTTP {status} from {url.split('?')[0]}: {body[:160]!r}")
            if status == 429:
                self.streak_429[key] += 1
                if self.streak_429[key] >= 3:
                    raise CircuitOpen(f"3 rate-limit replies in a row on '{key}' despite pacing")
                ra = hdr.get("retry-after", "")
                wait = float(ra) if ra.replace(".", "", 1).isdigit() else RATE_WINDOW_S
                self.next_ok[key] = max(self.next_ok[key], time.monotonic() + wait)
                self.retries += 1
                continue                                # wait out the window, then try again
            if status >= 0 and status not in RETRY_STATUS:
                break                                   # 4xx: not worth retrying
            if attempt < RETRIES:
                self.retries += 1
                back = NET_WAIT_S if status in (-1, -3) else 2.0 ** (attempt + 1)
                self.pause_until = max(self.pause_until, time.monotonic() + back)
        self.failures += 1
        if status in (-1, -3):                          # no reply: count separately from server refusals
            self.net_streak += 1
            if self.net_streak >= NET_BREAKER:
                raise CircuitOpen(f"{NET_BREAKER} requests in a row got no reply (network down?)")
            return None
        self.fail_streak += 1
        if self.fail_streak >= BREAKER:
            raise CircuitOpen(f"{BREAKER} failed requests in a row (last: HTTP {status} {url.split('?')[0]})")
        return None


def _load(p: Path) -> Any | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _save(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


# ── venues ──────────────────────────────────────────────────────────────────
async def ncr_cities(f: Fetcher) -> list[dict]:
    p = CKPT / "cities.json"
    data = _load(p) or await f.get(f"{API}/api/v1/cities")
    if not data:
        raise SystemExit("cities request failed")
    _save(p, data)
    items = data if isinstance(data, list) else data.get("data", [])
    return [{"city_id": c["id"], "city": c["name"]} for c in items if (c.get("cluster") or {}).get("name") == CLUSTER]


async def search_city(f: Fetcher, city: dict) -> list[dict]:
    p = CKPT / "search" / f"{city['city_id']}.json"
    if (done := _load(p)) is not None:
        return done
    venues, page, pages = [], 1, 1
    while page <= pages:
        j = await f.get(f"{API}/api/v1/venue-search", {"page": page, "per_page": PER_PAGE, "cityId": city["city_id"],
                                                       "venueName": "", "preferred_sports": ""})
        if not j:
            raise SystemExit(f"venue search failed: {city['city']} page {page}")
        pg = j.get("meta", {}).get("pagination", {})
        pages = int(pg.get("total_pages", 1))
        venues += [{"search_city": city["city"], **v} for v in j.get("data", [])]
        page += 1
    _save(p, venues)
    return venues


def _numeric_id(share_url: str) -> str:
    return share_url.rstrip("/").rsplit("/", 1)[-1]


async def venue_details(f: Fetcher, v: dict) -> dict | None:
    nid = _numeric_id(v["share_url"])
    p = CKPT / "venues" / f"{nid}.json"
    if (done := _load(p)) is not None:
        return done
    html = await f.get(v["share_url"], page=True)
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html or "", re.S)
    if not m:
        return None
    d = json.loads(m.group(1)).get("props", {}).get("pageProps", {}).get("venueDetails")
    if not d:
        return None
    d = {k: x for k, x in d.items() if k not in ("photos", "company_logo", "credit_plans", "meta")}
    d["numeric_id"] = nid
    _save(p, d)
    return d


def venue_row(d: dict, search_city: str) -> dict:
    name = d.get("name", "")
    text = f"{name} {d.get('address', '')}".lower().replace("sports school", "")
    return {"venue_uuid": d["id"], "numeric_id": d["numeric_id"], "name": name, "slug": d.get("slug"),
            "city": (d.get("city") or {}).get("name") or search_city, "search_city": search_city,
            "address": d.get("address"), "latitude": d.get("latitude"), "longitude": d.get("longitude"),
            "closest_metro": d.get("closest_metro"), "rating": d.get("rating"), "rating_count": d.get("rating_count"),
            "price_onwards": d.get("price_onwards"), "is_hudle_exclusive": d.get("is_hudle_exclusive"),
            "is_bookable": d.get("is_bookable"), "is_coaching": d.get("is_coaching"),
            "created_at": d.get("created_at"),
            "sports": ", ".join(sorted({s.get("name", "") for s in d.get("sports", []) or []})),
            "host_type": next((h for h, ws in HOST_WORDS if any(w in text for w in ws)), "standalone")}


def facility_rows(d: dict) -> list[dict]:
    rows = []
    for a in d.get("activities", []) or []:
        for fa in a.get("facilities", []) or []:
            rows.append({"venue_uuid": d["id"], "facility_uuid": fa.get("id"), "facility_id": fa.get("facility_id"),
                         "facility_name": fa.get("name"),
                         "sport_name": ((fa.get("sports") or [{}])[0]).get("name") or a.get("name"),
                         "slot_length": fa.get("slot_length"), "start_time": fa.get("start_time"),
                         "end_time": fa.get("end_time"), "base_price": fa.get("price"), "enabled": fa.get("enabled")})
    return rows


def sample_facilities(rows: list[dict]) -> list[dict]:
    """PlayAll's sports only, at most MAX_PER_SPORT facilities per sport (in listing order)."""
    out, n = [], Counter()
    for r in rows:
        sp = str(r["sport_name"] or "").strip().lower()
        if sp in SPORTS and n[sp] < MAX_PER_SPORT:
            n[sp] += 1
            out.append(r)
    return out


# ── slots ───────────────────────────────────────────────────────────────────
SLOT_COLS = ["venue_uuid", "facility_uuid", "booking_date", "start_min", "slot_min", "price", "total_count",
             "available_count", "is_available", "is_booked", "has_linked_facilities"]


def slot_rows(j: dict, venue_uuid: str, fac_uuid: str) -> tuple[list[dict], set[str]]:
    rows, dates = [], set()
    for day in (j.get("data") or {}).get("slot_data", []) or []:
        dates.add(day.get("date"))
        for s in day.get("slots", []) or []:
            t0 = datetime.strptime(s["start_time"], "%Y-%m-%d %H:%M:%S")
            t1 = datetime.strptime(s["end_time"], "%Y-%m-%d %H:%M:%S")
            rows.append({"venue_uuid": venue_uuid, "facility_uuid": fac_uuid, "booking_date": t0.date().isoformat(),
                         "start_min": t0.hour * 60 + t0.minute, "slot_min": int((t1 - t0).total_seconds() // 60),
                         "price": float(s.get("price") or 0), "total_count": s.get("total_count"),
                         "available_count": s.get("available_count"), "is_available": bool(s.get("is_available")),
                         "is_booked": bool(s.get("is_booked")),
                         "has_linked_facilities": bool(s.get("has_linked_facilities"))})
    return rows, dates


async def facility_slots(f: Fetcher, venue_uuid: str, fac_uuid: str, start: date, end: date) -> str:
    data_p, stat_p = CKPT / "slots" / f"{fac_uuid}.csv.gz", CKPT / "slots" / f"{fac_uuid}.json"
    st = _load(stat_p)
    if st and st.get("start") == start.isoformat() and st.get("end") == end.isoformat() and not st.get("failed"):
        return "no history (cached)" if st.get("no_history") else "cached"
    url = f"{API}/api/v1/web/venues/{venue_uuid}/facilities/{fac_uuid}/slots"
    want = (end - start).days + 1

    async def window(a: date, b: date):
        j = await f.get(url, {"start_date": a.isoformat(), "end_date": b.isoformat(), "grid": 1})
        return slot_rows(j, venue_uuid, fac_uuid) if isinstance(j, dict) else None

    probe = await f.get(url, {"start_date": start.isoformat(), "end_date": end.isoformat(), "grid": 1})
    if isinstance(probe, dict) and probe.get("_no_history"):
        _save(stat_p, {"start": start.isoformat(), "end": end.isoformat(), "slots": 0, "failed": [],
                       "no_history": True})
        return "no history"
    res = slot_rows(probe, venue_uuid, fac_uuid) if isinstance(probe, dict) else None
    failed: list[str] = []
    if res is not None and len(res[1]) >= want:
        rows = res[0]
    else:                                       # short or failed: fall back to 7-day chunks
        rows = []
        a = start
        while a <= end:
            b = min(a + timedelta(days=CHUNK_DAYS - 1), end)
            r = await window(a, b)
            (rows.extend(r[0]) if r is not None else failed.append(f"{a}..{b}"))
            a = b + timedelta(days=1)
    stat_p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(data_p, "wt", encoding="utf-8", newline="") as fh:
        pd.DataFrame(rows, columns=SLOT_COLS).to_csv(fh, index=False)
    _save(stat_p, {"start": start.isoformat(), "end": end.isoformat(), "slots": len(rows), "failed": failed})
    return "failed" if failed else "ok"


# ── summaries ───────────────────────────────────────────────────────────────
def daily_summary(slots: pd.DataFrame, venues: pd.DataFrame, facs: pd.DataFrame) -> pd.DataFrame:
    s = slots.copy()
    s["bookable"] = s["is_available"]
    s["booked"] = s["is_available"] & (s["is_booked"] | (s["available_count"] < s["total_count"]))
    s["prime"] = (s["start_min"] >= PRIME_START_MIN) & (s["start_min"] < PRIME_END_MIN)
    s["h"] = s["slot_min"] / 60
    s["booked_inr"] = np.where(s["booked"], s["price"], 0.0)
    s["bookable_price"] = np.where(s["bookable"], s["price"], np.nan)
    s["prime_bookable"] = s["prime"] & s["bookable"]
    s["prime_booked"] = s["prime"] & s["booked"]
    s["bookable_h"] = np.where(s["bookable"], s["h"], 0.0)
    s["booked_h"] = np.where(s["booked"], s["h"], 0.0)
    s["multi"] = s["total_count"] > 1
    g = s.groupby(["venue_uuid", "facility_uuid", "booking_date"]).agg(
        grid_slots=("bookable", "size"), bookable_slots=("bookable", "sum"), booked_slots=("booked", "sum"),
        booked_revenue_inr=("booked_inr", "sum"), avg_price_inr=("bookable_price", "mean"),
        prime_bookable_slots=("prime_bookable", "sum"), prime_booked_slots=("prime_booked", "sum"),
        bookable_hours=("bookable_h", "sum"), booked_hours=("booked_h", "sum"),
        multi_capacity=("multi", "any"), has_linked_facilities=("has_linked_facilities", "any")).reset_index()
    g["utilisation_pct"] = (100 * g["booked_slots"] / g["bookable_slots"].replace(0, np.nan)).round(2)
    g["avg_price_inr"] = g["avg_price_inr"].round(1)
    g["day_of_week"] = pd.to_datetime(g["booking_date"]).dt.strftime("%a")
    g = (g.merge(venues[["venue_uuid", "name", "city"]].rename(columns={"name": "venue_name"}), on="venue_uuid")
          .merge(facs[["facility_uuid", "sport_name", "facility_name"]], on="facility_uuid", how="left"))
    cols = ["venue_uuid", "venue_name", "city", "sport_name", "facility_uuid", "facility_name", "booking_date",
            "day_of_week", "grid_slots", "bookable_slots", "booked_slots", "utilisation_pct", "booked_revenue_inr",
            "avg_price_inr", "prime_bookable_slots", "prime_booked_slots", "bookable_hours", "booked_hours",
            "multi_capacity", "has_linked_facilities"]
    return g[cols].sort_values(["venue_uuid", "facility_uuid", "booking_date"])


def venue_summary(daily: pd.DataFrame, venues: pd.DataFrame, days: int) -> pd.DataFrame:
    g = daily.groupby("venue_uuid").agg(
        facilities=("facility_uuid", "nunique"), grid_slots=("grid_slots", "sum"),
        bookable_slots=("bookable_slots", "sum"), booked_slots=("booked_slots", "sum"),
        bookable_hours=("bookable_hours", "sum"), booked_hours=("booked_hours", "sum"),
        booked_revenue_inr=("booked_revenue_inr", "sum"), prime_bookable_slots=("prime_bookable_slots", "sum"),
        prime_booked_slots=("prime_booked_slots", "sum"),
        multi_capacity=("multi_capacity", "any"), has_linked_facilities=("has_linked_facilities", "any")).reset_index()
    per_day = daily.groupby(["venue_uuid", "booking_date"])["bookable_slots"].sum()
    g["days_with_bookable"] = g["venue_uuid"].map(per_day.gt(0).groupby(level=0).sum())
    g["utilisation"] = (g["booked_hours"] / g["bookable_hours"].replace(0, np.nan)).round(4)
    g["utilisation_prime"] = (g["prime_booked_slots"] / g["prime_bookable_slots"].replace(0, np.nan)).round(4)
    g["released_share"] = (g["bookable_slots"] / g["grid_slots"].replace(0, np.nan)).round(4)
    g["booked_inr_month"] = (g["booked_revenue_inr"] * 30 / days).round(0)
    v = venues.merge(g, on="venue_uuid", how="left")
    v["label_note"] = np.select(
        [v["grid_slots"].isna() & (v.get("no_history_facilities", 0) > 0), v["grid_slots"].isna(),
         v["bookable_hours"].fillna(0) == 0],
        ["venue hides past dates on Hudle", "no slot data (no PlayAll sport, not bookable, or failed)",
         "nothing offered on Hudle in the window"], "")
    return v


# ── overlaps ────────────────────────────────────────────────────────────────
STOP = {"sports", "sport", "arena", "academy", "club", "turf", "the", "by", "and", "of", "badminton", "football",
        "cricket", "box", "pickleball", "pickle", "ball", "court", "courts", "ground", "centre", "center", "complex",
        "futsal", "tennis", "zone", "hub", "playground", "play", "venue", "sector", "sec"}


def _norm(name: str) -> str:
    toks = re.sub(r"[^a-z0-9 ]", " ", str(name).lower()).split()
    return " ".join(t for t in toks if t not in STOP)


def name_sim(a: str, b: str) -> float:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    ta, tb = set(na.split()), set(nb.split())
    return round(max(SequenceMatcher(None, na, nb).ratio(), len(ta & tb) / len(ta | tb)), 3)


def _hav_m(lat, lon, lats, lons):
    p = np.pi / 180
    a = (np.sin((lats - lat) * p / 2) ** 2 + np.cos(lat * p) * np.cos(lats * p) * np.sin((lons - lon) * p / 2) ** 2)
    return 2 * 6_371_000 * np.arcsin(np.sqrt(a))


def overlaps(venues: pd.DataFrame) -> pd.DataFrame:
    """Hudle venues near PlayAll venues (registry pins) or Playo rivals. A PlayAll match also accepts a
    Hudle listing named 'PlayAll …' within 3 km, because some PlayAll pins are locality-level estimates."""
    locs = pd.read_csv(ROOT / "data" / "features" / "locations.csv")
    others = [("playall", locs[locs["kind"] == "existing"].rename(columns={"loc_id": "other_id"})),
              ("playo", pd.read_csv(ROOT / "data" / "features" / "rival_locations.csv").rename(columns={"loc_id": "other_id"}))]
    rows = []
    for v in venues.dropna(subset=["latitude", "longitude"]).itertuples():
        for plat, o in others:
            d = _hav_m(float(v.latitude), float(v.longitude), o["lat"].to_numpy(float), o["lon"].to_numpy(float))
            for i in np.where(d <= max(NEAR_LOG_M, 3000 if plat == "playall" else 0))[0]:
                sim = name_sim(v.name, o["name"].iat[i])
                named_playall = plat == "playall" and "playall" in str(v.name).lower().replace(" ", "")
                rule = ("gps < 100 m + name" if d[i] < MATCH_GPS_M and sim >= MATCH_NAME else
                        "'PlayAll' listing within 3 km" if named_playall and d[i] <= 3000 and sim >= 0.3 else "")
                if rule or d[i] <= NEAR_LOG_M:
                    rows.append({"venue_uuid": v.venue_uuid, "hudle_name": v.name, "hudle_city": v.city,
                                 "platform": plat, "other_id": o["other_id"].iat[i], "other_name": o["name"].iat[i],
                                 "distance_m": round(float(d[i])), "name_sim": sim, "is_match": bool(rule),
                                 "rule": rule})
    df = pd.DataFrame(rows, columns=["venue_uuid", "hudle_name", "hudle_city", "platform", "other_id", "other_name",
                                     "distance_m", "name_sim", "is_match", "rule"])
    # one match per Hudle venue and platform: the closest matched candidate
    m = df[df["is_match"]].sort_values("distance_m").drop_duplicates(["venue_uuid", "platform"])
    df["is_match"] = df.index.isin(m.index)
    return df.sort_values(["is_match", "platform", "distance_m"], ascending=[False, True, True])


# ── main ────────────────────────────────────────────────────────────────────
def _pick(vs: list[dict], limit: int) -> list[dict]:
    """Round-robin across cities, so a small test sees several cities."""
    by: dict[str, list[dict]] = {}
    for v in vs:
        by.setdefault(v["search_city"], []).append(v)
    out = []
    while len(out) < limit and any(by.values()):
        for c in list(by):
            if by[c] and len(out) < limit:
                out.append(by[c].pop(0))
    return out


async def run(limit: int | None, days: int, end: date | None = None) -> None:
    OUT.mkdir(exist_ok=True)
    end = end or date.today() - timedelta(days=1)
    start = end - timedelta(days=days - 1)
    t0 = time.time()
    async with httpx.AsyncClient(follow_redirects=True) as client:
        f = Fetcher(client)
        try:
            cities = await ncr_cities(f)
            print(f"{CLUSTER}: {len(cities)} Hudle cities: {', '.join(c['city'] for c in cities)}", flush=True)
            found: dict[str, dict] = {}
            for c in cities:
                vs = await search_city(f, c)
                for v in vs:
                    found.setdefault(v["id"], v)
                print(f"  search {c['city']}: {len(vs)} venues", flush=True)
            todo = list(found.values())
            print(f"{len(todo)} distinct venues · window {start} → {end} ({days} days)", flush=True)
            if limit:
                todo = _pick(todo, limit)
            vrows, frows = [], []
            for i, v in enumerate(todo, 1):
                d = await venue_details(f, v)
                if d is None:
                    print(f"[{i}/{len(todo)}] {v['name']}: venue page not parsed", flush=True)
                    continue
                vrows.append(venue_row(d, v["search_city"]))
                allf = [r for r in facility_rows(d) if r["enabled"] is not False]
                fr = sample_facilities(allf)
                vrows[-1].update({"facilities_listed": len(allf), "facilities_sampled": len(fr),
                                  "sports_sampled": ", ".join(sorted({str(r["sport_name"]) for r in fr}))})
                frows += fr
                res = []
                if d.get("is_bookable") is not False:
                    res = await asyncio.gather(*(facility_slots(f, d["id"], r["facility_uuid"], start, end) for r in fr))
                vrows[-1]["no_history_facilities"] = sum(str(x).startswith("no history") for x in res)
                print(f"[{i}/{len(todo)}] {d['name']} ({vrows[-1]['city']}): {len(fr)} facilities "
                      f"{dict(Counter(res))} | calls {f.calls:,} ({f.codes()}), {time.time() - t0:,.0f} s", flush=True)
        except CircuitOpen as e:
            print(f"\nSTOPPED by the circuit breaker: {e}\nCheckpoints are kept; re-run later to continue.", flush=True)
            raise SystemExit(2)
    print(f"Requests {f.calls:,} · retries {f.retries} · gave up {f.failures} · {f.codes()} · "
          f"{time.time() - t0:,.0f} s", flush=True)
    write_outputs(pd.DataFrame(vrows), pd.DataFrame(frows), days)


def write_outputs(venues: pd.DataFrame, facs: pd.DataFrame, days: int) -> None:
    venues.to_csv(OUT / "hudle_venues.csv", index=False)
    facs.to_csv(OUT / "hudle_facilities.csv", index=False)
    parts = []
    for fu in facs["facility_uuid"]:
        p = CKPT / "slots" / f"{fu}.csv.gz"
        if p.exists():
            try:
                parts.append(pd.read_csv(p))
            except pd.errors.EmptyDataError:
                pass
    slots = pd.concat([x for x in parts if len(x)], ignore_index=True) if parts else pd.DataFrame(columns=SLOT_COLS)
    slots.to_csv(OUT / "hudle_slots.csv.gz", index=False, compression="gzip")
    daily = daily_summary(slots, venues, facs)
    daily.to_csv(OUT / "hudle_daily_summary.csv", index=False)
    vs = venue_summary(daily, venues, days)
    vs.to_csv(OUT / "hudle_venue_summary.csv", index=False)
    ov = overlaps(venues)
    ov.to_csv(OUT / "hudle_overlaps.csv", index=False)
    sanity(slots, daily, vs, ov)


def sanity(slots, daily, vs, ov) -> None:
    print("\n── Sanity check ──")
    print(f"Venues {len(vs)} · facilities with slots {daily['facility_uuid'].nunique()} · facility-days {len(daily):,} "
          f"· dates {daily['booking_date'].min()} → {daily['booking_date'].max()}")
    tot = slots.assign(b=slots["is_available"] & (slots["is_booked"] | (slots["available_count"] < slots["total_count"])))
    print(f"Slots {len(tot):,} · offered on Hudle {tot['is_available'].mean():.1%} · booked {tot['b'].sum():,} "
          f"= {tot['b'].sum() / max(tot['is_available'].sum(), 1):.1%} of offered · multi-capacity slots "
          f"{(tot['total_count'] > 1).mean():.1%}")
    ok = vs[vs["bookable_hours"].fillna(0) > 0]
    print(f"Venue utilisation (of hours offered on Hudle), {len(ok)} venues: median {ok['utilisation'].median():.1%}, "
          f"p10 {ok['utilisation'].quantile(.1):.1%}, p90 {ok['utilisation'].quantile(.9):.1%} · released share median "
          f"{ok['released_share'].median():.1%}")
    cols = ["name", "city", "sports", "facilities", "bookable_hours", "utilisation", "released_share", "booked_inr_month"]
    with pd.option_context("display.width", 220, "display.max_colwidth", 40):
        print("\nTop 5 by utilisation (≥ 50 offered hours):")
        print(ok[ok["bookable_hours"] >= 50].nlargest(5, "utilisation")[cols].to_string(index=False))
        print("\nBottom 5:")
        print(ok[ok["bookable_hours"] >= 50].nsmallest(5, "utilisation")[cols].to_string(index=False))
        m = ov[ov["is_match"]]
        print(f"\nOverlaps: {int((m['platform'] == 'playall').sum())} PlayAll, {int((m['platform'] == 'playo').sum())} Playo")
        print(m[m["platform"] == "playall"][["hudle_name", "other_name", "distance_m", "name_sim", "rule"]].to_string(index=False))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # → etc. on a cp1252 console or log redirect
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="only this many venues (a test run)")
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--end", type=date.fromisoformat, metavar="YYYY-MM-DD",
                    help="last day of the window (default yesterday); pin it to resume an earlier run from its checkpoints")
    ap.add_argument("--match-only", action="store_true", help="redo overlaps from hudle_venues.csv")
    a = ap.parse_args()
    if a.match_only:
        ov = overlaps(pd.read_csv(OUT / "hudle_venues.csv"))
        ov.to_csv(OUT / "hudle_overlaps.csv", index=False)
        print(ov[ov["is_match"]].to_string(index=False))
        return
    asyncio.run(run(a.limit, a.days, a.end))


if __name__ == "__main__":
    main()
