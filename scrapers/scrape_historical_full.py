"""Historical court occupancy for every PlayAll venue × sport, walking back up to 2 years.

The availability endpoint (/api/app/arena/{venue}/sport/{sport}/date/{YYYY-MM-DD}/availability)
also answers for past dates, with each court-slot's price and booked flag as it ended up.

For each (venue_id, sport_id) pair the script walks backward from yesterday, 7 days per batch, and
stops once the pair has 21 consecutive days with no booked slot (the pair predates its launch) or
730 days are covered. Pairs are walked one at a time.

Server load: the first full run (6 requests in flight, 0.1 s pause) drew errors/timeouts on ~57% of
requests while single requests answered in ~1 s, so the server cannot take that concurrency. Now:
at most 2 in flight (--concurrency), 0.25 s pause after each, up to 4 retries with backoff
(2/4/8/16 s) on 429 / 5xx / timeouts, and any such error pauses *all* requests for the backoff time.
Status codes are counted and printed with every pair.

Checkpoints (playall_scrape_output/historical_checkpoints/): after every 7-day batch the court-days
(one row per court per day: slot start minutes, slot length, booked bitmap, prices) are appended to
{venue}__{sport}.part.csv and the .json status records how far back the walk got. A finished pair
becomes {venue}__{sport}.csv.gz. Re-running skips finished pairs, resumes an interrupted pair from
its oldest fetched date, and re-requests only dates that failed.

Outputs (playall_scrape_output/):
  historical_daily_summary.csv   one row per (venue_id, sport_id, booking_date)
  historical_court_days.csv.gz   all court-days (for shared-turf de-duplication and block detection)
  venue_launch_dates.csv         per venue: first booked date and venue_age_months
  venues_raw.json                the getAllVenues response (addresses / descriptions for host type)

  .venv\\Scripts\\python.exe scrape_historical_full.py [--max-days 730] [--stop-after 21] [--concurrency 2]
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

BASE_URL = "https://www.playall.in"
OUT = Path(__file__).resolve().parents[1] / "playall_scrape_output"
CKPT = OUT / "historical_checkpoints"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"),
    "Accept": "application/json",
    "Referer": f"{BASE_URL}/book-now",
}
CONCURRENCY = 2
DELAY_S = 0.25
TIMEOUT_S = 25.0
RETRIES = 4
BATCH_DAYS = 7
PRIME_START_MIN, PRIME_END_MIN = 18 * 60, 22 * 60      # slots starting 6:00–9:59 PM
RETRY_STATUS = {429, 500, 502, 503, 504}
COLS = ["venue_id", "sport_id", "booking_date", "court_id", "court_name", "starts", "durs", "booked", "prices"]
STATUS_NAME = {-1: "timeout", -2: "bad json", -3: "network"}


def _minutes(t: str) -> int:
    t = t.strip()
    hm, ap = t.split(" ")
    h, m = (int(x) for x in hm.split(":"))
    return (h % 12 + (12 if ap.upper() == "PM" else 0)) * 60 + m


# ── HTTP ────────────────────────────────────────────────────────────────────
class Fetcher:
    def __init__(self, client: httpx.AsyncClient, concurrency: int = CONCURRENCY):
        self.client = client
        self.sem = asyncio.Semaphore(concurrency)
        self.calls = self.retries = self.failures = 0
        self.status: Counter = Counter()
        self.pause_until = 0.0                      # shared cool-down after any 429 / 5xx / timeout

    def codes(self) -> str:
        return " ".join(f"{STATUS_NAME.get(k, k)}:{v:,}" for k, v in sorted(self.status.items()))

    async def get(self, url: str) -> Any | None:
        for attempt in range(RETRIES + 1):
            retry_after = None
            async with self.sem:
                wait = self.pause_until - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                try:
                    self.calls += 1
                    r = await self.client.get(url, headers=HEADERS, timeout=TIMEOUT_S)
                    status = r.status_code
                    retry_after = r.headers.get("retry-after")
                except httpx.TimeoutException:
                    status = -1
                except httpx.TransportError:
                    status = -3
                finally:
                    await asyncio.sleep(DELAY_S)
            if status == 200:
                try:
                    data = r.json()
                    self.status[200] += 1
                    return data
                except ValueError:
                    status = -2
            self.status[status] += 1
            if status >= 0 and status not in RETRY_STATUS:
                break                                   # 4xx other than 429: do not retry
            if attempt < RETRIES:
                self.retries += 1
                back = 2.0 ** (attempt + 1)             # 2, 4, 8, 16 s
                if retry_after and retry_after.isdigit():
                    back = max(back, float(retry_after))
                self.pause_until = max(self.pause_until, time.monotonic() + back)
                await asyncio.sleep(back)
        self.failures += 1
        return None


# ── venues ──────────────────────────────────────────────────────────────────
async def venue_pairs(f: Fetcher) -> tuple[list[dict], list[dict]]:
    data = await f.get(f"{BASE_URL}/api/facility/getAllVenues")
    if not data:
        raise SystemExit("getAllVenues failed")
    raw = data if isinstance(data, list) else data.get("data") or data.get("venues") or []
    (OUT / "venues_raw.json").write_text(json.dumps(raw, indent=1, ensure_ascii=False), encoding="utf-8")
    pairs = []
    for v in raw:
        vid = v.get("id") or v.get("arenaId")
        for sp in v.get("sports", []):
            pairs.append({"venue_id": vid, "venue_name": v.get("name"), "city": v.get("city"),
                          "sport_id": sp.get("sportId"), "sport_name": sp.get("sportName"),
                          "shared_ground": bool(sp.get("sharedGround", False))})
    return raw, pairs


# ── one pair ────────────────────────────────────────────────────────────────
def court_days(payload: dict, pair: dict, d: str) -> list[dict]:
    """One row per court for the day: slot starts, lengths, booked bitmap and prices, in slot order."""
    per: dict[str, dict] = {}
    for slot in payload.get("slotData", []) or []:
        a, b = (s.strip() for s in slot.get("slotTime", "").split(" - ", 1))
        s0, s1 = _minutes(a), _minutes(b)
        dur = (s1 - s0) % (24 * 60) or 60
        for c in slot.get("courts", []) or []:
            row = per.setdefault(c.get("courtId"), {"court_name": c.get("courtName"), "starts": [], "durs": [],
                                                    "booked": [], "prices": []})
            row["starts"].append(s0)
            row["durs"].append(dur)
            row["booked"].append("1" if c.get("booked") else "0")
            row["prices"].append(c.get("price", c.get("bookingPrice")) or 0)
    return [{"venue_id": pair["venue_id"], "sport_id": pair["sport_id"], "booking_date": d, "court_id": cid,
             "court_name": r["court_name"], "starts": "|".join(map(str, r["starts"])),
             "durs": "|".join(map(str, r["durs"])), "booked": "".join(r["booked"]),
             "prices": "|".join(map(str, r["prices"]))} for cid, r in per.items()]


def _paths(pair: dict) -> tuple[Path, Path, Path]:
    stem = f"{pair['venue_id']}__{pair['sport_id']}"
    return CKPT / f"{stem}.csv.gz", CKPT / f"{stem}.json", CKPT / f"{stem}.part.csv"


def read_court_days(p: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(p, dtype=str)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=COLS)


def _finish(data_p: Path, stat_p: Path, df: pd.DataFrame, status: dict) -> dict:
    df = df.reindex(columns=COLS).drop_duplicates(["booking_date", "court_id"])
    with gzip.open(data_p, "wt", encoding="utf-8", newline="") as fh:
        df.to_csv(fh, index=False)
    stat_p.write_text(json.dumps(status, indent=1))
    return status


async def scrape_pair(f: Fetcher, pair: dict, yesterday: date, max_days: int, stop_after: int) -> dict:
    data_p, stat_p, part_p = _paths(pair)
    st = json.loads(stat_p.read_text()) if stat_p.exists() else None
    if st and not st.get("in_progress") and st.get("stopped") == "max_days" and st.get("max_days", 0) < max_days:
        st = None                                        # an earlier, shorter run: walk the full window again
    if st and not st.get("in_progress") and not st.get("failed_dates"):
        return {**st, "skipped": True}

    async def fetch(d: str) -> tuple[str, Any]:
        url = (f"{BASE_URL}/api/app/arena/{pair['venue_id']}/sport/{pair['sport_id']}"
               f"/date/{d}/availability")
        return d, await f.get(url)

    if st and not st.get("in_progress"):                 # finished earlier: only re-request failed dates
        rows, failed = read_court_days(data_p).to_dict("records"), []
        for d, payload in await asyncio.gather(*(fetch(d) for d in st["failed_dates"])):
            (rows.extend(court_days(payload, pair, d)) if isinstance(payload, dict) else failed.append(d))
        return _finish(data_p, stat_p, pd.DataFrame(rows), {**st, "failed_dates": failed})

    if st:                                               # interrupted mid-walk: carry on from where it got to
        n, zero_streak, failed, oldest = st["days_requested"], st["zero_streak"], st["failed_dates"], st["oldest_date"]
    else:
        part_p.unlink(missing_ok=True)                   # a stale partial file from an unrecorded batch
        n, zero_streak, failed, oldest = 0, 0, [], None
    stopped = "max_days"
    while n < max_days:
        if zero_streak >= stop_after:
            stopped = f"{stop_after} days without bookings"
            break
        dates = [(yesterday - timedelta(days=n + i)).isoformat() for i in range(min(BATCH_DAYS, max_days - n))]
        batch: list[dict] = []
        for d, payload in await asyncio.gather(*(fetch(d) for d in dates)):   # newest → oldest
            if not isinstance(payload, dict):
                failed.append(d)
                continue                                 # a failed day neither extends nor breaks the streak
            cd = court_days(payload, pair, d)
            batch.extend(cd)
            zero_streak = zero_streak + 1 if sum(r["booked"].count("1") for r in cd) == 0 else 0
        if batch:
            pd.DataFrame(batch, columns=COLS).to_csv(part_p, mode="a", header=not part_p.exists(), index=False)
        n, oldest = n + len(dates), dates[-1]
        stat_p.write_text(json.dumps({**pair, "in_progress": True, "days_requested": n, "zero_streak": zero_streak,
                                      "oldest_date": oldest, "max_days": max_days, "stop_after": stop_after,
                                      "failed_dates": failed}, indent=1))
    if zero_streak >= stop_after:
        stopped = f"{stop_after} days without bookings"
    status = {**pair, "days_requested": n, "stopped": stopped, "oldest_date": oldest, "max_days": max_days,
              "stop_after": stop_after, "failed_dates": failed}
    out = _finish(data_p, stat_p, read_court_days(part_p), status)
    part_p.unlink(missing_ok=True)                       # its rows are now in the .csv.gz
    return out


# ── summaries ───────────────────────────────────────────────────────────────
def court_day_stats(cd: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Per court-day totals from the bitmaps (no slot-level expansion), plus booked % by start hour."""
    recs, hour_b, hour_n = [], np.zeros(24), np.zeros(24)
    for r in cd.itertuples(index=False):
        if not isinstance(r.booked, str) or not r.booked:
            continue
        starts = np.array(str(r.starts).split("|"), dtype=int)
        prices = np.array(str(r.prices).split("|"), dtype=float)
        b = np.frombuffer(r.booked.encode(), dtype=np.uint8) == ord("1")
        prime = (starts >= PRIME_START_MIN) & (starts < PRIME_END_MIN)
        hrs = (starts // 60) % 24
        np.add.at(hour_n, hrs, 1)
        np.add.at(hour_b, hrs, b)
        recs.append((r.venue_id, r.sport_id, r.booking_date, len(b), int(b.sum()), float(prices[b].sum()),
                     float(prices.sum()), int(prime.sum()), int((prime & b).sum())))
    df = pd.DataFrame(recs, columns=["venue_id", "sport_id", "booking_date", "total_slots", "booked_slots",
                                     "booked_revenue_inr", "max_possible_revenue_inr", "prime_total_slots",
                                     "prime_booked_slots"])
    with np.errstate(invalid="ignore"):
        hour = pd.Series(100 * hour_b / hour_n).round(1)[hour_n > 0]
    return df, hour


def daily_summary(stats: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    g = stats.groupby(["venue_id", "sport_id", "booking_date"]).sum(numeric_only=True).reset_index()
    g["utilisation_pct"] = (100 * g["booked_slots"] / g["total_slots"]).round(2)
    g["avg_price_inr"] = (g["max_possible_revenue_inr"] / g["total_slots"]).round(1)
    g["day_of_week"] = pd.to_datetime(g["booking_date"]).dt.strftime("%a")
    g = g.merge(pairs[["venue_id", "sport_id", "venue_name", "city", "sport_name"]], on=["venue_id", "sport_id"])
    cols = ["venue_id", "venue_name", "city", "sport_id", "sport_name", "booking_date", "day_of_week",
            "total_slots", "booked_slots", "utilisation_pct", "booked_revenue_inr", "max_possible_revenue_inr",
            "avg_price_inr", "prime_total_slots", "prime_booked_slots"]
    return g[cols].sort_values(["venue_id", "sport_id", "booking_date"])


def launch_dates(daily: pd.DataFrame, status: pd.DataFrame, today: date, max_days: int) -> pd.DataFrame:
    b = daily[daily["booked_slots"] > 0]
    first = b.groupby("venue_id")["booking_date"].min()
    by_pair = b.groupby(["venue_id", "sport_name"])["booking_date"].min().reset_index()
    first_sport = by_pair.sort_values("booking_date").groupby("venue_id")["sport_name"].first()
    censored = status.groupby("venue_id")["stopped"].apply(lambda s: (s == "max_days").any())
    names = daily.groupby("venue_id")[["venue_name", "city"]].first()
    out = names.join(first.rename("launch_date")).join(first_sport.rename("first_sport")).reset_index()
    out = out.merge(pd.DataFrame({"venue_id": status["venue_id"].unique()}), on="venue_id", how="right")
    ld = pd.to_datetime(out["launch_date"])
    out["venue_age_months"] = ((pd.Timestamp(today) - ld).dt.days / 30.44).round(1)
    out["launch_censored"] = out["venue_id"].map(censored).fillna(False)
    out["note"] = np.select(
        [out["launch_date"].isna(), out["launch_censored"]],
        ["no bookings found in the window", f"bookings run back to the {max_days}-day limit: launched earlier"], "")
    return out.sort_values("launch_date")


# ── main ────────────────────────────────────────────────────────────────────
async def run(max_days: int, stop_after: int, concurrency: int) -> None:
    OUT.mkdir(exist_ok=True)
    CKPT.mkdir(exist_ok=True)
    today = date.today()
    yesterday = today - timedelta(days=1)
    t0 = time.time()
    async with httpx.AsyncClient(follow_redirects=True, http2=False) as client:
        f = Fetcher(client, concurrency)
        _, pairs = await venue_pairs(f)
        print(f"{len({p['venue_id'] for p in pairs})} venues, {len(pairs)} venue-sport pairs; walking back from "
              f"{yesterday} up to {max_days} days (stop after {stop_after} days with no bookings), "
              f"{concurrency} requests in flight", flush=True)
        status = []
        for i, p in enumerate(pairs, 1):                 # one pair at a time: checkpoints land steadily
            s = await scrape_pair(f, p, yesterday, max_days, stop_after)
            status.append(s)
            tag = "skipped (checkpoint)" if s.get("skipped") else (
                f"{s['days_requested']} days → {s['oldest_date']} · {s['stopped']}"
                + (f" · {len(s['failed_dates'])} failed" if s["failed_dates"] else ""))
            print(f"[{i:3d}/{len(pairs)}] {p['venue_name']} · {p['sport_name']}: {tag} "
                  f"| calls {f.calls:,}, retries {f.retries} ({f.codes()}), {time.time() - t0:,.0f} s", flush=True)
    st = pd.DataFrame([{k: v for k, v in s.items() if k != "skipped"} for s in status])
    print(f"Requests {f.calls:,} · retries {f.retries} · gave up {f.failures} · {f.codes()} · "
          f"{time.time() - t0:,.0f} s", flush=True)

    frames = [read_court_days(_paths(p)[0]) for p in pairs]
    cd = pd.concat([x for x in frames if len(x)], ignore_index=True)
    cd.to_csv(OUT / "historical_court_days.csv.gz", index=False, compression="gzip")
    stats, hour = court_day_stats(cd)
    daily = daily_summary(stats, pd.DataFrame(pairs))
    daily.to_csv(OUT / "historical_daily_summary.csv", index=False)
    launch = launch_dates(daily, st, today, max_days)
    launch.to_csv(OUT / "venue_launch_dates.csv", index=False)
    sanity(daily, launch, hour)


def sanity(daily: pd.DataFrame, launch: pd.DataFrame, hour: pd.Series) -> None:
    print("\n── Sanity check ──")
    print(f"Rows: {len(daily):,} venue-sport-days · {daily['venue_id'].nunique()} venues · "
          f"{daily.groupby(['venue_id', 'sport_id']).ngroups} pairs · dates {daily['booking_date'].min()} → "
          f"{daily['booking_date'].max()}")
    tot = daily[["total_slots", "booked_slots"]].sum()
    print(f"Court-slots: {int(tot.total_slots):,}, booked {int(tot.booked_slots):,} "
          f"({100 * tot.booked_slots / tot.total_slots:.1f}%) · booked ₹ {daily['booked_revenue_inr'].sum():,.0f}")
    v = daily.groupby(["venue_id", "venue_name"])[["booked_slots", "total_slots"]].sum()
    v["utilisation_pct"] = (100 * v["booked_slots"] / v["total_slots"]).round(1)
    v = v.reset_index().merge(launch[["venue_id", "launch_date", "venue_age_months", "launch_censored"]],
                              on="venue_id", how="left")
    cols = ["venue_name", "utilisation_pct", "launch_date", "venue_age_months", "launch_censored"]
    with pd.option_context("display.width", 200):
        print("\nTop 5 by historical utilisation:\n" + v.nlargest(5, "utilisation_pct")[cols].to_string(index=False))
        print("\nBottom 5:\n" + v.nsmallest(5, "utilisation_pct")[cols].to_string(index=False))
        print("\nYoungest 5:\n" + v.nsmallest(5, "venue_age_months")[cols].to_string(index=False))
        print("\nOldest 5:\n" + v.nlargest(5, "venue_age_months")[cols].to_string(index=False))
    print("\nBooked % by slot start hour (all history): " + ", ".join(f"{k}h {x}" for k, x in hour.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-days", type=int, default=730)
    ap.add_argument("--stop-after", type=int, default=21)
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    a = ap.parse_args()
    asyncio.run(run(a.max_days, a.stop_after, a.concurrency))


if __name__ == "__main__":
    main()
