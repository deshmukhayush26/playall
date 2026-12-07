"""Pipeline 5b — imagery site scorecard (Gemini vision; needs GEMINI_API_KEY in .env).

For every site in data/features/site_context.csv (pipeline 5a), sends Gemini:
  * the Sentinel-2 true-colour thumbnail (1 km × 1 km box, 10 m pixels, site at the centre)
  * the measured facts: land-cover shares within 150 m / 500 m, nearest road class and distance,
    distance to a main road, parking nearby, what the pin sits inside
and asks for a structured scorecard against a fixed rubric (1–5 per item, with evidence).

What is NOT sent: venue names or anything about PlayAll — only the city and the numbers above.
The free Gemini tier may use requests to improve Google's products; the imagery is public
Sentinel-2 data and the facts are public OSM data.

Limits, stated in every row: 20 m imagery shows land cover and the street grid, not gates,
frontage or parking bays. This is a desk pre-screen that ranks which sites deserve a visit or
street-level photos; it is not a site visit.

Output: data/features/site_scorecard.csv
"""

from __future__ import annotations

import argparse
import base64
import json
import time

import pandas as pd

import hashlib

from .common import CACHE, ROOT, USER_AGENT, env, log, read_feature, write_output

API = "https://generativelanguage.googleapis.com/v1beta/models"
# The free tier allows only 20 requests/day on the full Flash model; Flash-Lite has its own, larger
# allowance and is plenty for a 1–5 rubric. Override with GEMINI_MODEL in .env.
DEFAULT_MODEL = "gemini-flash-lite-latest"
PAUSE_S = 6.0                     # free tier allows roughly 10 requests per minute
RUBRIC_VERSION = "v1.1 (2026-11-28)"

ITEMS = {
    "open_land": "Unbuilt or open land at/near the centre that could hold courts or a turf (~600 m² each)",
    "road_access": "Access by car: road class and distance to the nearest road and to a main road",
    "surroundings": "Demand context: dense residential/mixed use scores high; industrial, highway-only, "
                    "farmland or water scores low",
    "parking": "Room for parking: open land near the site, mapped parking, or wide roads",
    "overall": "Overall suitability of this spot for a multi-sport venue, from what is visible",
}

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        **{f"{k}_score": {"type": "INTEGER", "description": "1 (poor) to 5 (excellent)"} for k in ITEMS},
        **{f"{k}_evidence": {"type": "STRING", "description": "one short sentence"} for k in ITEMS},
        "land_use_guess": {"type": "STRING", "description": "e.g. dense residential, campus, commercial strip"},
        "red_flags": {"type": "ARRAY", "items": {"type": "STRING"}},
        "confidence": {"type": "STRING", "enum": ["low", "medium", "high"]},
        "visit_priority": {"type": "STRING", "enum": ["visit first", "visit", "low priority"]},
    },
    "required": [*(f"{k}_score" for k in ITEMS), *(f"{k}_evidence" for k in ITEMS), "land_use_guess",
                 "red_flags", "confidence", "visit_priority"],
}


def _fmt(v, f="{:.0f}") -> str:
    return "unknown" if v is None or (isinstance(v, float) and v != v) else f.format(v)


def prompt(r: pd.Series) -> str:
    rubric = "\n".join(f"- {k}: {d}" for k, d in ITEMS.items())
    inside = r.get("inside")
    inside_txt = f"{inside} ({r.get('inside_name') or 'unnamed'}, {_fmt(r.get('inside_area_m2'))} m²)" \
        if isinstance(inside, str) and inside else "nothing mapped"
    return f"""You are pre-screening sites for an urban multi-sport venue (box cricket / futsal turfs,
badminton, pickleball, basketball) in {r['city']}, India.

The operator often runs venues inside school or college campuses, malls or housing societies
under partnership, so being inside a campus or society is normal, not a red flag by itself.

The image is a Sentinel-2 true-colour composite, 1 km × 1 km, 20 m per pixel, north up, the site
exactly at the centre, captured {r.get('s2_date', 'unknown')}. At this resolution you can see land cover,
large buildings, open plots, vegetation and the main street grid. You cannot see gates, frontage,
signage or individual parking bays: do not guess those, mark confidence accordingly.

Measured facts (from the same imagery and OpenStreetMap):
- within 150 m: built {_fmt(r.get('frac_built_150m'), '{:.0%}')}, vegetation {_fmt(r.get('frac_vegetation_150m'), '{:.0%}')},
  open ground {_fmt(r.get('frac_open_ground_150m'), '{:.0%}')}, water {_fmt(r.get('frac_water_150m'), '{:.0%}')};
  unbuilt area ≈ {_fmt(r.get('unbuilt_m2_150m'))} m²
- within 500 m: built {_fmt(r.get('frac_built_500m'), '{:.0%}')}, vegetation {_fmt(r.get('frac_vegetation_500m'), '{:.0%}')},
  open ground {_fmt(r.get('frac_open_ground_500m'), '{:.0%}')}
- nearest road: {r.get('road_class') or 'none mapped within 300 m'} at {_fmt(r.get('road_dist_m'))} m;
  nearest main road (trunk/primary/secondary): {_fmt(r.get('major_road_dist_m'))} m
- mapped parking within 300 m: {_fmt(r.get('parking_within_300m'))}
- the point sits inside: {inside_txt}

Score each item 1–5 using the rubric and give one sentence of evidence that cites what you see
or the facts above:
{rubric}
List concrete red flags (e.g. "site is on a highway median", "no road within 300 m", "inside a
water body"). Set visit_priority to "visit first", "visit" or "low priority"."""


def score_site(r: pd.Series, model: str, key: str, refresh: bool) -> dict:
    img = ROOT / r["thumbnail"]
    if not img.exists():
        return {"error": "no thumbnail"}
    b64 = base64.b64encode(img.read_bytes()).decode()
    payload = {"contents": [{"role": "user", "parts": [{"text": prompt(r)},
                                                       {"inline_data": {"mime_type": "image/png", "data": b64}}]}],
               "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json",
                                    "responseSchema": SCHEMA}}
    # Own cache and no automatic retries: retrying a 429 burns the daily free quota.
    import requests
    cache = CACHE / "gemini" / (hashlib.sha1(json.dumps([model, payload], sort_keys=True).encode()).hexdigest() + ".json")
    if cache.exists() and not refresh:
        res = json.loads(cache.read_text(encoding="utf-8"))
    else:
        for attempt in range(3):            # 503 "high demand" is temporary: wait and retry
            try:
                r = requests.post(f"{API}/{model}:generateContent", json=payload, timeout=120,
                                  headers={"x-goog-api-key": key, "User-Agent": USER_AGENT})
            except requests.RequestException as e:
                return {"error": f"network: {str(e)[:120]}"}
            if r.status_code != 503:
                break
            time.sleep(10 * (attempt + 1))
        if r.status_code == 429:
            return {"error": "quota", "_quota": True}
        if not r.ok:
            return {"error": f"{r.status_code}: " + " ".join(r.text.split())[:120]}
        res = r.json()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(res), encoding="utf-8")
    try:
        text = res["candidates"][0]["content"]["parts"][0]["text"]
        out = json.loads(text)
    except (KeyError, IndexError, ValueError) as e:
        return {"error": f"unparseable reply: {e}"}
    out["red_flags"] = "; ".join(out.get("red_flags") or [])
    out["model_version"] = res.get("modelVersion", model)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pipelines site_vision", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=env("GEMINI_MODEL") or DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, help="score only the first N sites (testing)")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)
    key = env("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Add GEMINI_API_KEY=... to .env (free key from Google AI Studio).")
    ctx = read_feature("site_context")
    if a.limit:
        ctx = ctx.head(a.limit)
    log(f"Site scorecard: {len(ctx)} sites · model {a.model} · rubric {RUBRIC_VERSION}")
    rows = []
    for i, r in enumerate(ctx.itertuples(index=False), 1):
        r = pd.Series(r._asdict())
        was_cached = True
        t0 = time.time()
        res = score_site(r, a.model, key, a.refresh)
        was_cached = time.time() - t0 < 0.5
        if res.get("_quota"):
            log(f"  daily free quota reached for {a.model} after {i - 1} sites; re-run tomorrow (scored sites "
                "are cached) or set GEMINI_MODEL in .env to another model")
            break
        rows.append({"loc_id": r["loc_id"], "name": r["name"], "city": r["city"], **res})
        log(f"  [{i}/{len(ctx)}] {r['loc_id']}: " + (res.get("error") or
            f"overall {res.get('overall_score')} · {res.get('visit_priority')} · {res.get('confidence')}"))
        if not was_cached and i < len(ctx):
            time.sleep(PAUSE_S)
    df = pd.DataFrame(rows)
    df["rubric_version"] = RUBRIC_VERSION
    df["imagery"] = "Sentinel-2 true colour at 20 m, 1 km box"
    write_output(df, "site_scorecard", {"pipeline": "5b site_vision", "model_requested": a.model,
                                         "rubric": ITEMS, "rubric_version": RUBRIC_VERSION,
                                         "sent": "thumbnail + measured facts + city; no venue names"})


if __name__ == "__main__":
    main()
