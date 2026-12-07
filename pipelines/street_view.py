"""Pipeline 5c — street-level check (Mapillary photos + Gemini; needs MAPILLARY_ACCESS_TOKEN and
GEMINI_API_KEY in .env).

For every site in data/features/site_context.csv (pipeline 5a):
  * finds Mapillary street photos within ~SEARCH_M of the pin (Graph API v4), keeps the
    MAX_PHOTOS nearest (recent ones preferred), saves them to data/features/street_images/
  * sends them to Gemini Flash-Lite with a fixed rubric for what 20 m satellite imagery cannot show:
    road width and condition, visibility from the road, entrance access, on-street parking,
    neighbourhood activity (1–5 each, with evidence), plus red flags and confidence.
Sites without photos are listed with photos = 0; Mapillary coverage in Indian cities is patchy.

Mapillary images are CC BY-SA 4.0 (attribution: "© Mapillary contributors"). Venue names are not
sent to Gemini.

Output: data/features/street_scorecard.csv
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import time

import numpy as np
import pandas as pd

from .common import CACHE, FEATURES, ROOT, USER_AGENT, cached_request, env, haversine_km, log, read_feature, write_output
from .site_vision import API, DEFAULT_MODEL, PAUSE_S

GRAPH = "https://graph.mapillary.com/images"
SEARCH_M = 300
MAX_PHOTOS = 3
IMAGES = FEATURES / "street_images"
RUBRIC_VERSION = "street v1 (2026-11-28)"
ITEMS = {
    "road": "Road in front: width (lane / two-lane / wide arterial) and surface condition",
    "visibility": "Would a venue here be visible from the road (frontage, sight lines, clutter)?",
    "access": "Entrance access for cars and two-wheelers: gate width, turning room, obstructions",
    "parking": "Room to park: road shoulders, open plots, existing parking",
    "activity": "Signs of everyday local demand: housing, schools, shops, people on the street",
}
SCHEMA = {
    "type": "OBJECT",
    "properties": {
        **{f"street_{k}_score": {"type": "INTEGER", "description": "1 (poor) to 5 (excellent)"} for k in ITEMS},
        **{f"street_{k}_evidence": {"type": "STRING"} for k in ITEMS},
        "street_red_flags": {"type": "ARRAY", "items": {"type": "STRING"}},
        "street_confidence": {"type": "STRING", "enum": ["low", "medium", "high"]},
    },
    "required": [*(f"street_{k}_score" for k in ITEMS), *(f"street_{k}_evidence" for k in ITEMS),
                 "street_red_flags", "street_confidence"],
}


def find_photos(lat: float, lon: float, token: str) -> list[dict]:
    d_lat = SEARCH_M / 110_574
    d_lon = SEARCH_M / (111_320 * np.cos(np.radians(lat)))
    res = cached_request("mapillary", "GET", GRAPH, params={
        "bbox": f"{lon - d_lon:.6f},{lat - d_lat:.6f},{lon + d_lon:.6f},{lat + d_lat:.6f}",
        "fields": "id,captured_at,compass_angle,computed_geometry,geometry,thumb_1024_url", "limit": 100},
        headers={"Authorization": f"OAuth {token}"})
    photos = []
    for p in res.get("data", []) if isinstance(res, dict) else []:
        g = (p.get("computed_geometry") or p.get("geometry") or {}).get("coordinates")
        if not g or not p.get("thumb_1024_url"):
            continue
        dist = float(haversine_km(lat, lon, g[1], g[0]) * 1000)
        if dist <= SEARCH_M:
            photos.append({"id": p["id"], "dist_m": round(dist), "captured_at": p.get("captured_at"),
                           "url": p["thumb_1024_url"]})
    # nearest first, but prefer photos from the last 5 years
    recent_cut = (time.time() - 5 * 365 * 86400) * 1000
    photos.sort(key=lambda p: (p["captured_at"] is None or p["captured_at"] < recent_cut, p["dist_m"]))
    return photos[:MAX_PHOTOS]


def _download(photo: dict, path) -> bool:
    import requests
    if path.exists():
        return True
    try:
        r = requests.get(photo["url"], timeout=60, headers={"User-Agent": USER_AGENT})
    except requests.RequestException:
        return False
    if not r.ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    return True


def score(city: str, photos: list[dict], paths: list, key: str, model: str, refresh: bool) -> dict:
    import requests
    rubric = "\n".join(f"- {k}: {d}" for k, d in ITEMS.items())
    meta = "; ".join(f"photo {i + 1}: {p['dist_m']} m from the site, taken "
                     f"{time.strftime('%Y-%m', time.gmtime(p['captured_at'] / 1000)) if p['captured_at'] else 'date unknown'}"
                     for i, p in enumerate(photos))
    text = f"""You are pre-screening a site for an urban multi-sport venue (turfs, badminton, pickleball) in
{city}, India, using street-level photos taken near it ({meta}). The photos may face any direction and
may not show the exact plot; judge the street environment around the site.

Score each item 1–5 with one sentence of evidence citing what is visible. If the photos cannot
show an item, give 3 and say so, and lower confidence.
{rubric}
List concrete red flags (e.g. "single-lane road with open drain", "no space to stop a car")."""
    parts = [{"text": text}] + [{"inline_data": {"mime_type": "image/jpeg",
                                                 "data": base64.b64encode(p.read_bytes()).decode()}} for p in paths]
    payload = {"contents": [{"role": "user", "parts": parts}],
               "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json",
                                    "responseSchema": SCHEMA}}
    cache = CACHE / "gemini" / (hashlib.sha1(json.dumps([model, payload], sort_keys=True).encode()).hexdigest() + ".json")
    if cache.exists() and not refresh:
        res = json.loads(cache.read_text(encoding="utf-8"))
    else:
        for attempt in range(3):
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
        out = json.loads(res["candidates"][0]["content"]["parts"][0]["text"])
    except (KeyError, IndexError, ValueError) as e:
        return {"error": f"unparseable reply: {e}"}
    out["street_red_flags"] = "; ".join(out.get("street_red_flags") or [])
    out["street_model_version"] = res.get("modelVersion", model)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m pipelines street_view", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=env("GEMINI_MODEL") or DEFAULT_MODEL)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)
    token, key = env("MAPILLARY_ACCESS_TOKEN"), env("GEMINI_API_KEY")
    if not token:
        raise SystemExit("Add MAPILLARY_ACCESS_TOKEN=... to .env")
    if not key:
        raise SystemExit("Add GEMINI_API_KEY=... to .env")
    ctx = read_feature("site_context")
    log(f"Street view: {len(ctx)} sites · Mapillary within {SEARCH_M} m · {a.model}")
    rows = []
    for i, r in enumerate(ctx.itertuples(), 1):
        photos = find_photos(r.lat, r.lon, token)
        paths = []
        for k, p in enumerate(photos):
            path = IMAGES / f"{r.loc_id}_{k + 1}.jpg"
            if _download(p, path):
                paths.append(path)
        row = {"loc_id": r.loc_id, "name": r.name, "city": r.city, "photos": len(paths),
               "photo_ids": ";".join(str(p["id"]) for p in photos[:len(paths)]),
               "nearest_photo_m": photos[0]["dist_m"] if photos else np.nan,
               "photo_paths": ";".join(str(p.relative_to(ROOT)).replace("\\", "/") for p in paths)}
        if paths:
            t0 = time.time()
            res = score(r.city, photos[:len(paths)], paths, key, a.model, a.refresh)
            if res.get("_quota"):
                log(f"  daily free quota reached after {i - 1} sites; re-run tomorrow (done sites are cached)")
                break
            row.update(res)
            log(f"  [{i}/{len(ctx)}] {r.loc_id}: {len(paths)} photo(s) · " + (res.get("error") or
                f"road {res.get('street_road_score')} · access {res.get('street_access_score')}"))
            if time.time() - t0 > 0.5:
                time.sleep(PAUSE_S)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["street_rubric_version"] = RUBRIC_VERSION
    df["attribution"] = "Photos © Mapillary contributors, CC BY-SA 4.0"
    log(f"  sites with street photos within {SEARCH_M} m: {int((df['photos'] > 0).sum())} of {len(df)}")
    write_output(df, "street_scorecard", {"pipeline": "5c street_view", "search_m": SEARCH_M,
                                          "max_photos": MAX_PHOTOS, "rubric": ITEMS, "model_requested": a.model,
                                          "licence": "Mapillary CC BY-SA 4.0"})


if __name__ == "__main__":
    main()
