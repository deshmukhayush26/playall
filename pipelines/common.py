"""Shared plumbing for the data pipelines: paths, polite cached HTTP, geometry, outputs."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"            # large downloads (rasters, extracts)
CACHE = ROOT / "data" / "cache"        # API responses, one JSON file per request
FEATURES = ROOT / "data" / "features"  # pipeline outputs, keyed by loc_id
INPUTS = ROOT / "data" / "pipelines"   # hand-maintained pipeline inputs (extra candidates …)

USER_AGENT = "catchment-pipeline/0.1"  # generic on purpose: no personal or project details
MIN_INTERVAL_S = 1.0                   # at most one request per second to any public server

_last_call: dict[str, float] = {}


def log(msg: str) -> None:
    print(msg, flush=True)


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")


# ── HTTP ────────────────────────────────────────────────────────────────────

def session(total: int = 4, backoff: float = 2.0):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    retry = Retry(total=total, backoff_factor=backoff, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET", "POST"))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    return s


_SESSION = None
_QUICK_SESSION = None   # one retry, short timeout: for interactive use (the dashboard's lookup)
QUICK_TIMEOUT_S = 20


def _throttle(host: str) -> None:
    wait = MIN_INTERVAL_S - (time.monotonic() - _last_call.get(host, 0.0))
    if wait > 0:
        time.sleep(wait)
    _last_call[host] = time.monotonic()


def env(name: str) -> str | None:
    """Read a setting from the environment or the project's .env (KEY=VALUE, spaces and quotes ok).
    Values are never logged."""
    import os
    if os.environ.get(name):
        return os.environ[name].strip()
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() == name:
                    return v.strip().strip('"').strip("'") or None
    return None


def cached_request(namespace: str, method: str, url: str, *, payload: dict | None = None,
                   params: dict | None = None, form: dict | None = None, refresh: bool = False,
                   timeout: float = 120, headers: dict | None = None, quick: bool = False) -> dict:
    """JSON request with a disk cache keyed by (method, url, payload, params).

    Errors are returned as {"_error": status, "_body": text} and cached too, so a bad
    location does not hammer the server on every re-run (use refresh=True to retry).
    quick=True gives up fast (one retry, 20 s timeout), for a person waiting on the dashboard."""
    global _SESSION, _QUICK_SESSION
    key = json.dumps({"m": method, "u": url, "p": payload, "q": params, "f": form}, sort_keys=True)
    path = CACHE / namespace / (hashlib.sha1(key.encode()).hexdigest() + ".json")
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    if quick:
        _QUICK_SESSION = _QUICK_SESSION or session(total=1, backoff=1.0)
        sess, timeout = _QUICK_SESSION, (5, min(timeout, QUICK_TIMEOUT_S))   # (connect, read) seconds
    else:
        _SESSION = _SESSION or session()
        sess = _SESSION
    _throttle(url.split("/")[2])
    try:
        r = sess.request(method, url, json=payload, params=params, data=form, timeout=timeout,
                             headers=headers)   # headers (e.g. API keys) are not part of the cache key
    except Exception as e:  # noqa: BLE001 — network errors are returned, not cached
        return {"_error": "network", "_body": str(e)[:300]}
    if r.ok:
        try:
            out = r.json()
        except ValueError:
            return {"_error": "not-json", "_body": r.text[:300]}
    else:
        out = {"_error": r.status_code, "_body": r.text[:500]}
        if r.status_code in (429, 502, 503, 504):
            return out          # transient: do not cache
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out), encoding="utf-8")
    return out


def download(url: str, dest: Path, refresh: bool = False) -> Path:
    """Stream a large file to disk (skips if already present locally). Shows progress every 5%."""
    global _SESSION
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not refresh:
        return dest
    _SESSION = _SESSION or session()
    try:
        head = _SESSION.head(url, allow_redirects=True, timeout=60)
        size = int(head.headers.get("Content-Length", 0))
    except Exception:
        if dest.exists() and dest.stat().st_size > 0:
            return dest
        size = 0
    if dest.exists() and not refresh and (size == 0 or dest.stat().st_size == size):
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"  downloading {url.rsplit('/', 1)[-1]} ({size / 1e6:.0f} MB)")
    with _SESSION.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        done, step = 0, max(size // 20, 1)
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                before, done = done, done + len(chunk)
                if size and done // step != before // step:
                    log(f"    {done / size:.0%}")
    tmp.replace(dest)
    return dest


# ── Geometry ────────────────────────────────────────────────────────────────

def utm_epsg(lon: float, lat: float) -> int:
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def area_km2(geom) -> float:
    """Area of a lon/lat shapely geometry in km² (projected to its local UTM zone)."""
    from pyproj import Transformer
    from shapely.ops import transform

    c = geom.centroid
    t = Transformer.from_crs(4326, utm_epsg(c.x, c.y), always_xy=True)
    return transform(t.transform, geom).area / 1e6


def haversine_km(lat1, lon1, lat2, lon2):
    import numpy as np
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


# ── Outputs ─────────────────────────────────────────────────────────────────

def write_output(df: pd.DataFrame, name: str, meta: dict) -> Path:
    FEATURES.mkdir(parents=True, exist_ok=True)
    path = FEATURES / f"{name}.csv"
    df.to_csv(path, index=False)
    meta = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rows": len(df), "columns": list(df.columns), **meta}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log(f"  wrote {path.relative_to(ROOT)} ({len(df)} rows)")
    return path


def read_feature(name: str) -> pd.DataFrame:
    path = FEATURES / f"{name}.csv"
    if not path.exists():
        sys.exit(f"{path.relative_to(ROOT)} not found — run `python -m pipelines {name}` first.")
    return pd.read_csv(path)
