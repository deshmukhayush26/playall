"""Climate exposure (rainfall, heat, indoor vs. outdoor bias) for all 37 target cities & any lat/lon.

Uses the free Open-Meteo Historical Weather Archive API (2025 full calendar year, ERA5-Land /
reanalysis daily data) — no API key required, cached locally in data/cache/climate/.

    python -m pipelines.climate

Outputs:
    data/features/city_climate_37.csv
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import CACHE, FEATURES, ROOT, cached_request, log, write_output

CLIMATE_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2025-01-01"
END_DATE = "2025-12-31"


def climate_for_point(lat: float, lon: float, refresh: bool = False) -> dict:
    """Fetch 2025 daily max temperature & precipitation for a lat/lon from Open-Meteo (cached)."""
    # Round to 2 decimals (~1 km) for clean cache hits
    rlat, rlon = round(float(lat), 2), round(float(lon), 2)
    params = {
        "latitude": rlat,
        "longitude": rlon,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": "temperature_2m_max,precipitation_sum",
        "timezone": "Asia/Kolkata",
    }
    res = cached_request("climate", "GET", CLIMATE_URL, params=params, refresh=refresh, timeout=30, quick=True)
    if "_error" in res or "daily" not in res:
        return {"climate_error": str(res.get("_error", "no daily data"))}
    daily = res["daily"]
    tmax = np.array([x for x in daily.get("temperature_2m_max", []) if x is not None], dtype=float)
    rain = np.array([x for x in daily.get("precipitation_sum", []) if x is not None], dtype=float)
    ann_rain = float(rain.sum()) if len(rain) else np.nan
    rainy_days = int((rain >= 5.0).sum()) if len(rain) else 0          # >= 5mm disrupts outdoor turfs
    heavy_rain_days = int((rain >= 25.0).sum()) if len(rain) else 0
    hot_days_38 = int((tmax >= 38.0).sum()) if len(tmax) else 0        # >= 38 C heat stress outdoors
    hot_days_42 = int((tmax >= 42.0).sum()) if len(tmax) else 0
    mean_tmax = float(tmax.mean()) if len(tmax) else np.nan
    p95_tmax = float(np.percentile(tmax, 95)) if len(tmax) else np.nan

    # Indoor-sport bias score (0-100): higher rainfall disruption + extreme heat => stronger indoor (Badminton) case
    disrupted_days = rainy_days + int(0.5 * hot_days_38)
    if ann_rain >= 1500 or rainy_days >= 60 or hot_days_38 >= 75:
        bias = "Strong Indoor (Badminton) Bias"
    elif ann_rain >= 900 or rainy_days >= 35 or hot_days_38 >= 40:
        bias = "Moderate Indoor Bias"
    else:
        bias = "Balanced Indoor / Outdoor"

    return {
        "climate_year": 2025,
        "annual_rain_mm": round(ann_rain, 1),
        "rainy_days_5mm": rainy_days,
        "heavy_rain_days_25mm": heavy_rain_days,
        "hot_days_38c": hot_days_38,
        "hot_days_42c": hot_days_42,
        "mean_tmax_c": round(mean_tmax, 1),
        "p95_tmax_c": round(p95_tmax, 1),
        "outdoor_disrupted_days_est": disrupted_days,
        "climate_indoor_bias": bias,
        "climate_source": "Open-Meteo ERA5 Archive (2025 daily)",
    }


def target_37_cities() -> pd.DataFrame:
    """Return centre (lat, lon) for all 37 target cities from lookup_pack/index.json + locations.csv."""
    from .lookup_pack import EXTRA_CITIES
    locs = pd.read_csv(FEATURES / "locations.csv")
    rows = {}
    for city, g in locs.groupby("city"):
        rows[city] = (float(g["lat"].mean()), float(g["lon"].mean()))
    for city, (lat, lon) in EXTRA_CITIES.items():
        rows[city] = (float(lat), float(lon))
    tier1 = {"Delhi", "Gurugram", "Noida", "Greater Noida", "Faridabad", "Ghaziabad",
             "Mumbai", "Bengaluru", "Hyderabad", "Chennai", "Pune", "Kolkata", "Ahmedabad"}
    out = [{"city": c, "tier": "Tier 1" if c in tier1 else "Tier 2", "lat": round(lat, 4), "lon": round(lon, 4)}
           for c, (lat, lon) in sorted(rows.items())]
    return pd.DataFrame(out)


def main() -> None:
    cities = target_37_cities()
    log(f"Climate: fetching 2025 Open-Meteo daily archive for {len(cities)} target cities")
    recs = []
    for i, r in enumerate(cities.itertuples(), 1):
        c = climate_for_point(r.lat, r.lon)
        recs.append({"city": r.city, "tier": r.tier, "lat": r.lat, "lon": r.lon, **c})
        if i % 10 == 0 or i == len(cities):
            log(f"  {i}/{len(cities)} cities done")
    df = pd.DataFrame(recs)
    write_output(df, "city_climate_37", {
        "pipeline": "climate",
        "source": "Open-Meteo Historical Weather Archive API (2025-01-01 to 2025-12-31)",
        "cities": len(df),
    })
    print(df[["city", "tier", "annual_rain_mm", "rainy_days_5mm", "hot_days_38c", "mean_tmax_c", "climate_indoor_bias"]].to_string(index=False))


if __name__ == "__main__":
    main()
