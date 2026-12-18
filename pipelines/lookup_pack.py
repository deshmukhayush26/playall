"""Small raster pack for "Look up a point": the population, age and wealth rasters cut to the cities we cover.

    python -m pipelines lookup_pack

The full rasters (data/raw/, about 1.4 GB) are too big for the repository and for the free Streamlit
host, so the hosted dashboard cannot read them. This pipeline cuts each one to a padded box around every
city in the locations registry and the discovery regions, keeping the original pixel grid, so a lookup
inside a box gives exactly the numbers the full rasters give. Boxes that overlap are merged (Delhi NCR is
one box).

Inputs:  data/raw/worldpop/*.tif, data/raw/affluence/* (from `python -m pipelines population` and `affluence`)
Outputs: data/lookup_pack/<region>/ (pop100.tif, pop1k.tif, f10.tif … m55.tif, ghsl_total.tif,
         ghsl_nres.tif, rwi.csv) and data/lookup_pack/index.json. Commit these: they are what the hosted
         lookup reads.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import ROOT, log, read_feature, slug

PACK = ROOT / "data" / "lookup_pack"
INDEX = PACK / "index.json"
PAD_DEG = 0.30          # ≈ 30 km around a city's outermost location: more than a 15-min drive plus 6 km rings
RWI_PAD_DEG = 0.10      # wealth-index points just outside the box still inform cells at its edge

# Major Indian Tier-1 & Tier-2 expansion cities (centre lat, lon) added to the hosted lookup pack
EXTRA_CITIES: dict[str, tuple[float, float]] = {
    "Mumbai": (19.0760, 72.8777),
    "Bengaluru": (12.9716, 77.5946),
    "Hyderabad": (17.3850, 78.4867),
    "Pune": (18.5204, 73.8567),
    "Kolkata": (22.5726, 88.3639),
    "Ahmedabad": (23.0225, 72.5714),
    "Vadodara": (22.3072, 73.1812),
    "Bhopal": (23.2599, 77.4126),
    "Patna": (25.5941, 85.1376),
    "Thiruvananthapuram": (8.5241, 76.9366),
    "Ludhiana": (30.9010, 75.8573),
    "Amritsar": (31.6340, 74.8723),
    "Kanpur": (26.4499, 80.3319),
    "Agra": (27.1767, 78.0081),
    "Varanasi": (25.3176, 82.9739),
}


def _boxes() -> list[dict]:
    """One padded box per city (its locations, discovery regions, and EXTRA_CITIES), merged where overlapping."""
    from .discovery import REGIONS
    locs = read_feature("locations")
    boxes = []
    for city, g in locs.groupby("city"):
        boxes.append({"cities": {city}, "bbox": [g["lon"].min() - PAD_DEG, g["lat"].min() - PAD_DEG,
                                                 g["lon"].max() + PAD_DEG, g["lat"].max() + PAD_DEG]})
    for w, s, e, n, cities in REGIONS.values():
        boxes.append({"cities": set(cities), "bbox": [w - PAD_DEG, s - PAD_DEG, e + PAD_DEG, n + PAD_DEG]})
    for city, (lat, lon) in EXTRA_CITIES.items():
        boxes.append({"cities": {city}, "bbox": [lon - PAD_DEG, lat - PAD_DEG, lon + PAD_DEG, lat + PAD_DEG]})
    merged = True
    while merged:                      # merge until no two boxes overlap
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i]["bbox"], boxes[j]["bbox"]
                if a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]:
                    boxes[i] = {"cities": boxes[i]["cities"] | boxes[j]["cities"],
                                "bbox": [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]}
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    for b in boxes:
        b["bbox"] = [round(v, 4) for v in b["bbox"]]
        b["cities"] = sorted(b["cities"])
        b["name"] = "ncr" if "Delhi" in b["cities"] else slug(b["cities"][0])
    return sorted(boxes, key=lambda b: b["name"])


def _clip(src, bbox: list[float], dest) -> None:
    """Write the part of `src` inside bbox as a compressed GeoTIFF on the same pixel grid."""
    import rasterio
    from rasterio.windows import from_bounds

    win = from_bounds(*bbox, src.transform).round_offsets().round_lengths()
    fill = src.nodata if src.nodata is not None else 0
    data = src.read(1, window=win, boundless=True, fill_value=fill)
    prof = src.profile.copy()
    prof.update(driver="GTiff", width=int(win.width), height=int(win.height), transform=src.window_transform(win),
                compress="deflate", zlevel=9, predictor=3 if np.issubdtype(data.dtype, np.floating) else 2)
    if win.width >= 256 and win.height >= 256:
        prof.update(tiled=True, blockxsize=256, blockysize=256)
    else:
        prof.update(tiled=False)
        prof.pop("blockxsize", None)
        prof.pop("blockysize", None)
    with rasterio.open(dest, "w", **prof) as out:
        out.write(data, 1)


def build() -> list[dict]:
    import rasterio

    from . import affluence as af
    from . import population as pop

    wp, aff = pop.fetch(), af.fetch()
    rwi = pd.read_csv(aff["rwi"])
    boxes = _boxes()
    PACK.mkdir(parents=True, exist_ok=True)
    for b in boxes:
        d = PACK / b["name"]
        d.mkdir(exist_ok=True)
        files = {}
        for key, path in wp.items():                       # pop100, pop1k, f10 … m55
            with rasterio.open(path) as src:
                _clip(src, b["bbox"], d / f"{key}.tif")
            files[key] = f"{key}.tif"
        for key in ("ghsl_total", "ghsl_nres"):
            with af._open_zipped_tif(aff[key]) as src:
                _clip(src, b["bbox"], d / f"{key}.tif")
            files[key] = f"{key}.tif"
        w, s, e, n = b["bbox"]
        r = rwi[rwi["longitude"].between(w - RWI_PAD_DEG, e + RWI_PAD_DEG)
                & rwi["latitude"].between(s - RWI_PAD_DEG, n + RWI_PAD_DEG)]
        r.to_csv(d / "rwi.csv", index=False)
        files["rwi"] = "rwi.csv"
        b["files"] = files
        size = sum(f.stat().st_size for f in d.iterdir()) / 1e6
        log(f"  {b['name']}: {', '.join(b['cities'])} · {size:.1f} MB")
    INDEX.write_text(json.dumps({"pad_deg": PAD_DEG, "regions": boxes}, indent=1), encoding="utf-8")
    total = sum(f.stat().st_size for f in PACK.rglob("*") if f.is_file()) / 1e6
    log(f"Lookup pack: {len(boxes)} regions, {total:.0f} MB in data/lookup_pack/")
    return boxes


def region_for(lat: float, lon: float) -> dict | None:
    """The pack region containing the point, with absolute file paths; None outside every region."""
    if not INDEX.exists():
        return None
    for b in json.loads(INDEX.read_text(encoding="utf-8"))["regions"]:
        w, s, e, n = b["bbox"]
        if w <= lon <= e and s <= lat <= n:
            return {**b, "paths": {k: PACK / b["name"] / f for k, f in b["files"].items()}}
    return None


def covered_cities() -> list[str]:
    if not INDEX.exists():
        return []
    return sorted({c for b in json.loads(INDEX.read_text(encoding="utf-8"))["regions"] for c in b["cities"]})


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(prog="python -m pipelines lookup_pack", description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    build()


if __name__ == "__main__":
    main()
