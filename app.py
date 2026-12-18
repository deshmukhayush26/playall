"""
PlayAll Sports — Demand Catchment Gradient Explorer (Pilot: Delhi NCR)
=====================================================================

Interactive map for shortlisting neighbourhoods for new multi-sport venues.

  * Pilot scope  : Delhi, Gurugram, Noida, Greater Noida, Ghaziabad, Faridabad
                   (28 of PlayAll's 32 venues). Non-pilot Tier 2 starter data
                   can be switched on in the sidebar.
  * Renditions   : every neighbourhood is scored under several catchment
                   definitions (walk-in, parent drop-off, metro + walk, the
                   original 2/4/6 km rings, and a blend).
  * Cannibalisation: existing PlayAll venues (data/pilot/playall_venues.csv)
                   reduce the score of nearby neighbourhoods. Six decay
                   algorithms (linear, exponential, Gaussian, logistic,
                   power/gravity, step) × two methods (overlap penalty,
                   Huff fair-share) can be compared side by side.
  * Market data  : measured rival supply, prices and booking rates from the
                   team's scrape (data/pilot/scraped_data, via market.py) —
                   see SCRAPED_DATA_REVIEW.md.

Target audience is "young" = ages 14–30 (Excel schema; the hand estimates still use 12–20).

Runs 100% locally. No API keys. Neighbourhood data is an embedded,
hand-estimated starter dataset unless data/pilot/neighbourhoods.csv has rows.
See PILOT_PLAN.md and DATA_PLAN.md.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import math
from pathlib import Path

import altair as alt
import folium
import numpy as np
import pandas as pd
import streamlit as st
from branca.colormap import LinearColormap
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium

import market as mk
import site_model as sm

# ════════════════════════════════════════════════════════════════════════════
# 0. CONSTANTS
# ════════════════════════════════════════════════════════════════════════════

MACRO = "All-Cities Macro View"
MICRO = "City Micro-Market Drill-Down"

CITY_ZOOM = 12
YOUNG_BAND = "14–30"   # Excel schema band (measured data); hand estimates are 12–20

DATA_DIR = Path(__file__).parent / "data" / "pilot"
VENUES_CSV = DATA_DIR / "playall_venues.csv"
NEIGHBOURHOODS_CSV = DATA_DIR / "neighbourhoods.csv"
MEASURED_CSV = DATA_DIR / "neighbourhoods_measured.csv"   # WorldPop inputs (pipelines/neighbourhoods.py)
MEASURED_COLUMNS = ["pop_0_2km", "pop_2_4km", "pop_4_6km", "young_share_pct"]

PILOT_CITIES = ["Delhi", "Gurugram", "Noida", "Greater Noida", "Ghaziabad", "Faridabad"]

# Basemaps — all key-less. NOTE: CARTO's "CartoDB positron" tiles now return an
# "API KEY REQUIRED" watermark for anonymous use, so the default light basemap
# is Esri's World Light Gray Canvas (visually equivalent, free with attribution;
# check Esri's terms before commercial production use).
_ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"
BASEMAPS = {
    "Light Gray (Esri Canvas)": dict(
        tiles=_ESRI.format("World_Light_Gray_Base"),
        labels=_ESRI.format("World_Light_Gray_Reference"),
        attr="Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors",
        max_zoom=16,
    ),
    "OpenStreetMap": dict(
        tiles="OpenStreetMap", labels=None, attr=None, max_zoom=19,
    ),
}
DEFAULT_BASEMAP = "Light Gray (Esri Canvas)"

# Original concentric decay rings: (inner_km, outer_km, label, fill_opacity)
RINGS = [
    (0, 2, "Primary", 0.45),
    (2, 4, "Secondary", 0.25),
    (4, 6, "Tertiary", 0.10),
]

NO_METRO = "No metro access"
REC_COLORS = {
    "High Priority": "#1a9850",
    "Watchlist": "#f29e1f",
    "Low Priority": "#d73027",
    NO_METRO: "#9e9e9e",
}
REC_ICONS = {"High Priority": "🟢", "Watchlist": "🟡", "Low Priority": "🔴", NO_METRO: "⚪"}
TIER_COLORS = {"Tier 1": "#1f3a93", "Tier 2": "#8e44ad"}
VENUE_COLOR = "#111111"

HEAT_GRADIENT = {0.1: "#4575b4", 0.3: "#74add1", 0.5: "#fdd835", 0.7: "#f46d43", 0.9: "#d73027", 1.0: "#a50026"}

# Default model parameters (all editable in the sidebar)
DEFAULT_DECAY = (1.00, 0.60, 0.25)       # weights for 0–2 km, 2–4 km, 4–6 km rings
# Young pop in catchment, affluence, supply gap, revealed demand. Aligned with the Excel Master Data
# Schema (tier points × confidence / 5): young pop = catchment population (High, 3.5) + young share
# (High, 2.5); affluence 0 (schema: price ceiling, not utilisation); supply gap = competitor venue
# count (High, 3.3) + capacity (High, 2.0); revealed demand = competitor peak-slot availability
# (High, 2.0). Raw 3.60 / 0 / 3.18 / 1.20 → 45 / 0 / 40 / 15. The old defaults were 50 / 20 / 30 / 15.
DEFAULT_WEIGHTS = (45, 0, 40, 15)

# ── Catchment renditions ────────────────────────────────────────────────────
RENDITIONS = {
    # key:      (label,                         one-line description)
    "blended": ("Blended",                    "Weighted mix of walk-in, drop-off and metro catchments."),
    "walk":    ("Walk-in",                    "12–16 year olds walking over on their own after school."),
    "dropoff": ("Parent drop-off",            "Parents dropping kids by car/scooter, and 18–20s on their own "
                                              "two-wheeler, at evening peak."),
    "metro":   ("Metro + walk",               "Walk-in catchment plus people living near metro stations "
                                              "reachable door-to-door. Hubs with no station in walking range "
                                              "are not scored."),
    "rings":   ("Distance rings (original)",  "The original 2 / 4 / 6 km crow-flies rings with decay multipliers."),
}
RENDITION_KEYS = list(RENDITIONS)

DEFAULT_CATCH = dict(
    walk_min=15, walk_kmh=4.8,           # walk-in: ≤ 15 min at 4.8 km/h
    drop_min=15, drop_kmh=12,            # drop-off: ≤ 15 min; 12 km/h matches the median 15-min Valhalla
                                         # isochrone area around the 32 venues (15.5 km², free-flow)
    metro_min=25, metro_access_max=12,   # metro: ≤ 25 min door-to-door, ≤ 12 min walk to station
    blend=(40, 40, 20),                  # blended weights: walk, drop-off, metro
)

CIRCUITY = 1.3                  # road / footpath distance ÷ straight-line distance
EDGE_WEIGHT = 0.25              # decay weight at the time limit (matches the old 4–6 km ring weight)
METRO_WAIT_MIN = 3.0            # average platform wait
METRO_MIN_PER_STATION = 2.3     # average inter-station run time incl. dwell
METRO_EGRESS_MIN = 5.0          # average walk from destination station to home
METRO_STATION_RADIUS_KM = 0.8   # residential catchment around each station

# ── Cannibalisation by existing PlayAll venues ──────────────────────────────
DECAY_MODELS = {
    "none":        "No cannibalisation",
    "linear":      "Linear",
    "exponential": "Exponential",
    "gaussian":    "Gaussian",
    "logistic":    "Logistic (S-curve)",
    "power":       "Power / gravity",
    "step":        "Step (hard cutoff)",
}
DECAY_FAMILIES = [k for k in DECAY_MODELS if k != "none"]
DECAY_FORMULAS = {
    "linear":      r"f(t)=\max\!\left(0,\;1-\tfrac{t}{2T_{50}}\right)",
    "exponential": r"f(t)=2^{-t/T_{50}}",
    "gaussian":    r"f(t)=2^{-(t/T_{50})^2}",
    "logistic":    r"f(t)=\frac{1+e^{-kT_{50}}}{1+e^{k(t-T_{50})}}",
    "power":       r"f(t)=\left(1+\tfrac{t}{t_0}\right)^{-\beta},\;t_0=\tfrac{T_{50}}{2^{1/\beta}-1}",
    "step":        r"f(t)=\mathbb{1}[\,t\le T_{50}\,]",
}
OVERLAP_METHODS = {
    "penalty": "Overlap penalty",
    "huff":    "Huff fair-share",
}
DEFAULT_OVERLAP = dict(model="linear", method="penalty", t50=10, alpha=50, k=0.4, beta=2.0)
CLASS_STRENGTH = {"Multi-sport": 1.0, "Focused multi-sport": 0.7, "Single-sport": 0.4}
MAX_INFLUENCE_MIN = 60.0        # venues further than this (drive minutes) have no effect

# Fixed categorical order for the decay-curve chart (validated, see dataviz palette)
CURVE_COLORS_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
CURVE_COLORS_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"]

# Radial integration grid for ring-based population profiles
R_STEP_KM = 0.02
R_MAX_KM = 12.0
_R = np.arange(R_STEP_KM / 2, R_MAX_KM, R_STEP_KM)
_AREA = 2 * np.pi * _R * R_STEP_KM


# ════════════════════════════════════════════════════════════════════════════
# 1. STARTER DATASET (embedded, hand-estimated for the MVP)
# ════════════════════════════════════════════════════════════════════════════
# Ring populations are rough estimates of residents in each distance band.
# Rings are annuli (2–4 km excludes the inner 2 km). young_share_pct =
# residents aged 12–20 (%). Competitor courts = turf / pickleball / badminton
# courts within 4 km (non-PlayAll). metro_walk_min = walk to the nearest metro
# station (None = no station within ~15 min walk); metro_dirs = travel
# directions there (1 = terminal, 2 = through station, 4 = interchange).
# Coordinates and metro fields are approximate. Superseded by
# data/pilot/neighbourhoods.csv as soon as that file has rows.

CITY_META = {
    # city:           (state,            tier)
    # ── Pilot: Delhi NCR (one Tier 1 region, each city its own unit) ────────
    "Delhi":          ("Delhi",          "Tier 1"),
    "Gurugram":       ("Haryana",        "Tier 1"),
    "Faridabad":      ("Haryana",        "Tier 1"),
    "Noida":          ("Uttar Pradesh",  "Tier 1"),
    "Greater Noida":  ("Uttar Pradesh",  "Tier 1"),
    "Ghaziabad":      ("Uttar Pradesh",  "Tier 1"),
    # ── Other cities with a PlayAll venue ───────────────────────────────────
    "Chennai":        ("Tamil Nadu",     "Tier 1"),
    "Raipur":         ("Chhattisgarh",   "Tier 2"),
    # ── Non-pilot: Tier 2 (7th CPC HRA Y-class) ─────────────────────────────
    "Indore":         ("Madhya Pradesh", "Tier 2"),
    "Jaipur":         ("Rajasthan",      "Tier 2"),
    "Lucknow":        ("Uttar Pradesh",  "Tier 2"),
    "Surat":          ("Gujarat",        "Tier 2"),
    "Kochi":          ("Kerala",         "Tier 2"),
    "Nagpur":         ("Maharashtra",    "Tier 2"),
    "Coimbatore":     ("Tamil Nadu",     "Tier 2"),
    "Bhubaneswar":    ("Odisha",         "Tier 2"),
    "Chandigarh":     ("Chandigarh",     "Tier 2"),
    "Visakhapatnam":  ("Andhra Pradesh", "Tier 2"),
    "Nashik":         ("Maharashtra",    "Tier 2"),
    "Madurai":        ("Tamil Nadu",     "Tier 2"),
    "Mysuru":         ("Karnataka",      "Tier 2"),
    "Dehradun":       ("Uttarakhand",    "Tier 2"),
}

# (city, hub_name, lat, lon, pop_0_2km, pop_2_4km, pop_4_6km,
#  young_share_pct, affluence_index, competitor_courts, avg_peak_rate_inr,
#  metro_walk_min, metro_dirs)
HUB_ROWS = [
    # ── Delhi ───────────────────────────────────────────────────────────────
    ("Delhi", "Dwarka",                28.5810, 77.0570, 215000,  560000,  880000, 16.0, 4.1, 22, 1800,    6,    2),
    ("Delhi", "Janakpuri",             28.6219, 77.0878, 280000,  780000, 1150000, 15.5, 4.0, 20, 1700,    8,    4),
    ("Delhi", "Punjabi Bagh",          28.6680, 77.1310, 270000,  720000, 1100000, 14.5, 4.4, 19, 1900,    9,    4),
    ("Delhi", "Rohini",                28.7160, 77.1120, 290000,  720000, 1050000, 16.5, 3.8, 20, 1600,    6,    2),
    ("Delhi", "Pitampura",             28.6980, 77.1330, 300000,  760000, 1100000, 15.5, 4.1, 21, 1700,    6,    2),
    ("Delhi", "North Campus",          28.6840, 77.2060, 280000,  800000, 1150000, 20.0, 3.5, 11, 1400,    6,    2),
    ("Delhi", "Laxmi Nagar",           28.6310, 77.2770, 520000, 1050000, 1300000, 18.0, 3.1,  9, 1300,    4,    2),
    ("Delhi", "Mayur Vihar Ph-1",      28.6040, 77.2940, 330000,  900000, 1250000, 15.5, 3.8, 14, 1600,    7,    4),
    ("Delhi", "Lajpat Nagar",          28.5700, 77.2400, 260000,  680000, 1000000, 14.5, 4.3, 18, 2000,    5,    4),
    ("Delhi", "Greater Kailash",       28.5410, 77.2380, 190000,  620000,  980000, 13.0, 4.9, 26, 2500,    8,    2),
    ("Delhi", "Saket",                 28.5245, 77.2066, 200000,  600000,  950000, 14.0, 4.6, 24, 2200,    8,    2),
    ("Delhi", "Vasant Kunj",           28.5200, 77.1590, 120000,  330000,  600000, 14.0, 4.7, 17, 2300, None, None),
    # ── Gurugram ────────────────────────────────────────────────────────────
    ("Gurugram", "DLF Phase 1–3",          28.4900, 77.0930,  95000, 260000, 380000, 13.0, 4.7, 32, 2500,    8,    4),
    ("Gurugram", "Golf Course Road",       28.4500, 77.0990,  85000, 240000, 360000, 12.5, 4.9, 30, 2800,    7,    2),
    ("Gurugram", "Sushant Lok",            28.4630, 77.0730, 110000, 280000, 400000, 14.0, 4.4, 26, 2300,   10,    1),
    ("Gurugram", "Sohna Road",             28.4180, 77.0420,  90000, 230000, 330000, 14.5, 4.3, 22, 2200, None, None),
    ("Gurugram", "Golf Course Extension",  28.4230, 77.1010,  70000, 200000, 300000, 14.0, 4.4, 18, 2300,    8,    1),
    ("Gurugram", "Dwarka Expressway",      28.4970, 76.9950,  75000, 190000, 310000, 14.5, 4.1, 12, 2000, None, None),
    ("Gurugram", "Palam Vihar",            28.5040, 77.0390,  90000, 250000, 420000, 15.0, 4.0, 14, 1900, None, None),
    ("Gurugram", "New Gurgaon (Sec 82–90)", 28.3950, 76.9580, 40000, 110000, 170000, 14.5, 3.8,  6, 1700, None, None),
    # ── Noida ───────────────────────────────────────────────────────────────
    ("Noida", "Sector 18",                 28.5700, 77.3210, 130000, 400000, 620000, 14.5, 4.0, 20, 2000,    4,    2),
    ("Noida", "Sector 50–52",              28.5710, 77.3660, 120000, 360000, 560000, 15.5, 4.4, 22, 2100,    8,    4),
    ("Noida", "Sector 62",                 28.6270, 77.3650, 100000, 330000, 560000, 17.5, 3.8, 18, 1800,    8,    2),
    ("Noida", "Sector 76–78",              28.5680, 77.3870, 140000, 350000, 520000, 15.5, 4.0, 16, 1900,    7,    2),
    ("Noida", "Noida Expressway (Sec 137)", 28.5100, 77.4060, 85000, 210000, 300000, 16.0, 4.0, 12, 1900,    7,    2),
    # ── Greater Noida ───────────────────────────────────────────────────────
    ("Greater Noida", "Greater Noida West",   28.6040, 77.4300, 190000, 330000, 420000, 15.0, 3.6, 14, 1700, None, None),
    ("Greater Noida", "Knowledge Park",       28.4710, 77.4880,  45000, 120000, 210000, 22.0, 3.3,  6, 1300,    8,    2),
    ("Greater Noida", "Alpha–Beta (Pari Chowk)", 28.4700, 77.5100, 60000, 150000, 220000, 16.5, 3.6, 6, 1300,   8,    2),
    # ── Ghaziabad ───────────────────────────────────────────────────────────
    ("Ghaziabad", "Indirapuram",           28.6415, 77.3712, 160000, 380000, 600000, 15.5, 3.9, 16, 1700, None, None),
    ("Ghaziabad", "Vaishali",              28.6450, 77.3400, 170000, 420000, 650000, 15.0, 3.9, 15, 1700,    5,    1),
    ("Ghaziabad", "Raj Nagar Extension",   28.7000, 77.4300, 110000, 200000, 300000, 15.5, 3.5,  8, 1500, None, None),
    ("Ghaziabad", "Crossings Republik",    28.6290, 77.4380,  80000, 220000, 330000, 15.5, 3.4,  7, 1400, None, None),
    # ── Faridabad ───────────────────────────────────────────────────────────
    ("Faridabad", "NIT Faridabad",         28.3900, 77.3000, 200000, 380000, 450000, 16.5, 3.1,  8, 1200,    8,    2),
    ("Faridabad", "Sector 15–16",          28.3960, 77.3200, 140000, 330000, 420000, 15.0, 4.0, 12, 1500,    8,    2),
    ("Faridabad", "Greater Faridabad (Sec 75–89)", 28.3990, 77.3450, 70000, 180000, 300000, 15.0, 3.7, 5, 1500, None, None),
    ("Faridabad", "Ballabgarh",            28.3410, 77.3200, 120000, 220000, 260000, 17.0, 2.8,  4, 1000,    6,    1),
    # ══ Non-pilot Tier 2 starter data (hidden unless switched on) ═══════════
    ("Indore", "Vijay Nagar",        22.7533, 75.8937, 115000, 265000, 330000, 16.0, 4.1, 18, 1400, None, None),
    ("Indore", "Palasia",            22.7244, 75.8839, 128000, 290000, 360000, 14.0, 4.4, 15, 1500, None, None),
    ("Indore", "Rau",                22.6370, 75.8110,  42000,  98000, 140000, 16.5, 2.3,  4,  800, None, None),
    ("Indore", "Super Corridor",     22.7790, 75.8390,  38000, 110000, 210000, 15.0, 3.2,  3, 1100,   10,    2),
    ("Indore", "Nipania",            22.7650, 75.9200,  61000, 170000, 250000, 15.5, 3.8,  9, 1300, None, None),
    ("Jaipur", "Malviya Nagar",      26.8549, 75.8243, 135000, 310000, 420000, 15.0, 4.0, 22, 1500, None, None),
    ("Jaipur", "Vaishali Nagar",     26.9115, 75.7426, 120000, 280000, 360000, 15.5, 4.2, 19, 1500, None, None),
    ("Jaipur", "Mansarovar",         26.8640, 75.7620, 160000, 340000, 430000, 16.5, 3.3, 14, 1200,    8,    1),
    ("Jaipur", "C-Scheme",           26.9060, 75.8050,  85000, 300000, 470000, 12.5, 4.7, 16, 1800,   14,    2),
    ("Jaipur", "Jagatpura",          26.8200, 75.8600,  72000, 180000, 240000, 16.0, 3.0,  6, 1100, None, None),
    ("Lucknow", "Gomti Nagar",       26.8560, 81.0050, 140000, 320000, 410000, 15.0, 4.3, 24, 1600, None, None),
    ("Lucknow", "Hazratganj",        26.8500, 80.9460, 110000, 330000, 480000, 13.0, 3.9, 12, 1400,    5,    2),
    ("Lucknow", "Aliganj",           26.8920, 80.9420, 125000, 290000, 380000, 15.5, 3.4, 10, 1200,   14,    2),
    ("Lucknow", "Indira Nagar",      26.8790, 80.9970, 150000, 330000, 400000, 16.0, 3.6, 13, 1300,    7,    2),
    ("Lucknow", "Sushant Golf City", 26.7780, 81.0050,  34000,  90000, 160000, 14.5, 4.0,  5, 1500, None, None),
    ("Surat", "Vesu",                21.1420, 72.7740,  95000, 240000, 330000, 15.5, 4.5, 20, 1600, None, None),
    ("Surat", "Adajan",              21.1960, 72.7930, 150000, 340000, 420000, 15.5, 4.0, 17, 1400, None, None),
    ("Surat", "Piplod",              21.1590, 72.7710,  80000, 230000, 340000, 14.5, 4.3, 15, 1500, None, None),
    ("Surat", "Varachha",            21.2100, 72.8560, 210000, 420000, 480000, 16.0, 2.7,  9,  900, None, None),
    ("Surat", "Pal",                 21.2020, 72.7690,  70000, 190000, 300000, 16.0, 3.7,  7, 1300, None, None),
    ("Kochi", "Kakkanad",            10.0159, 76.3419,  68000, 160000, 230000, 14.0, 3.9, 10, 1300, None, None),
    ("Kochi", "Edappally",           10.0261, 76.3083,  90000, 220000, 300000, 15.0, 4.0, 14, 1400,    5,    2),
    ("Kochi", "Kadavanthra",          9.9667, 76.2990,  82000, 210000, 280000, 14.0, 4.4, 16, 1500,    6,    2),
    ("Kochi", "Vyttila",              9.9680, 76.3180,  76000, 200000, 270000, 14.5, 3.8, 12, 1300,    5,    2),
    ("Kochi", "Kaloor",               9.9970, 76.2990,  88000, 215000, 285000, 14.5, 3.7, 13, 1300,    5,    2),
    ("Nagpur", "Dharampeth",         21.1400, 79.0700, 105000, 260000, 360000, 14.0, 4.2, 15, 1300,    8,    2),
    ("Nagpur", "Manish Nagar",       21.0870, 79.0710,  70000, 170000, 240000, 15.5, 3.5,  6, 1100,   10,    2),
    ("Nagpur", "Wardhaman Nagar",    21.1450, 79.1300, 120000, 270000, 330000, 15.5, 3.6,  8, 1100,   10,    1),
    ("Nagpur", "Trimurti Nagar",     21.1180, 79.0500,  95000, 230000, 310000, 15.5, 3.3,  7, 1000,   12,    2),
    ("Nagpur", "Besa",               21.0700, 79.1000,  40000, 110000, 190000, 16.0, 2.8,  3,  900, None, None),
    ("Coimbatore", "RS Puram",       11.0070, 76.9500,  95000, 250000, 340000, 13.5, 4.3, 14, 1300, None, None),
    ("Coimbatore", "Peelamedu",      11.0270, 77.0120, 100000, 240000, 320000, 16.5, 3.8, 11, 1200, None, None),
    ("Coimbatore", "Saravanampatti", 11.0790, 76.9990,  55000, 140000, 210000, 17.5, 3.4,  8, 1100, None, None),
    ("Coimbatore", "Race Course",    11.0010, 76.9790,  70000, 260000, 350000, 12.5, 4.6, 12, 1500, None, None),
    ("Coimbatore", "Vadavalli",      11.0240, 76.9030,  45000, 120000, 200000, 17.0, 3.5,  4, 1000, None, None),
    ("Bhubaneswar", "Patia",            20.3540, 85.8190,  65000, 160000, 230000, 18.5, 3.6,  8, 1100, None, None),
    ("Bhubaneswar", "Saheed Nagar",     20.2900, 85.8450, 110000, 250000, 320000, 15.0, 3.9, 12, 1200, None, None),
    ("Bhubaneswar", "Khandagiri",       20.2580, 85.7800,  70000, 150000, 210000, 17.5, 2.9,  4,  900, None, None),
    ("Bhubaneswar", "Chandrasekharpur", 20.3250, 85.8150,  80000, 200000, 270000, 16.0, 3.9,  9, 1200, None, None),
    ("Chandigarh", "Sector 17",            30.7410, 76.7820,  60000, 210000, 330000, 12.5, 4.6, 18, 1700, None, None),
    ("Chandigarh", "Sector 35",            30.7230, 76.7600,  85000, 230000, 320000, 14.5, 4.4, 15, 1600, None, None),
    ("Chandigarh", "Manimajra",            30.7270, 76.8330,  90000, 170000, 230000, 15.5, 3.4,  7, 1200, None, None),
    ("Chandigarh", "Industrial Area Ph-1", 30.7040, 76.8020,  35000, 190000, 300000, 14.0, 3.7,  6, 1400, None, None),
    ("Visakhapatnam", "MVP Colony",    17.7410, 83.3360, 115000, 260000, 320000, 15.0, 4.0, 12, 1200, None, None),
    ("Visakhapatnam", "Madhurawada",   17.8210, 83.3600,  60000, 140000, 200000, 17.5, 3.5,  5, 1000, None, None),
    ("Visakhapatnam", "Gajuwaka",      17.6900, 83.2100, 140000, 290000, 340000, 16.0, 2.6,  7,  800, None, None),
    ("Visakhapatnam", "Dwaraka Nagar", 17.7280, 83.3050, 125000, 300000, 380000, 14.5, 3.9, 14, 1200, None, None),
    ("Visakhapatnam", "Rushikonda",    17.7820, 83.3850,  25000,  70000, 140000, 17.0, 4.1,  3, 1300, None, None),
    ("Nashik", "College Road",       20.0040, 73.7600,  90000, 210000, 290000, 17.0, 3.8,  9, 1000, None, None),
    ("Nashik", "Indira Nagar",       19.9780, 73.7980,  85000, 200000, 270000, 15.5, 3.2,  5,  900, None, None),
    ("Nashik", "Nashik Road",        19.9500, 73.8400, 100000, 210000, 260000, 15.5, 2.6,  4,  700, None, None),
    ("Nashik", "Pathardi Phata",     19.9430, 73.7700,  55000, 150000, 220000, 16.0, 3.0,  3,  800, None, None),
    ("Madurai", "Anna Nagar",        9.9210, 78.1450,   95000, 230000, 300000, 15.0, 3.4,  7,  900, None, None),
    ("Madurai", "Tallakulam",        9.9400, 78.1300,   90000, 240000, 320000, 14.5, 3.6,  8, 1000, None, None),
    ("Madurai", "SS Colony",         9.9230, 78.1000,   85000, 210000, 290000, 15.0, 3.3,  6,  900, None, None),
    ("Madurai", "Thiruparankundram", 9.8790, 78.0700,   50000, 120000, 190000, 16.5, 2.4,  2,  700, None, None),
    ("Mysuru", "Vijayanagar",        12.3270, 76.6170,  70000, 170000, 240000, 15.0, 3.8,  7, 1000, None, None),
    ("Mysuru", "Kuvempunagar",       12.2900, 76.6240,  75000, 180000, 250000, 15.5, 3.6,  6,  900, None, None),
    ("Mysuru", "Gokulam",            12.3330, 76.6340,  55000, 175000, 245000, 14.5, 4.0,  8, 1100, None, None),
    ("Mysuru", "Hebbal",             12.3500, 76.6170,  50000, 140000, 210000, 16.0, 3.1,  3,  900, None, None),
    ("Dehradun", "Rajpur Road",      30.3450, 78.0600,  65000, 170000, 230000, 14.0, 4.2,  9, 1200, None, None),
    ("Dehradun", "Ballupur",         30.3350, 78.0100,  60000, 150000, 210000, 16.0, 3.6,  5, 1000, None, None),
    ("Dehradun", "Prem Nagar",       30.3380, 77.9600,  45000, 100000, 140000, 19.0, 3.0,  3,  900, None, None),
    ("Dehradun", "Clement Town",     30.2690, 78.0090,  50000, 110000, 160000, 16.0, 3.2,  3,  900, None, None),
]

HUB_COLUMNS = [
    "city", "hub_name", "lat", "lon", "pop_0_2km", "pop_2_4km", "pop_4_6km",
    "young_share_pct", "affluence_index", "competitor_courts", "avg_peak_rate_inr",
    "metro_walk_min", "metro_dirs",
]


def _file_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


@st.cache_data
def load_data(include_non_pilot: bool, csv_mtime: float, pop_source: str = "hand",
              measured_mtime: float = 0.0) -> tuple[pd.DataFrame, str]:
    """Neighbourhood dataset: data/pilot/neighbourhoods.csv if it has rows, else the embedded starter set.

    pop_source="measured": ring populations and young share come from WorldPop
    (data/pilot/neighbourhoods_measured.csv, written by `python -m pipelines neighbourhoods`)."""
    source = "embedded starter data (hand-estimated)"
    df = pd.DataFrame(HUB_ROWS, columns=HUB_COLUMNS)
    if NEIGHBOURHOODS_CSV.exists():
        csv = pd.read_csv(NEIGHBOURHOODS_CSV)
        if len(csv):
            missing = [c for c in HUB_COLUMNS if c not in csv.columns]
            if missing:
                raise ValueError(f"{NEIGHBOURHOODS_CSV.name} is missing columns: {missing}")
            df = csv
            source = f"{NEIGHBOURHOODS_CSV.name} ({len(csv)} rows)"

    df = df.copy()
    if pop_source == "measured" and MEASURED_CSV.exists():
        m = pd.read_csv(MEASURED_CSV).set_index(["city", "hub_name"])
        key = pd.MultiIndex.from_frame(df[["city", "hub_name"]])
        hit = key.isin(m.index)
        for c in MEASURED_COLUMNS:
            df.loc[hit, c] = m.loc[key[hit], c].to_numpy()
        source = (f"population: WorldPop 2026 for {int(hit.sum())} of {len(df)} neighbourhoods; "
                  f"affluence and metro: {source}")
    df["metro_walk_min"] = pd.to_numeric(df["metro_walk_min"], errors="coerce").astype(float)
    df["metro_dirs"] = pd.to_numeric(df["metro_dirs"], errors="coerce").fillna(0).astype(int)
    if "state" not in df.columns or df["state"].isna().any():
        df["state"] = df.get("state", pd.Series(index=df.index, dtype=object)).fillna(
            df["city"].map(lambda c: CITY_META.get(c, ("Unknown", "Tier 2"))[0]))
    if "tier" not in df.columns or df["tier"].isna().any():
        df["tier"] = df.get("tier", pd.Series(index=df.index, dtype=object)).fillna(
            df["city"].map(lambda c: CITY_META.get(c, ("Unknown", "Tier 2"))[1]))
    if not include_non_pilot:
        df = df[df["city"].isin(PILOT_CITIES)]
    df["hub_id"] = df["city"] + " · " + df["hub_name"]
    ordered = ["hub_id", "city", "state", "tier"] + [c for c in HUB_COLUMNS if c != "city"]
    return df[ordered].reset_index(drop=True), source


@st.cache_data
def load_market(signature: float) -> dict | None:
    """Scraped market data (see market.py); None if the scrape folder is missing."""
    return mk.load_market()


@st.cache_data
def load_venues(csv_mtime: float, mkt_signature: float, strength_src: str) -> pd.DataFrame:
    """Existing PlayAll venues from data/pilot/playall_venues.csv (empty frame if missing).

    Where the scrape's playall_sites_master has the venue, its pin and court
    inventory override the CSV (22 of its pins match PlayAll's own Playo listing).
    strength_src: "inventory" (turf-equivalent courts) or "class" (multi / focused / single).
    """
    if not VENUES_CSV.exists():
        return pd.DataFrame(columns=["venue_id", "venue_name", "city", "locality", "lat", "lon",
                                     "coord_quality", "sports", "n_sports", "classification", "booking_url",
                                     "strength"])
    v = pd.read_csv(VENUES_CSV)
    v["class_strength"] = v["classification"].map(CLASS_STRENGTH).fillna(0.7)
    v["turf_eq"] = np.nan
    v["courts_total"] = pd.to_numeric(v.get("courts_total"), errors="coerce")
    mkt = load_market(mkt_signature)
    if mkt is not None:
        s = mkt["sites"].set_index("venue")
        hit = v["venue_name"].isin(s.index)
        names = v.loc[hit, "venue_name"]
        v.loc[hit, "lat"] = names.map(s["lat"]).to_numpy()
        v.loc[hit, "lon"] = names.map(s["lon"]).to_numpy()
        v.loc[hit, "coord_quality"] = np.where(names.map(s["playo_pin_gap_m"]).notna(),
                                               "verified_playo", "team_pin")
        v.loc[hit, "turf_eq"] = names.map(s["turf_eq"]).to_numpy()
        v.loc[hit, "courts_total"] = names.map(s["courts_total"]).to_numpy()
        v["inventory_strength"] = v["venue_name"].map(s["strength_inventory"])
    else:
        v["inventory_strength"] = np.nan
    if strength_src == "inventory":
        v["strength"] = v["inventory_strength"].fillna(v["class_strength"])
    else:
        v["strength"] = v["class_strength"]
    return v.dropna(subset=["lat", "lon"]).reset_index(drop=True)


@st.cache_data
def hub_market(base: pd.DataFrame, mkt_signature: float) -> pd.DataFrame:
    mkt = load_market(mkt_signature)
    return mk.hub_market(base, mkt) if mkt is not None else pd.DataFrame(index=base.index)


def attach_market(base: pd.DataFrame, mkt_signature: float, use_measured: bool) -> pd.DataFrame:
    """Add measured market columns and pick the competitor / rate inputs the score uses.

    courts_used : rival turf-equivalent courts within 4 km (measured) or competitor_courts (hand)
    rate_used   : median rival turf peak ₹/hr (measured) or avg_peak_rate_inr (hand)
    """
    df = base.copy()
    hm = hub_market(base, mkt_signature)
    if hm.empty:
        use_measured = False
    else:
        df = df.join(hm)
    if use_measured:
        df["courts_used"] = df["rival_turf_eq"].fillna(df["competitor_courts"])
        df["rate_used"] = df["turf_rate"].fillna(df["avg_peak_rate_inr"])
        df["market_src"] = df["market_src"].where(df["rival_turf_eq"].notna(), "hand estimate")
    else:
        df["courts_used"] = df["competitor_courts"].astype(float)
        df["rate_used"] = df["avg_peak_rate_inr"].astype(float)
        df["market_src"] = "hand estimate"
    if "booked_share" not in df.columns:
        df["booked_share"] = np.nan
    return df


# ════════════════════════════════════════════════════════════════════════════
# 2. CATCHMENT RENDITIONS & DEMAND SCORING MODEL
# ════════════════════════════════════════════════════════════════════════════
#
# Population profile: each hub's three ring populations give a radial density
# ρ(r) (uniform within each annulus; beyond 6 km the 4–6 km density is
# extrapolated). Travel time to radius r for a mode with speed v:
#
#       t(r) = r · CIRCUITY / v                     (crow-flies → network)
#
# Time-decayed catchment for a mode with limit T:
#
#       C_mode = ∫₀^R  ρ(r) · 2πr · exp(−λ·t(r)) dr,   λ = ln(1/EDGE_WEIGHT) / T
#
# Renditions: walk, dropoff, metro (walk + station corridors), rings
# (original 1.00/0.60/0.25), blended (weighted walk + drop-off + metro).
#
# For every rendition:
#   addressable_young = C × young_share_pct / 100          (ages 14–30; hand estimates 12–20)
#   young_per_court   = addressable_young / (competitor_courts + 1)
#   supply_gap_score  = 100 × robust_minmax( log1p(young_per_court) )
#   composite         = W_pop·n(addressable_young) + W_aff·n(affluence) + W_gap·gap/100
#                       + W_dem·n(rival booked share)       (revealed demand, measured only)
#   base_score        = 100 × composite / max(composite)   (best hub in scope = 100)
#
# Competitor courts come from the Playo scrape (market.py) when "measured" is on:
# rival turf-equivalent courts within 4 km, coverage-filled with the city density.
#
# Cannibalisation by existing PlayAll venues (section 2b):
#   demand_score      = base_score × (1 − α · O)            O ∈ [0, 1]
#   recommendation    = High Priority (≥75) | Watchlist (50–74) | Low Priority (<50)
# ════════════════════════════════════════════════════════════════════════════


def robust_minmax(s: pd.Series, lo_q: float = 0.05, hi_q: float = 0.95) -> pd.Series:
    """Percentile-clipped min-max normalisation to [0, 1] (NaN-preserving)."""
    lo, hi = s.quantile(lo_q), s.quantile(hi_q)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return pd.Series(np.nan, index=s.index)
    if hi - lo < 1e-12:
        return pd.Series(0.5, index=s.index).where(s.notna())
    return ((s - lo) / (hi - lo)).clip(0.0, 1.0)


def fit_lambda(decay: tuple[float, float, float]) -> float:
    """Fit λ in w(d)=exp(−λd) to ring weights at ring mid-points (1, 3, 5 km)."""
    w1, w2, w3 = (max(w, 0.01) for w in decay)
    d = np.array([1.0, 3.0, 5.0])
    y = -np.log(np.array([w1, w2, w3]) / w1)
    lam = float((d * y).sum() / (d * d).sum())
    return max(lam, 0.01)


def recommend(score: float) -> str:
    if pd.isna(score):
        return NO_METRO
    if score >= 75:
        return "High Priority"
    if score >= 50:
        return "Watchlist"
    return "Low Priority"


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorised great-circle distance in km."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def reach_km(limit_min: float, speed_kmh: float) -> float:
    """Straight-line radius reachable within limit_min at speed_kmh."""
    return limit_min / 60.0 * speed_kmh / CIRCUITY


def drive_min(km, speed_kmh: float):
    """Straight-line km → evening-peak drive minutes."""
    return np.asarray(km, dtype=float) * CIRCUITY / speed_kmh * 60.0


def mode_lambda_per_min(limit_min: float) -> float:
    return math.log(1.0 / EDGE_WEIGHT) / max(limit_min, 1e-6)


def density_at(df: pd.DataFrame, r_km: np.ndarray) -> np.ndarray:
    """People per km² at radii r_km for every hub, shape (hubs, len(r_km))."""
    rho = np.column_stack([
        df["pop_0_2km"].to_numpy(dtype=float) / (np.pi * 4.0),
        df["pop_2_4km"].to_numpy(dtype=float) / (np.pi * 12.0),
        df["pop_4_6km"].to_numpy(dtype=float) / (np.pi * 20.0),
    ])
    idx = np.digitize(r_km, [2.0, 4.0])   # 0: <2 km, 1: 2–4 km, 2: ≥4 km (extrapolated past 6)
    return rho[:, idx]


def radial_catchment(dens: np.ndarray, limit_min: float, speed_kmh: float) -> tuple[np.ndarray, np.ndarray]:
    """(time-decayed catchment, raw people within reach) for a single mode."""
    t = _R * CIRCUITY / speed_kmh * 60.0
    inside = t <= limit_min
    w = np.exp(-mode_lambda_per_min(limit_min) * t) * inside
    return dens @ (_AREA * w), dens @ (_AREA * inside)


def metro_catchment(df: pd.DataFrame, cp: dict, walk_eff: np.ndarray, walk_raw: np.ndarray):
    """Walk-in catchment + population around metro stations reachable door-to-door.

    Station-area density uses the city's median inner-ring density as a proxy
    (v2: real station locations from metro_stations.csv, GTFS run times).
    """
    access = df["metro_walk_min"].to_numpy(dtype=float)
    dirs = df["metro_dirs"].to_numpy(dtype=float)
    ok = np.isfinite(access) & (access <= cp["metro_access_max"]) & (dirs > 0)

    limit = cp["metro_min"]
    n_max = int(max(0, math.floor(limit / METRO_MIN_PER_STATION)))
    k = np.arange(1, n_max + 1)
    acc = np.where(np.isfinite(access), access, 0.0)
    t_k = acc[:, None] + METRO_WAIT_MIN + k[None, :] * METRO_MIN_PER_STATION + METRO_EGRESS_MIN
    reach = t_k <= limit
    w = np.where(reach, np.exp(-mode_lambda_per_min(limit) * t_k), 0.0)

    inner_rho = df["pop_0_2km"] / (np.pi * 4.0)
    city_rho = inner_rho.groupby(df["city"]).transform("median").to_numpy()
    station_pop = city_rho * np.pi * METRO_STATION_RADIUS_KM ** 2

    corridor_eff = station_pop * dirs * w.sum(axis=1)
    corridor_raw = station_pop * dirs * reach.sum(axis=1)
    eff = np.where(ok, walk_eff + corridor_eff, np.nan)
    raw = np.where(ok, walk_raw + corridor_raw, np.nan)
    stations = np.where(ok, dirs * reach.sum(axis=1), np.nan)
    return eff, raw, stations


def add_sibling_overlap(df: pd.DataFrame) -> pd.DataFrame:
    """Distance to the nearest candidate neighbourhood in the same city, and how
    many sit inside this one's 4 km secondary ring."""
    df = df.copy()
    nearest = pd.Series(np.nan, index=df.index)
    within4 = pd.Series(0, index=df.index)
    for _, g in df.groupby("city"):
        lat, lon = g["lat"].to_numpy(), g["lon"].to_numpy()
        dist = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
        np.fill_diagonal(dist, np.inf)
        nearest.loc[g.index] = dist.min(axis=1) if len(g) > 1 else np.nan
        within4.loc[g.index] = (dist <= 4.0).sum(axis=1)
    df["nearest_sibling_km"] = nearest.round(2)
    df["siblings_within_4km"] = within4.astype(int)
    return df


# Per-rendition column suffix → generic column used by maps, KPIs and tables
GENERIC_COLS = {
    "catch": "effective_pop",
    "reach_pop": "reach_pop",
    "young": "addressable_young",
    "ypc": "young_per_court",
    "gap": "supply_gap_score",
    "base": "base_score",
    "score": "demand_score",
    "rec": "recommendation",
    "nat": "national_rank",
    "cityrank": "city_rank",
}


def compute_scores(
    base: pd.DataFrame,
    cp: dict,
    weights: tuple[float, float, float, float],
    decay: tuple[float, float, float],
) -> pd.DataFrame:
    """Base score (before cannibalisation) for every hub under every catchment rendition."""
    df = base.copy()
    dens = density_at(df, _R)

    walk_eff, walk_raw = radial_catchment(dens, cp["walk_min"], cp["walk_kmh"])
    drop_eff, drop_raw = radial_catchment(dens, cp["drop_min"], cp["drop_kmh"])
    metro_eff, metro_raw, stations = metro_catchment(df, cp, walk_eff, walk_raw)

    w1, w2, w3 = decay
    rings_eff = (w1 * df["pop_0_2km"] + w2 * df["pop_2_4km"] + w3 * df["pop_4_6km"]).to_numpy(dtype=float)
    rings_raw = (df["pop_0_2km"] + df["pop_2_4km"] + df["pop_4_6km"]).to_numpy(dtype=float)

    bw, bd, bm = cp["blend"]
    bt = (bw + bd + bm) or 1.0
    blend_eff = (bw * walk_eff + bd * drop_eff + bm * np.nan_to_num(metro_eff)) / bt
    blend_raw = np.fmax(drop_raw, np.fmax(walk_raw, metro_raw))   # people reachable by any mode

    catches = {
        "blended": (blend_eff, blend_raw),
        "walk": (walk_eff, walk_raw),
        "dropoff": (drop_eff, drop_raw),
        "metro": (metro_eff, metro_raw),
        "rings": (rings_eff, rings_raw),
    }
    df["metro_stations_reachable"] = stations

    total = sum(weights) or 1.0
    wp, wa, wg, wh = (w / total for w in weights)
    n_aff = robust_minmax(df["affluence_index"])
    n_dem = robust_minmax(df["booked_share"]).fillna(0.5) if wh > 0 else 0.0
    young_frac = df["young_share_pct"] / 100.0
    courts = df["courts_used"] + 1

    for key, (eff, raw) in catches.items():
        catch = pd.Series(eff, index=df.index, dtype=float)
        young = catch * young_frac
        ypc = young / courts
        gap = 100.0 * robust_minmax(np.log1p(ypc))
        composite = wp * robust_minmax(young) + wa * n_aff + wg * gap / 100.0 + wh * n_dem
        best = composite.max()
        if not np.isfinite(best) or best <= 0:
            best = 1.0
        df[f"{key}_catch"] = catch
        df[f"{key}_reach_pop"] = pd.Series(raw, index=df.index, dtype=float)
        df[f"{key}_young"] = young
        df[f"{key}_ypc"] = ypc
        df[f"{key}_gap"] = gap
        df[f"{key}_base"] = (100.0 * composite / best).round(1)

    return add_sibling_overlap(df)


# ── 2b. Cannibalisation by existing PlayAll venues ──────────────────────────
#
# Each venue v has a strength s_v (Multi-sport 1.0, Focused 0.7, Single 0.4)
# and an influence f(t) that falls with evening-peak drive time t. All six
# decay families are calibrated to the same half-effect time T50 (f(T50) ≈ 0.5,
# except the step, which is 1 up to T50 and 0 after), and are 0 beyond
# MAX_INFLUENCE_MIN.
#
#   Overlap penalty : O = 1 − Π_v (1 − s_v · f(t_hub→v))
#                     (probability-style union of venue influences at the hub)
#   Huff fair-share : O = 1 − Σ_x P(x)·f(t_hub→x)·share(x) / Σ_x P(x)·f(t_hub→x)
#                     share(x) = f(t_hub→x) / (f(t_hub→x) + Σ_v s_v · f(t_v→x))
#                     over a polar population grid x around the hub — the share
#                     of the hub's decay-weighted catchment that existing
#                     venues would capture.
#
#   demand_score = base_score × (1 − α · O)


def decay_fn(family: str, t, ov: dict) -> np.ndarray:
    """Influence weight of an existing venue at drive time t (minutes)."""
    t = np.asarray(t, dtype=float)
    t50 = max(float(ov["t50"]), 1e-6)
    if family == "linear":
        w = np.clip(1.0 - t / (2.0 * t50), 0.0, 1.0)
    elif family == "exponential":
        w = 0.5 ** (t / t50)
    elif family == "gaussian":
        w = 0.5 ** ((t / t50) ** 2)
    elif family == "logistic":
        k = float(ov["k"])
        with np.errstate(over="ignore"):
            w = (1.0 + np.exp(-k * t50)) / (1.0 + np.exp(k * (t - t50)))
    elif family == "power":
        beta = float(ov["beta"])
        t0 = t50 / (2.0 ** (1.0 / beta) - 1.0)
        w = (1.0 + t / t0) ** (-beta)
    elif family == "step":
        w = (t <= t50).astype(float)
    else:
        w = np.zeros_like(t)
    return np.where(t <= MAX_INFLUENCE_MIN, np.clip(w, 0.0, 1.0), 0.0)


HUFF_DR_KM = 0.2
HUFF_ANGLES = 24


def _huff_overlap_all(df: pd.DataFrame, venues: pd.DataFrame, cp: dict, ov: dict) -> dict[str, np.ndarray]:
    """Huff fair-share overlap for every decay family, shape {family: (hubs,)}."""
    v_lat, v_lon = venues["lat"].to_numpy(), venues["lon"].to_numpy()
    s = venues["strength"].to_numpy()
    rmax = min(reach_km(3.0 * ov["t50"], cp["drop_kmh"]), R_MAX_KM)
    r = np.arange(HUFF_DR_KM / 2, max(rmax, HUFF_DR_KM), HUFF_DR_KM)
    th = np.linspace(0.0, 2 * np.pi, HUFF_ANGLES, endpoint=False)
    dens = density_at(df, r)                                  # (hubs, r)
    d_area = r * HUFF_DR_KM * (2 * np.pi / HUFF_ANGLES)       # (r,)
    t_c = drive_min(r, cp["drop_kmh"])[:, None]               # (r, 1)

    out = {fam: np.zeros(len(df)) for fam in DECAY_FAMILIES}
    for i, (lat, lon) in enumerate(zip(df["lat"].to_numpy(), df["lon"].to_numpy())):
        k_lon = 111.320 * math.cos(math.radians(lat))
        plat = lat + (r[:, None] * np.sin(th)[None, :]) / 110.574
        plon = lon + (r[:, None] * np.cos(th)[None, :]) / k_lon
        t_v = drive_min(haversine_km(plat[..., None], plon[..., None], v_lat, v_lon), cp["drop_kmh"])
        w_area = (dens[i] * d_area)[:, None]                  # (r, 1)
        for fam in DECAY_FAMILIES:
            f_c = decay_fn(fam, t_c, ov)                      # (r, 1)
            f_v = (decay_fn(fam, t_v, ov) * s).sum(axis=-1)   # (r, θ)
            denom = f_c + f_v
            share = np.divide(f_c, denom, out=np.zeros_like(denom), where=denom > 0)
            gross = float((w_area * f_c).sum() * len(th))
            net = float((w_area * f_c * share).sum())
            out[fam][i] = 1.0 - net / gross if gross > 0 else 0.0
    return out


def compute_overlap(df: pd.DataFrame, venues: pd.DataFrame, cp: dict, ov: dict) -> pd.DataFrame:
    """Overlap index O for every decay family + nearest-venue diagnostics."""
    df = df.copy()
    if venues.empty:
        for fam in DECAY_FAMILIES:
            df[f"ov_{fam}"] = 0.0
        df["nearest_venue"], df["nearest_venue_min"], df["venues_within_t50"] = "—", np.nan, 0
        return df

    dist = haversine_km(df["lat"].to_numpy()[:, None], df["lon"].to_numpy()[:, None],
                        venues["lat"].to_numpy()[None, :], venues["lon"].to_numpy()[None, :])
    t = drive_min(dist, cp["drop_kmh"])
    idx = t.argmin(axis=1)
    df["nearest_venue"] = venues["venue_name"].to_numpy()[idx]
    df["nearest_venue_min"] = t.min(axis=1).round(1)
    df["venues_within_t50"] = (t <= ov["t50"]).sum(axis=1)

    if ov["method"] == "huff":
        for fam, o in _huff_overlap_all(df, venues, cp, ov).items():
            df[f"ov_{fam}"] = np.clip(o, 0.0, 1.0)
    else:
        s = venues["strength"].to_numpy()[None, :]
        for fam in DECAY_FAMILIES:
            infl = np.clip(decay_fn(fam, t, ov) * s, 0.0, 1.0)
            df[f"ov_{fam}"] = 1.0 - np.prod(1.0 - infl, axis=1)
    return df


def finalize_scores(df: pd.DataFrame, ov: dict) -> pd.DataFrame:
    """Apply the selected cannibalisation model and rank every rendition."""
    df = df.copy()
    alpha = ov["alpha"] / 100.0
    o = df[f"ov_{ov['model']}"] if ov["model"] != "none" else pd.Series(0.0, index=df.index)
    df["overlap_index"] = o
    mult = 1.0 - alpha * o
    for key in RENDITION_KEYS:
        score = (df[f"{key}_base"] * mult).round(1)
        df[f"{key}_score"] = score
        df[f"{key}_rec"] = score.map(recommend)
        df[f"{key}_nat"] = score.rank(ascending=False, method="min").astype("Int64")
        df[f"{key}_cityrank"] = (score.groupby(df["city"]).rank(ascending=False, method="min")
                                 .astype("Int64"))
    return df


def apply_rendition(scored: pd.DataFrame, key: str) -> pd.DataFrame:
    """Copy one rendition's columns into the generic columns used by the UI."""
    df = scored.copy()
    for suffix, col in GENERIC_COLS.items():
        df[col] = df[f"{key}_{suffix}"]
    return df


def city_summary(hubs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hub-level metrics to one row per city for the macro view."""
    valid = hubs.dropna(subset=["demand_score"])
    top = valid.loc[valid.groupby("city")["demand_score"].idxmax(), ["city", "hub_name", "demand_score"]]
    top = top.rename(columns={"hub_name": "top_hub", "demand_score": "top_hub_score"})
    agg = hubs.groupby("city").agg(
        state=("state", "first"),
        tier=("tier", "first"),
        lat=("lat", "mean"),
        lon=("lon", "mean"),
        n_hubs=("hub_name", "count"),
        total_effective_pop=("effective_pop", "sum"),
        total_addressable_young=("addressable_young", "sum"),
        avg_demand_score=("demand_score", "mean"),
        high_priority_hubs=("recommendation", lambda s: int((s == "High Priority").sum())),
        competitor_courts=("courts_used", "sum"),
    ).reset_index()
    out = agg.merge(top, on="city", how="left")
    out["top_hub"] = out["top_hub"].fillna("—")
    out["avg_demand_score"] = out["avg_demand_score"].round(1)
    return out.sort_values("total_addressable_young", ascending=False).reset_index(drop=True)


# ════════════════════════════════════════════════════════════════════════════
# 3. FORMATTING HELPERS
# ════════════════════════════════════════════════════════════════════════════

def inr_fmt(n: float) -> str:
    """Indian digit grouping: 1234567 -> 12,34,567."""
    if pd.isna(n):
        return "—"
    n = int(round(n))
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        s = ",".join(groups) + "," + tail
    return ("-" if n < 0 else "") + s


def lakh(n: float) -> str:
    return "—" if pd.isna(n) else f"{n / 1e5:,.1f} L"


def fnum(x, fmt: str = "{:.0f}") -> str:
    return "—" if pd.isna(x) else fmt.format(x)


def frank(x) -> str:
    return "—" if pd.isna(x) else f"#{int(x)}"


def _row(label: str, value: str) -> str:
    return (
        f"<tr><td style='color:#666;padding:1px 10px 1px 0'>{label}</td>"
        f"<td style='font-weight:600;text-align:right'>{value}</td></tr>"
    )


def _badge(rec: str) -> str:
    return (
        f"<span style='background:{REC_COLORS[rec]};color:#fff;padding:1px 7px;"
        f"border-radius:9px;font-size:11px'>{rec}</span>"
    )


def hub_tooltip_html(r: pd.Series, rlabel: str) -> str:
    return (
        "<div style='font-family:sans-serif;font-size:12px;min-width:240px'>"
        f"<div style='font-size:13px;font-weight:700'>{r.hub_name}</div>"
        f"<div style='color:#666;margin-bottom:4px'>{r.city} · {r.tier} · {rlabel}</div>"
        "<table>"
        + _row("Catchment pop (decay-wtd)", inr_fmt(r.effective_pop))
        + _row(f"Addressable young ({YOUNG_BAND})", inr_fmt(r.addressable_young))
        + _row("Affluence index", f"{r.affluence_index:.1f} / 5")
        + _row("Rival courts (≤4 km)", f"{fnum(r.courts_used)} · {r.market_src}")
        + _row("Rival evening slots booked", "—" if pd.isna(r.booked_share) else f"{r.booked_share:.0%}")
        + _row("Score before PlayAll overlap", f"{fnum(r.base_score)} / 100")
        + _row("PlayAll overlap index", f"{r.overlap_index:.0%}")
        + _row("Demand score", f"{fnum(r.demand_score)} / 100")
        + _row("Rank in city", frank(r.city_rank))
        + "</table>"
        f"<div style='margin-top:4px'>{_badge(r.recommendation)}</div></div>"
    )


def hub_popup_html(r: pd.Series, p: dict) -> str:
    rend_rows = "".join(
        f"<tr><td style='padding-right:6px'>{'<b>' if k == p['rendition'] else ''}{RENDITIONS[k][0]}"
        f"{'</b>' if k == p['rendition'] else ''}</td>"
        f"<td style='text-align:right'>{fnum(r[f'{k}_score'])}</td>"
        f"<td style='text-align:right;color:#666'>{frank(r[f'{k}_cityrank'])}</td>"
        f"<td style='text-align:right;color:#666'>{lakh(r[f'{k}_reach_pop'])}</td></tr>"
        for k in RENDITION_KEYS
    )
    metro = ("none in walking range" if pd.isna(r.metro_walk_min)
             else f"{r.metro_walk_min:.0f} min walk · {int(r.metro_dirs)} direction(s)")
    near = ("—" if pd.isna(r.nearest_venue_min)
            else f"{r.nearest_venue} · {r.nearest_venue_min:.0f} min drive")
    return (
        "<div style='font-family:sans-serif;font-size:12px;width:310px'>"
        f"<div style='font-size:14px;font-weight:700'>{r.hub_name}</div>"
        f"<div style='color:#666;margin-bottom:6px'>{r.city}, {r.state} · {r.tier} · "
        f"rank {frank(r.national_rank)} overall</div>"
        f"<div style='margin-bottom:6px'>{_badge(r.recommendation)} "
        f"<b style='font-size:15px;margin-left:4px'>{fnum(r.demand_score)}</b>/100 "
        f"<span style='color:#666'>({RENDITIONS[p['rendition']][0]}; {fnum(r.base_score)} before "
        f"{r.overlap_index:.0%} PlayAll overlap)</span></div>"
        "<div style='font-weight:600'>Score by catchment definition</div>"
        "<table style='width:100%'><tr style='color:#888'><td></td><td style='text-align:right'>score</td>"
        "<td style='text-align:right'>city</td><td style='text-align:right'>reach</td></tr>"
        f"{rend_rows}</table>"
        "<table style='width:100%;margin-top:6px'>"
        + _row(f"Young share ({YOUNG_BAND})", f"{r.young_share_pct:.1f}%")
        + _row("Affluence index", f"{r.affluence_index:.1f} / 5")
        + _row("Rival courts (≤4 km)", f"{fnum(r.courts_used)} ({r.market_src})")
        + _row("Turf peak rate", f"₹{inr_fmt(r.rate_used)}/hr")
        + _row("Rival evening slots booked", "—" if pd.isna(r.booked_share) else f"{r.booked_share:.0%}")
        + _row("Nearest metro", metro)
        + _row("Nearest PlayAll venue", near)
        + _row(f"PlayAll venues ≤ {p['overlap']['t50']} min", str(int(r.venues_within_t50)))
        + "</table>"
        + _sport_mix_html(r)
        + "</div>"
    )


def _sport_mix_html(r) -> str:
    """Per-sport rival supply / booking / yield mini-table for a hub popup."""
    if "yield_box_cricket" not in r.index:
        return ""
    rows = "".join(
        f"<tr><td>{s}</td><td style='text-align:right'>{fnum(r[f'courts_{k}'])}</td>"
        f"<td style='text-align:right'>{r[f'booked_{k}']:.0%}</td>"
        f"<td style='text-align:right'>{'—' if pd.isna(r[f'yield_{k}']) else '₹' + fnum(r[f'yield_{k}'])}</td></tr>"
        for s, k in mk.SPORT_KEY.items()
    )
    return ("<div style='font-weight:600;margin-top:6px'>Rival market by sport (≤4 km, Playo)</div>"
            "<table style='width:100%'><tr style='color:#888'><td></td><td style='text-align:right'>courts</td>"
            "<td style='text-align:right'>booked</td><td style='text-align:right'>₹/court-hr</td></tr>"
            f"{rows}</table>")


def venue_popup_html(v: pd.Series) -> str:
    quality = {"poi_name_match": "matched to named place", "locality": "locality centre (approx.)",
               "estimated": "hand estimate", "city_centroid": "city centre — location unknown",
               "verified_playo": "verified against PlayAll's Playo listing", "team_pin": "team pin (scrape master)"}
    courts = "—" if pd.isna(v.get("courts_total")) else str(int(v.courts_total))
    if pd.notna(v.get("turf_eq")):
        courts += f" ({v.turf_eq:.1f} turf-eq)"
    return (
        "<div style='font-family:sans-serif;font-size:12px;width:260px'>"
        f"<div style='font-size:13px;font-weight:700'>★ {v.venue_name}</div>"
        f"<div style='color:#666;margin-bottom:4px'>{v.city} · {v.locality}</div>"
        "<table style='width:100%'>"
        + _row("Format", f"{v.classification} ({int(v.n_sports)} sports)")
        + _row("Sports", str(v.sports).replace(";", ","))
        + _row("Courts", courts)
        + _row("Overlap strength", f"{v.strength:.2f}")
        + _row("Pin accuracy", quality.get(str(v.coord_quality), str(v.coord_quality)))
        + "</table>"
        f"<div style='margin-top:4px'><a href='{v.booking_url}' target='_blank'>Booking page ↗</a></div></div>"
    )


def city_tooltip_html(c: pd.Series, rlabel: str) -> str:
    top = c.top_hub if pd.isna(c.top_hub_score) else f"{c.top_hub} ({c.top_hub_score:.0f})"
    return (
        "<div style='font-family:sans-serif;font-size:12px;min-width:230px'>"
        f"<div style='font-size:14px;font-weight:700'>{c.city}</div>"
        f"<div style='color:#666;margin-bottom:4px'>{c.state} · {c.tier} · {rlabel}</div>"
        "<table>"
        + _row("Micro-markets", str(c.n_hubs))
        + _row("Σ catchment pop*", lakh(c.total_effective_pop))
        + _row(f"Σ addressable young ({YOUNG_BAND})*", lakh(c.total_addressable_young))
        + _row("Avg demand score", f"{fnum(c.avg_demand_score)} / 100")
        + _row("Top hub", top)
        + _row("High-priority hubs", str(c.high_priority_hubs))
        + _row("Rival courts*", fnum(c.competitor_courts))
        + "</table>"
        "<div style='color:#888;font-size:10px;margin-top:4px'>*gross — hub catchments overlap. "
        "Click marker, then use the drill-down button below the map.</div></div>"
    )


def add_legend(m: folium.Map, html_body: str) -> None:
    legend = (
        "<div style='position:fixed;bottom:24px;left:12px;z-index:9999;background:rgba(255,255,255,.92);"
        "padding:8px 11px;border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.25);"
        f"font-family:sans-serif;font-size:11.5px;line-height:1.55;color:#222'>{html_body}</div>"
    )
    m.get_root().html.add_child(folium.Element(legend))


def _swatch(color: str, opacity: float = 1.0, round_: bool = True) -> str:
    radius = "50%" if round_ else "2px"
    return (
        f"<span style='display:inline-block;width:11px;height:11px;margin-right:6px;vertical-align:-1px;"
        f"background:{color};opacity:{opacity};border-radius:{radius};border:1px solid #444'></span>"
    )


# ════════════════════════════════════════════════════════════════════════════
# 4. MAP BUILDERS
# ════════════════════════════════════════════════════════════════════════════

def rendition_geometry(p: dict) -> dict:
    """Map geometry for the selected rendition (circles, sibling-link radius, heatmap decay)."""
    cp, key = p["catch"], p["rendition"]
    walk_r = reach_km(cp["walk_min"], cp["walk_kmh"])
    drop_r = reach_km(cp["drop_min"], cp["drop_kmh"])
    walk_lam = mode_lambda_per_min(cp["walk_min"]) * CIRCUITY / cp["walk_kmh"] * 60
    drop_lam = mode_lambda_per_min(cp["drop_min"]) * CIRCUITY / cp["drop_kmh"] * 60
    walk_c = (walk_r, f"Walk-in ≤ {cp['walk_min']} min", 0.35)
    drop_c = (drop_r, f"Drop-off ≤ {cp['drop_min']} min", 0.18)

    if key == "rings":
        return dict(circles=[(b, f"{lbl} {a}–{b} km", op) for a, b, lbl, op in reversed(RINGS)],
                    link_km=4.0, lam_km=p["lam"], cutoff=6.5)
    if key == "walk":
        return dict(circles=[walk_c], link_km=walk_r, lam_km=walk_lam, cutoff=walk_r)
    if key == "dropoff":
        return dict(circles=[drop_c], link_km=drop_r, lam_km=drop_lam, cutoff=drop_r)
    if key == "metro":
        return dict(circles=[walk_c], link_km=walk_r, lam_km=walk_lam, cutoff=walk_r)
    return dict(circles=[drop_c, walk_c], link_km=drop_r, lam_km=drop_lam, cutoff=drop_r)  # blended


def make_base_map(location: list[float], zoom: int, basemap: str) -> folium.Map:
    """Folium map on a key-less basemap (base tiles + optional label overlay)."""
    cfg = BASEMAPS[basemap]
    m = folium.Map(location=location, zoom_start=zoom, tiles=None, control_scale=True,
                   max_zoom=cfg["max_zoom"])
    folium.TileLayer(cfg["tiles"], attr=cfg["attr"], name=basemap, max_zoom=cfg["max_zoom"]).add_to(m)
    if cfg["labels"]:
        folium.TileLayer(cfg["labels"], attr=cfg["attr"], name="Place labels", overlay=True,
                         control=False, max_zoom=cfg["max_zoom"]).add_to(m)
    return m


def add_venue_layer(m: folium.Map, venues: pd.DataFrame, p: dict, cluster: bool) -> None:
    """Pin every existing PlayAll venue; optionally draw its T50 influence circle."""
    if venues.empty or not p["show_venues"]:
        return
    fg = folium.FeatureGroup(name=f"Existing PlayAll venues ({len(venues)})")
    target = MarkerCluster(name="PlayAll venues", disable_clustering_at_zoom=10).add_to(fg) if cluster else fg
    t50_km = reach_km(p["overlap"]["t50"], p["catch"]["drop_kmh"])
    for v in venues.itertuples():
        if p["show_influence"] and not cluster:
            folium.Circle(
                location=[v.lat, v.lon], radius=t50_km * 1000, color=VENUE_COLOR, weight=1,
                opacity=0.6, dash_array="3 5", fill=False,
                tooltip=f"{v.venue_name} · half-effect reach ({p['overlap']['t50']} min ≈ {t50_km:.1f} km)",
            ).add_to(fg)
        folium.Marker(
            location=[v.lat, v.lon],
            icon=folium.Icon(color="black", icon_color="#ffd200", icon="star", prefix="fa"),
            tooltip=f"★ {v.venue_name} ({v.classification})",
            popup=folium.Popup(venue_popup_html(pd.Series(v._asdict())), max_width=280),
        ).add_to(target)
    fg.add_to(m)


# Rival venues coloured by weekday-evening booked share (sequential, light → dark)
RIVAL_BANDS = [(0.10, "#fdd0a2"), (0.40, "#f16913"), (1.01, "#7f2704")]
RIVAL_NO_DATA = "#bdbdbd"
RIVAL_BANDS_LEGEND = [("under 10%", "#fdd0a2"), ("10–40%", "#f16913"), ("40% or more", "#7f2704"),
                      ("not bookable / no slot data", RIVAL_NO_DATA)]
ISO_FILL = "#5b6c8f"
ISO_OPACITY = {5: 0.22, 10: 0.14, 15: 0.08}


def _rival_color(share: float) -> str:
    if pd.isna(share):
        return RIVAL_NO_DATA
    return next(c for hi, c in RIVAL_BANDS if share < hi)


def add_rival_layer(m: folium.Map, rv: pd.DataFrame) -> None:
    """One dot per rival venue: size = turf-equivalent courts, colour = Playo booked share."""
    rv = rv.assign(rate_txt=[f"{s} ₹{r:.0f}" if pd.notna(r) else None for s, r in zip(rv["sport_group"], rv["rate"])])
    g = rv.groupby("playo_venue_id")
    agg = g.agg(venue=("venue", "first"), area=("area", "first"), lat=("lat", "first"), lon=("lon", "first"),
                turf_eq=("turf_eq", "sum"), listed=("listed", "sum"), booked=("booked", "sum"))
    agg["sports"] = g["sport_group"].agg(lambda s: ", ".join(sorted(s)))
    agg["rates"] = g["rate_txt"].agg(lambda s: ", ".join(s.dropna()) or "no rate card scraped")
    agg["share"] = np.where(agg["listed"] > 0, agg["booked"] / agg["listed"].where(agg["listed"] > 0), np.nan)
    fg = folium.FeatureGroup(name=f"Rival venues · Playo ({len(agg)})")
    for r in agg.itertuples():
        share = "no Playo slot data" if pd.isna(r.share) else f"{r.share:.0%} of {r.listed:.0f} evening slots booked"
        folium.CircleMarker(
            location=[r.lat, r.lon], radius=3 + 2.2 * math.sqrt(max(r.turf_eq, 0.0)),
            color="#444", weight=0.8, fill=True, fill_color=_rival_color(r.share), fill_opacity=0.9,
            tooltip=(f"<b>{r.venue}</b> · {r.area}<br>{r.sports}<br>{r.rates}<br>{share}"),
        ).add_to(fg)
    fg.add_to(m)


# Leaflet.heat alpha-composites overlapping points (A = 1 − Π(1 − aᵢ)). On a
# regular grid ~HEAT_OVERLAP points cover each pixel at the city zoom, so each
# point's weight is pre-inverted to make the rendered colour track the true
# surface value instead of saturating to red everywhere.
HEAT_RADIUS_PX = 12
HEAT_BLUR_PX = 22
HEAT_OVERLAP = 2.0


def demand_surface(hubs: pd.DataFrame, lam: float, cutoff_km: float) -> list[list[float]]:
    """Continuous demand gradient: max_hubs (0.1 + 0.9·score/100) · exp(−λ·d), d ≤ cutoff."""
    hubs = hubs.dropna(subset=["demand_score"])
    if hubs.empty:
        return []
    step_km = 0.25 if cutoff_km < 2.0 else 0.4
    pad_km = cutoff_km + 0.5
    lat0 = float(hubs["lat"].mean())
    k_lat = 110.574
    k_lon = 111.320 * math.cos(math.radians(lat0))
    lats = np.arange(hubs["lat"].min() - pad_km / k_lat, hubs["lat"].max() + pad_km / k_lat, step_km / k_lat)
    lons = np.arange(hubs["lon"].min() - pad_km / k_lon, hubs["lon"].max() + pad_km / k_lon, step_km / k_lon)
    glat, glon = np.meshgrid(lats, lons, indexing="ij")

    dy = (glat[..., None] - hubs["lat"].to_numpy()) * k_lat
    dx = (glon[..., None] - hubs["lon"].to_numpy()) * k_lon
    d = np.hypot(dx, dy)
    score = 0.1 + 0.9 * hubs["demand_score"].to_numpy() / 100.0
    v = (score * np.exp(-lam * d) * (d <= cutoff_km)).max(axis=-1)
    v = np.clip(v, 0.0, 0.98)

    keep = v > 0.03
    a = 1.0 - (1.0 - v[keep]) ** (1.0 / HEAT_OVERLAP)   # per-point alpha (see note above)
    return np.column_stack([glat[keep], glon[keep], a.round(4)]).tolist()


def build_macro_map(cities: pd.DataFrame, hubs: pd.DataFrame, venues: pd.DataFrame, p: dict,
                    rlabel: str) -> folium.Map:
    m = make_base_map([float(cities["lat"].mean()), float(cities["lon"].mean())], 9, p["basemap"])
    pad = 0.15
    m.fit_bounds([[cities["lat"].min() - pad, cities["lon"].min() - pad],
                  [cities["lat"].max() + pad, cities["lon"].max() + pad]])

    valid = hubs.dropna(subset=["demand_score"])
    if p["show_heat"] and not valid.empty:
        n = valid.groupby("city")["hub_name"].transform("count")
        pts = [[r.lat, r.lon, s / 100.0 / k] for r, s, k in zip(valid.itertuples(), valid["demand_score"], n)]
        HeatMap(pts, name="Demand heatmap (hub scores)", radius=26, blur=34, min_opacity=0.1,
                gradient=HEAT_GRADIENT).add_to(m)

    cmap = LinearColormap(["#d73027", "#fee08b", "#1a9850"], vmin=30, vmax=80,
                          caption=f"Avg neighbourhood demand score · {rlabel}")
    max_eff = max(cities["total_effective_pop"].max(), 1.0)
    fg = folium.FeatureGroup(name="City demand markers")
    for c in cities.itertuples():
        radius = 6 + 17 * math.sqrt(max(c.total_effective_pop, 0.0) / max_eff)
        fill = REC_COLORS[NO_METRO] if pd.isna(c.avg_demand_score) else cmap(min(max(c.avg_demand_score, 30), 80))
        folium.CircleMarker(
            location=[c.lat, c.lon],
            radius=radius,
            color=TIER_COLORS.get(c.tier, "#444"),
            weight=2.5,
            dash_array=None if c.tier == "Tier 1" else "5 4",
            fill=True,
            fill_color=fill,
            fill_opacity=0.75,
            tooltip=folium.Tooltip(city_tooltip_html(pd.Series(c._asdict()), rlabel), sticky=True),
        ).add_to(fg)
        folium.Marker(
            location=[c.lat, c.lon],
            icon=folium.DivIcon(
                icon_size=(0, 0),
                html=(f"<div style='transform:translate({radius + 4:.0f}px,-9px);white-space:nowrap;"
                      "font:600 11.5px sans-serif;color:#222;text-shadow:0 0 3px #fff,0 0 3px #fff'>"
                      f"{c.city}</div>"),
            ),
        ).add_to(fg)
    fg.add_to(m)
    cmap.add_to(m)
    add_venue_layer(m, venues, p, cluster=True)

    add_legend(m, (
        f"<b>City markers</b> · {rlabel}<br>"
        "Size = Σ catchment pop<br>"
        "Fill = avg demand score (colour bar)<br>"
        f"<span style='color:{TIER_COLORS['Tier 1']}'>━━</span> Tier 1 / NCR &nbsp; "
        f"<span style='color:{TIER_COLORS['Tier 2']}'>╍╍</span> Tier 2"
        + ("<br>★ Existing PlayAll venue (clustered)" if p["show_venues"] else "")
    ))
    folium.LayerControl(collapsed=True).add_to(m)
    return m


def build_micro_map(hubs: pd.DataFrame, venues: pd.DataFrame, p: dict) -> folium.Map:
    geo = rendition_geometry(p)
    rlabel = RENDITIONS[p["rendition"]][0]
    center = [float(hubs["lat"].mean()), float(hubs["lon"].mean())]
    m = make_base_map(center, CITY_ZOOM, p["basemap"])
    pad = 0.02
    m.fit_bounds([[hubs["lat"].min() - pad, hubs["lon"].min() - pad],
                  [hubs["lat"].max() + pad, hubs["lon"].max() + pad]])

    # 1) Continuous demand surface (bottom layer)
    if p["show_heat"]:
        pts = demand_surface(hubs, geo["lam_km"], geo["cutoff"])
        if pts:
            HeatMap(pts, name="Continuous demand heatmap", radius=HEAT_RADIUS_PX, blur=HEAT_BLUR_PX,
                    min_opacity=0.05, max_zoom=CITY_ZOOM, gradient=HEAT_GRADIENT).add_to(m)

    # 2) Catchment reach circles — outermost first so inner circles sit on top
    if p["show_rings"]:
        rings_fg = folium.FeatureGroup(name=f"Catchment reach · {rlabel}")
        for r in hubs.itertuples():
            col = REC_COLORS[r.recommendation]
            for i, (radius_km, lbl, opacity) in enumerate(geo["circles"]):
                folium.Circle(
                    location=[r.lat, r.lon],
                    radius=radius_km * 1000,
                    color=col,
                    weight=1.2,
                    opacity=0.7,
                    dash_array="4 4" if i == 0 and len(geo["circles"]) > 1 else None,
                    fill=True,
                    fill_color=col,
                    fill_opacity=opacity,
                    tooltip=f"<b>{r.hub_name}</b> · {lbl} (≈ {radius_km:.1f} km straight-line)",
                ).add_to(rings_fg)
        rings_fg.add_to(m)

    # 3) Sibling overlap links between candidate neighbourhoods
    link_r = geo["link_km"]
    if p["show_links"] and len(hubs) > 1:
        links_fg = folium.FeatureGroup(name=f"Candidate overlap links (≤ {2 * link_r:.1f} km)")
        rows = list(hubs.itertuples())
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                d = float(haversine_km(a.lat, a.lon, b.lat, b.lon))
                if d <= 2 * link_r:
                    severe = d <= link_r
                    folium.PolyLine(
                        [[a.lat, a.lon], [b.lat, b.lon]],
                        color="#b10026" if severe else "#555",
                        weight=3 if severe else 1.5,
                        dash_array=None if severe else "6 5",
                        opacity=0.85,
                        tooltip=(f"{a.hub_name} ↔ {b.hub_name}: {d:.1f} km — "
                                 + ("each sits inside the other's catchment (high cannibalisation)"
                                    if severe else "catchments overlap")),
                    ).add_to(links_fg)
        links_fg.add_to(m)

    # 3b) Measured market: PlayAll isochrones and rival venues
    box = 0.12
    lat_lo, lat_hi = hubs["lat"].min() - box, hubs["lat"].max() + box
    lon_lo, lon_hi = hubs["lon"].min() - box, hubs["lon"].max() + box
    mkt = p.get("mkt")
    if p.get("show_iso") and mkt and mkt.get("iso"):
        feats = [f for f in mkt["iso"]["features"]
                 if lat_lo <= f["properties"]["site_lat"] <= lat_hi and lon_lo <= f["properties"]["site_lng"] <= lon_hi]
        feats.sort(key=lambda f: -f["properties"]["drive_minutes"])
        if feats:
            folium.GeoJson(
                {"type": "FeatureCollection", "features": feats},
                name="PlayAll drive-time isochrones (5/10/15 min)",
                style_function=lambda f: {"color": "#3a3a3a", "weight": 1, "fillColor": ISO_FILL,
                                          "fillOpacity": ISO_OPACITY.get(f["properties"]["drive_minutes"], 0.1)},
                tooltip=folium.GeoJsonTooltip(fields=["venue", "drive_minutes", "area_km2"],
                                              aliases=["Venue", "Drive (min)", "Area (km²)"]),
            ).add_to(m)
    if p.get("show_rivals") and mkt:
        rv = mkt["rivals"]
        rv = rv[rv["lat"].between(lat_lo, lat_hi) & rv["lon"].between(lon_lo, lon_hi)]
        if len(rv):
            add_rival_layer(m, rv)

    # 4) Existing PlayAll venues near this city (all venues still count in the model)
    if not venues.empty:
        near = venues[venues["lat"].between(hubs["lat"].min() - box, hubs["lat"].max() + box)
                      & venues["lon"].between(hubs["lon"].min() - box, hubs["lon"].max() + box)]
        add_venue_layer(m, near, p, cluster=False)

    # 5) Hub markers + labels (top)
    hubs_fg = folium.FeatureGroup(name="Candidate neighbourhoods")
    for r in hubs.itertuples():
        s = pd.Series(r._asdict())
        col = REC_COLORS[r.recommendation]
        folium.CircleMarker(
            location=[r.lat, r.lon],
            radius=8,
            color="#111",
            weight=1.5,
            fill=True,
            fill_color=col,
            fill_opacity=1.0,
            tooltip=folium.Tooltip(hub_tooltip_html(s, rlabel), sticky=True),
            popup=folium.Popup(hub_popup_html(s, p), max_width=330),
        ).add_to(hubs_fg)
        folium.Marker(
            location=[r.lat, r.lon],
            icon=folium.DivIcon(
                icon_size=(0, 0),
                html=("<div style='transform:translate(12px,-10px);white-space:nowrap;"
                      "font:600 12px sans-serif;color:#111;text-shadow:0 0 3px #fff,0 0 3px #fff,0 0 3px #fff'>"
                      f"{r.hub_name} <span style='color:{col}'>{fnum(r.demand_score)}</span></div>"),
            ),
            popup=folium.Popup(hub_popup_html(s, p), max_width=330),
        ).add_to(hubs_fg)
    hubs_fg.add_to(m)

    recs = [k for k in REC_COLORS if k != NO_METRO or (hubs["recommendation"] == NO_METRO).any()]
    add_legend(m, (
        f"<b>Neighbourhood score</b> · {rlabel}<br>"
        + "".join(f"{_swatch(REC_COLORS[k])}{k}<br>" for k in recs)
        + "<b>Catchment reach</b><br>"
        + "".join(f"{_swatch('#555', op, False)}{lbl} (≈ {rad:.1f} km)<br>" for rad, lbl, op in geo["circles"])
        + (f"<span style='color:#b10026'>━━</span> candidates ≤ {link_r:.1f} km apart<br>"
           f"<span style='color:#555'>╍╍</span> candidates ≤ {2 * link_r:.1f} km apart<br>" if p["show_links"] else "")
        + ("<b>Rival venues</b> · evening slots booked<br>"
           + "".join(f"{_swatch(c)}{lbl}<br>" for lbl, c in RIVAL_BANDS_LEGEND)
           if p.get("show_rivals") else "")
        + ("<b>★</b> Existing PlayAll venue"
           + (f"<br><span style='color:#111'>┄┄</span> venue half-effect reach ({p['overlap']['t50']} min)"
              if p["show_influence"] else "") if p["show_venues"] else "")
    ))
    folium.LayerControl(collapsed=True).add_to(m)
    return m


# ════════════════════════════════════════════════════════════════════════════
# 5. v2 UPGRADE HOOKS (not called by the MVP — free/open data sources)
# ════════════════════════════════════════════════════════════════════════════

def get_ors_isochrone(lat: float, lon: float, intervals: list[int] = [5, 10, 15]):  # noqa: B006
    """v2 — Replace circular reach with drive-time catchments (OpenRouteService / Valhalla).

    Free tier: sign up at https://openrouteservice.org for a key (2,000 req/day),
    or self-host ORS / Valhalla with an India OSM extract for unlimited, key-less use.

        import openrouteservice
        client = openrouteservice.Client(key=os.environ["ORS_API_KEY"])
        iso = client.isochrones(
            locations=[[lon, lat]],              # NOTE: ORS expects lon, lat
            profile="driving-car",
            range=[m * 60 for m in intervals],   # seconds
            range_type="time",
            attributes=["area", "total_pop"],
        )
        return iso

    The same travel-time engine replaces drive_min() for the PlayAll overlap model.
    """
    raise NotImplementedError("v2 hook — see docstring")


def extract_worldpop_zonal_stats(polygon, raster_path: str):
    """v2 — Real ring/isochrone populations from WorldPop 100 m rasters.

    Download (free): https://hub.worldpop.org → Population Counts → India →
    'ind_ppp_2020_UNadj_constrained.tif'. Age/sex rasters give the 14–30 share.

        from rasterstats import zonal_stats
        return zonal_stats(polygon, raster_path, stats=["sum"], nodata=-99999)[0]["sum"]
    """
    raise NotImplementedError("v2 hook — see docstring")


def generate_h3_demand_grid(city_polygon, resolution: int = 9):
    """v2 — Uber H3 hexagonal demand gradient (res 9 ≈ 0.11 km² per cell).

        import h3
        cells = h3.geo_to_cells(city_polygon.__geo_interface__, res=resolution)
        # per cell: pop, young share; per hub & mode: Σ pop · exp(−λ · t(hub, cell))
    """
    raise NotImplementedError("v2 hook — see docstring")


def fetch_osm_competitors(lat: float, lon: float, radius_m: int = 4000):
    """v2 (bonus) — Competitor courts from OpenStreetMap via Overpass (free).

        q = f'''[out:json][timeout:25];
        (nwr["leisure"="pitch"]["sport"~"soccer|badminton|pickleball|tennis|cricket"]
             (around:{radius_m},{lat},{lon});
         nwr["leisure"="sports_centre"](around:{radius_m},{lat},{lon}););
        out center;'''

    OSM coverage of private turfs in India is patchy — the pilot uses
    data/pilot/competitors.csv collected by the team instead.
    """
    raise NotImplementedError("v2 hook — see docstring")


# ════════════════════════════════════════════════════════════════════════════
# 6. STREAMLIT UI
# ════════════════════════════════════════════════════════════════════════════

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
.kpi-grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin:6px 0 14px;}
.kpi {border:1px solid rgba(128,128,128,.25); border-radius:10px; padding:12px 14px;
      background:rgba(128,128,128,.06);}
.kpi .lbl {font-size:12px; opacity:.7; text-transform:uppercase; letter-spacing:.04em;}
.kpi .val {font-size:24px; font-weight:700; line-height:1.25; margin-top:2px;
           white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.kpi .sub {font-size:12.5px; opacity:.75; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
</style>
"""


def kpi_cards(items: list[tuple[str, str, str]]) -> None:
    cards = "".join(
        f"<div class='kpi'><div class='lbl'>{lbl}</div><div class='val' title='{val}'>{val}</div>"
        f"<div class='sub' title='{sub}'>{sub}</div></div>"
        for lbl, val, sub in items
    )
    st.markdown(f"<div class='kpi-grid'>{cards}</div>", unsafe_allow_html=True)


def _drill_into(city: str) -> None:
    """Callback: jump from the macro view into a city's drill-down."""
    st.session_state["view_mode"] = MICRO
    st.session_state["city_select"] = city


def sidebar() -> dict:
    sb = st.sidebar
    mode = sb.radio("View Mode", [MACRO, MICRO], key="view_mode")
    include_non_pilot = sb.toggle("Include non-pilot Tier 2 cities", value=False, key="include_non_pilot",
                                  help="Pilot = Delhi NCR (Delhi, Gurugram, Noida, Greater Noida, Ghaziabad, "
                                       "Faridabad). Scores are benchmarked against whichever cities are loaded.")
    pop_source = sb.radio(
        "Neighbourhood population", ["measured", "hand"], horizontal=True, key="pop_source",
        index=0 if MEASURED_CSV.exists() else 1, disabled=not MEASURED_CSV.exists(),
        format_func=lambda k: {"measured": "Measured (WorldPop)", "hand": "Hand estimates"}[k],
        help="Measured: residents in the 0–2 / 2–4 / 4–6 km rings and the 14–30 share from WorldPop 2026 "
             "(young share is district-level). Hand: the original estimates, which use the old 12–20 band. "
             "Affluence stays hand-estimated.")
    base, source = load_data(include_non_pilot, _file_mtime(NEIGHBOURHOODS_CSV), pop_source,
                             _file_mtime(MEASURED_CSV))
    mkt_sig = mk.data_signature()
    mkt = load_market(mkt_sig)
    mkt_ok = mkt is not None

    sb.subheader("Catchment Definition")
    rendition = sb.radio("Score neighbourhoods by", RENDITION_KEYS, key="rendition",
                         format_func=lambda k: RENDITIONS[k][0])
    sb.caption(RENDITIONS[rendition][1] + " The *Compare catchments* tab shows all definitions side by side.")

    sb.subheader("Existing PlayAll Overlap")
    d_ov = DEFAULT_OVERLAP
    model = sb.selectbox("Decay algorithm", list(DECAY_MODELS), key="overlap_model",
                         index=list(DECAY_MODELS).index(d_ov["model"]), format_func=lambda k: DECAY_MODELS[k])
    method = sb.radio("Method", list(OVERLAP_METHODS), key="overlap_method", horizontal=True,
                      format_func=lambda k: OVERLAP_METHODS[k],
                      help="Overlap penalty: how strongly nearby venues already cover this spot. "
                           "Huff fair-share: share of this spot's catchment existing venues would win.")
    t50 = sb.slider("Half-effect drive time T50 (min)", 3, 30, d_ov["t50"], 1, key="overlap_t50",
                    help="Drive time at which an existing venue's pull drops to half.")
    alpha = sb.slider("Max score reduction (%)", 0, 100, d_ov["alpha"], 5, key="overlap_alpha",
                      help="A neighbourhood fully covered by existing venues loses this % of its score.")
    strength_src = sb.radio(
        "Venue strength from", ["inventory", "class"], horizontal=True, key="strength_src",
        index=0 if mkt_ok else 1, disabled=not mkt_ok,
        format_func=lambda k: {"inventory": "Court inventory", "class": "Format class"}[k],
        help="Court inventory: √(turf-equivalent courts ÷ 4), clipped to 0.3–1.0, from the scraped site master. "
             "Format class: multi-sport 1.0, focused 0.7, single-sport 0.4.")
    with sb.expander("Curve shape (logistic / power)"):
        k = st.slider("Logistic steepness k (per min)", 0.1, 1.5, d_ov["k"], 0.05)
        beta = st.slider("Power exponent β", 1.0, 4.0, d_ov["beta"], 0.25)

    sb.subheader("Filters")
    tier = sb.radio("Tier", ["Both", "Tier 1", "Tier 2"], horizontal=True, key="tier",
                    disabled=not include_non_pilot)
    tier_df = base if tier == "Both" else base[base["tier"] == tier]
    states = sb.multiselect("State", sorted(tier_df["state"].unique()), key="states",
                            placeholder="All states")
    scope_df = tier_df if not states else tier_df[tier_df["state"].isin(states)]

    city = None
    if mode == MICRO:
        cities = sorted(scope_df["city"].unique())
        if cities:
            if st.session_state.get("city_select") not in cities:
                st.session_state["city_select"] = cities[0]
            city = sb.selectbox("City", cities, key="city_select")

    sb.subheader("Visual Layers")
    basemap = sb.selectbox("Basemap", list(BASEMAPS), index=list(BASEMAPS).index(DEFAULT_BASEMAP))
    show_venues = sb.toggle("Existing PlayAll venues (★ pins)", value=True)
    show_influence = sb.toggle("Venue half-effect circles", value=True, disabled=(mode == MACRO or not show_venues))
    show_rings = sb.toggle("Catchment Reach Circles", value=True, disabled=(mode == MACRO),
                           help="Drill-down only — circles are sub-pixel at national zoom.")
    show_heat = sb.toggle("Continuous Demand HeatMap", value=True)
    show_links = sb.toggle("Candidate Overlap Links", value=False, disabled=(mode == MACRO),
                           help="Lines between candidate neighbourhoods whose catchments overlap.")
    show_rivals = sb.toggle("Rival venues (Playo)", value=False, disabled=(mode == MACRO or not mkt_ok),
                            help="Every rival venue found within 5 km of a PlayAll site, coloured by its "
                                 "weekday-evening booking rate on Playo.")
    show_iso = sb.toggle("PlayAll drive-time isochrones", value=False, disabled=(mode == MACRO or not mkt_ok),
                         help="5 / 10 / 15-min drive areas around each venue (Valhalla, free-flow).")

    sb.subheader("Market Data")
    use_measured = sb.toggle(
        "Use measured market data (Playo scrape)", value=mkt_ok, disabled=not mkt_ok, key="use_measured",
        help="On: competitor supply = rival turf-equivalent courts within 4 km and peak rate = median rival turf "
             "₹/hr, both from data/pilot/scraped_data. Off: the hand-estimated competitor_courts and "
             "avg_peak_rate_inr.")
    if not mkt_ok:
        sb.caption("No scrape found in data/pilot/scraped_data — using hand estimates.")

    sb.subheader("Model Weights")
    wp = sb.slider(f"Young population ({YOUNG_BAND}) in catchment", 0, 100, DEFAULT_WEIGHTS[0], 5)
    wa = sb.slider("Affluence", 0, 100, DEFAULT_WEIGHTS[1], 5)
    wg = sb.slider("Supply Gap", 0, 100, DEFAULT_WEIGHTS[2], 5)
    wh = sb.slider("Revealed demand (rival booking rate)", 0, 100, DEFAULT_WEIGHTS[3], 5,
                   disabled=not use_measured,
                   help="Share of rival weekday-evening (6–10 pm) Playo slots already booked within 4 km, pulled "
                        "toward the city average where few slots were observed. High = demand outruns supply.")
    if not use_measured:
        wh = 0
    total = wp + wa + wg + wh
    if total == 0:
        sb.error("All weights are 0 — using equal weights.")
        wp = wa = wg = 1
        wh = 1 if use_measured else 0
        total = wp + wa + wg + wh
    sb.caption(f"Normalised → Young pop **{wp / total:.0%}** · Affluence **{wa / total:.0%}** · "
               f"Supply gap **{wg / total:.0%}**" + (f" · Revealed demand **{wh / total:.0%}**" if use_measured else ""))

    sb.subheader("Catchment Parameters")
    d = DEFAULT_CATCH
    with sb.expander("Walk-in", expanded=(rendition == "walk")):
        walk_min = st.slider("Max walk (min)", 5, 30, d["walk_min"], 1)
        walk_kmh = st.slider("Walking speed (km/h)", 3.0, 6.0, d["walk_kmh"], 0.1)
        st.caption(f"Reach ≈ {reach_km(walk_min, walk_kmh):.2f} km straight-line")
    with sb.expander("Parent drop-off", expanded=(rendition == "dropoff")):
        drop_min = st.slider("Max drive (min)", 5, 30, d["drop_min"], 1)
        drop_kmh = st.slider("Evening-peak road speed (km/h)", 8, 35, d["drop_kmh"], 1,
                             help="Also converts distance to drive time in the PlayAll overlap model.")
        st.caption(f"Reach ≈ {reach_km(drop_min, drop_kmh):.1f} km straight-line"
                   + (" — beyond 6 km the 4–6 km density is extrapolated."
                      if reach_km(drop_min, drop_kmh) > 6 else ""))
        iso_sum = mk.iso_reach_summary(mkt["iso"]) if mkt_ok else pd.DataFrame()
        if not iso_sum.empty:
            st.caption("Measured: the median Valhalla isochrone around PlayAll venues covers "
                       + ", ".join(f"{r.median_area_km2:.1f} km² in {int(t)} min"
                                   for t, r in iso_sum.iterrows())
                       + f" (free-flow). {drop_kmh} km/h here gives "
                       f"{math.pi * reach_km(drop_min, drop_kmh) ** 2:.1f} km² in {drop_min} min.")
    with sb.expander("Metro + walk", expanded=(rendition == "metro")):
        metro_min = st.slider("Max door-to-door (min)", 10, 45, d["metro_min"], 1)
        metro_access_max = st.slider("Max walk to station (min)", 3, 20, d["metro_access_max"], 1)
        st.caption(f"Assumes {METRO_WAIT_MIN:.0f} min wait, {METRO_MIN_PER_STATION} min per station, "
                   f"{METRO_EGRESS_MIN:.0f} min walk at the far end, {METRO_STATION_RADIUS_KM} km "
                   "station catchment.")
    with sb.expander("Blended mix", expanded=(rendition == "blended")):
        bw = st.slider("Walk-in weight", 0, 100, d["blend"][0], 5)
        bd = st.slider("Drop-off weight", 0, 100, d["blend"][1], 5)
        bm = st.slider("Metro weight", 0, 100, d["blend"][2], 5)
        if bw + bd + bm == 0:
            st.error("All blend weights are 0 — using equal weights.")
            bw = bd = bm = 1
    with sb.expander("Distance rings (original)", expanded=(rendition == "rings")):
        d1 = st.slider("Primary 0–2 km", 0.0, 1.0, DEFAULT_DECAY[0], 0.05)
        d2 = st.slider("Secondary 2–4 km", 0.0, 1.0, DEFAULT_DECAY[1], 0.05)
        d3 = st.slider("Tertiary 4–6 km", 0.0, 1.0, DEFAULT_DECAY[2], 0.05)
        if not (d1 >= d2 >= d3):
            st.warning("Decay weights usually fall with distance (primary ≥ secondary ≥ tertiary).")
        lam = fit_lambda((d1, d2, d3))
        st.caption(f"Equivalent continuous decay: w(d) = e^(−{lam:.3f}·d)")

    sb.caption(f"Neighbourhood data: {source}")

    catch = dict(walk_min=walk_min, walk_kmh=walk_kmh, drop_min=drop_min, drop_kmh=drop_kmh,
                 metro_min=metro_min, metro_access_max=metro_access_max, blend=(bw, bd, bm))
    overlap = dict(model=model, method=method, t50=t50, alpha=alpha, k=k, beta=beta, strength_src=strength_src)
    return dict(base=base, source=source, include_non_pilot=include_non_pilot, mode=mode, rendition=rendition,
                tier=tier, states=states, city=city, basemap=basemap, show_venues=show_venues,
                show_influence=show_influence, show_rings=show_rings, show_heat=show_heat, show_links=show_links,
                show_rivals=show_rivals and mkt_ok, show_iso=show_iso and mkt_ok,
                mkt=mkt, mkt_sig=mkt_sig, use_measured=use_measured and mkt_ok,
                weights=(wp, wa, wg, wh), decay=(d1, d2, d3), lam=lam, catch=catch, overlap=overlap)


TABLE_COLUMNS = [
    "city_rank", "national_rank", "city", "tier", "hub_name", "demand_score", "recommendation", "base_score",
    "overlap_index", "nearest_venue", "nearest_venue_min", "effective_pop", "reach_pop", "young_share_pct",
    "addressable_young", "affluence_index", "courts_used", "young_per_court", "supply_gap_score",
    "booked_share", "rate_used", "market_src", "metro_walk_min",
]
EXPORT_BASE_COLUMNS = [
    "city", "state", "tier", "hub_name", "lat", "lon",
    "pop_0_2km", "pop_2_4km", "pop_4_6km", "young_share_pct", "affluence_index",
    "competitor_courts", "avg_peak_rate_inr", "courts_used", "rate_used", "market_src",
    "metro_walk_min", "metro_dirs",
    "nearest_venue", "nearest_venue_min", "venues_within_t50", "overlap_index",
]
MARKET_EXPORT_COLUMNS = [
    "market_coverage", "rival_venues", "rival_turf_eq_measured", "rival_turf_eq", "rival_slots_listed",
    "booked_share", "turf_rate", "turf_rate_n",
]


def render_hub_table(view: pd.DataFrame, p: dict, scope_label: str) -> None:
    table = view.sort_values(["city", "demand_score"], ascending=[True, False], na_position="last")[TABLE_COLUMNS]
    table = table.reset_index(drop=True)
    table["recommendation"] = table["recommendation"].map(lambda r: f"{REC_ICONS[r]} {r}")
    table["overlap_index"] = table["overlap_index"] * 100
    table["booked_share"] = table["booked_share"] * 100
    ov = p["overlap"]
    st.caption(f"Scored by **{RENDITIONS[p['rendition']][0]}** catchment, then reduced for existing PlayAll venues "
               f"(**{DECAY_MODELS[ov['model']]}**, {OVERLAP_METHODS[ov['method']].lower()}, T50 {ov['t50']} min, "
               f"max −{ov['alpha']}%). Sorted by city, then score.")
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=min(38 + 35 * len(table), 560),
        column_config={
            "city_rank": st.column_config.NumberColumn("City rank", format="#%d", width="small"),
            "national_rank": st.column_config.NumberColumn("Overall rank", format="#%d", width="small"),
            "city": "City",
            "tier": "Tier",
            "hub_name": "Neighbourhood",
            "demand_score": st.column_config.ProgressColumn("Demand score", min_value=0, max_value=100,
                                                            format="%.0f"),
            "recommendation": "Recommendation",
            "base_score": st.column_config.NumberColumn("Before overlap", format="%.0f"),
            "overlap_index": st.column_config.NumberColumn("PlayAll overlap %", format="%.0f%%"),
            "nearest_venue": "Nearest PlayAll venue",
            "nearest_venue_min": st.column_config.NumberColumn("Drive (min)", format="%.0f"),
            "effective_pop": st.column_config.NumberColumn("Catchment pop (decay-wtd)", format="localized"),
            "reach_pop": st.column_config.NumberColumn("People within reach", format="localized"),
            "young_share_pct": st.column_config.NumberColumn(f"Young {YOUNG_BAND} %", format="%.1f"),
            "addressable_young": st.column_config.NumberColumn(f"Addressable {YOUNG_BAND}", format="localized"),
            "affluence_index": st.column_config.NumberColumn("Affluence", format="%.1f"),
            "courts_used": st.column_config.NumberColumn(
                "Rival courts" + (" (turf-eq)" if p["use_measured"] else ""), format="%.0f",
                help="Measured: rival courts within 4 km from Playo, weighted by peak ₹/hr relative to a turf "
                     "(badminton ≈ 0.3, pickleball ≈ 0.5). Hand: competitor_courts."),
            "young_per_court": st.column_config.NumberColumn("Young / court", format="localized"),
            "supply_gap_score": st.column_config.NumberColumn("Supply gap", format="%.0f"),
            "booked_share": st.column_config.NumberColumn(
                "Rival booked %", format="%.0f%%",
                help="Weekday 6–10 pm Playo slots already booked at rival venues within 4 km (4 sampled dates), "
                     "pulled toward the city average where few slots were seen."),
            "rate_used": st.column_config.NumberColumn("Turf peak ₹/hr", format="₹%d"),
            "market_src": st.column_config.TextColumn(
                "Market data", help="measured ≥ 90% of the 4 km disc inside the scrape footprint · partly measured "
                                    "30–90% (rest filled with the city density) · city average < 30%."),
            "metro_walk_min": st.column_config.NumberColumn("Metro walk (min)", format="%.0f"),
        },
    )
    thin = view[view["market_src"].isin(["city average", "no scrape in city"])]
    if p["use_measured"] and len(thin):
        st.caption("⚠️ Little or no scraped market data around: " + ", ".join(thin["hub_name"])
                   + ". Their rival supply is a city average. Extend the scrape there before relying on them.")

    export = view.sort_values("demand_score", ascending=False, na_position="last")[EXPORT_BASE_COLUMNS].copy()
    src = view.loc[export.index]
    for c in MARKET_EXPORT_COLUMNS + [f"{m}_{k}" for k in mk.SPORT_KEY.values()
                                      for m in ("courts", "booked", "rate", "yield")]:
        if c in src.columns:
            export[c] = src[c].round(3)
    for fam in DECAY_FAMILIES:
        export[f"overlap_{fam}"] = src[f"ov_{fam}"].round(3)
    for k in RENDITION_KEYS:
        export[f"{k}_catchment_pop"] = src[f"{k}_catch"].round(0)
        export[f"{k}_people_within_reach"] = src[f"{k}_reach_pop"].round(0)
        export[f"{k}_addressable_young"] = src[f"{k}_young"].round(0)
        export[f"{k}_score_before_overlap"] = src[f"{k}_base"]
        export[f"{k}_score"] = src[f"{k}_score"]
        export[f"{k}_recommendation"] = src[f"{k}_rec"]
        export[f"{k}_city_rank"] = src[f"{k}_cityrank"]
    cp = p["catch"]
    d1, d2, d3 = p["decay"]
    wp, wa, wg, wh = p["weights"]
    t = wp + wa + wg + wh
    export["model_params"] = (
        f"young={YOUNG_BAND}; weights pop={wp / t:.2f} aff={wa / t:.2f} gap={wg / t:.2f} demand={wh / t:.2f}; "
        f"market={'measured' if p['use_measured'] else 'hand'}; venue_strength={ov['strength_src']}; "
        f"walk={cp['walk_min']}min@{cp['walk_kmh']}kmh; drop={cp['drop_min']}min@{cp['drop_kmh']}kmh; "
        f"metro={cp['metro_min']}min,access<={cp['metro_access_max']}min; blend={cp['blend']}; "
        f"rings={d1:.2f}/{d2:.2f}/{d3:.2f}; overlap={ov['model']}/{ov['method']},T50={ov['t50']}min,"
        f"alpha={ov['alpha']}%,k={ov['k']},beta={ov['beta']}"
    )
    st.download_button(
        "⬇️ Download CSV (all catchment definitions and overlap models)",
        data=export.to_csv(index=False).encode("utf-8"),
        file_name=f"playall_demand_{scope_label}.csv",
        mime="text/csv",
    )


def render_compare(view: pd.DataFrame, p: dict) -> None:
    """Side-by-side scores for every catchment rendition (after the selected overlap model)."""
    metric = st.radio("Show", ["Demand score", "Rank within city", "Overall rank", "People within reach"],
                      horizontal=True, key="compare_metric")
    suffix = {"Demand score": "score", "Rank within city": "cityrank", "Overall rank": "nat",
              "People within reach": "reach_pop"}[metric]

    sel = p["rendition"]
    t = view.sort_values(["city", f"{sel}_score"], ascending=[True, False], na_position="last")
    out = t[["city", "hub_name"]].copy()
    for k in RENDITION_KEYS:
        out[k] = t[f"{k}_{suffix}"]

    ranks = t[[f"{k}_cityrank" for k in RENDITION_KEYS]].astype(float)
    ranks.columns = RENDITION_KEYS
    best = ranks.min(axis=1)
    out["best_under"] = [
        ", ".join(RENDITIONS[k][0] for k in RENDITION_KEYS if row[k] == b)
        for (_, row), b in zip(ranks.iterrows(), best)
    ]
    out["city_rank_range"] = [f"#{int(lo)} – #{int(hi)}" if lo != hi else f"#{int(lo)} (stable)"
                              for lo, hi in zip(ranks.min(axis=1), ranks.max(axis=1))]

    if suffix == "score":
        col_cfg = {k: st.column_config.ProgressColumn(RENDITIONS[k][0], min_value=0, max_value=100, format="%.0f")
                   for k in RENDITION_KEYS}
    elif suffix in ("cityrank", "nat"):
        col_cfg = {k: st.column_config.NumberColumn(RENDITIONS[k][0], format="#%d") for k in RENDITION_KEYS}
    else:
        col_cfg = {k: st.column_config.NumberColumn(RENDITIONS[k][0], format="localized") for k in RENDITION_KEYS}
    col_cfg.update({
        "city": "City",
        "hub_name": "Neighbourhood",
        "best_under": "Ranks best (in city) under",
        "city_rank_range": "City-rank range",
    })

    st.caption(f"Sorted by city, then by the selected definition (**{RENDITIONS[sel][0]}**). All scores include "
               "the selected PlayAll-overlap reduction. Metro + walk is blank for neighbourhoods with no station "
               "in walking range.")
    st.dataframe(out, hide_index=True, width="stretch", height=min(38 + 35 * len(out), 620),
                 column_config=col_cfg)

    stable = (ranks.max(axis=1) == ranks.min(axis=1)).sum()
    st.caption(f"{stable} of {len(ranks)} neighbourhoods keep the same city rank under every definition.")


def _is_dark_theme() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def decay_curve_chart(ov: dict) -> None:
    """Line chart of the six decay families on a shared T50, with hover crosshair."""
    t = np.round(np.arange(0.0, 45.01, 0.5), 2)
    labels = [DECAY_MODELS[f] for f in DECAY_FAMILIES]
    rows = [{"t": float(x), "model": DECAY_MODELS[f], "w": float(w)}
            for f in DECAY_FAMILIES for x, w in zip(t, decay_fn(f, t, ov))]
    df = pd.DataFrame(rows)
    colors = CURVE_COLORS_DARK if _is_dark_theme() else CURVE_COLORS_LIGHT
    sel_label = DECAY_MODELS.get(ov["model"], "")

    color = alt.Color("model:N", scale=alt.Scale(domain=labels, range=colors),
                      legend=alt.Legend(orient="top", title=None, columns=3, symbolType="stroke"))
    x = alt.X("t:Q", title="Evening-peak drive time from an existing venue (min)",
              axis=alt.Axis(grid=False, tickCount=9))
    y = alt.Y("w:Q", title="Venue influence f(t)", scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format="%", tickCount=5, gridOpacity=0.35))
    base = alt.Chart(df).encode(x=x, y=y, color=color)
    lines = base.mark_line(strokeCap="round").encode(
        strokeWidth=alt.condition(alt.datum.model == sel_label, alt.value(3.5), alt.value(2)))
    hover = alt.selection_point(nearest=True, on="pointerover", fields=["t"], empty=False, clear="pointerout")
    catcher = alt.Chart(df).mark_rule(opacity=0, strokeWidth=12).encode(x="t:Q").add_params(hover)
    rule = alt.Chart(df).mark_rule(color="gray", strokeWidth=1).encode(x="t:Q").transform_filter(hover)
    points = base.mark_point(filled=True, size=70, stroke="white", strokeWidth=1.5).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("model:N", title="Algorithm"), alt.Tooltip("t:Q", title="Drive (min)"),
                 alt.Tooltip("w:Q", title="Influence", format=".0%")],
    )
    t50_rule = alt.Chart(pd.DataFrame({"t": [float(ov["t50"])], "lbl": [f"T50 = {ov['t50']} min"]})).mark_rule(
        strokeDash=[4, 4], color="gray").encode(x="t:Q")
    t50_text = alt.Chart(pd.DataFrame({"t": [float(ov["t50"])], "lbl": [f"T50 = {ov['t50']} min"]})).mark_text(
        align="left", dx=4, dy=-6, color="gray").encode(x="t:Q", y=alt.value(8), text="lbl:N")
    chart = (lines + catcher + rule + points + t50_rule + t50_text).properties(height=300)
    st.altair_chart(chart, width="stretch")

    with st.expander("Curve values (table view)"):
        pts = [0, 5, 10, 15, 20, 30, 45]
        tbl = pd.DataFrame({f"{m} min": decay_fn(f, np.array([float(m)]), ov)[0] * 100 for m in pts}
                           for f in DECAY_FAMILIES)
        tbl.insert(0, "Algorithm", labels)
        st.dataframe(tbl, hide_index=True, width="stretch",
                     column_config={f"{m} min": st.column_config.NumberColumn(f"{m} min", format="%.0f%%")
                                    for m in pts})


def render_overlap(view: pd.DataFrame, venues: pd.DataFrame, p: dict) -> None:
    """Compare the six decay algorithms for the selected catchment definition."""
    ov = p["overlap"]
    sel = p["rendition"]
    alpha = ov["alpha"] / 100.0
    st.markdown(
        f"Each existing PlayAll venue pulls demand from nearby neighbourhoods. All six algorithms share the same "
        f"half-effect time **T50 = {ov['t50']} min**; they differ in how fast the pull fades. Venue strength: "
        + ("√(turf-equivalent courts ÷ 4), clipped to 0.3–1.0, from the scraped court inventory. "
           if ov["strength_src"] == "inventory" else "multi-sport 1.0, focused (2 sports) 0.7, single-sport 0.4. ")
        +
        f"Method: **{OVERLAP_METHODS[ov['method']]}**. Score after overlap = score × (1 − {alpha:.2f} × overlap)."
    )
    decay_curve_chart(ov)

    t = view.sort_values(["city", f"{sel}_base"], ascending=[True, False])
    out = t[["city", "hub_name", f"{sel}_base"]].rename(columns={f"{sel}_base": "base"}).copy()
    for fam in DECAY_FAMILIES:
        out[fam] = (t[f"{sel}_base"] * (1.0 - alpha * t[f"ov_{fam}"])).round(1)
    out["nearest_venue"] = t["nearest_venue"]
    out["nearest_venue_min"] = t["nearest_venue_min"]
    out["venues_within_t50"] = t["venues_within_t50"]

    spread = out[DECAY_FAMILIES].max(axis=1) - out[DECAY_FAMILIES].min(axis=1)
    out["spread"] = spread
    col_cfg = {fam: st.column_config.ProgressColumn(DECAY_MODELS[fam], min_value=0, max_value=100, format="%.0f")
               for fam in DECAY_FAMILIES}
    col_cfg.update({
        "city": "City",
        "hub_name": "Neighbourhood",
        "base": st.column_config.NumberColumn("No overlap", format="%.0f"),
        "nearest_venue": "Nearest PlayAll venue",
        "nearest_venue_min": st.column_config.NumberColumn("Drive (min)", format="%.0f"),
        "venues_within_t50": st.column_config.NumberColumn(f"Venues ≤ {ov['t50']} min", format="%d"),
        "spread": st.column_config.NumberColumn("Spread", format="%.0f",
                                                help="Max − min score across algorithms: how much the choice "
                                                     "of algorithm matters for this neighbourhood."),
    })
    st.caption(f"Scores for **{RENDITIONS[sel][0]}** under each algorithm. A large *spread* means the algorithm "
               "choice decides this neighbourhood; calibrate with booking data before trusting it.")
    st.dataframe(out, hide_index=True, width="stretch", height=min(38 + 35 * len(out), 620), column_config=col_cfg)

    if not venues.empty:
        missing = venues[venues["coord_quality"].isin(["city_centroid", "estimated"])]
        if len(missing):
            st.caption("⚠️ Approximate venue pins (fix lat/lon in `data/pilot/playall_venues.csv`): "
                       + ", ".join(f"{r.venue_name} ({r.coord_quality})" for r in missing.itertuples()))


def render_sport_mix(view: pd.DataFrame, p: dict) -> None:
    """Sports Mix Decision Engine (IRR input) + rival yield by sport."""
    import sports_mix as smx

    st.subheader("Sports Mix Decision Engine (Site Recommendation)")
    st.caption(
        "Hierarchy: **1. Badminton** (FAR + ≥4 courts) → **2. Box Cricket / Futsal Turfs** (rectangular ground) → "
        "**3. Pickleball** (multi-sport add-on only, ideally on existing basketball courts). "
        "Principle: high local competition validates demand."
    )
    c1, c2, c3, c4 = st.columns(4)
    area = c1.number_input("Usable area (sq.ft)", min_value=2000, max_value=100000, value=14000, step=1000, key="smx_area")
    host = c2.selectbox("Host type", ["standalone", "school", "college", "mall"], key="smx_host")
    cities = sorted(view["city"].dropna().unique().tolist()) or ["Delhi"]
    city = c3.selectbox("City", cities, key="smx_city")
    far_ok = c4.checkbox("Construction / FAR permitted", value=(host == "standalone"), key="smx_far")
    c5, c6, c7, c8 = st.columns(4)
    rect_ok = c5.checkbox("Rectangular ground", value=True, key="smx_rect")
    has_bb = c6.checkbox("Existing basketball court", value=(host in ("school", "college")), key="smx_bb")
    multi_ok = c7.checkbox("Balance multi-sport mix", value=True, key="smx_multi")
    rivals_5km = c8.number_input("Rival venues (5 km)", min_value=0, max_value=100, value=12, step=1, key="smx_riv")

    rec = smx.recommend_sports_mix(
        smx.SiteConstraints(
            usable_area_sqft=float(area), construction_permitted=far_ok, is_rectangular=rect_ok,
            has_existing_basketball_court=has_bb, host_type=host, target_multi_sport=multi_ok,
        ),
        smx.LocalMarketSignals(city=city, rival_venues_5km=int(rivals_5km)),
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recommended Surfaces", rec.total_surfaces)
    m2.metric("Space Used", f"{rec.sqft_used:,} / {area:,} sq.ft")
    m3.metric("Demand Signal", rec.demand_signal_tier)
    m4.metric("Est. Prime Rate-Card", f"₹{rec.irr_inputs['est_prime_ratecard_inr_month'] / 1e5:.2f}L / mo")
    if rec.allocations:
        st.dataframe(
            pd.DataFrame([a.__dict__ for a in rec.allocations])[
                ["sport", "courts", "role", "capex_tier", "est_rate_inr_hr", "sqft_allocated", "rationale"]
            ],
            hide_index=True, width="stretch",
            column_config={
                "sport": "Sport", "courts": "Courts / Turfs", "role": "Role",
                "capex_tier": "CapEx", "est_rate_inr_hr": st.column_config.NumberColumn("Est. ₹/hr", format="₹%d"),
                "sqft_allocated": st.column_config.NumberColumn("Area (sq.ft)", format="%d"),
                "rationale": "Rationale",
            },
        )
    for w in rec.warnings:
        st.warning(w)
    with st.expander("Decision log & IRR engine inputs", expanded=False):
        for line in rec.constraints_log:
            st.markdown(f"- {line}")
        st.json(rec.irr_inputs)
    st.divider()

    mkt = p.get("mkt")
    if not mkt or "yield_box_cricket" not in view.columns:
        st.info("Needs the scraped market data in data/pilot/scraped_data.")
        return
    rv = mkt["rivals"][mkt["rivals"]["city"].isin(view["city"].unique())]
    st.markdown(
        "**Rival yield** = median weekday peak rate × share of weekday 6–10 pm Playo slots already booked, i.e. "
        "₹ a rival court earns per evening hour *through Playo*. Venues also take walk-in and phone bookings, so "
        "absolute values understate real occupancy; compare sports and areas, not absolute ₹.")
    rows = []
    for s in mk.SPORTS:
        d = rv[rv["sport_group"] == s]
        share = d["booked"].sum() / d["listed"].sum() if d["listed"].sum() > 0 else np.nan
        rate = d["rate"].median()
        y = rate * share if pd.notna(rate) and pd.notna(share) else np.nan
        rows.append(dict(sport=s, rival_venues=d["playo_venue_id"].nunique(), priced=int(d["rate"].notna().sum()),
                         slots=d["listed"].sum(), rate=rate, booked=share * 100 if pd.notna(share) else np.nan,
                         yield_hr=y, footprint=mk.SPORT_FOOTPRINT_SQM[s],
                         yield_100sqm=y / mk.SPORT_FOOTPRINT_SQM[s] * 100 if pd.notna(y) else np.nan))
    summ = pd.DataFrame(rows).sort_values("yield_hr", ascending=False, na_position="last")
    ymax = float(np.nanmax([summ["yield_hr"].max(), 1.0]))
    smax = float(np.nanmax([summ["yield_100sqm"].max(), 1.0]))
    st.dataframe(summ, hide_index=True, width="stretch", column_config={
        "sport": "Sport",
        "rival_venues": st.column_config.NumberColumn("Rival venues", format="%d"),
        "priced": st.column_config.NumberColumn("With rate card", format="%d"),
        "slots": st.column_config.NumberColumn("Evening slots seen", format="%d"),
        "rate": st.column_config.NumberColumn("Median peak ₹/hr", format="₹%d"),
        "booked": st.column_config.NumberColumn("Booked", format="%.0f%%"),
        "yield_hr": st.column_config.ProgressColumn("₹ / court-hour", min_value=0, max_value=ymax, format="₹%.0f"),
        "footprint": st.column_config.NumberColumn("Footprint m²", format="%d"),
        "yield_100sqm": st.column_config.ProgressColumn("₹ / 100 m²-hour", min_value=0, max_value=smax,
                                                        format="₹%.0f"),
    })
    st.caption(f"Rivals within 5 km of the PlayAll sites in {', '.join(sorted(view['city'].unique()))}. "
               "Slots are from 4 sampled dates. Footprints include run-off (PILOT_PLAN.md §4); badminton and "
               "table tennis need a covered hall.")

    st.markdown("**By neighbourhood:** rival ₹ per court-hour within 4 km (pulled toward the city figure where "
                "few slots were seen)")
    keys = mk.SPORT_KEY
    t = view.sort_values(["city", "demand_score"], ascending=[True, False], na_position="last")
    out = t[["city", "hub_name", "demand_score", "market_src"]].copy()
    for s, k in keys.items():
        out[k] = t[f"yield_{k}"]
    per_m2 = pd.DataFrame({s: t[f"yield_{k}"] / mk.SPORT_FOOTPRINT_SQM[s] for s, k in keys.items()})
    out["best_per_court"] = t[[f"yield_{k}" for k in keys.values()]].idxmax(axis=1, skipna=True).map(
        {f"yield_{k}": s for s, k in keys.items()})
    out["best_per_m2"] = per_m2.idxmax(axis=1, skipna=True)
    vmax = float(np.nanmax([out[list(keys.values())].max().max(), 1.0]))
    cfg = {k: st.column_config.ProgressColumn(s, min_value=0, max_value=vmax, format="₹%.0f") for s, k in keys.items()}
    cfg.update({"city": "City", "hub_name": "Neighbourhood",
                "demand_score": st.column_config.NumberColumn("Demand score", format="%.0f"),
                "market_src": "Market data", "best_per_court": "Best ₹ / court",
                "best_per_m2": "Best ₹ / m²"})
    st.dataframe(out, hide_index=True, width="stretch", height=min(38 + 35 * len(out), 620), column_config=cfg)


def render_venues(venues: pd.DataFrame, p: dict) -> None:
    """Benchmark of the existing PlayAll venues' catchments: the future calibration set."""
    mkt = p.get("mkt")
    if not mkt:
        st.info("Needs the scraped market data in data/pilot/scraped_data.")
        return
    s = mkt["sites"].copy()
    pois = mkt.get("pois")
    if pois is not None:
        p15 = pois[pois["drive_minutes"] == 15].set_index("site_id")
        for c in ["schools_and_colleges", "offices_and_coworking", "large_residential_complexes_2to60ha",
                  "apartment_buildings", "rival_total_google_reviews"]:
            s[c] = s["site_id"].map(p15[c])
    strength = venues.set_index("venue_name")["strength"] if not venues.empty else pd.Series(dtype=float)
    s["strength"] = s["venue"].map(strength)
    s["rival_booked_share_5km"] = s["rival_booked_share_5km"] * 100
    cols = ["city", "venue", "pin_status", "courts_total", "turf_eq", "strength", "iso_15min_km2",
            "schools_and_colleges", "offices_and_coworking", "large_residential_complexes_2to60ha",
            "apartment_buildings", "rival_venues_1km", "rival_venues_5km", "rival_booked_share_5km",
            "rival_turf_rate_5km", "rival_total_google_reviews", "own_playo_rating", "own_playo_rating_count",
            "affluence_locality", "sale_price_sqft", "relative_affluence", "rent_2bhk_month", "rent_3bhk_month",
            "lease_observations", "lease_min_sqft_month", "lease_max_sqft_month", "lease_status"]
    cols = [c for c in cols if c in s.columns]
    st.markdown(
        "What surrounds each existing venue: the court inventory that sets its overlap strength, its 15-min drive "
        "area, the demand generators inside it, and the rival market. **Once PlayAll's results arrive "
        "(`playall_actuals.csv` or `ceo_ratings.csv`), this is the training set for calibrating the weights.**")
    st.dataframe(s.sort_values(["city", "venue"])[cols], hide_index=True, width="stretch",
                 height=min(38 + 35 * len(s), 620), column_config={
        "city": "City", "venue": "Venue", "pin_status": "Pin",
        "courts_total": st.column_config.NumberColumn("Courts", format="%d"),
        "turf_eq": st.column_config.NumberColumn("Turf-eq", format="%.1f",
                                                 help="Turfs (box cricket and futsal share one turf, so the larger "
                                                      "count) + other courts × their peak-rate weight."),
        "strength": st.column_config.NumberColumn("Overlap strength", format="%.2f"),
        "iso_15min_km2": st.column_config.NumberColumn("15-min area km²", format="%.1f"),
        "schools_and_colleges": st.column_config.NumberColumn("Schools + colleges", format="%d"),
        "offices_and_coworking": st.column_config.NumberColumn("Offices", format="%d"),
        "large_residential_complexes_2to60ha": st.column_config.NumberColumn("Large housing complexes", format="%d"),
        "apartment_buildings": st.column_config.NumberColumn("Apartment blocks", format="%d"),
        "rival_venues_1km": st.column_config.NumberColumn("Rivals ≤1 km", format="%d"),
        "rival_venues_5km": st.column_config.NumberColumn("Rivals ≤5 km", format="%d"),
        "rival_booked_share_5km": st.column_config.NumberColumn("Rival booked %", format="%.0f%%"),
        "rival_turf_rate_5km": st.column_config.NumberColumn("Rival turf ₹/hr", format="₹%d"),
        "rival_total_google_reviews": st.column_config.NumberColumn("Rival Google reviews (15 min)",
                                                                    format="localized"),
        "own_playo_rating": st.column_config.NumberColumn("Own Playo rating", format="%.1f"),
        "own_playo_rating_count": st.column_config.NumberColumn("Own Playo ratings", format="%d"),
        "affluence_locality": "Price locality",
        "sale_price_sqft": st.column_config.NumberColumn("Sale ₹/sq ft", format="₹%d"),
        "relative_affluence": st.column_config.NumberColumn("Affluence (× city)", format="%.2f"),
        "rent_2bhk_month": st.column_config.NumberColumn("2BHK rent ₹/month", format="₹%d"),
        "rent_3bhk_month": st.column_config.NumberColumn("3BHK rent ₹/month", format="₹%d"),
        "lease_observations": st.column_config.NumberColumn("Commercial lease listings", format="%d"),
        "lease_min_sqft_month": st.column_config.NumberColumn("Lease min ₹/sq ft/month", format="₹%.1f"),
        "lease_max_sqft_month": st.column_config.NumberColumn("Lease max ₹/sq ft/month", format="₹%.1f"),
        "lease_status": "Lease data status",
    })
    st.caption("Affluence and rents: the team's Housing.com research (provisional; 27 of 32 venues have a usable "
               "sale price). Commercial lease listings are asking rents for small plots near each venue, none "
               "validated as an actual sports-site rent, so they are shown for context and not scored.")
    st.caption("Demand generators and Google reviews are counted inside the 15-min isochrone; rivals within "
               "straight-line 1 / 5 km and PlayAll's six sports only. Isochrones are free-flow (no traffic).")
    if mkt.get("unlisted_playall"):
        st.caption("❓ Playo lists PlayAll-branded venues that are not in the site master: "
                   + ", ".join(mkt["unlisted_playall"]) + ". Confirm with PlayAll and add them if they are live.")


def render_methodology(p: dict, n_hubs: int) -> None:
    cp = p["catch"]
    d1, d2, d3 = p["decay"]
    wp, wa, wg, wh = p["weights"]
    t = wp + wa + wg + wh
    bw, bd, bm = cp["blend"]
    bt = bw + bd + bm
    ov = p["overlap"]
    st.markdown("**Catchment definitions** — each neighbourhood is scored under all five")
    st.latex(r"C_{mode} = \int_0^{R} \rho(r)\,2\pi r\;e^{-\lambda\,t(r)}\,dr,\qquad "
             r"t(r) = \frac{r \cdot %.1f}{v},\quad \lambda = \frac{\ln 4}{T}" % CIRCUITY)
    st.markdown(
        f"- **Walk-in:** walking at {cp['walk_kmh']} km/h, T = {cp['walk_min']} min "
        f"(≈ {reach_km(cp['walk_min'], cp['walk_kmh']):.2f} km straight-line).\n"
        f"- **Parent drop-off:** road at {cp['drop_kmh']} km/h evening peak, T = {cp['drop_min']} min "
        f"(≈ {reach_km(cp['drop_min'], cp['drop_kmh']):.1f} km).\n"
        f"- **Metro + walk:** walk-in catchment plus, for each station reachable within {cp['metro_min']} min "
        f"door-to-door, the people within {METRO_STATION_RADIUS_KM} km of it (city-median density × "
        f"directions available). Only neighbourhoods within {cp['metro_access_max']} min walk of a station.\n"
        f"- **Distance rings (original):** {d1:.2f}·P₀₋₂ + {d2:.2f}·P₂₋₄ + {d3:.2f}·P₄₋₆.\n"
        f"- **Blended:** {bw / bt:.2f}·walk + {bd / bt:.2f}·drop-off + {bm / bt:.2f}·metro (no metro → 0)."
    )
    st.markdown(f"**Addressable young ({YOUNG_BAND}), supply gap and score before overlap**")
    st.latex(r"Y = C\cdot\frac{\text{young\_share\_pct}}{100}\qquad"
             r"G = 100\cdot\tilde n\!\left(\ln\!\left(1+\frac{Y}{\text{courts}+1}\right)\right)")
    st.latex(rf"S_c = {wp / t:.2f}\,\tilde n(Y) + {wa / t:.2f}\,\tilde n(\text{{affluence}})"
             rf" + {wg / t:.2f}\,\tfrac{{G}}{{100}} + {wh / t:.2f}\,\tilde n(b)"
             rf"\qquad S_0 = 100\cdot\frac{{S_c}}{{S_{{c,max}}}}")
    if p["use_measured"]:
        st.markdown(
            "**Measured market inputs** (`data/pilot/scraped_data`, see `market.py`)\n"
            f"- **courts** = rival turf-equivalent courts within {mk.MARKET_RADIUS_KM:.0f} km: Σ courts × "
            "(sport's median peak ₹/hr ÷ turf median), so a badminton court ≈ 0.3 turf and a pickleball court ≈ 0.5. "
            "Courts missing from a rate card take the sport median.\n"
            f"- Rivals were scraped only within {mk.SCRAPE_RADIUS_KM:.0f} km of the PlayAll sites. The part of a "
            "neighbourhood's disc outside that footprint is filled with the city's median rival density: "
            "courts = measured + (1 − coverage) · π r² · ρ_city.\n"
            "- **b (revealed demand)** = (Σ booked + K·b_city) / (Σ listed + K) over rival weekday 6–10 pm Playo "
            f"slots within {mk.MARKET_RADIUS_KM:.0f} km, K = {mk.PRIOR_SLOTS:.0f} slots: a few observed slots stay "
            "close to the city rate.\n"
            "- **Turf peak ₹/hr** = median of rival box-cricket / futsal weekday peak rates within 4 km "
            f"(city median if fewer than {mk.MIN_PRICED}). Shown, not scored.\n"
            "- ⚠️ Booked share counts Playo bookings only (4 sampled dates). Areas where venues sell offline "
            "look cold. It agrees with an independent signal, though: rivals with more Google reviews show "
            "higher booked shares.")
    else:
        st.markdown("**Market inputs:** hand-estimated `competitor_courts` and `avg_peak_rate_inr`; "
                    "revealed demand is off.")
    st.markdown("**Existing PlayAll overlap (cannibalisation)**")
    if ov["strength_src"] == "inventory":
        st.latex(r"t = \text{evening-peak drive minutes},\qquad s_v = \operatorname{clip}\!\left("
                 r"\sqrt{\text{turf-eq courts}_v / 4},\;0.3,\;1\right)")
    else:
        st.latex(r"t = \text{evening-peak drive minutes},\qquad s_v \in \{1.0,\;0.7,\;0.4\}\ "
                 r"\text{(multi / focused / single-sport)}")
    for fam in DECAY_FAMILIES:
        st.latex(rf"\textbf{{{DECAY_MODELS[fam].split(' ')[0]}}}:\quad " + DECAY_FORMULAS[fam])
    st.latex(r"\text{Penalty: } O = 1-\prod_v\bigl(1-s_v f(t_v)\bigr)\qquad "
             r"\text{Huff: } O = 1-\frac{\sum_x P_x f(t_{hx})\,\frac{f(t_{hx})}{f(t_{hx})+\sum_v s_v f(t_{vx})}}"
             r"{\sum_x P_x f(t_{hx})}")
    st.latex(rf"S = S_0\cdot\bigl(1 - {ov['alpha'] / 100:.2f}\,O\bigr)")
    st.markdown(
        f"- All curves share T50 = {ov['t50']} min (f = 0.5 there; the step is 1 up to T50 and 0 after) and are "
        f"cut off beyond {MAX_INFLUENCE_MIN:.0f} min. Logistic k = {ov['k']}/min, power β = {ov['beta']}.\n"
        "- **Penalty** asks how strongly existing venues already cover the neighbourhood itself. **Huff** asks what "
        "share of the neighbourhood's decay-weighted catchment existing venues would win if a new venue opened at "
        f"its centre (polar population grid, {HUFF_ANGLES} directions × {HUFF_DR_KM} km rings).\n"
        "- Drive time = straight-line km × "
        f"{CIRCUITY} ÷ {cp['drop_kmh']} km/h. v2 swaps in an OSRM/Valhalla matrix calibrated with "
        "`drive_time_samples.csv`.\n"
        f"- $\\tilde n(\\cdot)$ = robust min-max (5th–95th percentile), benchmarked on all {n_hubs} loaded "
        "neighbourhoods, separately for each catchment definition.\n"
        "- **High Priority** ≥ 75 · **Watchlist** 50–74 · **Low Priority** < 50 (after overlap).\n"
        "- Scores are relative: S₀ = 100 × (score ÷ best neighbourhood's score), so the label counts depend on the "
        "top scorer. Compare the order, not only the labels.\n"
        "- ⚠️ With *Neighbourhood population: Measured*, ring populations and the 14–30 share come from WorldPop "
        "2026 (the young share is district-level, so it does not vary within a district). Affluence and metro "
        "access are still hand-estimated. Venue pins come from the scraped site master (22 of 32 checked "
        "against PlayAll's own Playo listings). Validate before any capex decision."
    )


DISCOVERY_COLORS = {"High Priority": REC_COLORS["High Priority"], "Watchlist": REC_COLORS["Watchlist"],
                    "Low Priority": REC_COLORS["Low Priority"]}


@st.cache_data
def load_discovery(sig: tuple) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    feats = Path(__file__).parent / "data" / "features"
    gp, zp = feats / "discovery_grid.csv", feats / "discovery_zones.csv"
    if not (gp.exists() and zp.exists()):
        return None
    grid, zones = pd.read_csv(gp), pd.read_csv(zp)
    # Enrichment from the other pipelines, once `python -m pipelines all` has run on the zones
    for name, cols in (("population", ["pop_car15", "young_14_30_car15"]),
                       ("competition", ["playo_venues_car15", "playo_coverage_car15"]),
                       ("affluence", ["property_inr_per_sqft"]),
                       ("drive_time", ["car_15min_km2", "snap_flag"])):
        f = feats / f"{name}.csv"
        if f.exists():
            x = pd.read_csv(f)
            keep = ["loc_id"] + [c for c in cols if c in x.columns]
            zones = zones.merge(x[keep], on="loc_id", how="left")
    return grid, zones


def render_discovery_zones(p: dict, venues: pd.DataFrame) -> None:
    feats = Path(__file__).parent / "data" / "features"
    data = load_discovery(_files_sig([feats / "discovery_grid.csv", feats / "discovery_zones.csv",
                                      feats / "population.csv", feats / "competition.csv"]))
    if data is None:
        st.info("Run `.venv\\Scripts\\python.exe -m pipelines discovery` (about 15 minutes the first time), then "
                "`-m pipelines all` to add drive-time areas, population, competitors and prices for the zones.")
        return
    grid, zones = data
    if p["mode"] == MICRO and p.get("city"):
        grid, zones = grid[grid["city"] == p["city"]], zones[zones["city"] == p["city"]]
    if grid.empty:
        st.info("No grid points for this city (the grid covers the Delhi NCR pilot cities).")
        return
    st.markdown(
        f"Instead of ranking only the hand-picked neighbourhoods, a point every 2 km across the region is scored "
        f"with the same model and defaults ({len(grid)} urban points shown), and the best peaks at least 3 km apart "
        "become **opportunity zones**, up to 5 per city. Scores are relative to the best grid point in the "
        "region, so cities stay comparable. Grid points have no affluence or metro data yet (city median, no "
        "metro), so the ranking is driven by population, competition and overlap with existing venues: check "
        "each zone's prices and site before acting on it.")
    lat_c, lon_c = float(grid["lat"].mean()), float(grid["lon"].mean())
    m = make_base_map([lat_c, lon_c], 11 if p["mode"] == MICRO else 10, p["basemap"])
    m.fit_bounds([[grid["lat"].min(), grid["lon"].min()], [grid["lat"].max(), grid["lon"].max()]])
    fg = folium.FeatureGroup(name="Grid points (2 km)")
    for r in grid.itertuples():
        col = DISCOVERY_COLORS.get(r.recommendation, "#9e9e9e")
        folium.CircleMarker([r.lat, r.lon], radius=4, weight=0, fill=True, fill_color=col, fill_opacity=0.55,
                            tooltip=f"{r.city} · score {r.demand_score:.0f} · {r.pop_0_2km:,.0f} residents within 2 km"
                            ).add_to(fg)
    fg.add_to(m)
    zg = folium.FeatureGroup(name="Opportunity zones")
    for r in zones.itertuples():
        col = DISCOVERY_COLORS.get(r.recommendation, "#9e9e9e")
        folium.Circle([r.lat, r.lon], radius=1500, color=col, weight=2, fill=False,
                      tooltip=f"<b>{r.zone_name}</b> ({r.city} #{r.city_rank}) · score {r.demand_score:.0f}").add_to(zg)
        folium.Marker([r.lat, r.lon], icon=folium.DivIcon(icon_size=(0, 0), html=(
            "<div style='transform:translate(-10px,-10px);width:20px;height:20px;border-radius:50%;"
            f"background:{col};color:#fff;font:700 11px/20px sans-serif;text-align:center;"
            f"border:1.5px solid #111'>{r.city_rank}</div>")),
            tooltip=f"<b>{r.zone_name}</b> · {r.city} #{r.city_rank} · {r.listed_match}").add_to(zg)
    zg.add_to(m)
    if not venues.empty:
        for v in venues.itertuples():
            folium.Marker([v.lat, v.lon], tooltip=f"★ {v.venue_name}",
                          icon=folium.Icon(color="black", icon_color="#ffd200", icon="star", prefix="fa")).add_to(m)
    add_legend(m, "<b>Grid score</b> (region-relative)<br>"
               + "".join(f"{_swatch(c)}{k}<br>" for k, c in DISCOVERY_COLORS.items())
               + "Numbered circles: opportunity zones (rank within city)<br>★ PlayAll venue")
    folium.LayerControl(collapsed=True).add_to(m)
    st_folium(m, key=f"zones_map_{p.get('city')}_{p['mode']}", height=560, use_container_width=True,
              returned_objects=[])

    z = zones.sort_values(["city", "city_rank"]).copy()
    z["booked_pct"] = z["booked_share"] * 100
    cols = [c for c in ["city", "city_rank", "zone_name", "demand_score", "recommendation", "pop_0_2km",
                        "pop_car15", "booked_pct", "playo_coverage_car15", "nearest_venue", "nearest_venue_min",
                        "property_inr_per_sqft", "listed_match", "nearest_listed", "nearest_listed_km", "snap_flag",
                        "lat", "lon"] if c in z.columns]
    st.dataframe(z[cols], hide_index=True, width="stretch", height=min(38 + 35 * len(z), 620), column_config={
        "city": "City", "city_rank": st.column_config.NumberColumn("Rank in city", format="%d"),
        "zone_name": "Zone (OSM name)",
        "demand_score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
        "recommendation": "Label",
        "pop_0_2km": st.column_config.NumberColumn("Residents ≤2 km", format="localized"),
        "pop_car15": st.column_config.NumberColumn("Residents, 15-min drive", format="localized"),
        "booked_pct": st.column_config.NumberColumn("Rival booked %", format="%.0f%%"),
        "playo_coverage_car15": st.column_config.NumberColumn("Playo scrape covers", format="percent"),
        "nearest_venue": "Nearest PlayAll", "nearest_venue_min": st.column_config.NumberColumn("Drive (min)", format="%.0f"),
        "property_inr_per_sqft": st.column_config.NumberColumn("Price ₹/sq ft", format="₹%d"),
        "listed_match": "Hand-picked list?", "nearest_listed": "Nearest listed neighbourhood",
        "nearest_listed_km": st.column_config.NumberColumn("km", format="%.1f"), "snap_flag": "Drive-time check",
        "lat": st.column_config.NumberColumn("Lat", format="%.4f"), "lon": st.column_config.NumberColumn("Lon", format="%.4f")})
    n_new = int((z["listed_match"] == "new").sum())
    st.caption(f"{n_new} of {len(z)} zones are not near any hand-picked neighbourhood (more than 3 km away). "
               "Next steps for a zone: price it (data/pipelines/price_worklist.csv), add it to the Playo scrape "
               "list, then look for plots and run them through ③ Location lookup.")
    st.download_button("Download zones (CSV)", z[cols].to_csv(index=False).encode("utf-8"),
                       file_name="discovery_zones.csv", mime="text/csv")


# ════════════════════════════════════════════════════════════════════════════
# 7. SECTION ①: EXISTING PLAYALL VENUES (scored by site_model.py)
# ════════════════════════════════════════════════════════════════════════════

EXISTING = "① Existing venues: how they rank"
DISCOVERY = "② New locations: where to invest"
NCR_FOCUS = "Delhi NCR"

SM_SIGNALS = [  # feature, sidebar label, chart label, sign
    ("f_students", "Schools + colleges nearby", "Schools + colleges", 1),
    ("f_offices", "Offices nearby", "Offices", 1),
    ("f_housing", "Housing nearby", "Housing", 1),
    ("f_revealed", "Rival booking rate (revealed demand)", "Rival booking rate", 1),
    ("f_rival_supply", "Penalty: rival courts nearby", "Rival courts", -1),
    ("f_sister", "Penalty: other PlayAll courts nearby", "Other PlayAll courts", -1),
    ("f_affluence", "Affluence (locality property price)", "Affluence", 1),
    ("f_population", "Residents within the drive time", "Residents", 1),
    ("f_households", "Household density (drive time)", "Household density", 1),
    ("f_young", "Young 14–30 share (drive time)", "Young 14–30 share", 1),
    ("f_working", "Working-age share (drive time)", "Working-age share", 1),
    ("f_rival_venues", "Penalty: rival venues nearby", "Rival venues", -1),
]
# Chart colour groups (≤ 6 colours): signals are named in the tooltip.
SM_GROUP = {"f_population": "People nearby", "f_households": "People nearby", "f_young": "People nearby",
            "f_working": "People nearby", "f_housing": "People nearby", "f_students": "Schools & offices",
            "f_offices": "Schools & offices", "f_revealed": "Rival booking rate",
            "f_rival_supply": "Competition (penalty)", "f_rival_venues": "Competition (penalty)",
            "f_sister": "Other PlayAll (penalty)", "f_affluence": "Affluence"}
SM_GROUPS = ["People nearby", "Schools & offices", "Rival booking rate", "Competition (penalty)",
             "Other PlayAll (penalty)", "Affluence"]
SM_LABEL = {f: lbl for f, _, lbl, _ in SM_SIGNALS}
EX_DEFAULTS = {
    "ex_rank_by": "location", "ex_cities": [], "ex_catch_min": sm.CATCH_MIN,
    "ex_radius": float(mk.SCRAPE_RADIUS_KM), "ex_ignore_poi": True, "ex_booking_city": False,
    "ex_map_focus": NCR_FOCUS, "ex_basemap": DEFAULT_BASEMAP, "ex_show_iso": True, "ex_show_rivals": False,
    **{f"ex_w_{f}": int(round(abs(sm.SCHEMA_WEIGHTS.get(f, 0.0)) * 100)) for f, *_ in SM_SIGNALS},
}
EX_FROZEN = {f"ex_w_{f}": int(round(abs(sm.ALL_WEIGHTS.get(f, 0.0)) * 100)) for f, *_ in SM_SIGNALS}
# Forward-looking scraped revenue is intentionally excluded from the UI (only completed rival-based models & physical inventory)
RANK_BY = {
    "location": "Location strength (Current: Rivals-Only Demand)",
    "volume": "Capacity-weighted volume (courts × location)",
    "affluence_rent": "Keshav's method: Affluence / Cost (vs. Noida 73)",
    "breakeven": "Combined build: Break-Even Occupancy + Demand",
}
ECON_METHODS_CSV = Path(__file__).parent / "data" / "features" / "venue_economics_methods.csv"
ECON_BENCHMARK_JSON = Path(__file__).parent / "data" / "features" / "economics_benchmark.json"
VENUE_PERF = Path(__file__).parent / "data" / "features" / "venue_performance.csv"
VENUE_PERF_HIST = Path(__file__).parent / "data" / "features" / "venue_performance_hist.csv"
# Every candidate demand model's out-of-fold expectation per venue (demand_model.py → export_options)
DM_OPTIONS = sm.PRED_DIR / "demand_model_options.csv"
DM_OPTIONS_META = sm.PRED_DIR / "demand_model_options_meta.csv"
DM_VERDICT_PTS = 15            # demand_model.VERDICT_PTS: gaps smaller than this are within the model's error
STABILITY_DRAWS = 500
RANK_BAND_COLORS = [("Top third", REC_COLORS["High Priority"]), ("Middle third", REC_COLORS["Watchlist"]),
                    ("Bottom third", REC_COLORS["Low Priority"])]


def _ex_restore() -> None:
    """Streamlit drops a widget's value while the other section is shown; put it back."""
    for k, d in EX_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = st.session_state.get(f"_keep_{k}", d)


def _ex_remember() -> None:
    for k in EX_DEFAULTS:
        if k in st.session_state:
            st.session_state[f"_keep_{k}"] = st.session_state[k]


def _ex_reset_weights(frozen: bool = False) -> None:
    for f, *_ in SM_SIGNALS:
        k = f"ex_w_{f}"
        st.session_state[k] = st.session_state[f"_keep_{k}"] = (EX_FROZEN if frozen else EX_DEFAULTS)[k]


# Historical booked ₹ (scrape_historical_full.py → revenue.py) replaces the 30-day forward view when present:
# the forward view misses late bookings. Columns are renamed onto the names the table already uses.
HIST_TO_TABLE = {"booked_inr_month_12m_steady": "booked_inr_month", "ratecard_inr_month_12m_steady": "ratecard_inr_month",
                 "utilisation_12m_steady": "utilisation", "utilisation_oneoff_8w": "utilisation_oneoff",
                 "yield_12m_steady": "yield", "booked_inr_per_court_hour_12m_steady": "booked_inr_per_court_hour",
                 "utilisation_prime_12m_steady": "utilisation_prime", "flag": "status"}


@st.cache_data
def load_revenue(sig: tuple) -> pd.DataFrame | None:
    """Scraped revenue per venue (revenue.py) plus the demand model's out-of-sample expectation.

    Basis: last-12-month steady-state history (venue_performance_hist.csv) when it exists, else the
    30-day forward scrape (venue_performance.csv). The forward ₹ is kept as booked_inr_month_fwd."""
    if not VENUE_PERF.exists():
        return None
    fwd = pd.read_csv(VENUE_PERF)
    fwd = fwd[fwd["site_id"].notna() & (fwd["site_id"] != "")].copy()
    if VENUE_PERF_HIST.exists():
        h = pd.read_csv(VENUE_PERF_HIST).dropna(subset=["site_id"]).rename(columns=HIST_TO_TABLE)
        v = h.merge(fwd[["site_id", "venue", "booked_inr_month"]].rename(
            columns={"booked_inr_month": "booked_inr_month_fwd"}), on="site_id", how="left")
        v["revenue_basis"] = "history"
    else:
        v = fwd
        v["revenue_basis"] = "forward"
    v["site_id"] = v["site_id"].str[1:].astype(int)
    files = sorted(sm.PRED_DIR.glob("revenue_ranking_*.csv"))
    if files:
        r = pd.read_csv(files[-1])
        r = r[r["site_id"].notna()].assign(site_id=lambda d: d["site_id"].str[1:].astype(int)).set_index("site_id")
        for c in ("expected_utilisation_oos", "utilisation_vs_expected_pts", "verdict", "expected_booked_inr_month",
                  "revenue_pct_of_expected"):
            if c in r:
                v[c] = v["site_id"].map(r[c])
    keep = ["site_id", "revenue_basis", "booked_inr_floor_month", "booked_inr_month", "booked_inr_per_surface_month",
            "fullday_booked_inr_month", "booked_inr_raw_month", "days_1_3_oneoff_runrate_month",
            "booked_inr_month_fwd", "ratecard_inr_month", "active_surfaces", "physical_surfaces",
            "blocked_hours_share", "utilisation", "fullday_utilisation", "utilisation_prime",
            "utilisation_oneoff", "yield", "booked_inr_per_court_hour", "host_type", "launch_date",
            "venue_age_months", "expected_utilisation_oos", "utilisation_vs_expected_pts", "verdict",
            "expected_booked_inr_month", "revenue_pct_of_expected", "status"]
    return v[[c for c in keep if c in v.columns]]


@st.cache_data
def load_model_options(sig: tuple) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """(one row per candidate demand model with its out-of-sample scores, production first then by 32-fold rho;
    expected utilisation per venue, one column per model, indexed by numeric site_id)."""
    if not (DM_OPTIONS.exists() and DM_OPTIONS_META.exists()):
        return None
    meta = pd.read_csv(DM_OPTIONS_META)
    meta["production"] = meta["production"].astype(str).str.lower().eq("true")
    meta = meta.sort_values(["production", "lovo_rho"], ascending=False).reset_index(drop=True)
    wide = pd.read_csv(DM_OPTIONS)
    wide = wide[wide["site_id"].notna()].assign(site_id=lambda d: d["site_id"].str[1:].astype(int)).set_index("site_id")
    return meta, wide


def _dm_label(r: pd.Series) -> str:
    return (f"{'★ ' if r['production'] else ''}ρ {r['lovo_rho']:+.2f} · {r['model']} · {r['features']}"
            f" · rivals {r['rivals']}")


def apply_demand_model(sub: pd.DataFrame, dm: tuple[pd.DataFrame, pd.DataFrame], key: str) -> pd.DataFrame:
    """Swap the Expected / vs expected / Verdict columns to another candidate model's out-of-fold
    expectation. The production model's values come straight from revenue_ranking_*.csv."""
    meta, wide = dm
    if key not in wide or meta.loc[meta["key"] == key, "production"].any():
        return sub
    sub = sub.copy()
    exp = sub["site_id"].map(wide[key])
    gap = ((sub["utilisation"] - exp) * 100).round(1)
    sub["expected_utilisation_oos"] = exp
    sub["utilisation_vs_expected_pts"] = gap
    sub["expected_booked_inr_month"] = (sub["ratecard_inr_month"] * exp).round(0)
    sub["revenue_pct_of_expected"] = (sub["booked_inr_month"] / sub["expected_booked_inr_month"].where(lambda x: x > 0)
                                      * 100).round(0)
    sub["verdict"] = np.select(
        [sub["verdict"].eq("not trading yet"), exp.isna(), gap >= DM_VERDICT_PTS, gap <= -DM_VERDICT_PTS],
        ["not trading yet", "no location model / no steady-state label", "well above its location",
         "well below its location"], "within model error of its location")
    return sub


def render_dm_choice(q: dict) -> None:
    """Which demand model fills the Expected / Verdict columns, its scores, and the full comparison."""
    meta = q.get("dm_meta")
    if meta is None or not q.get("dm_key"):
        return
    r = meta.set_index("key").loc[q["dm_key"]]
    sp = "" if pd.isna(r["spatial_rho"]) else f" · spatial blocks ρ {r['spatial_rho']:+.2f}"
    st.caption(f"**Expected / vs expected / Verdict** columns: {r['model']} · {r['features']} · rivals {r['rivals']}"
               f"{' (**production model**)' if r['production'] else ' (not the production model)'}. "
               f"Out of sample: 32-fold ρ {r['lovo_rho']:+.2f} (90% CI {r['lovo_ci90_low']:+.2f} to "
               f"{r['lovo_ci90_high']:+.2f}) · error {r['lovo_mae_pts']:.1f} pts · leave-one-city-out ρ "
               f"{r['city_out_rho']:+.2f}{sp}. ρ is the rank correlation between expected and actual utilisation: "
               "+1 = same order, 0 = no relation.")
    with st.expander(f"Compare all {len(meta)} demand models"):
        st.dataframe(meta[["production", "lovo_rho", "lovo_ci90_low", "lovo_ci90_high", "lovo_mae_pts",
                           "city_out_rho", "spatial_rho", "model", "features", "rivals", "source"]],
                     hide_index=True, width="stretch", column_config={
                         "production": st.column_config.CheckboxColumn("Prod."),
                         "lovo_rho": st.column_config.NumberColumn(
                             "32-fold ρ", format="%+.2f", help="Rank correlation, each venue predicted by a model "
                                                                "that never saw it. Higher is better."),
                         "lovo_ci90_low": st.column_config.NumberColumn("CI low", format="%+.2f"),
                         "lovo_ci90_high": st.column_config.NumberColumn("CI high", format="%+.2f"),
                         "lovo_mae_pts": st.column_config.NumberColumn(
                             "Error (pts)", format="%.1f", help="Mean absolute error in utilisation points. "
                                                                 "Predicting the average for every venue: 15.0."),
                         "city_out_rho": st.column_config.NumberColumn(
                             "City-out ρ", format="%+.2f", help="Each city predicted by a model trained on the others."),
                         "spatial_rho": st.column_config.NumberColumn(
                             "Spatial ρ", format="%+.2f", help="15 map blocks held out in turn (benchmark models only)."),
                         "model": "Model", "features": "Features", "rivals": "Rival venues in training",
                         "source": st.column_config.TextColumn("Run", help="grid: the selection grid · benchmark: "
                                                                          "Ridge vs LightGBM / EBM run"),
                     })
        st.caption("Picking a model here changes this table only. The production model (★) is chosen by "
                   "choose() in demand_model.py and writes demand_prediction.csv and revenue_ranking_*.csv. "
                   "With 32 venues, differences in ρ below about 0.05 are noise, and picking the top scorer "
                   "out of many overstates how well it will do on new venues.")


def _short(venue: str) -> str:
    return venue.removeprefix("PlayAll ").strip()


def _files_sig(paths) -> tuple:
    return tuple((str(p), p.stat().st_mtime) for p in paths if p.exists())


@st.cache_data(show_spinner=False)
def site_features_cached(mkt_signature: float, catch_min: int, radius_km: float,
                         ignore_poi: bool, booking_city: bool) -> pd.DataFrame:
    return sm.site_features(load_market(mkt_signature), catch_min, radius_km, ignore_poi, booking_city)


@st.cache_data
def load_frozen(sig: tuple) -> tuple[str, pd.DataFrame] | None:
    """The oldest frozen prediction file: the one made before any PlayAll results were seen."""
    files = sorted(sm.PRED_DIR.glob("site_predictions_*.csv"))
    return (files[0].name, pd.read_csv(files[0])) if files else None


@st.cache_data
def load_outcomes(sig: tuple) -> tuple[str, pd.DataFrame | None]:
    """PlayAll's own results: figures (playall_actuals.csv) or 1–5 ratings (ceo_ratings.csv)."""
    if not sig:
        return "", None
    try:
        a = sm.load_actuals()
    except (SystemExit, Exception) as e:  # noqa: BLE001 — show the problem instead of crashing
        return f"could not read: {e}", None
    return a.attrs.get("source", ""), a


def existing_sidebar(mkt: dict) -> dict:
    _ex_restore()
    if st.session_state.get("ex_rank_by") not in RANK_BY:
        st.session_state["ex_rank_by"] = "location"
    sb = st.sidebar
    cities = sorted(mkt["sites"]["city"].unique())
    sb.subheader("Ranking")
    rank_by = sb.radio("Rank venues by", list(RANK_BY), key="ex_rank_by", format_func=RANK_BY.get,
                       help="Forward-looking scraped revenue is hidden until completed historical bookings are loaded. "
                            "Location: catchment demand strength learned from 542 completed 28-day Hudle + 222 Playo "
                            "rivals. Volume: physical court inventory × location strength.")
    sel = sb.multiselect("Cities in the ranking", cities, key="ex_cities", placeholder="All cities",
                         help="Venues are ranked against each other within this selection.")
    view_mode = sb.radio("View mode", ["Executive (clean)", "Analyst (all columns & controls)"],
                         horizontal=True, key="ex_view_mode",
                         help="Executive shows 10 crisp decision columns and hides raw model sliders; "
                              "Analyst exposes all 25+ metrics and weight sliders.")
    is_analyst = view_mode.startswith("Analyst")
    dm = load_model_options(_files_sig([DM_OPTIONS, DM_OPTIONS_META]))
    dm_key = None
    if dm is not None and rank_by == "revenue":
        keys = dm[0]["key"].tolist()
        if st.session_state.get("ex_demand_model") not in keys:
            kept = st.session_state.get("_keep_ex_demand_model")
            st.session_state["ex_demand_model"] = kept if kept in keys else keys[0]
        labels = {r["key"]: _dm_label(r) for _, r in dm[0].iterrows()}
        if is_analyst:
            dm_key = sb.selectbox("Demand model (Expected and Verdict columns)", keys, key="ex_demand_model",
                                  format_func=labels.get,
                                  help="★ = production model. ρ = rank correlation between each venue's expected and "
                                       "actual utilisation, predicted without seeing that venue (higher is better). "
                                       "Changes the Expected, vs expected and Verdict columns only.")
        else:
            dm_key = st.session_state["ex_demand_model"]
        st.session_state["_keep_ex_demand_model"] = dm_key

    raw = {}
    with sb.expander("Signal weights (Analyst)", expanded=is_analyst):
        for f, label, _, sign in SM_SIGNALS:
            raw[f] = sign * st.slider(label, 0, 50, step=1, key=f"ex_w_{f}")
        total = sum(abs(v) for v in raw.values())
        if total == 0:
            st.error("All weights are 0 — using the schema weights.")
            raw = {f: sm.SCHEMA_WEIGHTS.get(f, 0.0) * 100 for f in raw}
            total = 100.0
        weights = {f: v / total for f, v in raw.items()}
        c1, c2 = st.columns(2)
        c1.button("Schema weights", on_click=_ex_reset_weights, width="stretch",
                  help="Defaults: the Excel Master Data Schema, tier points × confidence ÷ 5 (see site_model.py).")
        c2.button("Frozen weights", on_click=_ex_reset_weights, kwargs={"frozen": True}, width="stretch",
                  help="The 27 Nov 2026 frozen ranking: schools 20 · offices 10 · housing 20 · rival bookings 30 · "
                       "rival courts −10 · other PlayAll −10.")
        st.caption("Defaults follow the Excel schema: residents 14 · household density 11 · young share 10 · "
                   "working-age 7 · schools 10 · offices 8 · rival booking rate 8 · rival venues −13 · rival courts −8 "
                   "· other PlayAll −10. Affluence is 0 (the schema gives it a price role, not a demand role).")

    with sb.expander("Signal definitions (Analyst)", expanded=is_analyst):
        catch_min = st.select_slider("Drive time for schools, offices, housing", options=[5, 10, 15],
                                     key="ex_catch_min", format_func=lambda m: f"{m} min",
                                     help="Counts inside the venue's Valhalla drive-time area (free-flow).")
        radius = st.slider("Radius for rivals and other PlayAll venues (km)", 1.0, 5.0, step=0.5, key="ex_radius",
                           help="Rivals were scraped up to 5 km from each venue, so 5 km is the maximum.")
        ignore_poi = st.toggle("Treat implausible map counts as unknown", key="ex_ignore_poi",
                               help="Six Noida / Greater Noida venues show 0–4 schools within a 15-min drive: "
                                    "OpenStreetMap gaps or pins snapped inside a campus. On: they count as average. "
                                    "Off: they count as zero.")
        booking_city = st.toggle("Rival booking rate relative to its city", key="ex_booking_city",
                                 help="Playo use differs by city (Delhi 6% of evening slots booked, Noida 17%, Chennai "
                                      "31%). On: compare each venue's surroundings with its own city's average.")

    sb.subheader("Map")
    focus_opts = [NCR_FOCUS] + [c for c in cities if c not in PILOT_CITIES]
    if st.session_state.get("ex_map_focus") not in focus_opts:
        st.session_state["ex_map_focus"] = NCR_FOCUS
    focus = sb.selectbox("Map focus", focus_opts, key="ex_map_focus")
    basemap = sb.selectbox("Basemap", list(BASEMAPS), key="ex_basemap")
    show_iso = sb.toggle("Drive-time areas", key="ex_show_iso",
                         help="The isochrone used for the school / office / housing counts.")
    show_rivals = sb.toggle("Rival venues (Playo)", key="ex_show_rivals")
    _ex_remember()
    return dict(rank_by=rank_by, cities=sel, raw=raw, weights=weights, catch_min=catch_min, radius=radius,
                ignore_poi=ignore_poi, booking_city=booking_city, focus=focus, basemap=basemap,
                show_iso=show_iso, show_rivals=show_rivals, dm_key=dm_key, is_analyst=is_analyst,
                dm_meta=dm[0] if dm is not None else None, dm=dm)


def rank_stability(sub: pd.DataFrame, weights: dict, rank_by: str,
                   n: int = STABILITY_DRAWS) -> tuple[pd.DataFrame, int]:
    """Rank range when every weight is redrawn anywhere between 0 and twice its setting."""
    m = len(sub)
    top = max(1, min(10, m // 3))
    if rank_by in ("affluence_rent", "breakeven"):
        rk_col, _ = _rank_col(rank_by)
        fixed = sub[rk_col].to_numpy(float) if rk_col in sub else np.arange(1, m + 1, dtype=float)
        return pd.DataFrame({"rank_p10": fixed, "rank_p50": fixed, "rank_p90": fixed,
                             "top_share": (fixed <= top).astype(float)}, index=sub.index), top
    feats = list(weights)
    Z = sub[feats].to_numpy(float)
    w = np.array([weights[f] for f in feats])
    rng = np.random.default_rng(7)
    S = Z @ (w[:, None] * rng.uniform(0.0, 2.0, size=(len(feats), n)))
    if rank_by == "volume":
        r = S.argsort(axis=0).argsort(axis=0)
        S = sub["turf_eq"].to_numpy(float)[:, None] * (0.5 + r / max(m - 1, 1))
    ranks = (-S).argsort(axis=0).argsort(axis=0) + 1
    return pd.DataFrame({"rank_p10": np.percentile(ranks, 10, axis=1), "rank_p50": np.median(ranks, axis=1),
                         "rank_p90": np.percentile(ranks, 90, axis=1), "top_share": (ranks <= top).mean(axis=1)},
                        index=sub.index), top


def _rank_col(rank_by: str) -> tuple[str, str]:
    if rank_by == "revenue":
        return "rank_revenue", "booked_inr_month"
    if rank_by == "affluence_rent":
        return "rank_affluence_rent", "affluence_rent_vs_noida73"
    if rank_by == "breakeven":
        return "rank_breakeven", "viability_margin_pts"
    return ("rank_location", "location_score") if rank_by == "location" else ("rank_volume", "volume_index")


def build_existing_map(sub: pd.DataFrame, q: dict, mkt: dict) -> folium.Map:
    rank_col, score_col = _rank_col(q["rank_by"])
    pts = sub[sub["city"].isin(PILOT_CITIES)] if q["focus"] == NCR_FOCUS else sub[sub["city"] == q["focus"]]
    if pts.empty:
        pts = sub
    m = make_base_map([float(pts["lat"].mean()), float(pts["lon"].mean())], 11, q["basemap"])
    pad = 0.03
    m.fit_bounds([[pts["lat"].min() - pad, pts["lon"].min() - pad], [pts["lat"].max() + pad, pts["lon"].max() + pad]])

    if q["show_iso"] and mkt.get("iso"):
        ids = set(sub["site_id"])
        feats = [f for f in mkt["iso"]["features"]
                 if f["properties"].get("site_id") in ids and f["properties"]["drive_minutes"] == q["catch_min"]]
        if feats:
            folium.GeoJson(
                {"type": "FeatureCollection", "features": feats},
                name=f"{q['catch_min']}-min drive-time areas",
                style_function=lambda f: {"color": "#3a3a3a", "weight": 1, "fillColor": ISO_FILL, "fillOpacity": 0.12},
                tooltip=folium.GeoJsonTooltip(fields=["venue", "drive_minutes", "area_km2"],
                                              aliases=["Venue", "Drive (min)", "Area (km²)"]),
            ).add_to(m)
    if q["show_rivals"]:
        box = 0.12
        rv = mkt["rivals"]
        rv = rv[rv["lat"].between(pts["lat"].min() - box, pts["lat"].max() + box)
                & rv["lon"].between(pts["lon"].min() - box, pts["lon"].max() + box)]
        if len(rv):
            add_rival_layer(m, rv)

    n = len(sub)
    fg = folium.FeatureGroup(name="PlayAll venues (ranked)")
    for r in sub.sort_values(rank_col, ascending=False).itertuples():
        rank = getattr(r, rank_col)
        band = min(2, int((rank - 1) * 3 // n))
        col = RANK_BAND_COLORS[band][1]
        moved = "" if pd.isna(r.frozen_rank) else (
            f"<br>Frozen rank #{r.frozen_rank:.0f}" + (f" ({r.frozen_rank - rank:+.0f})" if r.frozen_rank != rank else ""))
        flag = f"<br><span style='color:#b35900'>⚠ {r.data_flags}</span>" if r.data_flags else ""
        tip = (f"<b>#{rank} {r.venue}</b> · {r.city}<br>"
               f"Location score {r.location_score:+.2f} · volume index {r.volume_index:.1f}<br>"
               f"{r.courts_total:.0f} courts ({r.turf_eq:.1f} turf-eq)<br>"
               f"Rival evening slots booked within {q['radius']:g} km: {r.rival_booked_shrunk:.0%}<br>"
               f"Within {q['catch_min']} min: {r.students_10:.0f} schools + colleges, {r.offices_10:.0f} offices, "
               f"{r.apartments_10:.0f} apartment blocks{moved}{flag}")
        folium.CircleMarker(
            location=[r.lat, r.lon], radius=6 + 3 * math.sqrt(max(r.turf_eq, 0.0)), color="#111", weight=1.5,
            fill=True, fill_color=col, fill_opacity=0.95, tooltip=folium.Tooltip(tip, sticky=True),
        ).add_to(fg)
        folium.Marker(
            location=[r.lat, r.lon],
            icon=folium.DivIcon(icon_size=(0, 0), html=(
                "<div style='transform:translate(13px,-9px);white-space:nowrap;font:600 12px sans-serif;"
                "color:#111;text-shadow:0 0 3px #fff,0 0 3px #fff,0 0 3px #fff'>"
                f"<span style='color:{col}'>#{rank}</span> {_short(r.venue)}</div>")),
        ).add_to(fg)
    fg.add_to(m)
    add_legend(m, (
        f"<b>PlayAll venues</b> · {RANK_BY[q['rank_by']].split(' (')[0].lower()} rank<br>"
        + "".join(f"{_swatch(c)}{lbl}<br>" for lbl, c in RANK_BAND_COLORS)
        + "Circle size = courts<br>"
        + (f"{_swatch(ISO_FILL, 0.4, False)}{q['catch_min']}-min drive-time area<br>" if q["show_iso"] else "")
        + ("<b>Rival venues</b> · evening slots booked<br>"
           + "".join(f"{_swatch(c)}{lbl}<br>" for lbl, c in RIVAL_BANDS_LEGEND) if q["show_rivals"] else "")
    ))
    folium.LayerControl(collapsed=True).add_to(m)
    return m


def render_ex_ranking(sub: pd.DataFrame, q: dict, frozen_name: str | None) -> None:
    st.info(
        "**No forward-looking or synthetic revenue shown:** Venues are ranked strictly on **real completed rival "
        "demand** (542 Hudle 28-day historical actuals + 222 Playo rivals) and **verified physical court inventory**. "
        "Actual PlayAll revenue will be enabled once completed 7-day / nightly bookings are loaded."
    )
    sp_opts = {
        "All sports (venue total)": None,
        "Badminton (rivals-only model)": ("badminton", ("badminton",)),
        "Turfs: Box Cricket / Futsal (rivals-only model)": ("turf", ("box cricket", "futsal")),
        "Pickleball (rivals-only model)": ("pickleball", ("pickleball",)),
        "Basketball": (None, ("basketball",)),
        "Table Tennis": (None, ("table tennis",)),
    }
    sp_choice = st.selectbox("Sport view", list(sp_opts), key="ex_sport_view",
                             help="Rank venues for a single sport using physical surface listings and "
                                  "sport-specific Rivals-Only Demand Percentiles (zero forward PlayAll data).")
    dp_sp_path = VENUE_PERF.parent / "demand_prediction_sport.csv"
    dp_path = VENUE_PERF.parent / "demand_prediction.csv"
    if sp_opts[sp_choice] is not None:
        mkey, kws = sp_opts[sp_choice]
        vs_path = VENUE_PERF.parent / "venue_sport_performance.csv"
        if vs_path.exists():
            vs = pd.read_csv(vs_path)
            s_low = vs["sport"].fillna("").str.lower()
            mask = pd.Series(False, index=vs.index)
            for kw in kws:
                mask |= s_low.str.contains(kw, regex=False)
            vs = vs[mask & vs["site_id"].notna() & (vs["site_id"] != "")].copy()
            vs["num_id"] = vs["site_id"].str[1:].astype(int)
            vs = vs[vs["num_id"].isin(sub["site_id"])]
            g = vs.groupby(["site_id", "num_id", "venue"]).agg(
                listings=("sport", lambda s: ", ".join(sorted(set(s)))),
            ).reset_index()
            smap = sub.set_index("site_id")
            g["city"] = g["num_id"].map(smap["city"])
            g["host_type"] = g["num_id"].map(smap["host_type"]) if "host_type" in smap else ""
            g["location_score"] = g["num_id"].map(smap["location_score"])
            if mkey and dp_sp_path.exists():
                dp_sp = pd.read_csv(dp_sp_path).set_index("loc_id")
                if f"{mkey}_pctile" in dp_sp.columns:
                    g["sport_demand_pctile"] = g["site_id"].map(dp_sp[f"{mkey}_pctile"])
                if f"{mkey}_raw_score" in dp_sp.columns:
                    g["sport_demand_score"] = g["site_id"].map(dp_sp[f"{mkey}_raw_score"])
            sort_c = "sport_demand_pctile" if "sport_demand_pctile" in g.columns else "location_score"
            g = g.sort_values(sort_c, ascending=False).reset_index(drop=True)
            g.insert(0, "sport_rank", np.arange(1, len(g) + 1))
            scols = ["sport_rank", "venue", "city", "host_type", "listings", "location_score"]
            for ec in ("sport_demand_pctile", "sport_demand_score"):
                if ec in g.columns:
                    scols.append(ec)
            st.dataframe(g[scols], hide_index=True, width="stretch", column_config={
                "sport_rank": st.column_config.NumberColumn("Rank", format="%d"),
                "venue": "Venue", "city": "City", "host_type": "Host", "listings": "Physical surface(s)",
                "location_score": st.column_config.NumberColumn("Location score", format="%+.2f"),
                "sport_demand_pctile": st.column_config.ProgressColumn(
                    "Rivals-Only Demand Pctile", min_value=0, max_value=100, format="%.0fth"),
                "sport_demand_score": st.column_config.NumberColumn("Raw demand score", format="%+.2f"),
            })
            st.caption(f"Showing {len(g)} PlayAll venues offering {sp_choice.split(' (')[0]} — ranked strictly by completed rival demand (zero forward PlayAll data).")

            # Compare this sport against PlayAll Noida 73's real historical reading
            sp_label_short = sp_choice.split(" (")[0]
            n73_row = g[g["site_id"] == "S30"]
            n73_rank_txt = (f"#{int(n73_row['sport_rank'].iloc[0])} of {len(g)}"
                            if len(n73_row) else "not in filtered table")
            n73_hist = {
                "badminton": {
                    "actual": "70.2%",
                    "window": "365d (19,471 / 27,740 slots · 4 courts; 730d: 68.2%)",
                    "pctile": "41st",
                    "exp_active": "23.0%",
                    "exp_all": "16.8%",
                    "gap": "+47.2 pts vs. Hudle-active",
                    "verdict": "**Under-predicted:** Noida 73's actual Badminton utilisation (70.2%) is much stronger than its 41st-percentile model rank (and ~3× the Hudle-active baseline of 23.0%). This reflects strong local badminton academy/repeat demand plus PlayAll capturing 100% of bookings vs. Hudle's aggregator share.",
                },
                "turf": {
                    "actual": "44.3%",
                    "window": "365d Box Cricket (6,461 / 14,600 slots · 1 turf; 730d: 39.9%; Futsal has only a 1-day stub)",
                    "pctile": "48th",
                    "exp_active": "13.6%",
                    "exp_all": "9.2%",
                    "gap": "+30.7 pts vs. Hudle-active",
                    "verdict": "**Rank reasonable, % under-predicted (channel scale):** The model places Noida 73 mid-pack (48th percentile), consistent with solid 44.3% Box Cricket utilisation on 1 turf. The +30.7 pt gap in raw % comes from Hudle only seeing aggregator bookings (14.9% active mean) vs. PlayAll seeing 100% of bookings.",
                },
                "pickleball": {
                    "actual": "9.4%",
                    "window": "242d since Apr 2026 launch (2,599 / 27,588 slots · 3 courts)",
                    "pctile": "64th",
                    "exp_active": "14.2%",
                    "exp_all": "9.4%",
                    "gap": "-4.8 pts vs. Hudle-active (0.0 pts vs. Hudle-all)",
                    "verdict": "**Close on %, slightly over-predicted on rank:** Actual 9.4% matches the Hudle-all expected rate (9.4%) and sits within 4.8 pts of Hudle-active (14.2%), though a 64th-percentile location would normally perform higher once past its Year-1 ramp-up.",
                },
            }
            st.markdown(f"#### Noida 73 Historical Ground-Truth Check — {sp_label_short}")
            if mkey in n73_hist:
                h = n73_hist[mkey]
                st.dataframe(pd.DataFrame([{
                    "Noida 73 Rank in Table": n73_rank_txt,
                    "Model Demand Pctile": h["pctile"],
                    "Noida 73 Actual Util": h["actual"],
                    "Expected (Hudle Active / All)": f"{h['exp_active']} / {h['exp_all']}",
                    "Gap": h["gap"],
                    "Historical Sample": h["window"],
                }]), hide_index=True, width="stretch")
                st.markdown(h["verdict"])
            else:
                st.warning(
                    f"**No historical data present for {sp_label_short} in PlayAll Noida 73.** "
                    "Our past-date scrape for Noida 73 only covers **Badminton**, **Box Cricket**, and **Pickleball**, "
                    f"so we cannot compare the model's {sp_label_short} prediction against Noida 73's actuals yet."
                )
            return

    rank_col, score_col = _rank_col(q["rank_by"])
    t = sub.sort_values(rank_col).copy()
    # Attach pure Rivals-Only Demand Percentiles (overall + sport-specific)
    t["loc_key"] = t["site_id"].map(lambda x: f"S{int(x):02d}")
    if dp_path.exists():
        dp = pd.read_csv(dp_path).set_index("loc_id")
        if "pctile_all" in dp.columns:
            t["rivals_demand_pctile"] = t["loc_key"].map(dp["pctile_all"])
    if dp_sp_path.exists():
        dp_sp = pd.read_csv(dp_sp_path).set_index("loc_id")
        for sk in ("badminton", "turf", "pickleball"):
            if f"{sk}_pctile" in dp_sp.columns:
                t[f"{sk}_pctile"] = t["loc_key"].map(dp_sp[f"{sk}_pctile"])
    t["vs_frozen"] = [("—" if pd.isna(f) else "=" if f == r else f"▲ {f - r:.0f}" if f > r else f"▼ {r - f:.0f}")
                      for f, r in zip(t["frozen_rank"], t[rank_col])]
    t["rival_booked_pct"] = t["rival_booked_shrunk"] * 100
    is_analyst = bool(q.get("is_analyst", False))
    cols = [rank_col, "venue", "city", "host_type", "active_surfaces", "turf_eq", "location_score",
            "rivals_demand_pctile", "badminton_pctile", "turf_pctile", "pickleball_pctile"]
    if q["rank_by"] == "volume":
        cols += ["location_multiplier", "volume_index"]
    elif q["rank_by"] == "affluence_rent":
        cols = [rank_col, "venue", "city", "host_type", "affluence_rent_vs_noida73", "affluence_rent_ratio",
                "rwi_car15", "effective_rent_sqft", "rent_sqft", "rivals_demand_pctile"]
    elif q["rank_by"] == "breakeven":
        cols = [rank_col, "venue", "city", "host_type", "active_surfaces", "breakeven_util_pct",
                "hudle_floor_util_pct", "viability_margin_pts", "est_monthly_cost_inr", "est_ratecard_inr_mo",
                "rivals_demand_pctile"]
    if is_analyst:
        cols += [c for c in ("vs_frozen", "rival_booked_pct", "students_10", "offices_10", "apartments_10",
                             "rival_turf_eq_5km", "sister_venues_5km", "relative_affluence", "sale_price_sqft",
                             "pop_catchment", "own_playo_rating_count", "data_flags") if c not in cols]
    cols = [c for c in cols if c in t.columns]
    m, km = q["catch_min"], f"{q['radius']:g} km"
    hist = t.get("revenue_basis", pd.Series(dtype=str)).eq("history").any()
    basis = ("last 12 months of past bookings, counted from 3 months after the venue's first booking "
             "(playall.in history)" if hist else "next 30 days (playall.in forward scrape)")
    if q["rank_by"] == "revenue":
        render_dm_choice(q)
    st.dataframe(t[cols], hide_index=True, width="stretch", height=min(38 + 35 * len(t), 760), column_config={
        rank_col: st.column_config.NumberColumn("Rank", format="%d"),
        "vs_frozen": st.column_config.TextColumn(
            "vs frozen", help=f"Change against the ranking frozen in {frozen_name or '—'} (▲ = moved up). "
                              "In revenue mode: against the frozen volume ranking, the revenue guess made before "
                              "any bookings were seen."),
        "active_surfaces": st.column_config.NumberColumn(
            "Active surfaces", format="%d",
            help="Deduplicated physical playing surfaces excluding permanently locked (>=90%) dead courts."),
        "booked_inr_floor_month": st.column_config.NumberColumn(
            "Prime Floor ₹ / mo", format="₹%d",
            help="Prime-hours (Mon–Sat 6 PM–12 AM + Sun All Day) one-off bookings at cheapest listing price."),
        "booked_inr_month": st.column_config.NumberColumn(
            "Prime ₹ / mo (cleaned)", format="₹%d",
            help=f"Primary metric ({basis}): Mon–Sat 6 PM–12 AM + Sun All Day booked ₹ on deduplicated active "
                 "surfaces (excludes dead courts, 9v9 composite dupes, and venue closures)."),
        "booked_inr_per_surface_month": st.column_config.NumberColumn(
            "Prime ₹ / surface", format="₹%d",
            help="Prime ₹ / mo divided by active physical surfaces — normalises revenue by venue inventory."),
        "fullday_booked_inr_month": st.column_config.NumberColumn(
            "Full-Day Cleaned ₹ / mo", format="₹%d",
            help="Full-day cleaned ceiling ₹ / mo (deduplicated surfaces, dead courts + school/college weekday "
                 "05–16 standing blocks removed), shown alongside Prime ₹ for comparison."),
        "booked_inr_raw_month": st.column_config.NumberColumn(
            "Raw ₹ / mo (uncleaned)", format="₹%d",
            help="Uncleaned raw sum of every slot flagged booked across all sport listings (for reference only)."),
        "days_1_3_oneoff_runrate_month": st.column_config.NumberColumn(
            "Prime D1–3 run-rate ₹", format="₹%d",
            help="Prime-window one-off bookings on Days 1–3 ahead scaled to 30 days (short-lead proxy)."),
        "fullday_util_pct": st.column_config.NumberColumn(
            "Full-Day Util", format="%.0f%%",
            help="Full-day cleaned utilisation (excluding dead courts, closures, and school/college daytime blocks)."),
        "blocked_pct": st.column_config.NumberColumn(
            "Blocked hrs %", format="%.0f%%",
            help="Share of listed physical surface hours removed as non-customer blocks."),
        "booked_inr_month_fwd": st.column_config.NumberColumn(
            "Booked ₹ (next 30 days)", format="₹%d",
            help="The forward view from the 3 Dec 2026 scrape, for comparison; it misses late bookings."),
        "prime_pct": st.column_config.NumberColumn("Prime 6–10 PM", format="%.0f%%",
                                                   help="Utilisation of slots starting 6:00–9:59 PM."),
        "host_type": st.column_config.TextColumn(
            "Host", help="school / college / mall / standalone, parsed from the venue's name and address."),
        "venue_age_months": st.column_config.NumberColumn(
            "Age (months)", format="%.0f", help="Months since the venue's first booked slot in the history."),
        "status": st.column_config.TextColumn("Data note"),
        "utilisation_pct": st.column_config.NumberColumn(
            "Utilisation", format="%.0f%%",
            help=f"Booked ÷ available court-hours, {basis.split(' (')[0]} (includes standing blocks)."),
        "oneoff_pct": st.column_config.NumberColumn(
            "One-off bookings", format="%.0f%%",
            help="Utilisation from bookings that are not standing weekly blocks (academies, memberships, "
                 "school hours…)" + (", last 8 weeks." if hist else ".")),
        "yield_pct": st.column_config.NumberColumn("Yield", format="%.0f%%", help="Booked ₹ ÷ full rate-card ₹."),
        "booked_inr_per_court_hour": st.column_config.NumberColumn(
            "₹ per court-hour", format="₹%d",
            help="Booked ₹ ÷ available court-hours: earnings per unit of capacity."),
        "expected_pct": st.column_config.NumberColumn(
            "Expected (model)", format="%.0f%%",
            help="Utilisation the demand model predicts from the venue's location (and, in the new feature set, "
                 "its host type and age), by a model that never saw this venue (32-fold cross-validation, "
                 "demand_model.py)."),
        "utilisation_vs_expected_pts": st.column_config.NumberColumn(
            "vs expected", format="%+.0f pts", help="Actual minus expected utilisation."),
        "verdict": "Verdict",
        "expected_booked_inr_month": st.column_config.NumberColumn(
            "Expected ₹ / month", format="₹%d",
            help="What this venue's courts, hours and rate card would earn at the expected utilisation."),
        "revenue_pct_of_expected": st.column_config.ProgressColumn(
            "Revenue vs expected", format="%d%%", min_value=0, max_value=200,
            help="Booked ₹ as a % of expected ₹. 100% = earns what its location predicts; fair to small "
                 "venues, unlike a ₹ gap."),
        "venue": "Venue", "city": "City",
        "location_score": st.column_config.NumberColumn(
            "Location score", format="%+.2f", help="Weighted sum of the standardised signals (0 = average venue)."),
        "rivals_demand_pctile": st.column_config.ProgressColumn(
            "Overall Demand Pctile", min_value=0, max_value=100, format="%.0fth",
            help="0–100 percentile from the Rivals-Only Ridge model (trained strictly on 542 completed 28-day Hudle + 222 Playo rivals)."),
        "badminton_pctile": st.column_config.NumberColumn("Badminton Pctile", format="%.0fth"),
        "turf_pctile": st.column_config.NumberColumn("Turf Pctile", format="%.0fth"),
        "pickleball_pctile": st.column_config.NumberColumn("Pickleball Pctile", format="%.0fth"),
        "turf_eq": st.column_config.NumberColumn("Turf-eq courts", format="%.1f"),
        "location_multiplier": st.column_config.NumberColumn("Location ×", format="%.2f"),
        "volume_index": st.column_config.NumberColumn("Volume index", format="%.1f",
                                                      help="Turf-eq courts × location multiplier."),
        "rival_booked_pct": st.column_config.NumberColumn(f"Rival booked % ({km})", format="%.0f%%",
                                                          help="Shrunk toward the all-city rate where few slots "
                                                               "were observed."),
        "students_10": st.column_config.NumberColumn(f"Schools + colleges ({m} min)", format="%d"),
        "offices_10": st.column_config.NumberColumn(f"Offices ({m} min)", format="%d"),
        "apartments_10": st.column_config.NumberColumn(f"Apartment blocks ({m} min)", format="%d"),
        "rival_turf_eq_5km": st.column_config.NumberColumn(f"Rival turf-eq ({km})", format="%.0f"),
        "sister_venues_5km": st.column_config.NumberColumn(f"Other PlayAll ({km})", format="%d"),
        "own_playo_rating_count": st.column_config.NumberColumn(
            "Own Playo ratings", format="%d", help="Not used in the score. A rough popularity check."),
        "relative_affluence": st.column_config.NumberColumn(
            "Affluence (× city)", format="%.2f",
            help="Locality residential sale ₹/sq ft ÷ the city's benchmark (team research, Housing.com)."),
        "sale_price_sqft": st.column_config.NumberColumn("Sale ₹/sq ft", format="₹%d"),
        "pop_catchment": st.column_config.NumberColumn(f"Residents ({m} min drive)", format="localized"),
        "affluence_rent_vs_noida73": st.column_config.NumberColumn(
            "Affluence / Cost (× Noida 73)", format="%.2f×",
            help="Keshav's method: Meta RWI ÷ effective rent, indexed so PlayAll Noida 73 = 1.00×."),
        "affluence_rent_ratio": st.column_config.NumberColumn(
            "Affluence / Rent ratio", format="%.2f",
            help="(Meta RWI × 100) ÷ effective rent (₹/sq.ft/mo)."),
        "rwi_car15": st.column_config.NumberColumn("Meta RWI (15-min)", format="%.2f"),
        "effective_rent_sqft": st.column_config.NumberColumn(
            "Eff. rent ₹/sq ft", format="₹%.0f",
            help="Market rent guardrail × 0.35 for school/college institutional ties; 1.0× for standalone/mall."),
        "rent_sqft": st.column_config.NumberColumn("Market rent ₹/sq ft", format="₹%.0f"),
        "breakeven_util_pct": st.column_config.NumberColumn(
            "Break-Even Util %", format="%.1f%%",
            help="(Est. monthly rent + ₹75k fixed opex) ÷ Full-day list rate-card. Lower is safer."),
        "hudle_floor_util_pct": st.column_config.NumberColumn(
            "Hudle Active Exp %", format="%.1f%%",
            help="Expected 28d occupancy calibrated strictly on active completed Hudle venues (aggregator-only floor)."),
        "viability_margin_pts": st.column_config.NumberColumn(
            "Safety Margin (pts)", format="%+.1f",
            help="Hudle Active Exp % minus Break-Even Util %. Higher = stronger economic buffer over rent."),
        "est_monthly_cost_inr": st.column_config.NumberColumn("Est. Cost / mo", format="₹%d"),
        "est_ratecard_inr_mo": st.column_config.NumberColumn(
            "Full-Day Rate-Card / mo", format="₹%d",
            help="Physical bookable court-hours × list rate (zero forward bookings used)."),
        "data_flags": "Data flags",
    })
    st.download_button("Download this ranking (CSV)", t[cols].to_csv(index=False).encode("utf-8"),
                       file_name=f"playall_existing_ranking_{q['rank_by']}.csv", mime="text/csv")


def render_ex_why(sub: pd.DataFrame, q: dict) -> None:
    rank_col, _ = _rank_col(q["rank_by"])
    order = [_short(v) for v in sub.sort_values("location_score", ascending=False)["venue"]]
    rows = [{"venue": _short(r["venue"]), "signal": SM_LABEL[f], "group": SM_GROUP.get(f, "Other"),
             "contribution": q["weights"][f] * r[f], "z": r[f]}
            for _, r in sub.iterrows() for f in q["weights"] if q["weights"][f] != 0]
    df = pd.DataFrame(rows)
    labels = SM_GROUPS
    colors = CURVE_COLORS_DARK if _is_dark_theme() else CURVE_COLORS_LIGHT
    st.markdown("Each bar splits a venue's **location score** into its signals. Bars to the right push the venue "
                "up, bars to the left pull it down; the black tick is the total. Signals are standardised, so "
                "0 means an average PlayAll venue.")
    bars = alt.Chart(df).mark_bar().encode(
        y=alt.Y("venue:N", sort=order, title=None),
        x=alt.X("contribution:Q", stack="zero", title="Contribution to location score"),
        color=alt.Color("group:N", scale=alt.Scale(domain=labels, range=colors),
                        legend=alt.Legend(orient="top", title=None, columns=3)),
        tooltip=[alt.Tooltip("venue:N", title="Venue"), alt.Tooltip("signal:N", title="Signal"),
                 alt.Tooltip("contribution:Q", title="Contribution", format="+.2f"),
                 alt.Tooltip("z:Q", title="Signal vs average (std units)", format="+.2f")],
    )
    tot = alt.Chart(sub.assign(venue_s=[_short(v) for v in sub["venue"]])).mark_tick(
        color="black", thickness=2.5, size=16).encode(
        y=alt.Y("venue_s:N", sort=order), x="location_score:Q",
        tooltip=[alt.Tooltip("venue_s:N", title="Venue"), alt.Tooltip("location_score:Q", title="Total", format="+.2f")])
    st.altair_chart((bars + tot).properties(height=24 * len(order) + 60), width="stretch")
    if q["rank_by"] == "volume":
        st.caption("Volume rank also multiplies by court capacity, so a big venue in an average location can "
                   "out-rank a small venue in a strong one.")


def render_ex_sensitivity(sub: pd.DataFrame, q: dict) -> None:
    rank_col, _ = _rank_col(q["rank_by"])
    n = len(sub)
    stab, top = rank_stability(sub, q["weights"], q["rank_by"])
    s = sub.join(stab)
    s["venue_s"] = [_short(v) for v in s["venue"]]
    order = list(s.sort_values(rank_col)["venue_s"])

    st.markdown(f"#### 1. How stable is each rank?\nEvery weight was redrawn {STABILITY_DRAWS} times, anywhere "
                "between 0 and twice its current setting. The bar spans the middle 80% of the ranks each venue "
                "got; the dot is its rank with the current weights.")
    base = alt.Chart(s).encode(y=alt.Y("venue_s:N", sort=order, title=None))
    band = base.mark_rule(strokeWidth=6, opacity=0.35, color="#5b6c8f").encode(
        x=alt.X("rank_p10:Q", title="Rank (1 = best)", scale=alt.Scale(domain=[1, n])), x2="rank_p90:Q")
    dot = base.mark_point(filled=True, size=70, color="#111").encode(
        x=f"{rank_col}:Q",
        tooltip=[alt.Tooltip("venue_s:N", title="Venue"), alt.Tooltip(f"{rank_col}:Q", title="Current rank"),
                 alt.Tooltip("rank_p10:Q", title="Best 10%", format=".0f"),
                 alt.Tooltip("rank_p90:Q", title="Worst 10%", format=".0f"),
                 alt.Tooltip("top_share:Q", title=f"In top {top}", format=".0%")])
    st.altair_chart((band + dot).properties(height=22 * n + 50), width="stretch")
    robust = s[s["top_share"] >= 0.8].sort_values(rank_col)["venue_s"].tolist()
    if robust:
        st.caption(f"In the top {top} in at least 80% of weight draws: **{', '.join(robust)}**.")

    st.markdown("#### 2. Sweep one weight")
    c1, c2 = st.columns([1, 2])
    feat = c1.selectbox("Signal", [f for f, *_ in SM_SIGNALS], format_func=SM_LABEL.get, key="ex_sweep_feat")
    pick = c2.multiselect("Venues", order, default=order[:8], key="ex_sweep_venues")
    sign = dict((f, sg) for f, *_, sg in SM_SIGNALS)[feat]
    rows = []
    for v in range(0, 55, 5):
        raw = dict(q["raw"])
        raw[feat] = sign * v
        tot = sum(abs(x) for x in raw.values())
        if tot == 0:
            continue
        r2 = sm.score(sub, {k: x / tot for k, x in raw.items()})
        rows += [{"weight": v, "venue": _short(a), "rank": b} for a, b in zip(r2["venue"], r2[rank_col])
                 if _short(a) in pick]
    if rows and pick:
        df = pd.DataFrame(rows)
        lines = alt.Chart(df).mark_line(point=True).encode(
            x=alt.X("weight:Q", title=f"Weight on {SM_LABEL[feat].lower()} (others fixed)"),
            y=alt.Y("rank:Q", title="Rank", scale=alt.Scale(reverse=True, domain=[1, n])),
            color=alt.Color("venue:N", legend=alt.Legend(orient="right", title=None)),
            tooltip=["venue:N", "weight:Q", "rank:Q"])
        cur = alt.Chart(pd.DataFrame({"w": [abs(q["raw"][feat])]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x="w:Q")
        st.altair_chart((lines + cur).properties(height=320), width="stretch")
        st.caption("Dashed line = current setting.")

    st.markdown("#### 3. Drop one signal at a time")
    out = pd.DataFrame({"Venue": s["venue_s"], "Current rank": s[rank_col]})
    for f in q["weights"]:
        w2 = {k: (0.0 if k == f else v) for k, v in q["weights"].items()}
        if not any(w2.values()):
            continue
        r2 = sm.score(sub, w2)[rank_col].to_numpy()
        out[SM_LABEL[f]] = s[rank_col].to_numpy() - r2
    st.dataframe(out.sort_values("Current rank"), hide_index=True, width="stretch",
                 height=min(38 + 35 * len(out), 560),
                 column_config={c: st.column_config.NumberColumn(c, format="%+d") for c in out.columns[2:]})
    st.caption("Places gained (+) or lost (−) when that signal is removed. A large number means the venue's rank "
               "rests on that one signal.")


def render_ex_validation(sub: pd.DataFrame, q: dict, outcomes: tuple, frozen: tuple | None) -> None:
    rank_col, score_col = _rank_col(q["rank_by"])
    src, a = outcomes
    if a is not None:
        df = sub.merge(a[[c for c in a.columns if c not in sub.columns or c == "site_id"]], on="site_id", how="inner")
        if "monthly_revenue" in df:
            df["revenue_per_turf_eq"] = df["monthly_revenue"] / df["turf_eq"]
        if "months_open_at_start" in df:
            df = df[~(df["months_open_at_start"] < sm.MIN_MONTHS_OPEN)]
        loc_t = sm._first(df, ["occupancy", "revenue_per_turf_eq", "busy_tier"], min_n=5)
        vol_t = sm._first(df, ["monthly_revenue", "overall_tier"], min_n=5)
        target = loc_t if q["rank_by"] in ("location", "affluence_rent", "breakeven") else vol_t
        if target is None:
            st.warning(f"{src} has fewer than 5 usable venues for this ranking yet.")
            return
        r_now, n = sm._spearman(df[score_col], df[target])
        r_frz, _ = sm._spearman(df["frozen_val"], df[target])
        cards = [("Outcome data", src, f"compared on {n} venues · target {target}"),
                 ("Current settings", f"{r_now:+.2f}", "rank correlation with actual (1 = perfect)"),
                 ("Frozen ranking", f"{r_frz:+.2f}", frozen[0] if frozen else "")]
        if q["rank_by"] == "volume":
            r_base, _ = sm._spearman(df["turf_eq"], df[target])
            cards.append(("Baseline: courts only", f"{r_base:+.2f}", "the model has to beat this"))
        kpi_cards(cards)
        df["venue_s"] = [_short(v) for v in df["venue"]]
        ch = alt.Chart(df).mark_circle(size=90, opacity=0.8).encode(
            x=alt.X(f"{rank_col}:Q", title="Predicted rank (current settings)", scale=alt.Scale(reverse=False)),
            y=alt.Y(f"{target}:Q", title=target.replace("_", " ")),
            tooltip=["venue_s:N", f"{rank_col}:Q", f"{target}:Q"])
        st.altair_chart(ch.properties(height=340), width="stretch")
        st.caption("Tuning the sliders until this looks good is over-fitting. The honest score is the frozen "
                   "ranking's. Run `site_model.py validate` for weights that are checked on venues left out.")
        return

    st.info("**Waiting for PlayAll's results.** Either fill `data/pilot/playall_actuals.csv` with figures, or ask "
            "the CEO to rate each venue 1–5 in `data/pilot/ceo_ratings.csv` (busy for its size, and overall). "
            "This tab then shows how well the frozen ranking and the current settings match reality."
            + (f" ({src})" if src else ""))
    tpl = DATA_DIR / "ceo_ratings_TEMPLATE.csv"
    if tpl.exists():
        st.download_button("Download the CEO rating form (CSV)", tpl.read_bytes(), file_name="ceo_ratings.csv",
                           mime="text/csv")
    st.markdown("#### Interim check: PlayAll's own Playo rating counts")
    d = sub.dropna(subset=["own_playo_rating_count"]).copy()
    if len(d) >= 5:
        r_now, n = sm._spearman(d["location_score"], d["own_playo_rating_count"])
        r_frz, _ = sm._spearman(d["frozen_location"], d["own_playo_rating_count"])
        kpi_cards([("Venues listed on Playo", str(n), "with a rating count"),
                   ("Current settings", f"{r_now:+.2f}", "rank correlation, location score vs ratings"),
                   ("Frozen ranking", f"{r_frz:+.2f}", frozen[0] if frozen else "")])
        d["venue_s"] = [_short(v) for v in d["venue"]]
        ch = alt.Chart(d).mark_circle(size=90, opacity=0.8).encode(
            x=alt.X("rank_location:Q", title="Predicted location rank"),
            y=alt.Y("own_playo_rating_count:Q", title="Ratings on PlayAll's Playo listing",
                    scale=alt.Scale(type="symlog")),
            tooltip=["venue_s:N", "rank_location:Q", "own_playo_rating_count:Q"])
        st.altair_chart(ch.properties(height=300), width="stretch")
        st.caption("A weak proxy: rating counts grow with time open and with how much a venue pushes Playo. Use it "
                   "as a sanity check only.")


FEATURES_DIR = Path(__file__).parent / "data" / "features"


def render_site_check(sub: pd.DataFrame) -> None:
    """Pipeline 5a (Sentinel-2 land cover + OSM access) and 5b (Gemini scorecard) for each venue."""
    ctx_p, card_p = FEATURES_DIR / "site_context.csv", FEATURES_DIR / "site_scorecard.csv"
    if not ctx_p.exists():
        st.info("Run `.venv\\Scripts\\python.exe -m pipelines site` (satellite land cover and road access), then "
                "`-m pipelines site_vision` (Gemini scorecard; needs GEMINI_API_KEY in .env).")
        return
    ctx = pd.read_csv(ctx_p)
    ids = "S" + sub["site_id"].astype(int).astype(str).str.zfill(2)
    ctx = ctx[ctx["loc_id"].isin(set(ids))]
    card = pd.read_csv(card_p) if card_p.exists() else pd.DataFrame(columns=["loc_id"])
    t = ctx.merge(card.drop(columns=[c for c in ("name", "city") if c in card], errors="ignore"),
                  on="loc_id", how="left")
    street_p = FEATURES_DIR / "street_scorecard.csv"
    if street_p.exists():
        stc = pd.read_csv(street_p).drop(columns=["name", "city"], errors="ignore")
        t = t.merge(stc, on="loc_id", how="left")
    st.markdown("A desk pre-screen of each venue's immediate surroundings: Sentinel-2 land cover read at 20 m, "
                "OpenStreetMap road access, and a Gemini score of the satellite image against a fixed rubric. "
                "At this resolution it shows land cover and the street grid, not gates or parking bays, so use it "
                "to decide where to look closer, not as a site visit. **Not used in the location score.**")
    cols = [c for c in ["name", "city", "overall_score", "visit_priority", "open_land_score", "road_access_score",
                        "surroundings_score", "parking_score", "confidence", "frac_built_150m",
                        "frac_open_ground_150m", "unbuilt_m2_150m", "road_class", "road_dist_m", "major_road_dist_m",
                        "parking_within_300m", "inside", "red_flags", "photos", "street_road_score",
                        "street_access_score", "street_visibility_score"] if c in t.columns]
    st.dataframe(t[cols].sort_values("overall_score", ascending=False) if "overall_score" in t else t[cols],
                 hide_index=True, width="stretch", height=min(38 + 35 * len(t), 520), column_config={
        "name": "Venue", "city": "City",
        "overall_score": st.column_config.NumberColumn("AI overall (1–5)", format="%d"),
        "open_land_score": st.column_config.NumberColumn("Open land", format="%d"),
        "road_access_score": st.column_config.NumberColumn("Road access", format="%d"),
        "surroundings_score": st.column_config.NumberColumn("Surroundings", format="%d"),
        "parking_score": st.column_config.NumberColumn("Parking", format="%d"),
        "frac_built_150m": st.column_config.NumberColumn("Built ≤150 m", format="percent"),
        "frac_open_ground_150m": st.column_config.NumberColumn("Open ground ≤150 m", format="percent"),
        "unbuilt_m2_150m": st.column_config.NumberColumn("Unbuilt m² ≤150 m", format="localized"),
        "road_dist_m": st.column_config.NumberColumn("Nearest road (m)", format="%d"),
        "major_road_dist_m": st.column_config.NumberColumn("Main road (m)", format="%d"),
        "parking_within_300m": st.column_config.NumberColumn("Parking ≤300 m", format="%d"),
        "inside": "Pin sits inside", "red_flags": "AI red flags",
        "photos": st.column_config.NumberColumn("Street photos", format="%d"),
        "street_road_score": st.column_config.NumberColumn("Street: road", format="%d"),
        "street_access_score": st.column_config.NumberColumn("Street: access", format="%d"),
        "street_visibility_score": st.column_config.NumberColumn("Street: visibility", format="%d")})
    pick = st.selectbox("Look at one venue", t["name"].tolist(), key="ex_site_pick")
    r = t[t["name"] == pick].iloc[0]
    c1, c2 = st.columns([1, 2])
    img = Path(__file__).parent / str(r.get("thumbnail", ""))
    if img.is_file():
        c1.image(str(img), caption=f"Sentinel-2, {r.get('s2_date', '')} · 1 km box · 20 m pixels", width=300)
    lines = [f"**{k.replace('_', ' ').title()}** {int(r[k + '_score'])}/5 · {r.get(k + '_evidence', '')}"
             for k in ("open_land", "road_access", "surroundings", "parking", "overall")
             if pd.notna(r.get(k + "_score"))]
    c2.markdown("\n\n".join(lines) if lines else "No AI scorecard yet for this venue.")
    if isinstance(r.get("model_version"), str):
        c2.caption(f"{r['model_version']} · rubric {r.get('rubric_version', '')} · confidence {r.get('confidence', '')}")
    if isinstance(r.get("photo_paths"), str) and r["photo_paths"]:
        st.markdown("**Street level** (Mapillary)")
        paths = [Path(__file__).parent / x for x in r["photo_paths"].split(";")]
        cols = st.columns(len(paths))
        for col, path in zip(cols, paths):
            if path.is_file():
                col.image(str(path), width="stretch")
        st.markdown("\n\n".join(
            f"**{k.title()}** {int(r[f'street_{k}_score'])}/5 · {r.get(f'street_{k}_evidence', '')}"
            for k in ("road", "visibility", "access", "parking", "activity") if pd.notna(r.get(f"street_{k}_score"))))
        st.caption(f"Photos © Mapillary contributors, CC BY-SA 4.0 · {r.get('street_model_version', '')} · "
                   f"confidence {r.get('street_confidence', '')}")
    elif "photos" in r and r.get("photos") == 0:
        st.caption("No Mapillary street photos within 300 m of this venue.")


def render_ex_method(q: dict, frozen: tuple | None) -> None:
    st.markdown(
        f"**Location score** = Σ weight × signal, each signal standardised across the venues (0 = average). "
        f"Schools, offices and housing are counted inside each venue's {q['catch_min']}-min Valhalla drive-time area "
        "from OpenStreetMap (log scale). Rival booking rate = share of rival weekday 6–10 pm Playo slots booked "
        f"within {q['radius']:g} km, pulled toward the all-city rate where few slots were seen. Rival and other-PlayAll "
        "courts are turf-equivalent courts within the same radius.\n\n"
        "**Volume index** = turf-equivalent courts × location multiplier (0.5 for the weakest location up to 1.5 for "
        "the strongest).\n\n"
        f"**Frozen ranking:** `{frozen[0] if frozen else 'none yet'}` was saved before any PlayAll results were seen. "
        "The sidebar's default settings reproduce it exactly. 'vs frozen' shows how your settings move each venue.")
    st.markdown("#### What would improve this model")
    st.dataframe(pd.DataFrame([
        ("PlayAll results per venue: figures, or CEO 1–5 ratings", "CEO", "Missing",
         "Without it the weights are judgement. With it they are measured."),
        ("Population inside each drive-time area (WorldPop)", "Pipelines", "Done",
         "A signal at weight 0 until the weights are aligned."),
        ("PlayAll's own Playo slot bookings (same scraper as rivals)", "Team", "Missing",
         "A performance proxy within days."),
        ("School and office counts for the 6 flagged Noida / Greater Noida venues (Google Places)", "Team",
         "Missing", "OSM gaps currently make them 'average'."),
        ("Re-snapped pins for Gaurcity 1 and Noida 105", "Team", "Missing", "Their drive-time areas are too small."),
        ("More slot-scrape dates (2–3 weeks), with dates recorded", "Team", "4 dates", "Steadier booking rates."),
        ("Affluence: locality property prices", "Team", "27 of 32 venues (Housing.com)",
         "Now a signal at weight 0; candidate neighbourhoods still need prices."),
        ("Opening month, operating hours, host type (school / standalone / mall)", "CEO", "Missing",
         "Separates location from operations."),
    ], columns=["Input", "From", "Status", "Why it matters"]), hide_index=True, width="stretch")


def render_existing_section() -> None:
    mkt_sig = mk.data_signature()
    mkt = load_market(mkt_sig)
    st.title("Existing PlayAll venues: how we rank them")
    if mkt is None:
        st.error("This section needs the team's scrape in data/pilot/scraped_data/.")
        return
    q = existing_sidebar(mkt)
    venues = load_venues(_file_mtime(VENUES_CSV), mkt_sig, "inventory")
    feats = site_features_cached(mkt_sig, q["catch_min"], q["radius"], q["ignore_poi"], q["booking_city"])
    sub = feats if not q["cities"] else feats[feats["city"].isin(q["cities"])]
    sub = sm.score(sub.reset_index(drop=True), q["weights"])
    rev = load_revenue(_files_sig([VENUE_PERF, VENUE_PERF_HIST, *sorted(sm.PRED_DIR.glob("revenue_ranking_*.csv"))]))
    if rev is not None:
        sub = sub.merge(rev, on="site_id", how="left")
        sub["rank_revenue"] = sub["booked_inr_month"].rank(ascending=False, method="min",
                                                           na_option="bottom").astype(int)
        if q["dm_key"] and "verdict" in sub:
            sub = apply_demand_model(sub, q["dm"], q["dm_key"])
    elif q["rank_by"] == "revenue":
        st.warning("No scraped revenue yet (run revenue.py). Ranking by volume instead.")
        q["rank_by"] = "volume"
    if ECON_METHODS_CSV.exists():
        econ = pd.read_csv(ECON_METHODS_CSV)
        drop_dup = [c for c in econ.columns if c in sub.columns and c != "site_id"]
        sub = sub.merge(econ.drop(columns=drop_dup), on="site_id", how="left")
    for rk_col, sc_col in (("rank_affluence_rent", "affluence_rent_vs_noida73"), ("rank_breakeven", "viability_margin_pts")):
        if sc_col in sub.columns:
            sub[rk_col] = sub[sc_col].rank(ascending=False, method="min", na_option="bottom").astype(int)
        else:
            sub[rk_col] = sub["rank_location"] if "rank_location" in sub else np.arange(1, len(sub) + 1)
    rank_col, score_col = _rank_col(q["rank_by"])

    frozen = load_frozen(_files_sig(sorted(sm.PRED_DIR.glob("site_predictions_*.csv"))))
    if frozen:
        f = frozen[1].set_index("site_id")
        # Revenue mode compares with the frozen volume ranking: the model's revenue guess before bookings.
        sub["frozen_val"] = sub["site_id"].map(f["volume_index" if q["rank_by"] == "revenue" else score_col])
        sub["frozen_location"] = sub["site_id"].map(f["location_score"])
        sub["frozen_rank"] = sub["frozen_val"].rank(ascending=False, method="min")
    else:
        sub["frozen_val"] = sub["frozen_location"] = sub["frozen_rank"] = np.nan
    outcomes = load_outcomes(_files_sig([sm.ACTUALS, sm.CEO_RATINGS]))

    n = len(sub)
    st.markdown(
        "**Model & Training Dataset:** Venues are ranked by **RidgeRivalsOnly** (L2-regularised Ridge regression, "
        "fitted overall and separately for **Badminton**, **Turfs**, and **Pickleball**) across **14 location & venue "
        "features** — 15-min drive catchment population, household density, young share (14–30), working-age share, "
        "rival peak booking rate, competitor venue count & court capacity, PlayAll overlap, 10-min OSM schools & "
        "offices, host type, venue age, and deduplicated physical court inventory. The model is trained **100% on "
        "completed rival bookings** (**542 Hudle Delhi NCR venues with 28 completed past days** of actual slot "
        "occupancy + **222 Playo rivals**, 764 rivals total) with **zero forward-looking PlayAll data and zero "
        "synthetic data**. Verified **5-fold out-of-sample CV** strictly on the 542 completed 28-day Hudle venues: "
        "**Overall ρ = +0.435** (+0.472 on active venues ≥ 1 hr/day, *p* = 2.1×10⁻²⁶), **Turfs ρ = +0.513** (*n*=294), "
        "**Badminton ρ = +0.442** (+0.508 active, *n*=159), and **Pickleball ρ = +0.411** (*n*=219)."
    )

    with st.expander("Historical ground-truth check — PlayAll Noida 73 (only live trading site with past scrapes)", expanded=True):
        val_rows = pd.DataFrame([
            {
                "PlayAll Noida 73 (Past Scrape)": "Combined — All Active Sports (365d)",
                "Model Demand Pctile": "62nd",
                "Actual Util (Past)": "40.8%",
                "Expected (Hudle Active Scale)": "20.0%",
                "Gap (Actual − Expected)": "+20.8 pts",
                "Assessment": "Directionally right (above-avg venue); ~2× higher % due to channel scale",
            },
            {
                "PlayAll Noida 73 (Past Scrape)": "↳ Badminton (4 courts, 365d)",
                "Model Demand Pctile": "41st",
                "Actual Util (Past)": "70.2%",
                "Expected (Hudle Active Scale)": "23.0%",
                "Gap (Actual − Expected)": "+47.2 pts",
                "Assessment": "Under-predicted — strong local academy/repeat demand + 100% channel capture",
            },
            {
                "PlayAll Noida 73 (Past Scrape)": "↳ Box Cricket (1 turf, 365d)",
                "Model Demand Pctile": "48th",
                "Actual Util (Past)": "44.3%",
                "Expected (Hudle Active Scale)": "13.6%",
                "Gap (Actual − Expected)": "+30.7 pts",
                "Assessment": "Mid-pack rank is reasonable; absolute % higher due to 100% channel capture",
            },
            {
                "PlayAll Noida 73 (Past Scrape)": "↳ Pickleball (3 courts, 242d)",
                "Model Demand Pctile": "64th",
                "Actual Util (Past)": "9.4%",
                "Expected (Hudle Active Scale)": "14.2%",
                "Gap (Actual − Expected)": "-4.8 pts",
                "Assessment": "Close on % (matches 9.4% Hudle-all); still ramping up since Apr 2026",
            },
        ])
        st.dataframe(val_rows, hide_index=True, width="stretch")
        st.markdown(
            "**Is the result correct or not?** **Partially — right on overall direction, off on absolute % scale and Badminton rank.** "
            "The model correctly flags Noida 73 as an above-average venue overall (62nd percentile vs. 40.8% actual utilisation) and lands within 4.8 pts on Pickleball (9.4% actual vs. 14.2% Hudle-active / 9.4% Hudle-all). "
            "However, it **under-predicts Badminton** (41st pctile vs. 70.2% actual) and **under-states absolute utilisation by ~2×–3×** on mature sports because Hudle's 28-day baseline only sees bookings placed via the Hudle aggregator (19.3% active mean), whereas PlayAll's API sees 100% of bookings (app + walk-ins + academies). "
            "*Note: FPGS Gurugram 64 was excluded from validation because it had 0 / 3,192 bookings over 21 days (not trading yet).*"
        )

    if ECON_BENCHMARK_JSON.exists():
        import json as _json
        bm = _json.loads(ECON_BENCHMARK_JSON.read_text(encoding="utf-8"))
        cv_m = {m["id"]: m for m in bm.get("hudle_542_cv_benchmark", {}).get("methods", [])}
        n73_bm = bm.get("playall_noida73_check", {})
        with st.expander("3-Method Benchmark (542 Completed Hudle Venues + Noida 73 Ground Truth)", expanded=False):
            m1 = cv_m.get("current_demand", {})
            m2 = cv_m.get("teammate_affluence_rent", {})
            m3 = cv_m.get("improved_breakeven_demand", {})
            bm_df = pd.DataFrame([
                {
                    "Method": "1. Current: RidgeRivalsOnly (14 features)",
                    "542-Hudle OOS ρ": f"{m1.get('oos_rho_all', 0):+.3f}",
                    "Active-285 OOS ρ": f"{m1.get('oos_rho_active', 0):+.3f}",
                    "Noida 73 Score & Rank": f"62nd pct (#{n73_bm.get('method_1_rank_of_32', '—')} of 32) · Hudle exp 20.0%",
                    "Verdict": "Best pure demand/occupancy predictor; separates Noida 73 clearly.",
                },
                {
                    "Method": "2. Keshav's Method: Affluence / Cost (vs. Noida 73)",
                    "542-Hudle OOS ρ": f"{m2.get('oos_rho_all', 0):+.3f} (mkt-only {m2.get('market_rent_only_rho_all', 0):+.3f})",
                    "Active-285 OOS ρ": f"{m2.get('oos_rho_active', 0):+.3f} (mkt-only {m2.get('market_rent_only_rho_active', 0):+.3f})",
                    "Noida 73 Score & Rank": f"{n73_bm.get('method_2_vs_noida73', 1.0):.2f}× (#{n73_bm.get('method_2_rank_of_33', '—')} of 33)",
                    "Verdict": "Good price-vs-rent intuition, but needs catchment & competition controls when used standalone.",
                },
                {
                    "Method": "3. Combined Build: Break-Even % + Rivals Demand",
                    "542-Hudle OOS ρ": f"Demand {m3.get('demand_oos_rho_all', 0):+.3f} (Margin {m3.get('oos_rho_all', 0):+.3f})",
                    "Active-285 OOS ρ": f"Demand {m3.get('demand_oos_rho_active', 0):+.3f}",
                    "Noida 73 Score & Rank": f"Break-even {n73_bm.get('method_3_breakeven_util_pct', 0):.1f}% vs. Actual {n73_bm.get('actual_365d_util_pct', 40.8):.1f}%",
                    "Verdict": "Builds on Keshav's insight: preserves +0.435/+0.472 demand accuracy & adds real rent hurdle (46.2% BE vs. 40.8% Noida 73 actual).",
                },
            ])
            st.dataframe(bm_df, hide_index=True, width="stretch")
            st.caption(
                "Switch **Rank venues by** in the left sidebar to test any of the 3 methods across all 32 venues."
            )

    if n < 3:
        st.warning("Pick at least 3 venues to rank.")
        _ex_remember()
        return

    fmap = build_existing_map(sub, q, mkt)
    st_folium(fmap, key=f"ex_map_{q['focus']}", height=560, use_container_width=True, returned_objects=[])

    tabs = st.tabs(["Ranking", "Why each venue ranks where it does", "Sensitivity", "Validation",
                    "Catchment detail", "Site check (satellite + AI)", "How it works & what would improve it"])
    with tabs[0]:
        render_ex_ranking(sub, q, frozen[0] if frozen else None)
    with tabs[1]:
        render_ex_why(sub, q)
    with tabs[2]:
        render_ex_sensitivity(sub, q)
    with tabs[3]:
        render_ex_validation(sub, q, outcomes, frozen)
    with tabs[4]:
        render_venues(venues, {"mkt": mkt})
    with tabs[5]:
        render_site_check(sub)
    with tabs[6]:
        render_ex_method(q, frozen)


# ════════════════════════════════════════════════════════════════════════════
# 8. SECTION ③: LOCATION LOOKUP (pipelines/lookup.py)
# ════════════════════════════════════════════════════════════════════════════

LOOKUP = "③ Location lookup: stats for any point"
CANDIDATES_EXTRA = Path(__file__).parent / "data" / "pipelines" / "candidates_extra.csv"
LOOKUP_DEFAULT = (28.5672, 77.3211)   # Noida Sector 18


def _lookup_ready() -> str | None:
    feats = Path(__file__).parent / "data" / "features"
    need = ["locations.csv", "affluence.csv", "competitors.csv"]
    missing = [n for n in need if not (feats / n).exists()]
    if missing:
        return ("Run the pipelines once first: `.venv\\Scripts\\python.exe -m pipelines all` "
                f"(missing {', '.join(missing)}).")
    try:
        import pyproj  # noqa: F401
        import rasterio  # noqa: F401
        import shapely  # noqa: F401
    except ImportError:
        return "Install the packages in requirements.txt: `pip install -r requirements.txt`."
    from pipelines.lookup import _full_rasters_present
    from pipelines.lookup_pack import INDEX
    if not INDEX.exists() and not _full_rasters_present():
        return ("The lookup pack (data/lookup_pack/) is missing. Build it once with "
                "`python -m pipelines lookup_pack` and commit the folder.")
    return None


class _NotCached(Exception):
    """Carries a lookup result that must not be cached (st.cache_data never caches an exception)."""

    def __init__(self, result: dict):
        super().__init__("partial lookup")
        self.result = result


@st.cache_data(show_spinner=False)
def _run_lookup_cached(lat: float, lon: float, name: str, city: str | None) -> dict:
    from pipelines.lookup import lookup
    r = lookup(lat, lon, name, city)
    if r.get("errors") or r.get("approx"):
        raise _NotCached(r)
    return r


def run_lookup(lat: float, lon: float, name: str, city: str | None) -> dict:
    """Complete results are cached; partial or approximate ones (routing server busy) are not, so
    pressing Get statistics again retries the server instead of replaying the failure."""
    try:
        return _run_lookup_cached(lat, lon, name, city)
    except _NotCached as e:
        return e.result


@st.cache_data(show_spinner=False)
def score_point(lat: float, lon: float, name: str, city: str, mkt_sig: float) -> pd.DataFrame | None:
    """Score the point with section ②'s default model, alongside that city's scope of neighbourhoods."""
    from pipelines.lookup import _sources
    from pipelines.neighbourhoods import ring_stats

    pilot = city in PILOT_CITIES
    base, _ = load_data(not pilot, _file_mtime(NEIGHBOURHOODS_CSV), "measured", _file_mtime(MEASURED_CSV))
    ref = base[base["city"] == city]
    if ref.empty:
        ref = base
    rings = ring_stats(_sources(lat, lon)[0].pop, lat, lon)
    state, tier = CITY_META.get(city, ("Unknown", "Tier 2"))
    row = {"hub_id": f"{city} · {name}", "city": city, "state": state, "tier": tier, "hub_name": name,
           "lat": lat, "lon": lon, **rings,
           "affluence_index": float(ref["affluence_index"].median()),
           "competitor_courts": float(ref["competitor_courts"].median()),
           "avg_peak_rate_inr": float(ref["avg_peak_rate_inr"].median()),
           "metro_walk_min": np.nan, "metro_dirs": 0}
    b = pd.concat([base, pd.DataFrame([row])], ignore_index=True)
    b = attach_market(b, mkt_sig, True)
    ov = dict(DEFAULT_OVERLAP, strength_src="inventory")
    venues = load_venues(_file_mtime(VENUES_CSV), mkt_sig, "inventory")
    s = compute_scores(b, DEFAULT_CATCH, DEFAULT_WEIGHTS, DEFAULT_DECAY)
    s = compute_overlap(s, venues, DEFAULT_CATCH, ov)
    s = finalize_scores(s, ov)
    return apply_rendition(s, "blended")


def _set_point_from_click() -> None:
    clk = (st.session_state.get("lk_map") or {}).get("last_clicked")
    if clk:
        st.session_state["lk_lat"] = round(float(clk["lat"]), 6)
        st.session_state["lk_lon"] = round(float(clk["lng"]), 6)


def _save_candidate(name: str, city: str, lat: float, lon: float) -> None:
    CANDIDATES_EXTRA.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{"name": name, "city": city, "lat": lat, "lon": lon}])
    if CANDIDATES_EXTRA.exists():
        old = pd.read_csv(CANDIDATES_EXTRA)
        row = pd.concat([old, row], ignore_index=True).drop_duplicates(["name", "city"], keep="last")
    row.to_csv(CANDIDATES_EXTRA, index=False)
    st.session_state["lk_saved"] = f"Saved “{name}” to data/pipelines/candidates_extra.csv"


def render_lookup_section() -> None:
    st.title("Location lookup: statistics for any point")
    st.caption("Click the map or type coordinates, then **Get statistics**. Drive-time areas come from the free "
               "Valhalla server. Population (WorldPop 2026) and affluence (Meta wealth index, GHSL building "
               "volume) come from the lookup pack, cut to the cities we cover; competitors from the pipeline files.")
    problem = _lookup_ready()
    if problem:
        st.error(problem)
        return
    st.session_state.setdefault("lk_lat", LOOKUP_DEFAULT[0])
    st.session_state.setdefault("lk_lon", LOOKUP_DEFAULT[1])
    sb = st.sidebar
    basemap = sb.selectbox("Basemap", list(BASEMAPS), index=list(BASEMAPS).index(DEFAULT_BASEMAP), key="lk_basemap")

    lat, lon = st.session_state["lk_lat"], st.session_state["lk_lon"]
    pick = make_base_map([lat, lon], 12, basemap)
    folium.Marker([lat, lon], tooltip="Selected point",
                  icon=folium.Icon(color="red", icon="crosshairs", prefix="fa")).add_to(pick)
    venues = load_venues(_file_mtime(VENUES_CSV), mk.data_signature(), "inventory")
    for v in venues.itertuples():
        folium.CircleMarker([v.lat, v.lon], radius=5, color="#111", fill=True, fill_color="#ffd200",
                            fill_opacity=1, tooltip=f"★ {v.venue_name}").add_to(pick)
    st_folium(pick, key="lk_map", height=380, use_container_width=True, returned_objects=["last_clicked"],
              on_change=_set_point_from_click)

    c1, c2, c3, c4 = st.columns([2, 1, 1, 1.4])
    name = c1.text_input("Name", value="Custom point", key="lk_name")
    c2.number_input("Latitude", key="lk_lat", format="%.6f", step=0.001)
    c3.number_input("Longitude", key="lk_lon", format="%.6f", step=0.001)
    known = sorted(set(CITY_META) | set(venues["city"]))
    city_opt = c4.selectbox("City", ["Auto (nearest known)"] + known, key="lk_city")
    go = st.button("Get statistics", type="primary")
    if go:
        st.session_state["lk_query"] = (round(st.session_state["lk_lat"], 6), round(st.session_state["lk_lon"], 6),
                                        name, None if city_opt.startswith("Auto") else city_opt)
    q = st.session_state.get("lk_query")
    if not q:
        st.info("Pick a point, then press **Get statistics**. The first lookup takes about 15 seconds while the "
                "population and affluence files load; later ones take a few seconds.")
        return
    from pipelines.lookup import OutsideCoverage
    with st.spinner("Computing drive-time areas, population, affluence and competitors…"):
        try:
            r = run_lookup(*q)
        except OutsideCoverage as e:
            st.warning(str(e))
            return
    if r.get("errors"):
        st.warning("Some parts failed: " + "; ".join(r["errors"]))
    if r.get("approx"):
        st.info("**Approximate:** the free routing server did not answer, so "
                + "; ".join(r["approx"]) + ". Population and rival counts below use those areas. "
                "Press **Get statistics** again in a minute for exact drive-time areas.")
    lat, lon, name, _ = q
    city = r["city"]

    def g(k, fmt="{:,.0f}"):
        v = r.get(k)
        return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)

    st.subheader(f"{name} · {city}")
    kpi_cards([
        ("Residents, 15-min drive", g("pop_car15"), f"{g('area_km2_car15', '{:.1f}')} km² · 10 min: {g('pop_car10')}"),
        ("Ages 14–30 / 25–59 (15-min)", f"{g('young_14_30_car15')} / {g('working_25_59_car15')}",
         f"young {g('young_14_30_share_car15', '{:.0%}')} · working {g('working_25_59_share_car15', '{:.0%}')}"),
        ("Households, 15-min drive", g("households_car15"),
         f"10-min density: {g('hh_density_car10')} hh/km² (Census {r.get('household_size_used', 4.45)}/hh)"),
        ("OSM Schools / Offices (10-min)", f"{g('osm_schools_car10')} / {g('osm_offices_car10')}",
         f"Nearest metro: {g('metro_km', '{:.1f}')} km ({r.get('metro_station', '—')})"),
        (("Property price", g("property_inr_per_sqft", "₹{:,.0f}/sq ft"),
          f"residential sale, nearest priced locality {g('price_nearest_km', '{:.1f}')} km away")
         if r.get("property_inr_per_sqft") else
         ("Affluence (satellite)", g("affluence_index_car15", "{:.0f}th pct (natl)"),
          f"RWI {g('rwi_car15', '{:.2f}')} · GHSL {g('res_m3_per_cap_car15', '{:.1f}')} m³/cap")),
        ("Rivals (Playo 15m / Hudle city)", f"{g('playo_venues_car15')} / {g('hudle_tier1_city_venues', '{:,.0f}')}",
         f"{g('playo_booked_share_car15', '{:.0%}')} Playo booked · Hudle median start: {g('hudle_tier1_median_price_inr', '₹{:,.0f}')}"),
        ("Climate (2025 Open-Meteo)", r.get("climate_indoor_bias", "—"),
         f"{g('annual_rain_mm', '{:,.0f}')} mm rain ({g('rainy_days_5mm')}d) · {g('hot_days_38c')}d ≥38°C"),
        ("Nearest PlayAll venue", g("nearest_playall_min", "{:.0f} min"),
         f"{r.get('nearest_playall', '—')} · {r.get('playall_within_15min', 0)} within 15 min"),
    ])
    if pd.notna(r.get("dm_demand_pctile")):
        sp_bits = []
        if pd.notna(r.get("dm_badminton_pctile")):
            sp_bits.append(f"Badminton **{r['dm_badminton_pctile']:.0f}th pct**")
        if pd.notna(r.get("dm_turf_pctile")):
            sp_bits.append(f"Turfs **{r['dm_turf_pctile']:.0f}th pct**")
        if pd.notna(r.get("dm_pickleball_pctile")):
            sp_bits.append(f"Pickleball **{r['dm_pickleball_pctile']:.0f}th pct**")
        sp_line = (" · Sport models: " + " | ".join(sp_bits)) if sp_bits else ""
        st.success(
            f"**Unified Rivals-Only Demand Model (542 completed 28d Hudle + 222 Playo rivals · zero forward PlayAll data):** "
            f"**{r['dm_demand_pctile']:.0f}th percentile** overall{sp_line}"
        )
    if (r.get("playo_coverage_car15") or 0) < 0.9:
        st.caption("⚠️ The team's Playo scrape covers only part of this catchment, so rival counts are a floor. "
                   "Add the point to the scrape list (data/pipelines/playo_scrape_centres.csv) for full numbers.")

    sc = score_point(lat, lon, name, city, mk.data_signature())
    if sc is not None:
        me = sc[sc["hub_name"] == name].iloc[0]
        peers = sc[sc["city"] == city]
        better = int((peers["demand_score"] > me["demand_score"]).sum())
        if pd.notna(r.get("dm_demand_pctile")):
            with st.expander("Legacy Section ② neighbourhood score (for comparison)", expanded=False):
                st.caption(
                    f"Legacy hand-weighted score: **{fnum(me['demand_score'])} ({me['recommendation']})** · ranks "
                    f"{better + 1} of {len(peers)} in {city} (blended catchment, WorldPop; metro=none, city-median affluence)."
                )
        else:
            st.markdown(
                f"**Predicted demand score: {fnum(me['demand_score'])} ({me['recommendation']})** · ranks "
                f"{better + 1} of {len(peers)} in {city} under section ②'s default model.")

    m = make_base_map([lat, lon], 12, basemap)
    if r.get("isochrones", {}).get("features"):
        feats = sorted(r["isochrones"]["features"], key=lambda f: -f["properties"]["minutes"])
        folium.GeoJson({"type": "FeatureCollection", "features": feats}, name="Drive / walk time",
                       style_function=lambda f: {
                           "color": "#2b8cbe" if f["properties"]["profile"] == "walk" else "#3a3a3a",
                           "weight": 1.5 if f["properties"]["profile"] == "walk" else 1,
                           "fillColor": ISO_FILL, "fillOpacity": 0.0 if f["properties"]["profile"] == "walk"
                           else ISO_OPACITY.get(f["properties"]["minutes"], 0.1)},
                       tooltip=folium.GeoJsonTooltip(fields=["profile", "minutes", "area_km2"],
                                                     aliases=["Mode", "Minutes", "Area (km²)"])).add_to(m)
    comp = r.get("competitors", pd.DataFrame())
    if len(comp):
        fg = folium.FeatureGroup(name="Competitors")
        for v in comp.drop_duplicates("venue_id").itertuples():
            if v.source == "playo":
                share = (v.slots_booked / v.slots_listed) if v.slots_listed and v.slots_listed > 0 else np.nan
                col = _rival_color(share)
                tip = f"<b>{v.name}</b> (Playo)<br>{', '.join(sorted(comp.loc[comp.venue_id == v.venue_id, 'sport_group']))}"
            else:
                col, tip = "#9e9e9e", f"{v.name or 'Unnamed'} (OSM {v.leisure})<br>{v.osm_sport}"
            folium.CircleMarker([v.lat, v.lon], radius=4 if v.source == "osm" else 6, color="#444", weight=0.8,
                                fill=True, fill_color=col, fill_opacity=0.9, tooltip=tip).add_to(fg)
        fg.add_to(m)
    for v in venues.itertuples():
        folium.Marker([v.lat, v.lon], tooltip=f"★ {v.venue_name}",
                      icon=folium.Icon(color="black", icon_color="#ffd200", icon="star", prefix="fa")).add_to(m)
    folium.Marker([lat, lon], tooltip=name, icon=folium.Icon(color="red", icon="crosshairs", prefix="fa")).add_to(m)
    add_legend(m, ("<b>Drive time</b> 5 / 10 / 15 min (shaded) · walk 15 min (blue line)<br>"
                   "<b>Playo rivals</b> · evening slots booked<br>"
                   + "".join(f"{_swatch(c)}{lbl}<br>" for lbl, c in RIVAL_BANDS_LEGEND)
                   + f"{_swatch('#9e9e9e')}OpenStreetMap facility (often school / park grounds)<br>★ PlayAll venue"))
    st_folium(m, key=f"lk_result_{lat}_{lon}", height=520, use_container_width=True, returned_objects=[])

    t1, t2, t3, t4 = st.tabs(["Competitors by sport", "PlayAll venues nearby", "Sports Mix & Revenue Estimate", "All numbers"])
    with t1:
        sports = ["box_cricket", "futsal", "badminton", "pickleball", "basketball", "table_tennis"]
        st.dataframe(pd.DataFrame({
            "Sport": ["Box cricket", "Futsal / football", "Badminton", "Pickleball", "Basketball", "Table tennis"],
            "Venues within 10 min": [r.get(f"venues_{k}_car10", 0) for k in sports],
            "Venues within 15 min": [r.get(f"venues_{k}_car15", 0) for k in sports]}),
            hide_index=True, width="stretch")
        st.caption("Counts combine Playo venues and OpenStreetMap facilities. OSM mostly maps school and society "
                   "grounds, so treat OSM-only counts as an upper bound on commercial competition.")
    with t2:
        st.dataframe(r.get("playall_nearby", pd.DataFrame()), hide_index=True, width="stretch",
                     column_config={"drive_min": st.column_config.NumberColumn("Drive (min, free-flow)", format="%.0f")})
    with t3:
        import sports_mix as smx
        st.caption(
            "Site-specific sports mix recommendation using this point's live catchment signals "
            "(WorldPop young share, Meta affluence, and Playo rivals). Adjust site constraints below:"
        )
        lc1, lc2, lc3, lc4 = st.columns(4)
        lk_area = lc1.number_input("Usable area (sq.ft)", 2000, 100000, 14000, 1000, key=f"lk_area_{lat}_{lon}")
        lk_host = lc2.selectbox("Host type", ["standalone", "school", "college", "mall"], key=f"lk_host_{lat}_{lon}")
        lk_far = lc3.checkbox("Construction / FAR allowed", value=(lk_host == "standalone"), key=f"lk_far_{lat}_{lon}")
        lk_rect = lc4.checkbox("Rectangular ground", value=True, key=f"lk_rect_{lat}_{lon}")
        lc5, lc6, lc7 = st.columns(3)
        lk_bb = lc5.checkbox("Existing basketball court (for Pickleball overlay)", value=(lk_host in ("school", "college")),
                             key=f"lk_bb_{lat}_{lon}")
        ultra_prime = lc6.checkbox("Ultra-prime micro-market (e.g. South Mumbai / Lutyens)", value=False,
                                   key=f"lk_up_{lat}_{lon}")
        def_rent = float(r.get("rent_ultra_prime_inr_sqft_mo" if ultra_prime else "rent_benchmark_inr_sqft_mo") or 60.0)
        if lk_host in ("school", "college"):
            def_rent = 0.0
        rent_sqft = lc7.number_input("Est. rent (₹/sq.ft/mo, editable)", 0.0, 1500.0, def_rent, 10.0,
                                     key=f"lk_rent_{lat}_{lon}_{ultra_prime}_{lk_host}",
                                     help="Editable guardrail from data/pipelines/commercial_rents.csv; override with actual broker quote.")
        pop15 = float(r.get("pop_car15") or 1)
        y15 = float(r.get("young_14_30_car15") or 0)
        y_share = (y15 / pop15) if pop15 > 0 else 0.30
        rec = smx.recommend_sports_mix(
            smx.SiteConstraints(
                usable_area_sqft=float(lk_area), construction_permitted=lk_far,
                is_rectangular=lk_rect, has_existing_basketball_court=lk_bb, host_type=lk_host,
            ),
            smx.LocalMarketSignals(
                city=str(city or "Delhi"),
                affluence_rwi=float(r.get("rwi_car15") or 1.0),
                young_share=y_share,
                schools_10min=int(r.get("osm_schools_car10") or 0),
                offices_10min=int(r.get("osm_offices_car10") or 0),
                rival_venues_5km=int(r.get("playo_venues_car15") or 0) + int(r.get("hudle_tier1_city_venues") or 0),
                rival_booked_share=float(r.get("playo_booked_share_car15") or 0.15),
            ),
        )
        est_rc = rec.irr_inputs["est_prime_ratecard_inr_month"]
        eval_method = st.radio(
            "Evaluation method",
            [
                "Combined Build: Break-Even Occupancy + Rivals Demand (Recommended)",
                "Keshav's Method: Affluence / Cost Ratio (vs. Noida 73)",
                "Current: Scenario Utilisation Stress-Test",
            ],
            horizontal=True,
            key=f"lk_eval_method_{lat}_{lon}",
        )
        opex_col, _ = st.columns([1, 2])
        fixed_opex_mo = opex_col.number_input(
            "Monthly fixed opex (₹, staff + utilities)",
            0, 500000, 75000, 5000,
            key=f"lk_opex_{lat}_{lon}",
            help="Added to monthly rent when computing Break-Even Occupancy %.",
        )
        est_rent_mo = float(lk_area) * float(rent_sqft)
        total_cost_mo = est_rent_mo + float(fixed_opex_mo)

        if eval_method.startswith("Combined"):
            # Note: est_rc is ~116h prime/mo; full-day bookable commercial ratecard is roughly 1.8x prime ratecard
            est_fullday_rc = est_rc * 1.8
            be_prime_pct = (total_cost_mo / est_rc * 100.0) if est_rc > 0 else np.nan
            be_fullday_pct = (total_cost_mo / est_fullday_rc * 100.0) if est_fullday_rc > 0 else np.nan
            dm_pct = r.get("dm_demand_pctile")
            # Interpolate Hudle-active expected floor from 542-Hudle active range (~6% at p10, ~20% at p62, ~31% at p97)
            hudle_floor = float(np.clip(6.0 + (float(dm_pct) / 100.0) * 26.0, 5.0, 35.0)) if pd.notna(dm_pct) else np.nan
            rm1, rm2, rm3, rm4, rm5 = st.columns(5)
            rm1.metric("Recommended Surfaces", rec.total_surfaces)
            rm2.metric("Space Used", f"{rec.sqft_used:,} sq.ft")
            rm3.metric("Total Monthly Cost", f"₹{total_cost_mo / 1e5:.2f}L / mo",
                       delta=f"Rent ₹{est_rent_mo/1e5:.2f}L + Opex ₹{fixed_opex_mo/1e5:.2f}L")
            rm4.metric("Break-Even Util (Full-Day)", f"{be_fullday_pct:.1f}%" if np.isfinite(be_fullday_pct) else "—",
                       delta=f"Prime-only BE: {be_prime_pct:.1f}%" if np.isfinite(be_prime_pct) else None)
            rm5.metric("Noida 73 Actual Benchmark", "40.8% (365d)",
                       delta=f"{40.8 - be_fullday_pct:+.1f} pts vs. Noida 73 actual" if np.isfinite(be_fullday_pct) else None)
            pct_str = f"**{dm_pct:.0f}th percentile**" if pd.notna(dm_pct) else "**N/A**"
            floor_str = f" (Hudle aggregator floor ~{hudle_floor:.0f}%)" if np.isfinite(hudle_floor) else ""
            if np.isfinite(be_fullday_pct):
                if be_fullday_pct <= 25.0:
                    st.success(
                        f"**Strong Unit Economics ({be_fullday_pct:.1f}% full-day break-even)** · Catchment demand ranks at "
                        f"{pct_str}{floor_str}. Even modest occupancy covers rent + ₹{fixed_opex_mo:,.0f} opex."
                    )
                elif be_fullday_pct <= 45.0:
                    st.info(
                        f"**Moderate Hurdle ({be_fullday_pct:.1f}% full-day break-even)** · Close to Noida 73's 40.8% "
                        f"proven actuals. Catchment demand is {pct_str}{floor_str}; verify peak anchor demand before signing."
                    )
                else:
                    st.error(
                        f"**High Rent Trap ({be_fullday_pct:.1f}% full-day break-even > 45%)** · Requires above-Noida-73 "
                        f"occupancy just to cover rent + opex. Negotiate rent down or switch to a school rev-share deal."
                    )
        elif eval_method.startswith("Keshav"):
            rwi_pt = float(r.get("rwi_car15") or 1.0)
            aff_val_pt = max(rwi_pt, 0.05) * 100.0
            eff_rent_pt = float(rent_sqft) * (0.35 if lk_host in ("school", "college") else 1.0)
            if eff_rent_pt > 0:
                ratio_pt = aff_val_pt / eff_rent_pt
                n73_mult = ratio_pt / 1.649   # Noida 73 baseline ratio (107.2 / 65.0 = 1.649)
            else:
                ratio_pt, n73_mult = np.nan, np.nan
            rm1, rm2, rm3, rm4, rm5 = st.columns(5)
            rm1.metric("Meta RWI (15-min)", f"{rwi_pt:.2f}")
            rm2.metric("Effective Rent", f"₹{eff_rent_pt:.0f} / sq.ft",
                       delta="0.35× institutional" if lk_host in ("school", "college") else "1.0× commercial")
            rm3.metric("Affluence / Cost Ratio", f"{ratio_pt:.2f}" if np.isfinite(ratio_pt) else "∞ (₹0 rent)")
            rm4.metric("vs. Noida 73 (1.00×)", f"{n73_mult:.2f}×" if np.isfinite(n73_mult) else "—")
            rm5.metric("Rivals Demand Pctile", f"{r['dm_demand_pctile']:.0f}th" if pd.notna(r.get("dm_demand_pctile")) else "—")
            st.info(
                "**542-Hudle Benchmark Note:** Keshav's `Affluence / Cost` captures rent sensitivity cleanly, "
                "but on its own has ρ = −0.045 (market rent) / +0.212 (host-adjusted) against real occupancy — "
                "use the Combined Build tab alongside `RidgeRivalsOnly` (ρ = +0.435 / +0.472) for catchment demand."
            )
        else:
            scen_u = st.slider(
                "Scenario prime utilisation assumption (for rent feasibility stress-test)",
                min_value=10, max_value=85, value=45, step=5, format="%d%%",
                key=f"lk_scen_u_{lat}_{lon}",
                help="Explicit user scenario input (no forward PlayAll data used). Adjust to test break-even rent.",
            ) / 100.0
            est_rev_mo = est_rc * scen_u
            rent_pct = (est_rent_mo / est_rev_mo * 100.0) if est_rev_mo > 0 else np.nan
            max_rent_pct = float(r.get("max_viable_rent_pct_rev") or 35.0)

            rm1, rm2, rm3, rm4, rm5 = st.columns(5)
            rm1.metric("Recommended Surfaces", rec.total_surfaces)
            rm2.metric("Space Used", f"{rec.sqft_used:,} sq.ft")
            rm3.metric("Demand Signal", rec.demand_signal_tier)
            rm4.metric("Est. Prime Rate-Card", f"₹{est_rc / 1e5:.2f}L / mo")
            rm5.metric("Est. Monthly Rent", f"₹{est_rent_mo / 1e5:.2f}L / mo",
                       delta=f"{rent_pct:.0f}% of est. rev" if np.isfinite(rent_pct) and est_rent_mo > 0 else "Rev-share / ₹0 rent",
                       delta_color="inverse" if (np.isfinite(rent_pct) and rent_pct > max_rent_pct) else "normal")
            if est_rent_mo > 0 and np.isfinite(rent_pct):
                if rent_pct > max_rent_pct:
                    st.error(
                        f"**Rent Guardrail FAILED ({rent_pct:.0f}% > {max_rent_pct:.0f}% max):** "
                        f"Est. rent (₹{est_rent_mo / 1e5:.2f}L/mo at ₹{rent_sqft:.0f}/sq.ft) is too high relative to "
                        f"estimated sports revenue (~₹{est_rev_mo / 1e5:.2f}L/mo). Standalone lease is unfeasible here — "
                        f"pursue a zero-rent revenue-share school/club/rooftop partnership instead."
                    )
                else:
                    st.success(f"**Rent Guardrail PASSED ({rent_pct:.0f}% ≤ {max_rent_pct:.0f}% max)** at ₹{rent_sqft:.0f}/sq.ft/mo.")
        if rec.allocations:
            st.dataframe(
                pd.DataFrame([a.__dict__ for a in rec.allocations])[
                    ["sport", "courts", "role", "capex_tier", "est_rate_inr_hr", "sqft_allocated", "rationale"]
                ],
                hide_index=True, width="stretch",
                column_config={"est_rate_inr_hr": st.column_config.NumberColumn("Est. ₹/hr", format="₹%d")},
            )
        for w in rec.warnings:
            st.warning(w)
    with t4:
        flat = {k: v for k, v in r.items() if not isinstance(v, (pd.DataFrame, dict, list))}
        st.dataframe(pd.DataFrame({"Statistic": list(flat), "Value": [str(v) for v in flat.values()]}),
                     hide_index=True, width="stretch", height=480)

    st.button("Save as a candidate location", on_click=_save_candidate, args=(name, city, lat, lon),
              help="Adds it to data/pipelines/candidates_extra.csv, so the next `python -m pipelines all` run "
                   "includes it in every table.")
    if st.session_state.get("lk_saved"):
        st.success(st.session_state.pop("lk_saved"))


def main() -> None:
    st.set_page_config(page_title="PlayAll · Venue Explorer", page_icon="🏸", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    st.sidebar.title("PlayAll · Venue Explorer")
    section = st.sidebar.radio("Section", [EXISTING, DISCOVERY, LOOKUP], key="section",
                               help="Start with how the model ranks PlayAll's existing venues, then use it to "
                                    "find new locations, then look up any point on the map.")
    st.sidebar.divider()
    if section == EXISTING:
        render_existing_section()
        return
    if section == LOOKUP:
        render_lookup_section()
        return

    p = sidebar()
    base = attach_market(p["base"], p["mkt_sig"], p["use_measured"])
    venues = load_venues(_file_mtime(VENUES_CSV), p["mkt_sig"], p["overlap"]["strength_src"])
    scored = compute_scores(base, p["catch"], p["weights"], p["decay"])
    scored = compute_overlap(scored, venues, p["catch"], p["overlap"])
    scored = finalize_scores(scored, p["overlap"])
    rkey = p["rendition"]
    rlabel = RENDITIONS[rkey][0]

    view = apply_rendition(scored, rkey)
    if p["tier"] != "Both":
        view = view[view["tier"] == p["tier"]]
    if p["states"]:
        view = view[view["state"].isin(p["states"])]
    if p["mode"] == MICRO and p["city"]:
        view = view[view["city"] == p["city"]]

    scope_title = "Delhi NCR Pilot" if not p["include_non_pilot"] else "Delhi NCR Pilot + Tier 2"
    st.title(f"New locations: where to invest · {scope_title}")
    ov = p["overlap"]
    ov_txt = ("no PlayAll overlap" if ov["model"] == "none"
              else f"PlayAll overlap: {DECAY_MODELS[ov['model']]} ({OVERLAP_METHODS[ov['method']].lower()})")
    if p["mode"] == MACRO:
        st.caption(f"City overview · catchment: **{rlabel}** · {ov_txt} · young = {YOUNG_BAND} · "
                   f"★ = existing PlayAll venue.")
    else:
        st.caption(f"Neighbourhood drill-down · **{p['city']}** · catchment: **{rlabel}** · {ov_txt} · "
                   f"young = {YOUNG_BAND} · ★ = existing PlayAll venue.")

    if view.empty:
        st.warning("No neighbourhoods match the current filters.")
        st.stop()

    valid = view.dropna(subset=["demand_score"])
    n_high = int((view["recommendation"] == "High Priority").sum())
    n_city = view["city"].nunique()
    if valid.empty:
        st.info(f"None of these neighbourhoods has a metro station within {p['catch']['metro_access_max']} min "
                "walk, so the Metro + walk definition cannot score them. Pick another definition or raise "
                "the max walk to station.")
        top_kpi = ("Top-ranked neighbourhood", "—", "none scored under this definition")
        avg_kpi = ("Avg demand score", "—", "")
    else:
        top = valid.loc[valid["demand_score"].idxmax()]
        top_kpi = ("Top-ranked neighbourhood", top["hub_name"],
                   f"{top['city']} · score {top['demand_score']:.0f} · overall {frank(top['national_rank'])}")
        avg_kpi = ("Avg demand score", f"{valid['demand_score'].mean():.1f}",
                   f"{valid['base_score'].mean():.1f} before PlayAll overlap")
    n_na = int((view["recommendation"] == NO_METRO).sum())
    venues_here = venues[venues["city"].isin(view["city"].unique())] if not venues.empty else venues
    kpi_cards([
        ("Neighbourhoods shown", str(len(view)),
         f"{n_city} cit{'y' if n_city == 1 else 'ies'} · {view['state'].nunique()} state(s)"),
        avg_kpi,
        top_kpi,
        ("High-priority", str(n_high),
         f"{(view['recommendation'] == 'Watchlist').sum()} watchlist · "
         f"{(view['recommendation'] == 'Low Priority').sum()} low"
         + (f" · {n_na} no metro" if n_na else "")),
        ("PlayAll venues here", str(len(venues_here)),
         f"avg overlap {view['overlap_index'].mean():.0%} · T50 {ov['t50']} min"),
    ])

    if p["mode"] == MACRO:
        cities = city_summary(view)
        map_venues = venues if p["include_non_pilot"] else venues_here
        fmap = build_macro_map(cities, view, map_venues, p, rlabel)
        out = st_folium(fmap, key="macro_map", height=650, use_container_width=True,
                        returned_objects=["last_object_clicked"])
        clicked = (out or {}).get("last_object_clicked")
        if clicked:
            dist = haversine_km(clicked["lat"], clicked["lng"], cities["lat"].to_numpy(), cities["lon"].to_numpy())
            i = int(np.argmin(dist))
            if dist[i] < 60:
                c = cities.iloc[i]["city"]
                st.button(f"🔎 Drill down into {c}", on_click=_drill_into, args=(c,), type="primary")
        else:
            st.caption("Tip: click a city marker to get a one-click drill-down button here.")

        tab_hubs, tab_zones, tab_compare, tab_sports, tab_overlap, tab_cities, tab_method = st.tabs(
            ["Ranked neighbourhoods", "Discovery zones (grid)", "Compare catchments", "Sport mix",
             "PlayAll overlap models", "City summary", "Methodology"])
        with tab_cities:
            st.dataframe(
                cities[["city", "state", "tier", "n_hubs", "total_effective_pop", "total_addressable_young",
                        "avg_demand_score", "top_hub", "top_hub_score", "high_priority_hubs", "competitor_courts"]],
                hide_index=True, width="stretch",
                column_config={
                    "n_hubs": st.column_config.NumberColumn("Neighbourhoods"),
                    "total_effective_pop": st.column_config.NumberColumn("Σ catchment pop", format="localized"),
                    "total_addressable_young": st.column_config.NumberColumn(f"Σ addressable {YOUNG_BAND}",
                                                                             format="localized"),
                    "avg_demand_score": st.column_config.ProgressColumn("Avg demand score", min_value=0,
                                                                        max_value=100, format="%.1f"),
                    "top_hub": "Top neighbourhood",
                    "top_hub_score": st.column_config.NumberColumn("Top score", format="%.0f"),
                    "high_priority_hubs": st.column_config.NumberColumn("High-priority"),
                    "competitor_courts": st.column_config.NumberColumn("Comp. courts"),
                },
            )
            st.caption("Σ values are gross: neighbourhood catchments overlap, so city totals double-count shared areas.")
        scope = "ncr_pilot" if not p["include_non_pilot"] else "all_cities"
    else:
        fmap = build_micro_map(view, venues, p)
        st_folium(fmap, key=f"micro_map_{p['city']}", height=640, use_container_width=True,
                  returned_objects=[])
        tab_hubs, tab_zones, tab_compare, tab_sports, tab_overlap, tab_method = st.tabs(
            ["Ranked neighbourhoods", "Discovery zones (grid)", "Compare catchments", "Sport mix",
             "PlayAll overlap models", "Methodology"])
        scope = p["city"].lower().replace(" ", "_")

    with tab_hubs:
        render_hub_table(view, p, scope)
    with tab_zones:
        render_discovery_zones(p, venues)
    with tab_compare:
        render_compare(view, p)
    with tab_sports:
        render_sport_mix(view, p)
    with tab_overlap:
        render_overlap(view, venues, p)
    with tab_method:
        render_methodology(p, len(base))


if __name__ == "__main__":
    main()
