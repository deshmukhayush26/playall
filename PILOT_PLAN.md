# Pilot Plan: Delhi NCR

**Goal:** shortlist neighbourhoods and specific sites in Delhi NCR for the next PlayAll venues, using
just enough data to make a defensible call. The pilot does not need full India-wide coverage. That is
[DATA_PLAN.md](DATA_PLAN.md).

**Pilot cities:** Delhi, Gurugram, Noida, Greater Noida, Ghaziabad, Faridabad.
28 of PlayAll's 32 venues are here, so this is also where we can calibrate the model against real
venues.

**How the dashboard uses the data:** every CSV lives in [data/pilot/](data/pilot/). The app picks
them up automatically: `playall_venues.csv` now, `neighbourhoods.csv` as soon as it has rows. Run it
with `.\.venv\Scripts\streamlit.exe run app.py`.

---

## 1. How a site gets scored

Scoring happens in four layers, in this order:

```
1. Neighbourhood demand         young (12–20) population in catchment, affluence, supply gap
        ↓                        (five catchment definitions: walk-in, drop-off, metro, rings, blended)
2. Existing PlayAll overlap     score × (1 − α · overlap)        ← built, six algorithms
        ↓
3. Site gates (pass / fail)     enough usable area? evening hours available? land use allows it?
        ↓
4. Site adjustments             × access multiplier × capacity factor
        ↓
   Site score → shortlist
```

- Layers 1–2 are built and run on starter data today.
- Layers 3–4 need `candidate_sites.csv`, which the team is collecting. They will be added to the app
  once the first sites are in.

---

## 2. Data sources for the pilot

We only collect what the pilot needs. **P0** = needed to shortlist; **P1** = improves accuracy; **P2** = nice to have.

| # | Data | Source (all free) | CSV | Priority |
|---|---|---|---|---|
| 1 | Existing PlayAll venues: exact location, courts, bookings, customer pincodes | PlayAll internal data + the venue list (pre-filled) | `playall_venues.csv` | **P0** |
| 2 | Candidate sites: plot size, access, hours | Site visits; school/college partnerships; mall rooftops; brokers | `candidate_sites.csv` | **P0** |
| 3 | Neighbourhood list + population at 0–2 / 2–4 / 4–6 km | Neighbourhood points from OSM / sector maps; population from **WorldPop 2020 100 m** (constrained) zonal sums; cross-check with **Census 2011 ward PCA** | `neighbourhoods.csv` | **P0** |
| 4 | Affluence | **Delhi circle-rate colony categories A–H**; **Haryana collector rates** (Gurugram, Faridabad); **UP circle rates** (Noida, Greater Noida, Ghaziabad) | `circle_rates.csv` → `affluence_index` | **P0** |
| 5 | Competitor courts | **Done within 5 km of every PlayAll site** (Playo scrape in `scraped_data/`, see [SCRAPED_DATA_REVIEW.md](SCRAPED_DATA_REVIEW.md)). Still missing: Vasant Kunj, New Gurgaon, Raj Nagar Extension, Ballabgarh | `scraped_data/competitor_supply*.csv` | **P0** |
| 6 | Young share (12–20) | Census 2011 ward **0–6 population** (these children are 15–21 in 2026) + **UDISE+** class 6–12 enrolment | `schools.csv` → `young_share_pct` | P1 |
| 7 | Metro stations | OSM; DMRC / NMRC / Rapid Metro station lists | `metro_stations.csv` | P1 |
| 8 | Evening-peak drive times | Self-hosted OSRM (Geofabrik Northern Zone extract) + ~300 sampled trips per city from the free tier of Google Maps / TomTom | `drive_time_samples.csv` | P1 |
| 9 | Land use at candidate sites | Delhi MPD-2021/2041; Gurugram Master Plan 2031 (DTCP/GMDA); Noida & Greater Noida master plans; FMDA Faridabad; GDA Ghaziabad | `candidate_sites.land_use_zone` | P2 |

**Getting ring populations without coding (QGIS):**

1. Load the WorldPop raster `ind_ppp_2020_UNadj_constrained.tif`.
2. Add the neighbourhood points.
3. Use *Buffer* at 2, 4 and 6 km (in a metric CRS, e.g. EPSG:32643).
4. Run *Zonal statistics → Sum* on each buffer.
5. Subtract to get the rings: `pop_2_4km` = sum(4 km) − sum(2 km), and `pop_4_6km` = sum(6 km) − sum(4 km).

---

## 3. Drive-time accessibility

Accessibility enters the scoring twice.

**a) In the neighbourhood score (built).** The *Parent drop-off* catchment counts people within
15 min at evening-peak speed. Today, drive time is estimated as straight-line distance × 1.3 ÷ 18 km/h.

**Pilot upgrade:**

1. Run OSRM in Docker on the Northern Zone OSM extract to get real road-network times between
   every neighbourhood, site and venue.
2. Sample about 300 trips per city between 5 and 8 pm through a free-tier traffic API. Log them in
   `drive_time_samples.csv`.
3. Fit a peak-hour correction factor (API minutes ÷ OSRM minutes) per city.
4. Apply that factor to the OSRM matrix.

The same matrix feeds the PlayAll overlap model (section 5).

**b) At site level (to add).** Two sites in the same neighbourhood can differ a lot on access. The
survey columns in `candidate_sites.csv` turn into a multiplier. The starting values below are to be
calibrated in section 6:

| Factor | Values → multiplier |
|---|---|
| Road access (`road_access`) | arterial 1.00 · sub-arterial 0.95 · local street 0.90 · lane under 6 m 0.75 |
| Parking (`parking_spaces`) | ≥ 15: 1.00 · 5–14: 0.95 · under 5: 0.85 · none: 0.75 |
| Metro (`metro_walk_min`) | ≤ 10 min walk: × 1.05 |
| Entry (`gated_entry`) | school/society security check at the gate: × 0.95 |
| Own drop-off catchment | Re-run the drop-off catchment at the site's exact coordinates instead of the neighbourhood centre |

---

## 4. Buildable / usable sports area

Many existing venue names look like school campuses (APS, DIS, JIS, KPS, MAPS, NVM, SVIS, JKG, MPS,
SRM, Modern School, SWS…). So the realistic supply of land is **school and college grounds, mall
rooftops, club grounds and vacant plots**, not open land purchases. The UDISE+ school list
(`schools.csv`) doubles as a list of sites to approach.

### Gates (a site must pass all of them)

| Gate | Rule (pilot starting point) |
|---|---|
| Area | `usable_area_sqm` ≥ footprint of the smallest viable format (see below) |
| Shape | Turf formats need `longest_side_m` ≥ 30 and `shortest_side_m` ≥ 18 |
| Hours | Available on weekday evenings (5–10 pm) and on weekends. This is the core booking window. |
| Land use | `land_use_zone` permits recreation/sports, or the site is an institutional campus |
| Lease | A lease model (`lease_model`) is agreed in principle |

### Court footprints (approximate, including run-off; ops should confirm against existing venues)

| Format | Playing area | Footprint incl. run-off | Notes |
|---|---|---|---|
| Box cricket / 5-a-side futsal turf | ~25–35 m × 15–20 m | **~550–650 m²** | At most PlayAll venues one turf probably hosts both (time-sliced). Please confirm. |
| Futsal 9v9 (as at DIS Dwarka) | ~45–50 m × 25–30 m | ~1,400–1,600 m² | |
| Pickleball | 13.4 × 6.1 m | **~170 m² per court** | Often several courts side by side |
| Badminton | 13.4 × 6.1 m | ~145 m² per court | Needs a covered hall with a high ceiling |
| Basketball | 28 × 15 m (full) | ~600 m² full · ~210 m² half | |
| Table tennis | 2.74 × 1.53 m table | ~30–60 m² per table | Indoor |

### Capacity factor

Work out which mix of courts fits `usable_area_sqm`, preferring the sports PlayAll already sells
most: box cricket at 84% of venues, futsal 63%, pickleball 59%, badminton 34%, basketball 34%.

```
capacity_factor = min(1, bookable court-hours per week ÷ reference court-hours of a typical 4-sport venue)
```

So a site that fits one turf plus two pickleball courts scores about 1.0. A site that fits only one
badminton court scores far less.

---

## 5. Existing PlayAll catchment overlap (built)

Each existing venue pulls demand from around it, and a new site near it shares that demand. The app
pins all 32 venues (★). All of them count, including venues across city borders.

**Six decay algorithms**, all tuned to the same half-effect drive time **T50** (default 10 min):

| Algorithm | Shape | Behaviour in dense NCR |
|---|---|---|
| **Linear** (default) | Falls in a straight line to 0 at 2 × T50 | Clean cut-off; easy to explain |
| Exponential | Halves every T50 | Long tail. 20+ venues each add a little, so even neighbourhoods 30 min from any venue lose 20–40%. |
| Gaussian | Flat near the venue, then drops quickly | Similar to linear, with a softer edge |
| Logistic (S-curve) | Plateau, then a sharp drop around T50 | Steepness k is adjustable |
| Power / gravity | Slow, heavy tail | Strongest long-range effect. Penalises almost everywhere in NCR. |
| Step | Full effect inside T50, none outside | Sensitive to where you set T50 |

**Two ways to apply them:**

- **Overlap penalty:** how strongly existing venues already cover the neighbourhood itself, as
  `1 − Π(1 − strength × f(t))`.
- **Huff fair-share:** if we opened at this spot, what share of its catchment would existing venues
  still win? This is the standard retail-location model, and is the better one once real
  populations are in.

**Venue strength:** multi-sport 1.0, focused (2 sports) 0.7, single-sport 0.4.
**Score after overlap:** `score × (1 − α × overlap)`, where α is the maximum reduction (default 50%).

The *PlayAll overlap models* tab shows every neighbourhood under all six algorithms, plus a
*spread* column. A large spread means the choice of algorithm decides that neighbourhood, so it
needs calibration before we trust it.

---

## 6. Calibration: why the venue data matters most

The 28 NCR venues are our training set. With these fields filled in `playall_venues.csv`, we stop
guessing:

| Field | What it calibrates |
|---|---|
| `top_customer_pincodes` (top 5–10 by bookings, with %) | **Which decay algorithm and T50 are right.** We fit each curve to the real share of bookings by drive-time band and pick the one with the lowest error. |
| `monthly_bookings`, `occupancy_pct` | Whether high model scores really mean busy venues; also re-weights young pop vs affluence vs supply gap |
| Booking changes when a nearby PlayAll venue opened | The cannibalisation strength α, measured directly |
| `courts_total`, `usable_area_sqm` | The capacity factor and court footprints |
| `peak_rate_inr` | Price sensitivity by affluence |

---

## 7. CSV column guide

All files are in [data/pilot/](data/pilot/). Use one row per item, decimal-degree coordinates
(e.g. `28.5642, 77.0578`), and leave a cell blank if unknown. **No personal names or phone
numbers**; use roles (e.g. "school principal") instead.

### `playall_venues.csv` (pre-filled, needs fixes and extra fields)

- **Fix these pins first.** `coord_quality` = `city_centroid` or `estimated` means the pin is a guess:
  - Modern School Greater Noida and SWS Greater Noida: location unknown
  - Faridabad 82, Noida 73, Noida 141, Orbit Mall Jaipur: hand estimates
  - Hindusthan College Coimbatore: two campuses, so it's unclear which one
- **Then fix these:** AHS Rohini and SVIS Dwarka use the locality centre. DIS Dwarka was matched to
  Delhi International School, Sector 23; please confirm.
- When a pin is fixed, set `coord_quality` = `exact`.
- **Add for each venue:** `courts_total`, `usable_area_sqm`, `opened_year`, `monthly_bookings`,
  `occupancy_pct`, `peak_rate_inr`, `top_customer_pincodes` (e.g. `110085:22%; 110034:15%; …`).

### `neighbourhoods.csv` (replaces the hand-estimated starter data once it has rows)

| Column | Meaning |
|---|---|
| `city`, `hub_name`, `lat`, `lon` | Neighbourhood name and centre point (required) |
| `pop_0_2km`, `pop_2_4km`, `pop_4_6km` | Residents in each ring; rings exclude the inner ring (required) |
| `young_share_pct` | % of residents aged 12–20 (required) |
| `affluence_index` | 1–5, from circle-rate category or rate band (required) |
| `competitor_courts` | Non-PlayAll courts within 4 km, from `competitors.csv` (required) |
| `avg_peak_rate_inr` | Typical competitor peak ₹/hr (required) |
| `metro_walk_min`, `metro_dirs` | Walk to the nearest station; 1 = terminal, 2 = through, 4 = interchange (blank if none) |
| `state`, `tier`, `households_0_2km`, `circle_rate_category`, `source_notes` | Optional |

### `candidate_sites.csv`

| Column | Meaning / allowed values |
|---|---|
| `site_type` | `school_ground` · `college_ground` · `mall_rooftop` · `club` · `vacant_plot` · `society` · `other` |
| `owner_type` | `private_school` · `govt_school` · `college` · `mall` · `rwa` · `private_owner` · `govt_body` |
| `plot_area_sqm`, `usable_area_sqm` | Total, and what's left after buildings, setbacks and circulation |
| `longest_side_m`, `shortest_side_m` | Of the usable rectangle |
| `surface` | `concrete` · `grass` · `mud` · `turf` · `other` |
| `covered`, `floodlights`, `gated_entry` | `y` / `n` |
| `land_use_zone` | As written in the master plan (e.g. "Public & Semi-Public", "Recreational") |
| `available_hours` | e.g. `Mon-Fri 16:00-22:00; Sat-Sun 06:00-22:00` |
| `lease_model` | `revenue_share` · `fixed_rent` · `partnership` · `unknown` |
| `road_access` | `arterial` · `sub_arterial` · `local` · `lane` |
| `road_width_m`, `distance_to_arterial_m`, `metro_walk_min`, `parking_spaces` | Numbers |
| `surveyed_by`, `survey_date`, `photos_link`, `notes` | Team initials, YYYY-MM-DD, shared-drive link |

### `competitors.csv`, `metro_stations.csv`, `circle_rates.csv`, `schools.csv`, `drive_time_samples.csv`

The headers are self-explanatory. Put the listing URL or document link in `source` / `source_url`
and the date in `captured_date`.

---

## 8. Order of work

1. ~~Fix the 7 approximate venue pins~~. Done: the scraped site master now supplies all 32 pins.
   Next, **add the venue performance fields** (section 6). These have the most impact on the model.
2. Fill `neighbourhoods.csv` (populations, young share, affluence) for the 36 pilot neighbourhoods
   already in the app. Add new ones freely.
3. Capture circle rates. Competitors come from the scrape; extend it around the four uncovered
   neighbourhoods (see [SCRAPED_DATA_REVIEW.md](SCRAPED_DATA_REVIEW.md) "Asks for the team").
4. Survey candidate sites in the top 2–3 neighbourhoods per city (by city rank in the app).
5. I then add the site layer (gates, access multiplier, capacity factor) and fit the decay
   algorithm to the customer pincode data.
