# Data Pipelines

Public-data pipelines that compute the Excel schema's location variables for **any** point in India:
existing PlayAll venues, candidate neighbourhoods, or a grid over a new city. PlayAll's internal
data is not available, so everything here comes from open or scrapeable sources.

## How they fit together

```
 0. locations ──► 1. drive time ──► 2. population ──┐
   (where)        (catchment       (people, ages,   │
                   polygons)        households)     ├──► data/features/*.csv ──► site_model.py (existing venues)
                       │                            │                        └► app.py (new locations)
                       ├──────────► 3. competitors ─┤
                       ├──────────► 4. affluence ───┘
                       └──────────► 5. site & buildable area (candidate plots only; imagery)
```

Pipeline 1's catchment polygons are the unit every later pipeline aggregates into, so it comes first.

**Conventions**

- Code lives in `pipelines/`. Run with `.venv\Scripts\python.exe -m pipelines <name>`.
- Outputs go to `data/features/`: one CSV per pipeline, keyed by `loc_id`, plus a `.meta.json`
  recording sources, parameters and run date.
- Downloads are kept in `data/raw/`, and API responses in `data/cache/`, so a re-run makes no new
  requests unless `--refresh` is passed.
- Public servers are used politely: one request per second and a generic user agent.
- Extra libraries are listed in `requirements-pipelines.txt` (shapely, rasterio, pyproj, requests).

## The pipelines

| # | Pipeline | Excel variables (importance) | Source | Output | Status |
|---|---|---|---|---|---|
| 0 | **Locations registry** | — | Site master (32 venues), app neighbourhoods (106), optional `candidates_extra.csv`, optional city grid | `locations.csv` | Built |
| 1 | **Drive time** | Drive-time accessibility (High); input to Existing PlayAll overlap (High) | Valhalla routing on OSM roads (the team's server). Car 5/10/15 min, walk 15 min, and a drive-time matrix to every PlayAll venue | `isochrones.geojson`, `drive_time.csv`, `drive_matrix.csv` | Built |
| 2 | **Population** | Catchment population (High), Young population 14–30 (High), Household density (High), Working-age population (Medium) | WorldPop 2026: 100 m total population (one 748 MB download), 1 km age-sex bands for age shares. Household size by state | `population.csv` | Built |
| 3 | **Competitors** | Competitor venue count by sport (High), Competitor court / turf capacity (High); peak price and slot availability come from the Playo scrape | OSM via Overpass (free); the team's Playo scrape (ingest, plus generated scrape centres for new areas); optional Google Places (needs an API key); de-duplicated into one table | `competitors.csv`, `competition.csv`, `playo_scrape_centres.csv` | Built (Playo + OSM; no paid API) |
| 4 | **Affluence** | Affluence proxy (High) | Property ₹/sq ft or circle rates entered by the team (the main measure), plus two satellite-based signals: Meta's Relative Wealth Index (non-commercial licence, accepted for now) and GHSL residential floor volume per resident | `affluence.csv` | Built (property-price input awaiting data) |
| 5 | **Site & buildable area** | Site visit scorecard (Critical), Buildable / usable sports area (High), plus Road access, Parking, Frontage (Medium) | For a specific plot: Google Open Buildings and OSM footprints, road class and width, landuse, open-area estimate; Sentinel-2 land cover; Mapillary street-level photos scored by a vision model against a fixed rubric, with human review | `site_context.csv`, `site_scorecard.csv` | 5a built (no key); 5b built (Gemini key). Mapillary street photos still pending approval |
| P | **Schools & offices (OSM)** | Schools and colleges (Medium), Offices and co-working (Medium), for every location the demand model touches (the team's counts exist only for the 32 PlayAll sites) | Overpass, one small query per 0.25° tile and kind (cached, 1 req/s): amenity=school/college/university; office=* or amenity=coworking_space; counted inside the car 10/15-min areas | `pois.csv` | Built (`python -m pipelines pois`) |
| H | **Hudle rivals (training rows)** | Utilization rate (Critical) as a model target, via Delhi NCR venues on Hudle | `scrape_hudle.py`: booked ÷ offered hours over the last 28 days (slot API, 5 requests a minute) + the same catchment features as the Playo rivals; venues matched to PlayAll or Playo are left out | `hudle_rival_locations.csv`, `hudle_rival_features.csv`, `hudle_rival_isochrones.geojson` | Built (`python -m pipelines rivals --source hudle`) |
| R | **Rivals (training rows)** | Utilization rate (Critical) as a model target, via rival venues | The team's Playo slot scrape (222 venues with booked / listed slots) + the same isochrone, population, affluence and competitor measures as pipelines 1–4, competitors excluding the venue itself | `rival_locations.csv`, `rival_features.csv`, `rival_isochrones.geojson`, `competition_model.csv` | Built (`python -m pipelines rivals`; used by demand_model.py) |

## Running everything

- **All pipelines:** `.venv\Scripts\python.exe -m pipelines all` runs 0 → 1 → 2 → 3 → 4 and then
  writes the app's measured neighbourhood inputs.
  - **First run:** downloads about 1.3 GB and takes 10–15 minutes, mostly waiting on the public
    routing server.
  - **Later runs:** only fetch what is new.
- **One point:** `.venv\Scripts\python.exe -m pipelines lookup --lat 28.5672 --lon 77.3211` prints
  every statistic for a single point in about 15 seconds. The dashboard's section ③ does the same
  with a map click and a button, scores the point with the new-locations model, and can save it
  as a candidate.
- **New candidates:** add them to `data/pipelines/candidates_extra.csv` (or use "Save as a
  candidate" in section ③), then run `all`.

## Decisions needed later

- **Pipeline 3:** a Google Places API key, if you want venues that are on neither Playo nor OSM.
  Google bills per request, after a monthly free allowance.
- **Pipeline 4:** non-commercial licence accepted for now (27 November 2026). Revisit before any
  commercial use, or drop `rwi_*`.
- **Pipeline 5:**
  - **Imagery.** Google, Esri and Mapbox satellite terms restrict automated analysis.
    Sentinel-2 (10 m) and Mapillary are open but coarser or patchier.
  - **Vision model.** It needs an API key, and each scored site costs a few cents.
- **Weights.** Once pipelines 1–4 exist, align both models' weights with the Excel schema
  (summarised in the chat of 27 November 2026). The frozen ranking stays as it is.

## Pipeline notes

### 0. Locations

`loc_id` is stable: `S01`–`S32` for existing venues (site master `site_id`), and `H-<city>-<name>`
for neighbourhoods. Add candidates in `data/pipelines/candidates_extra.csv` (columns `name, city,
lat, lon`, optional `loc_id`). `--grid "<city>" <spacing_km>` adds a grid over a city's bounding
box.

### 1. Drive time

- **Engine:** Valhalla public server (FOSSGIS), the same one the team used. Set `VALHALLA_URL` to
  point at a local Docker Valhalla for larger runs.
- **Profiles:** car 5/10/15 min (the schema's 15-min catchment, plus the 10-min one the models use
  now) and walking 15 min.
- **Gated campuses:** pins inside one used to snap to internal roads (the tiny Gaurcity 1 and
  Noida 105 areas). Requests now set `minimum_reachability`, so the start point snaps to a road
  connected to the wider network.
- **Matrix:** drive minutes from every location to every PlayAll venue within 30 km, for the
  overlap model.
- **Limitation:** free-flow speeds; no traffic data exists on the public server. Evening-peak
  times need a calibration sample, e.g. Google Distance Matrix with a departure time.

**Results (27 November 2026, 132 locations):**

- **Existing venues:** the median 15-min car area is 15.4 km², against 15.5 km² in the team's
  file.
- **Public-road snapping:** fixed Gaurcity 1 (2.1 → 9.7 km²) and Bisrakh (5.5 → 7.9 km²).
- **Still flagged (`snap_flag`), to be re-pinned by the team:**
  - Noida 105 (3.1 km²): its road access looks genuinely limited (expressway and river).
  - Noida Expressway (Sec 137) at 1.4 km² and Raj Nagar Extension at 3.8 km²: hand-placed
    centre points that probably sit in a badly connected spot.
- **Matrix:** 1,230 location-to-venue pairs. Roads are 1.44× straight-line distance (the app
  assumes 1.3). The median candidate is 22 min from its nearest PlayAll venue.
- **Server limits:** at most 100 source × target pairs per matrix request and 150 km per route,
  so the matrix is built with one request per location.

### 2. Population

- **Method:** the 100 m resident count is summed inside each drive-time area. Age groups apply the
  1 km age-sex shares of the cell each 100 m cell falls in. 528 polygons take about 80 seconds
  once the files are downloaded (1.1 GB in `data/raw/worldpop/`).
- **Results:**
  - The median 15-min car catchment is 231,000 residents for candidate neighbourhoods and 319,000
    for existing venues.
  - Ages 14–30 are about 30% of residents, and 12–20 about 15%.
  - Against the app's hand estimates: they rank neighbourhood population fairly similarly (rank
    correlation 0.56), but the hand-guessed young shares have no relationship with WorldPop's
    (0.05).
- **Limitation, young share:** WorldPop applies district-level age proportions, so the young
  *share* is the same everywhere in a district (all six Coimbatore neighbourhoods: 27.4%). Within
  a city, young population therefore ranks exactly like total population. No public grid or
  Census product gives ward-level age in India. The usable proxy for within-city youth is school
  and college enrolment (UDISE+ school-level data, AISHE). That is a follow-up for pipeline 3 or 4.
- **Limitation, households:** households = population ÷ average household size, which is a
  single national placeholder (4.4) until `data/pipelines/household_size.csv` gets state values
  (NFHS-5 state reports). Until then, household density is just population density rescaled.

### 4. Affluence

- **Signals:**
  - **Meta Relative Wealth Index (2021, about 2.4 km tiles), weighted by population:** each
    100 m WorldPop cell takes its nearest wealth-index tile.
  - **GHSL residential floor volume per resident** (2025, 1 km): total minus non-residential
    volume, divided by WorldPop residents.
  - **Downloads:** 264 MB in `data/raw/affluence/`. A run takes about 1 minute.
- **Finding: neither satellite signal ranks neighbourhoods within a city.**
  - The wealth index's stated error is about ±0.5, while its spread inside any city is only
    0.03–0.21. It puts Ballabgarh above Saket, and Noida Sector 18 near the bottom of NCR.
  - Floor volume per person is highest in newer, lower-density areas (Faridabad, outer
    Gurugram, Coimbatore).
  - Against the app's hand estimates within a city: +0.06 (wealth index) and +0.28 (floor
    volume).
  - Against rival turf prices (35 locations with 3 or more priced rivals): −0.20 and −0.29.
    Turf prices are themselves an imperfect check, since land cost and demand pressure push them
    up in dense west Delhi.
  - So `affluence_index_*` is kept only as a national, between-city signal, and is labelled weak
    within cities.
- **Property prices are the main measure.**
  - **To set up:** run `python -m pipelines affluence --make-template` to write
    `data/pipelines/locality_prices_TEMPLATE.csv`, which lists all 132 locations with coordinates.
  - **For the team:** fill `value` (₹/sq ft) and save the file as `locality_prices.csv`.
    - **Sources:** a portal's locality average (99acres, MagicBricks or Housing.com, looked up by
      hand, since their terms forbid scraping), or official circle rates (`unit = inr_per_sqm`).
    - Enter one `measure` per sheet, so like is compared with like.
    - Extra localities can be added without coordinates; they are geocoded with OSM Nominatim.
  - **What the pipeline does with them:** log-standardises prices within each city and measure,
    then spreads them to each location (inverse-distance weighting within 3 km, otherwise the
    nearest point within 6 km, same city only).
  - **When it switches over:** `affluence_city_pct_*` ranks on prices for any city where every
    location has one.
- **Untried options:**
  - Delhi's official A–H colony categories (about 1,600 colonies, geocodable), which would give
    an official within-Delhi check.
  - VIIRS night lights, which need a free login and saturate in cities anyway.

### 3. Competitors

- **Sources:**
  - **The team's Playo scrape:** 453 venues, the best quality.
  - **OpenStreetMap via the free Overpass servers:** about 3,400 sports facilities across the
    22 cities.
  - Only 32 OSM entries matched a Playo venue (same sport within 150 m) and were dropped as
    duplicates.
- **Finding: OSM cannot replace Playo.** Where both exist (54 fully scraped locations), OSM
  facility counts have no relationship with Playo commercial supply (rank correlation 0.05).
  - Indian OSM mostly maps school and society grounds: 877 of its entries are basketball courts,
    and 75% are unnamed.
  - OSM counts are kept only as an upper bound.
- **Without paid APIs, commercial competitors outside the scraped area need the team's Playo
  scraper.** `data/pipelines/playo_scrape_centres.csv` lists the 78 locations whose 15-min
  catchment is less than 90% scraped (17 in NCR). After scraping, append those centres to
  `scraped_data/scrape_centres_extra.csv`.
- **Per catchment** (car 10 and 15 min): Playo venues, turf-equivalent courts, booking rate,
  OSM facilities, unique venues per sport, and how much of the catchment the Playo scrape covers.

### Measured inputs for the new-locations model

`python -m pipelines neighbourhoods` writes `data/pilot/neighbourhoods_measured.csv`: WorldPop
ring populations (0–2, 2–4, 4–6 km) and the 12–20 share for all 100 neighbourhoods. The app's
*Neighbourhood population* switch uses it, and it is on by default when the file exists.

- **Against the hand estimates:** the ring populations rank neighbourhoods similarly (rank
  correlation 0.76–0.79), but the hand values were about a third too low. The young shares have
  no relationship (0.07).
- **Effect on the NCR pilot ranking** (`pilot_predictions.py`):
  - The order stays close to the hand-estimate version (rank correlation 0.88).
  - Labels shift, because scores are relative to the top neighbourhood: High Priority goes from
    4 to 10 and Low Priority from 23 to 16.

### 5. Site context and scorecard

- **5a (`python -m pipelines site`, no key):**
  - Runs on the 32 venues plus saved candidates.
  - Sentinel-2 L2A comes from Microsoft Planetary Computer, using an anonymous read token. The
    AWS copy ran at about 11 KB/s from here, against about 500 KB/s for Planetary Computer.
  - **Land cover:** least-cloudy scene of the past year, read at 20 m, with built, vegetation,
    open-ground and water shares within 150 m and 500 m, and the unbuilt area.
  - **Thumbnail:** a 1 km true-colour image of each site.
  - **OSM:** the nearest road and its class, distance to a main road, parking within 300 m, and
    what the pin sits inside.
- **5b (`python -m pipelines site_vision`, needs `GEMINI_API_KEY` in `.env`):**
  - **Rubric:** each thumbnail and its measured facts go to `gemini-flash-lite-latest` (the free
    tier allows only 20 requests a day on full Flash), which scores
    open land, road access, surroundings, parking and overall (1–5, each with a sentence of
    evidence), plus red flags, confidence and a visit priority.
  - **What is sent:** no venue names, only the city and the numbers.
  - **Pacing:** about 6 seconds between calls, for the free tier.
  - **Retries:** quota errors stop the run, and the scored sites stay cached; "model overloaded"
    errors are retried after 10 s and 20 s.
  - **Results (28 November):** 32 of 32 venues scored. Overall 2 for 15 venues, 3 for 12 and 4 for
    5; 4 are "visit first".
  - **Status:** a desk pre-screen, not a site visit.
  - **In the dashboard:** section ①, tab *Site check*.
- **Pending:** Mapillary street-level photos (access token awaiting approval), for frontage and
  gate checks.

### Team research added 28 November 2026

Four files in `scraped_data/` describe the 32 existing venues. Despite its name,
`candidate_sites.csv` does not list new sites.

- **`candidate_sites.csv`:** the locality residential sale price (₹/sq ft, Housing.com), relative
  affluence (= locality price ÷ city benchmark price), and 2BHK and 3BHK rents.
  - 27 of 32 venues have a usable sale price.
  - The prices agree with rival turf prices (rank correlation +0.55), the independent check the
    satellite proxies failed.
- **`playall_model_features_v1.csv`:** the team's WorldPop counts at 1, 3 and 5 km with age
  bands, plus the same affluence fields.
  - The counts roughly match ours (rank correlation 0.48 and 0.75; ours use drive-time areas,
    theirs circles).
  - Their youth share is also constant per district.
- **`playall_lease_coverage_32.csv` and `playall_commercial_lease_observations.csv`:** 15
  commercial-plot asking rents near 14 venues. None is validated as an actual sports-site rent, so
  they are shown for context only.
- **How they are used:**
  - Relative affluence and WorldPop residents are now signals in the existing-venue ranking, at
    weight 0 until the weights are aligned.
  - Sale prices feed pipeline 4's property-price layer, within 2 km only, since prices change
    within a kilometre.
  - Rents and leases appear in section ①'s *Catchment detail* tab.

### Grid-and-zones discovery (`python -m pipelines discovery`)

Replaces "rank 36 hand-picked names" with "score the whole region".

1. **Grid.** A point every 2 km over the NCR box (1,287 points). Each gets residents in the 0–2,
   2–4 and 4–6 km rings, computed from one in-memory 100 m WorldPop window (about 1 s for the
   region), plus the 12–20 share.
   - Points with fewer than 40,000 residents within 2 km are dropped, leaving 613 urban points.
   - Each point's city comes from OpenStreetMap's administrative areas: about 630 free Nominatim
     lookups, around 15 minutes the first time and cached afterwards. Noida and Greater Noida share
     a district, so the nearest listed location decides between them.
2. **Score.** Section ②'s model with its default settings. Grid points have no affluence (each
   takes its city median) and no metro data, so population, competition and overlap drive the
   ranking. Scores are relative to the best grid point in the region.
3. **Zones.** Within each city, the best point becomes a zone; every point within 3 km is
   suppressed; repeat, up to 5 zones per city.
   - Names come from Nominatim reverse geocoding.
   - Each zone is matched against the hand-picked list (within 3 km).
4. **Enrichment.** Zones go into the locations registry (`Z-<city>-<n>`), so `python -m pipelines
   all` gives them drive-time areas, population, competitors, affluence and a Playo scrape entry.

**Results (28 November 2026):**
- 30 zones, 13 of them not near any hand-picked neighbourhood: for example Nawada, Yamuna Vihar
  and Shahdara North in Delhi, and Rameshwar Park (Loni), Shyam Enclave and Kavi Nagar in
  Ghaziabad.
- Best grid score per city: Delhi 100, Ghaziabad 93, Noida 82, Greater Noida 54, Gurugram 51,
  Faridabad 38.
- Gurugram and Faridabad are much less dense, so with no affluence signal their zones stay
  Watchlist or Low Priority. Prices for the zones are the next input to collect.

The dashboard shows this in section ②, tab *Discovery zones (grid)*.

### 5c. Street-level check (`python -m pipelines street_view`, needs `MAPILLARY_ACCESS_TOKEN`)

- **What it does:** takes the 3 nearest Mapillary photos within 300 m of each site, preferring
  ones from the last 5 years. Gemini Flash-Lite scores road, visibility, access, parking and
  activity (1–5, each with evidence).
- **Coverage is thin:** 5 of 32 venues have photos within 300 m (8 within 500 m).
- **Licence:** the photos are CC BY-SA 4.0, credited "© Mapillary contributors".
- **In the dashboard:** section ①, tab *Site check*.

### Property prices: the worklist (`python -m pipelines affluence --make-worklist`)

Property portals forbid automated collection. Official circle rates are published as PDFs behind
captchas (Uttar Pradesh), as a village-level portal (Haryana) and as colony categories (Delhi).
None of these can be collected automatically and legally, so prices are collected by hand, as
efficiently as possible.

- **The file:** `data/pipelines/price_worklist.csv` has one row per discovery zone and per pilot
  neighbourhood. Each row has the locality name, city, coordinates and a one-click search link.
- **What to fill in:** `value` (average residential sale ₹/sq ft from Housing.com, the same source
  as the team's venue prices) and `source_url`.
- **Delhi alternative:** `delhi_category` (A–H) from the MCD property-tax colony list. It is
  converted to the 2014 official residential land circle rate, a separate measure that is never
  mixed with portal prices.
- **How it is used:** the affluence pipeline reads the worklist directly, and blank rows are
  ignored. Re-running `--make-worklist` keeps whatever has been typed in.
