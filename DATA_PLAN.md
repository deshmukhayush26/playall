# Data Plan — Sub-area Demand Register for Tier 1 + Tier 2 India

**Goal:** list every sub-area in every Tier 1 and Tier 2 city, and attach four metrics to each:

1. **Catchment population**: people who can reach a venue there within X minutes, weighted by distance decay
2. **Affluence proxy**
3. **Household density**
4. **Young population share**: **ages 12–20** (teens and college freshers)

This is a plan only. `app.py` has not been changed yet and still shows the old placeholder cities.

### Decisions taken (2026-11-27)

| # | Decision |
|---|---|
| 1 | Scope is **Tier 1 + Tier 2 only**. Tier 3 is dropped. |
| 2 | "Young" means **12–20**. The definition is fluid, so the pipeline stores single-year or 5-year bands and the band can be changed later. |
| 3 | Travel: **walk-in + parent drop-off + metro** (see §3.1). This follows from the 12–20 band, because most of that group cannot drive. |
| 4 | **Free data only by default.** Paid sources are listed as optional upgrades. |
| 5 | **Electoral rolls approved**, aggregate-only, no personal data stored. |
| 6 | **Pilot in North India, starting with Delhi NCR.** |

---

## 0. Scope

| Item | Proposal |
|---|---|
| Tier definition | Use the **7th CPC HRA city classification** because it is official, stable and defensible. **X-class = Tier 1** (8 cities: Delhi, Mumbai, Bengaluru, Chennai, Kolkata, Hyderabad, Ahmedabad, Pune). **Y-class = Tier 2** (about 90–100 cities/UAs, e.g. Jaipur, Lucknow, Chandigarh, Indore, Surat, Kochi…). |
| Delhi NCR | Gurugram, Noida/Greater Noida, Ghaziabad and Faridabad are treated as **one Tier 1 region** (NCR), with **each city as its own unit**. They are functionally part of the Delhi market regardless of how individual HRA orders classify them. |
| Tier 3 | **Dropped.** Cities in the current app are kept only if they appear on the Y list. |
| City extent | The municipal corporation / development-authority boundary **plus** the contiguous built-up area (GHSL urban centre / Census UA). Fast-growing peripheries, such as Gurugram's Dwarka Expressway and New Gurgaon sectors or Noida Extension, are often the best venue sites. |
| Reference year | Estimates are for **2026**. Census 2011 is the latest released census. The Census 2027 houselisting phase ran in 2026, but its tables will not be available for planning for a while. |

---

## 1. Granularity ladder

Each level is listed below with where its boundaries come from and what we use it for. A level is only useful if we can get *boundaries* for it, not just a list of names.

| # | Level | Typical size | Units (all cities) | Boundary source | Role in this project |
|---|---|---|---|---|---|
| G0 | Country | – | 1 | – | National benchmarking of scores |
| G1 | State | – | ~25 | Survey of India / DataMeet | Filters, state-level priors |
| G2 | District | – | ~100 | Census 2011 / DataMeet | Census age tables live here (urban split) |
| G3 | City / UA | 50–1,500 km² | ~100 | Census UA, GHSL UCDB, OSM admin | Macro view, city ranking |
| G4 | Zone / admin ward | 10–50 km² | ~1,000 | Municipal GIS (e.g. Mumbai A–T wards, Chennai zones) | Operations reporting |
| G5 | **Municipal / electoral ward** | 1–10 km² | ~10,000 | Municipal GIS, DataMeet, state GIS, NUIS/AMRUT | **Census 2011 PCA control totals** (pop, households) |
| G6 | **Locality / neighbourhood** (named) | 0.5–3 km² | ~15,000–30,000 | OSM `place=suburb/neighbourhood`, property-portal localities, built by us | **Decision unit: the "sub-area" we shortlist** |
| G6b | PIN code | 2–20 km² | ~2,000 | India Post boundary on data.gov.in (verify version) | Crosswalk for portals, ads, delivery data |
| G6c | Polling part (booth area) | ~1,000–1,500 electors | ~150,000 | Points from ECI/CEO sites → Voronoi clipped to ward | **Most granular *current* age and adult count we can get** |
| G7 | Census enumeration block | ~120–150 households | – | Not public | Not usable |
| G8 | **H3 res 9 hexagon** | ≈0.11 km² (~1–3 city blocks) | ~1–2 M | Generated | **Atomic compute unit. Every source is apportioned to it.** |
| G8b | H3 res 10 / 100 m raster | ≈0.015 km² | ~10 M | Generated / WorldPop, GHSL | Heatmap rendering, fine dasymetric step |
| G9 | Street segment | 50–300 m of road | ~millions | OSM road graph | Site frontage, access. **Synthetic**: aggregated from buildings |
| G10 | Building | – | ~100 M+ | Google Open Buildings, MS footprints, OSM | Dasymetric layer to spread population onto actual housing |

### Recommendation

- **Compute at H3 res 9 (G8).** It is small enough to separate one side of a highway from the other, and large enough that the modelled values aren't noise.
- **Shortlist at locality level (G6).** That is how customers, brokers and booking apps refer to places. Each locality is a set of H3 cells.
- **Calibrate at ward (G5) and polling-part (G6c) level.** These are the most granular levels with *counted* (not modelled) numbers.
- **Use buildings (G10) only as weights** to push counted totals down to the cells where people actually live.
- **Be honest about street level (G9).** No public dataset measures population per street. Street figures are building estimates summed along road segments. That is useful for picking a plot, but it must not be presented as measured.

Real resolution is limited by the coarsest input that varies. For example, Census age data has no variation within a district, so going to street level adds no real information on age unless electoral rolls are used.

---

## 2. Building the sub-area register: "every sub-area"

There is no official list of neighbourhoods in India. We build one by combining several sources.

1. **City boundary**: Census UA polygon ∪ GHSL urban centre ∪ municipal limit.
2. **Wards (G5)**:
   - DataMeet `Municipal_Spatial_Data` (GitHub) for the big cities
   - city GIS / smart-city portals
   - state GIS (KGIS Karnataka, MRSAC Maharashtra, etc.)
   - NUIS / AMRUT GIS master-plan base maps
   - Bhuvan
   - Fallback: digitise from the gazette ward-delimitation notifications.
   - Ward boundaries have been redrawn since 2011, so we need a **2011 → current crosswalk** using area/building-weighted overlay.
3. **Locality names (G6)**, taken as the union of:
   - OSM `place=suburb|neighbourhood|quarter` and `admin_level=9/10` boundaries
   - property-portal locality lists (99acres, MagicBricks, Housing.com, NoBroker)
   - India Post post-office names
   - Playo/Hudle venue localities
   - ward names
4. **Deduplicate** names with fuzzy matching and transliteration variants (e.g. "Vijay Nagar" / "Vijaynagar"), followed by manual review of the leftovers.
5. **Locality polygons**: OSM polygon if one exists. Otherwise build a Voronoi polygon from the locality centroids, clipped to the ward and the built-up mask, then snap it to H3 res 9 cells.
6. **Quality check**: every residential H3 cell belongs to exactly one locality, and every ward has at least one locality.

Expected size: Tier 1 cities have roughly 300–1,500 localities each, and Tier 2 cities roughly 80–400.

---

## 3. Metric-by-metric sourcing

### 3.1 Catchment population

| Step | Source | Native granularity | Notes |
|---|---|---|---|
| Counted control totals | **Census 2011 PCA, ward-wise** (population, households, 0–6 pop, literacy, workers) | Ward (G5) | Counted, but 15 years old |
| Growth to 2026 | National Commission on Population Technical Group projections (2011–2036, state urban); GHSL built-up change 2011→2025; **electoral roll elector counts** (2025–26 rolls, refreshed under the SIR revision in many states) | State / built-up 100 m / polling part | Elector count ÷ adult share gives a current population estimate per part. This is the best "now" signal. |
| Modelled population grids | **WorldPop** 100 m constrained (2020, plus the newer 2015–2030 series if released for India); **GHSL GHS-POP R2023A** 100 m (2025/2030 epochs); **Meta HRSL** 30 m; LandScan Global 1 km | 30 m – 1 km | Used as *weights*, not truth. They are themselves disaggregated from Census 2011. |
| Dasymetric weights | **Google Open Buildings v3** (polygons) + **Open Buildings 2.5D Temporal** (heights, 2016–2023); Microsoft Global ML Building Footprints; GHS-BUILT-H/V (height, volume) | Building / 100 m | Residential floor area = footprint × floors, with commercial/industrial masked out using land use |
| Land-use mask | AMRUT GIS master plans; city Development Plans / Master Plans (e.g. Mumbai DP 2034, Delhi MPD); OSM `landuse=*` | Parcel / zone | Also shows *future* residential growth areas |
| Travel time | Self-hosted **Valhalla** on the Geofabrik India OSM extract (pedestrian, bicycle, `motor_scooter`, auto and multimodal-transit profiles); OSRM for fast cell×cell matrices; OpenRouteService / GraphHopper as alternatives | Road graph | Free. Free-flow speeds are too optimistic for Indian cities. |
| Transit | **Delhi Open Transit Data** (GTFS for buses, and DMRC metro if published there; verify); DMRC / Noida Metro / Rapid Metro Gurugram station lists from OSM | Stop / line | Free. Metro access matters a lot for teens in NCR. |
| Traffic calibration | **Free tiers** of Google Maps Platform, TomTom or HERE, **sampled** at evening peak (5–8 pm) | Point-to-point | About 300–500 sampled trips per city fits within free monthly quotas. Use them to fit a speed-reduction factor per road class. Never run the whole matrix through an API. |

#### Travel modes (the old question 3, explained)

A "catchment" means *how far people will travel to the venue*. Two things decide its size: **how they travel** and **how long they'll put up with the trip**. With a 12–20 audience, most users can't drive, so instead of a single car/scooter catchment we model three:

| Catchment | Who it represents | Mode & limit | Weight in score |
|---|---|---|---|
| **Walk-in** | 12–16 year olds coming on their own after school | Walking, ≤ 15 min (~1.2 km) | High |
| **Drop-off** | Parents dropping kids by car or scooter; 18–20 year olds on their own two-wheeler | Two-wheeler/car at evening peak, ≤ 15 min | High |
| **Metro** | Older teens and college students in NCR | Walk to station + metro + walk, ≤ 25 min | Medium (NCR, Lucknow and Jaipur only) |

The time limits are starting values, exposed as sliders in the app, and will be recalibrated later using real booking distances.

**Method:**

```
pop_cell = ward_total_2026 × (res_floor_area_cell / res_floor_area_ward)
catchment_m(site) = Σ_cells pop_cell × exp(−λ_m · t_m(site, cell)),   t_m ≤ limit_m, m ∈ {walk, drop-off, metro}
catchment(site)   = max or weighted sum over modes (to be decided in the pilot)
```

We precompute a travel-time matrix between H3 cells for each mode, using OSRM/Valhalla. We avoid one isochrone polygon per site because that does not scale to around 1M cells.

### 3.2 Affluence proxy (composite index)

No single source is enough, so we build a weighted index and validate it against property prices.

| Signal | Source | Granularity | Strength / caveat |
|---|---|---|---|
| **Government guidance values / circle rates** *(primary, free)* | **Delhi: colony categories A–H** (circle rates); **Haryana collector rates** (Gurugram, Faridabad: sector/colony-wise, per district); **UP circle rates** (Noida, Ghaziabad, Lucknow: per district/sector); **Rajasthan DLC rates** (Jaipur); Chandigarh collector rates; outside the north: Maharashtra IGR ASR, Karnataka Kaveri, Tamil Nadu (street-wise), Telangana IGRS | Colony / sector / street | Legally clean and very granular. Often lag market prices, but the *ranking* within a city is reliable. Delhi's A–H grading is an affluence classification in its own right. |
| **Rent & sale ₹/sq ft** | 99acres, MagicBricks, Housing.com, NoBroker, SquareYards, Makaan listings | Locality / project | Strongest signal. **Scraping is against most portals' ToS.** Free route: manual capture of a validation sample (~50 localities per city). Paid option: PropEquity, Liases Foras, Anarock. |
| New-build supply & price | **State RERA portals** (MahaRERA, K-RERA, TG-RERA…) | Project (point) | Gives unit counts, unit sizes and sometimes price. Also feeds household density. |
| Night-time lights | NASA Black Marble VNP46A3/A4, EOG VIIRS annual VNL v2 (~500 m); **SDGSAT-1 Glimmer** (10–40 m, via registration) | 10 m – 500 m | Saturates in urban cores and picks up commercial lighting. Secondary signal only. |
| Building form | Open Buildings 2.5D: footprint size, height, spacing, gated-complex patterns | Building | Separates large bungalows and high-rise towers from dense informal housing |
| Asset ownership | **Census 2011 Houselisting (HLPCA / H-series)**: car, two-wheeler, computer, banking | Town (ward in some releases; verify per state) | Counted but dated |
| Slums (negative signal) | Census 2011 slum tables; state slum boards; Bhuvan; ML-detected informal settlements | Ward / polygon | Masks out areas that look dense but have low ability to pay |
| Premium POI density | OSM + Google Places (paid) + brand store locators (Starbucks, Decathlon, Cult.fit, premium car dealers, international schools, ICSE/IB schools) | Point | Strong urban signal and cheap to compute |
| Vehicle mix | VAHAN dashboard (Parivahan) car vs two-wheeler registrations | RTO (≈ city/zone) | Coarse; used for a city-level prior |
| School fees | UDISE+ school locations, private vs government share | School point | Private-school share is a good neighbourhood affluence proxy |
| Card-spend / telecom data | Commercial vendors | Locality / PIN | Paid. Optional later validation. |

**Index:** z-score each signal within the city, then combine them (PCA or fixed weights). Keep a **within-city rank** and a **national rank** separately, because ₹/sq ft is not comparable between Mumbai and Indore. Validate by checking the correlation with portal ₹/sq ft in pilot cities.

### 3.3 Household density

| Signal | Source | Granularity |
|---|---|---|
| Households (counted) | Census 2011 PCA `No_HH`, ward-wise → projected | Ward |
| Average household size | Census 2011 ward HH size; NFHS-5 urban district | Ward / district |
| Dwelling-unit estimate | Residential floor area ÷ typical unit size (calibrated per city from RERA) | Building → H3 |
| New housing stock since 2011 | **RERA project registrations** (units, location); Open Buildings 2.5D temporal change 2016–2023 | Project / building |
| Property-tax assessments | Municipal property-tax databases (residential assessments per ward; some are on city portals, otherwise via RTI) | Ward / parcel |
| Electors per part | Electoral rolls ÷ adults per household | Polling part |

Output: **households / km² per H3 cell**, rolled up to locality, along with the 2011 figure and growth since then.

### 3.4 Young population share (12–20)

With a 12–20 band, **most of the group is under 18 and is not on electoral rolls.** So the approach is split:

- **12–17 (school-age):** comes from the Census 2011 cohort and school enrolment
- **18–20:** comes from electoral rolls and colleges

| Signal | Source | Granularity | Covers | Notes |
|---|---|---|---|---|
| **Census 2011 cohort carry-forward** | Census 2011 PCA, ward-wise **population aged 0–6** | **Ward** | Ages 15–21 in 2026 | Children aged 0–6 in 2011 are 15–21 in 2026, so this is a *counted*, ward-level signal for most of the band. Must be adjusted for migration since 2011 (large in Gurugram and Noida). |
| **School enrolment** | **UDISE+** school directory with enrolment by class (class 7–12 ≈ ages 12–17), school lat/long, management type (private/government) | School point | 12–17 | Schools sit inside their own catchments, so enrolment is spread back to homes with a short-distance decay (private schools draw from further away). Private-school share also feeds affluence. |
| **Electoral rolls** | State CEO / ECI part-wise rolls (age per elector) | **Polling part (~1,000 electors)** | 18–20 (+ all adults for the population total) | First-time voters (18–20) per part. Under-counts students registered at home. **Aggregate at parse time; never store names.** Many rolls are image PDFs, so this needs OCR. |
| **Colleges & coaching** | **AISHE** (colleges & universities with enrolment); coaching hubs (JEE/NEET coaching clusters, e.g. Delhi's Kalu Sarai, Laxmi Nagar) from OSM / Google Maps manual capture; PG/hostel listings | Point | 17–20 | Captures migrant students that the rolls miss |
| Census age tables | Census 2011 C-13 (single-year age), urban | District / larger cities | 12–20 exactly | City-level control total, projected to 2026 |
| Modelled age grids | WorldPop age/sex 100 m (bands 10–14, 15–19, 20–24); Meta HRSL youth 15–24 | 30–100 m | Approximate | Little variation within a city. Fallback only. |
| Digital audience *(optional)* | Meta Marketing API reach estimates (13–17, 18–20) at ~1 km radius pins | ~1 km radius | 13–20 | Free with an ad account. Teen targeting is restricted, so availability for 13–17 must be checked. Validation only. |

**Method:**

1. Start each ward from its 2011 0–6 cohort, adjusted for migration by the ward's 2011→2026 population growth.
2. Spread the ward figure to H3 cells using residential floor area.
3. Reweight cells using nearby class 7–12 enrolment (12–17) and first-time voters per polling part (18–20).
4. Scale so the city total matches Census C-13 ages 12–20 projected to 2026.

Stored as single-year estimates where possible, so the band can be changed later without rebuilding.

---

## 4. Master source catalogue

| Source | Publisher | Metrics | Finest granularity | Vintage | Access / licence | Cost |
|---|---|---|---|---|---|---|
| Census 2011 PCA (ward) | ORGI | Pop, HH, 0–6, literacy, workers | Ward | 2011 | censusindia.gov.in, open | Free |
| Census 2011 HLPCA / H-series | ORGI | Assets, housing | Town (ward in some) | 2011 | Open | Free |
| Census 2011 C-13/C-14 | ORGI | Age | District / city | 2011 | Open | Free |
| Census 2011 slum tables | ORGI | Slum pop | Ward (some towns) | 2011 | Open | Free |
| NCP Technical Group projections | MoHFW | Growth | State (urban) | 2020 report | Open | Free |
| Electoral rolls | ECI / state CEOs | Adults, age | Polling part | 2025–26 | Public PDFs; personal data, aggregate only | Free + OCR effort |
| WorldPop (pop + age/sex) | Univ. Southampton | Pop, age | 100 m | 2020 (+ newer series) | CC BY 4.0 | Free |
| GHSL (POP, BUILT-S/H/V, SMOD, UCDB) | EC JRC | Pop, built-up, height, urban extent | 100 m | 1975–2030 | Open | Free |
| Meta HRSL | Meta / CIESIN (HDX) | Pop, youth 15–24 | 30 m | ~2020 | CC BY | Free |
| LandScan Global | ORNL | Ambient pop | 1 km | Annual | CC BY 4.0 | Free |
| Google Open Buildings v3 + 2.5D Temporal | Google | Footprints, height, change | Building / 4 m | 2016–2023 | CC BY 4.0 / ODbL | Free |
| MS Global ML Building Footprints | Microsoft | Footprints | Building | ~2022 | ODbL | Free |
| OpenStreetMap (Geofabrik India) | OSM | Roads, POIs, places, land use, pitches | Feature | Daily | ODbL | Free |
| Valhalla / OSRM / ORS / GraphHopper | Open source | Travel time | Road graph | – | Self-host | Free (compute) |
| Google Maps Platform / TomTom / HERE | Commercial | Traffic-aware times | Point | Live | API free tiers | Free within quota (sample only) |
| Delhi Open Transit Data | Govt of NCT Delhi | Bus GTFS (+ metro, verify) | Stop | Live | Open, registration | Free |
| Development authority sector maps (HSVP, DTCP Haryana, Noida/YEIDA/GNIDA, GDA, DDA) | State govts | Sector boundaries, land use | Sector / plot | Varies | Public PDFs / GIS | Free (digitising effort) |
| VIIRS Black Marble / EOG VNL | NASA / Colorado School of Mines | Night lights | ~500 m | Monthly / annual | Open | Free |
| SDGSAT-1 Glimmer | CBAS | Night lights | 10–40 m | 2022+ | Registration | Free |
| Ward boundaries | DataMeet, municipal GIS, state GIS, NUIS/AMRUT, Bhuvan | Geometry | Ward | Varies | Mostly open; some via RTI | Free |
| PIN code boundaries | India Post (data.gov.in) | Geometry | PIN | 2024–25 | OGD licence | Free |
| Master / Development Plans, AMRUT GIS | Development authorities, TCPO, MoHUA | Land use, growth zones | Parcel / zone | Varies | Public PDFs / GIS | Free (digitising effort) |
| Guidance values / circle rates | State IGR / revenue depts | Land value | Street / zone / colony | Annual | Public | Free |
| RERA project data | State RERA authorities | Units, location, price | Project | Live | Public | Free |
| Property portals | 99acres, MagicBricks, Housing, NoBroker, SquareYards | ₹/sq ft, rent | Locality / listing | Live | ToS restricts scraping | Licence or manual |
| Licensed real-estate data | PropEquity, Liases Foras, Anarock | Prices, absorption | Micro-market / project | Quarterly | Commercial | Paid |
| UDISE+ | MoE | School points, enrolment | School | Annual | Open | Free |
| AISHE | MoE | Colleges, enrolment | Institution | Annual | Open | Free |
| VAHAN dashboard | MoRTH | Vehicle mix | RTO | Live | Open | Free |
| NFHS-5 | MoHFW / IIPS | HH size, wealth quintile | District (urban) | 2019–21 | Open | Free |
| Meta Marketing API | Meta | Age & interest audience | ~1 km radius | Live | Ad account, ToS | Free |
| Playo / Hudle / KheloMore / Google Places | Commercial | Competitor courts, prices | Venue | Live | ToS / paid API | Varies |
| data.gov.in, smartcities.data.gov.in, city open-data portals, OpenCity | Govt / civic | Misc. ward data | Ward | Varies | OGD | Free |

---

## 5. Coverage matrix: what we have at each level

✅ = counted / measured · 🟡 = modelled or proxy · ❌ = not available

| Metric | City (G3) | Ward (G5) | Locality (G6) | Polling part (G6c) | H3 res 9 (G8) | Building / street (G9–10) |
|---|---|---|---|---|---|---|
| Population | ✅ Census | ✅ Census 2011 | 🟡 aggregated | ✅ electors (18+) | 🟡 dasymetric | 🟡 dasymetric |
| Households | ✅ | ✅ Census 2011 | 🟡 | 🟡 | 🟡 floor-area based | 🟡 |
| Young share (12–20) | ✅ C-13 | ✅ 2011 0–6 cohort (aged forward) | 🟡 from wards + schools + parts | ✅ rolls (18–20 only) | 🟡 smoothed | ❌ don't claim it |
| Affluence | 🟡 | 🟡 guidance values | ✅ portal ₹/sq ft | 🟡 | 🟡 composite | 🟡 building form, street guidance values (TN) |
| Catchment pop | – | – | 🟡 | – | 🟡 routed | 🟡 routed from site |

---

## 6. Pipeline

```
data/
  raw/<source>/<city>/...       untouched downloads + manifest.json (url, licence, date, sha256)
  interim/                      cleaned, reprojected (EPSG:4326 storage, UTM 43N/44N/45N for metric ops)
  processed/
    cities.parquet              G3
    wards.parquet               G5 (+ 2011↔current crosswalk)
    localities.parquet          G6  ← the shortlist register
    h3_r9.parquet               G8  atomic metrics
    travel_r9.parquet           cell→cell minutes ≤ 20 (two-wheeler, car; evening peak)
```

Tooling: `geopandas`, `duckdb` (spatial + h3 extensions), `rasterio` + `exactextract` for zonal stats, `h3`, `osmnx`, Valhalla/OSRM in Docker, `pdfplumber` + OCR for rolls. Everything is stored as GeoParquet so the Streamlit app reads it directly.

Steps per city:

1. Boundaries
2. H3 fill
3. Wards + crosswalk
4. Localities
5. Population (dasymetric)
6. Households
7. Youth share
8. Affluence index
9. Travel matrix
10. Catchment
11. Score
12. QA

---

## 7. Phasing

| Phase | Cities | Purpose |
|---|---|---|
| **P0: setup** | – | Freeze the city list, build the scaffold, set up Valhalla/OSRM with the Northern India OSM extract |
| **P1a: pilot** | **Gurugram** and **Noida + Greater Noida** | Sector-planned cities: HSVP/DTCP and Noida Authority sectors give a ready-made locality register. Rich RERA data (H-RERA, UP-RERA). Fast growth stresses the 2011→2026 projection. |
| **P1b: pilot** | **Delhi** (MCD's 250 wards + NDMC + Cantonment) | Hardest and most important. Colony A–H categories give affluence for free, and DataMeet has Delhi ward maps. |
| **P2: rest of NCR + North Tier 2** | Ghaziabad, Faridabad; then Chandigarh tricity (with Mohali, Panchkula), Jaipur, Lucknow, plus other North Y-class cities (e.g. Kanpur, Agra, Ludhiana, Amritsar, Dehradun; confirm against the Y list) | Reuses the same state portals (Haryana, UP, Punjab, Rajasthan CEO/RERA/circle rates) |
| **P3: other Tier 1** | Mumbai, Bengaluru, Hyderabad, Chennai, Pune, Kolkata, Ahmedabad | Heavy ward-boundary churn (e.g. Bengaluru's GBA restructuring) |
| **P4: other Tier 2** | Remaining Y cities, batched by state | Scale; expect weaker ward GIS, so more fallback to Voronoi/OSM |
| **P5: validation** | All | Back-test against known venue performance (PlayAll + Playo booking density); spot-check localities on the ground |

---

## 8. Risks and known gaps

- **Census age data is 15 years old.** The 2011→2026 projection is the largest single error source. The 0–6 cohort carry-forward breaks down in wards with heavy migration since 2011 (most of Gurugram and Noida), so school enrolment carries more weight there.
- **Most of the 12–20 band (12–17) has no direct current count.** School enrolment is measured where children *study*, not where they *live*, so spreading it back to homes is modelled.
- **Electoral rolls:** approved for aggregate-only use. They hold personal data, so names are never stored. Many are image PDFs (OCR cost). They cover only 18–20 of the young band and under-count migrants.
- **Ward boundaries have changed** since 2011 and keep changing. Every Census number has to go through an area crosswalk.
- **Property-portal ToS:** use licensed data or government guidance values for anything beyond a manual pilot.
- **Modelled grids are circular.** WorldPop, GHSL and HRSL are all derived from Census 2011, so agreement between them is *not* validation.
- **Free-flow routing understates travel time.** Peak-hour calibration is required, or catchments will be 1.5–2× too large.
- **Peri-urban growth:** new townships outside corporation limits barely exist in 2011 data. Use RERA and Open Buildings temporal change there.

---

## 9. Free vs optional paid

The default pipeline uses **only free sources**. Paid sources are optional upgrades:

| Optional paid upgrade | What it improves | Free fallback |
|---|---|---|
| Property-price licence (PropEquity, Liases Foras, Anarock) | Affluence accuracy | Circle/collector rates + manual portal sample |
| Traffic API beyond free quota | Drop-off catchment accuracy | Free-tier sample per city |
| Google Places bulk | Competitor and POI completeness | OSM + manual capture of booking-app venues |
| Card-spend / telecom footfall | Affluence and youth validation | Correlation checks against circle rates and UDISE+ |

## 10. Open questions

1. Should the three catchments (walk-in, drop-off, metro) be **combined into one score**, or shown side by side? Proposal: show them side by side in the pilot, then decide.
2. Confirm the North Tier 2 list once the Y-class order has been checked.
