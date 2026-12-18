```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Run from `e:\playall v1`; the dashboard opens at <http://localhost:8501>.

# PlayAll Sports — Demand Catchment Explorer

Streamlit + Folium dashboard that scores micro-markets (sub-areas of Indian cities) for
multi-sport venue expansion using completed rival booking data (`RidgeRivalsOnly`, 542 Hudle + 222 Playo venues) and site unit-economics guardrails.

## Repository Structure

```text
app.py                      # Streamlit dashboard entrypoint
demand_model.py             # Core 14-feature Rivals-Only demand model
demand_model_sport.py       # Sport-specific models (Badminton, Turfs, Pickleball)
economics_methods.py        # 3-method benchmark (Current vs. Keshav's Method vs. Break-Even + Demand)
sports_mix.py               # Sports mix decision engine (FAR / turf / pickleball rules)
site_model.py               # Existing-venue location scoring helpers
market.py                   # Rival market data loader
revenue.py                  # Surface deduplication & slot audit pipeline
pilot_predictions.py        # Frozen prediction helper
pipelines/                  # Geospatial, climate, OSM, WorldPop & lookup-pack pipelines
data/                       # Processed features, lookup packs & pilot inputs
scrapers/                   # Data collection & nightly snapshot scrapers (PlayAll, Hudle)
reports/
  ├── generators/           # Reproducible HTML -> PDF & Excel template builders
  ├── pdf/                  # Audited executive & technical PDF reports
  └── templates/            # Excel booking export templates & master schema
docs/                       # Design plans, math specs & data audit notes
tests/                      # Automated verification suite (`unittest` / `pytest`)
```

### Extending Modularly
- **New tests:** drop `tests/test_*.py` and run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
- **New data pipelines / scrapers:** add scrapers under `scrapers/` and derived outputs under `data/features/` or `data/pipelines/`.
- **New reports:** place generator scripts in `reports/generators/`, output PDFs in `reports/pdf/`, and templates in `reports/templates/`.

## Run & Verify

From the project folder (`e:\playall v1`):

**Run tests (zero network / zero forward leakage checks)**

```powershell
$env:OPENBLAS_NUM_THREADS=1; $env:OMP_NUM_THREADS=1
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**PowerShell (Dashboard)**

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

**Git Bash**

```bash
source .venv/Scripts/activate
streamlit run app.py
```

**One-liner without activating the venv**

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

The app opens at <http://localhost:8501>. Stop it with `Ctrl+C`.

### First-time setup (only if `.venv` is missing)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use the one-liner above.

## Three sections

Pick one at the top of the sidebar.

1. **Existing venues: how they rank.** The 32 PlayAll venues. By default they are ranked by
   **revenue**: booked ₹ per month over the last 12 months of playall.in booking history, counted from
   3 months after each venue's first booking ([revenue.py](revenue.py); the 30-day forward scrape is
   the fallback and is shown alongside). Next to it: utilisation, prime-time and one-off utilisation,
   yield, ₹ per court-hour, host type, venue age, and the utilisation the demand model expects for
   the venue ([demand_model.py](demand_model.py)). The location and volume rankings
   ([site_model.py](site_model.py)) are still there; their weights default to the Excel schema, and
   the frozen 27 Nov weights are one click away. Tabs show why each venue ranks where it does, how
   stable each rank is, and how well the ranking matched reality.
2. **New locations: where to invest.** The neighbourhood catchment model described below. Its
   populations come from WorldPop by default (a sidebar switch returns to the hand estimates).
   The *Discovery zones (grid)* tab scores a point every 2 km across the 10 cities with a PlayAll
   venue (NCR's six, Chennai, Coimbatore, Jaipur, Raipur) and picks up to 5 opportunity zones per
   city (`python -m pipelines discovery`; `--region ncr` runs one region). No LLM: WorldPop, OSM
   reverse geocoding and the section ② score, so the same inputs always give the same zones.
3. **Location lookup: stats for any point.** Click the map and press *Get statistics* to get the
   point's drive-time areas, residents, young people, households, affluence, competitors, nearest
   PlayAll venues, and a predicted score. Rasters come from the **lookup pack** (`data/lookup_pack/`,
   43 MB, committed): the WorldPop, GHSL and Meta wealth rasters cut to padded boxes around every
   city we cover, on the original pixel grid, so the numbers match the full 1.4 GB rasters exactly.
   That is what makes the lookup work on the hosted dashboard. Outside those cities it needs the full
   rasters on the machine (`python -m pipelines population` and `affluence`). Rebuild the pack after
   adding cities: `python -m pipelines lookup_pack`.

## Revenue and the demand model

Run in this order after a new slot scrape (`playall_scraper.py`):

```powershell
.\.venv\Scripts\python.exe scrape_historical_full.py  # past occupancy, up to 2 years (resumable; hours)
.\.venv\Scripts\python.exe revenue.py                 # venue revenue + utilisation, forward and historical
.\.venv\Scripts\python.exe -m pipelines rivals        # catchment features for 222 Playo rivals (cached)
.\.venv\Scripts\python.exe scrape_hudle.py            # Delhi NCR venues on Hudle, last 28 days (≈8 h: rate-limited)
.\.venv\Scripts\python.exe -m pipelines rivals --source hudle   # catchment features for the Hudle venues
.\.venv\Scripts\python.exe -m pipelines pois          # OSM schools + offices per drive-time area (after the rivals)
.\.venv\Scripts\python.exe -m pipelines metro         # OSM distance to the nearest metro station (after the rivals)
.\.venv\Scripts\python.exe audit_hudle_overlap.py     # Hudle vs playall.in bookings at the shared venues
.\.venv\Scripts\python.exe demand_model.py            # CV grid, Ridge vs LightGBM / EBM benchmark (~40 min), predictions
```

After `python -m pipelines discovery` adds zones, give them features before the model scores them:
`locations → drive_time → population → competitors → affluence → rivals → pois → metro → demand_model.py`
(each is `python -m pipelines <name>`; API answers are cached, so only the new zones call out).

- `revenue.py` → `data/features/venue_performance.csv`: per venue, available and booked court-hours,
  utilisation (all bookings, one-off, standing weekly blocks, peak, weekend), rate-card ₹, booked ₹,
  yield and ₹ per court-hour. Slot prices are per slot (checked: a 1-hour booking costs the sum of
  its two 30-min slots); shared box-cricket/futsal turfs are counted once.
- `scrape_historical_full.py`: the availability endpoint also answers for past dates. It walks each
  venue × sport back from yesterday (up to 730 days; a pair stops after 21 days in a row with no
  booking) at 2 requests in flight, pausing everything on any server error. It checkpoints every
  7-day batch in `playall_scrape_output/historical_checkpoints/`, so a re-run carries on. Outputs:
  `historical_daily_summary.csv`, `historical_court_days.csv.gz`, `venue_launch_dates.csv`.
- **PlayAll closed the history route on 4 Dec 2026.** Mid-run, the endpoint began answering
  "400 Date is in the past", and Cloudflare began rate-limiting this IP. Only Noida 73 (badminton and box cricket,
  2 years) and FPGS Gurugram 64 (21 days) were collected. Until PlayAll shares a bookings export,
  the model uses the forward label.
- `scrape_hudle.py`: the Delhi NCR venues listed on Hudle (790), with each venue's last 28 completed
  days of slot occupancy for PlayAll's sports (at most 3 courts per sport per venue). Hudle throttles
  its slot API at 5 requests a minute, and the scraper keeps to that from the response headers. A
  circuit breaker stops it on a block. Utilisation is booked ÷ hours *offered on Hudle* (many venues
  offer only part of their day there: `released_share`). `hudle_overlaps.csv` lists Hudle venues
  matching a PlayAll venue or Playo rival (< 100 m + similar name, or a "PlayAll …" listing within
  3 km); those are left out of training. To resume an interrupted run on a later day, pin its
  window: `scrape_hudle.py --end 2026-12-04` (otherwise the window moves with today's date and the
  checkpoints don't match).
- `demand_model.py` trains on PlayAll venues plus rival rows from each platform. Rival labels are
  shrunk and rank-normalised *within* their platform, because each one sees only its own bookings.
  The CV is run with Playo rivals only and with Playo + Hudle.
- With that history, `revenue.py` also writes `data/features/venue_performance_hist.csv` (last 12
  months from 3 months after launch, last 3 months, since launch; host type; age; a flag for venues
  under 3 months old) and `venue_month_performance.csv` (booked ₹ per venue per month).
- `demand_model.py` follows the workbook's Framework sheet: location features (now including OSM
  schools and offices) plus venue host type and age predict utilisation,
  with schema-derived weights (importance tier × confidence ÷ 5) and fitted alternatives compared by
  32-fold cross-validation (each venue predicted by a model that never saw it) and leave-one-city-out.
  Outputs: `data/pilot/predictions/demand_model_cv_<date>.csv`, `revenue_ranking_<date>.csv`,
  `demand_model.json`, and `data/features/demand_prediction.csv` (all 182 locations, with a caution
  flag for cities that have no PlayAll venue).
- **Benchmark** (`demand_benchmark_<date>.csv`): the production Ridge against Ridge + two interactions
  (affluence × metro, population × rival density), a shallow LightGBM and an Explainable Boosting
  Machine, on the same splits: 32-fold, leave-one-city-out, and spatial blocks (15 K-Means blocks over
  all ~796 venues; a held-out block's rivals leave training too). Three rival setups: all Hudle with an
  `is_hudle_exclusive` control, Hudle-exclusive only, and active Hudle only (≥ 28 booked hours).
  Scores are always on the 32 PlayAll venues. A challenger replaces production only if it beats both
  its setup's Ridge and the production pick on 32-fold *and* leave-one-city-out rank correlation.
  Extra packages: `pip install -r requirements-pipelines.txt` (scikit-learn, lightgbm, interpret).
- **Production model (decision, 8 Dec 2026): rivals-only Ridge.** It learns the ranking from the 764
  rival venues only (13 features, labels = rank within each platform) and uses the PlayAll venues only to
  set the % scale, so all 32 PlayAll venues are a clean test set. `PRODUCTION` in `demand_model.py` pins
  it; `choose()`'s pick and any benchmark winner are logged, not adopted. Its rank correlation is
  scored on the raw score (one % scale is fitted once in use, so the scale cannot reorder venues);
  error and verdicts use a % scale refitted in every fold.
- **Actual vs predicted revenue:** `revenue_ranking_<date>.csv` has `expected_booked_inr_month` (rate
  card × expected utilisation), `revenue_pct_of_expected` (booked ₹ ÷ expected ₹ × 100) and
  `rank_vs_expected`. The % suits small venues, which a ₹ gap would always rank as small.
- **Model selector in the dashboard:** `demand_model_options.csv` (each candidate's out-of-fold expected
  utilisation per venue) and `demand_model_options_meta.csv` (its scores). In *Existing PlayAll venues*,
  ranked by revenue, the sidebar's "Demand model" box switches the Expected / vs expected / Verdict
  columns between all 28 candidates; ★ marks production. It does not change the production model,
  which `choose()` in `demand_model.py` picks.

## Status: Delhi NCR pilot

- **Scope:** Delhi, Gurugram, Noida, Greater Noida, Ghaziabad and Faridabad (36 neighbourhoods).
  The non-pilot Tier 2 starter data can be switched on in the sidebar.
- **Existing PlayAll venues** (all 32) are read from
  [data/pilot/playall_venues.csv](data/pilot/playall_venues.csv) and pinned on the maps as ★.
- **Catchment definitions:** every neighbourhood is scored under five: walk-in, parent drop-off,
  metro + walk, the original 2/4/6 km rings, and a blend. "Young" = ages 14–30 (Excel schema).
- **Cannibalisation:** nearby PlayAll venues reduce a neighbourhood's score. You can pick from six
  decay algorithms (linear, exponential, Gaussian, logistic, power, step) and two methods (overlap
  penalty, Huff fair-share). The *PlayAll overlap models* tab compares them.
- **Measured market data** from the team's Playo / Google / Valhalla scrape
  ([data/pilot/scraped_data/](data/pilot/scraped_data/), read by [market.py](market.py)) supplies
  venue pins and court counts, rival supply, rival prices and a "revealed demand" score
  component (rival booking rate). It also feeds the *Sport mix* and *PlayAll venues* tabs. A sidebar
  switch reverts to the hand estimates. Review and caveats: [SCRAPED_DATA_REVIEW.md](SCRAPED_DATA_REVIEW.md).
- **Neighbourhood populations and young share** come from WorldPop 2026 by default
  (`python -m pipelines neighbourhoods`; a sidebar switch returns to the hand estimates).
  **Affluence** for new neighbourhoods is still hand-estimated. Measured locality prices exist for
  the 32 existing venues, and `data/pipelines/locality_prices_TEMPLATE.csv` is ready for the rest.
- **Site performance model:** [site_model.py](site_model.py) ranks the 32 existing sites from the
  scrape (frozen before seeing PlayAll's results) and validates against `playall_actuals.csv`.
  The two-stage plan (existing sites → new Tier 1 / Tier 2 locations) is in
  [PREDICTION_PLAN.md](PREDICTION_PLAN.md).
- **Every formula, step by step:** [MODEL_MATHS.md](MODEL_MATHS.md).
- **Pilot data collection, site factors and CSV formats:** see [PILOT_PLAN.md](PILOT_PLAN.md).
  The long-term India-wide plan is in [DATA_PLAN.md](DATA_PLAN.md).
