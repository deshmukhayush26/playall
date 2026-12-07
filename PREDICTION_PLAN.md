# Prediction Plan: Existing Sites, Then New Cities

Two stages, run in this order:

1. **Rank the 32 existing PlayAll sites** using only the team's scraped data. Freeze that ranking,
   then compare it with PlayAll's actual results from the CEO. This shows which location signals
   predict performance and by how much.
2. **Score new Tier 1 / Tier 2 locations** with the same signals, using the weights that stage 1
   calibrated.

Stage 2 is only as trustworthy as stage 1's check. If the frozen ranking does not beat
"bigger venues earn more", the signals need work before they are used to pick new cities.

The code is in [site_model.py](site_model.py).

## Stage 1: blind ranking of the existing sites

**Status:** done. The ranking was frozen on 27 November 2026, before any PlayAll performance data
was seen, at [data/pilot/predictions/site_predictions_2026-11-27.csv](data/pilot/predictions/site_predictions_2026-11-27.csv).
Do not edit or overwrite it. If the model changes, run `predict` again on a later date; the
validation always scores the oldest file.

It gives two ranks:

- **Location rank** predicts demand per court, regardless of venue size. Compare it with
  **occupancy** or **revenue per court**.
- **Volume rank** = court capacity × a location multiplier (0.5× for the weakest location, 1.5×
  for the strongest). Compare it with **total monthly revenue**.

**Signals used.** All of them can be computed for any point in India, which is what makes stage 2
possible.

| Signal | Source | Prior weight |
|---|---|---|
| Schools + colleges within a 10-min drive | OSM, inside the Valhalla isochrone | +0.20 |
| Offices within 10 min | OSM | +0.10 |
| Housing (apartment buildings + large complexes) within 10 min | OSM | +0.20 |
| Share of rival weekday-evening slots booked, within 5 km | Playo scrape | +0.30 |
| Rival courts within 5 km (turf-equivalent) | Playo scrape | −0.10 |
| Other PlayAll courts within 5 km | Master file | −0.10 |

The weights are judgement calls; stage 1's check replaces them with measured ones.

**Data problem found while building it.** Six Noida and Greater Noida sites show 0–4 schools
even within a 15-minute drive: Noida 73, 105, 141, BSIC 46, Bisrakh and Gaurcity 1. OpenStreetMap
is under-mapped there, and two of those drive-time areas are tiny because the pin snapped inside a
gated campus. Their school, office and housing counts are treated as unknown (average) rather than
zero, and the CSV's `data_flags` column says so.

**Predicted top 5 by location:** MPS Noida 11, Orbit Mall Jaipur, GTB Model Town, SVIS Dwarka,
MGR Mogappair East.

**Predicted top 5 by volume:** MGR Mogappair East, GTB Model Town, DIS Dwarka, Orbit Mall,
MPS Noida 11.

**Interim sanity check:** location score vs PlayAll's own Playo rating count, for the 22 venues
listed on Playo, has a rank correlation of 0.33. That is a weak proxy, not validation.

### What to ask the CEO for

Fill [data/pilot/playall_actuals_TEMPLATE.csv](data/pilot/playall_actuals_TEMPLATE.csv) (already
lists the 32 sites) and save it as `data/pilot/playall_actuals.csv`.

| Column | Why |
|---|---|
| `period_start`, `period_end`, `months_in_period` | The same 6–12 month window for every venue, so seasons don't distort the comparison |
| `revenue_inr` | **Required.** Total for the period, all channels (Playo, app, walk-in, memberships, coaching) |
| `booked_court_hours`, `available_court_hours` | Gives occupancy, the cleanest measure of location demand |
| `bookings` | Secondary volume measure |
| `opened_month` (YYYY-MM) | Venues open under 6 months at period start are excluded, because they are still ramping up |
| `operating_hours_per_day`, `host_type` (school campus / standalone / mall) | School-hosted venues lose daytime hours; this explains differences the location can't |
| `notes` | Renovations, closures, special contracts |

**Per-sport revenue, if the CEO can split it, is the most valuable extra.** It would tell us which
sports to put where.

### If the CEO won't share figures: 1–5 ratings per venue

Give him [data/pilot/ceo_ratings_TEMPLATE.csv](data/pilot/ceo_ratings_TEMPLATE.csv) and ask him to
save it as `data/pilot/ceo_ratings.csv`. It lists the 32 venues by city, deliberately not in our
predicted order, so our ranking can't anchor his answers. He fills in:

| Column | Question |
|---|---|
| `busy_tier` | "How busy is this venue for its size?" 1 = bottom fifth of PlayAll venues, 5 = top fifth |
| `overall_tier` | "How well does it do overall (revenue)?" Same 1–5 scale |
| `opened_month` | Optional; lets the check exclude venues still ramping up |
| `comment` | Optional, one line for venues whose result has a non-location cause: management, hours, a recent opening |

Ask for a rough even spread, about 6 venues per tier; otherwise everything ends up a "3" or "4".
`site_model.py validate` reads the ratings file when there is no figures file.

**What it costs in accuracy:** on simulated data, ratings in fifths gave almost the same answers as
exact figures. The location check came out at 0.62 vs 0.59, and the same signals came out as
important.

**What doesn't work:** a single 1–5 rating of "how good is the ranking overall". It's one number,
so it can't say which signals are right or refit any weights, and showing him our ranking first
biases the answer.

**Alternative:** he runs `validate` on his own laptop with the real figures and sends back only
the printout. It contains correlations and weights, no revenue.

**Rules that keep the check honest:**

- Don't adjust the frozen file after seeing results.
- Compare like with like: each venue over the same period, and occupancy against the location rank.
- The model must beat the baseline "court count alone". With about 30 venues, a rank correlation
  above about 0.35 is unlikely to be chance.

### Running the check

```powershell
.\.venv\Scripts\python.exe site_model.py validate
```

It reports three things:

1. Whether the frozen ranking matched reality, against the court-count baseline, plus how many of
   the predicted top 10 were really top 10.
2. Which individual signals track performance, flagging any whose direction contradicts the prior
   (e.g. rival courts helping, not hurting).
3. Refitted weights, checked by leave-one-out cross-validation. They are saved to
   `data/pilot/predictions/calibrated_weights.json` only if they predict held-out venues better
   than the prior weights.

## Pilot neighbourhoods: frozen predictions and Vishal's opinion

The same honesty rule applies to new locations: freeze the predictions before showing them.

1. Run `.venv\Scripts\python.exe pilot_predictions.py`. It writes:
   - `data/pilot/predictions/pilot_neighbourhoods_<date>.csv`: the 36 NCR neighbourhoods under
     the dashboard's default settings, with WorldPop populations;
   - `data/pilot/ceo_neighbourhood_ratings_TEMPLATE.csv`: a form listed by city and name, not in
     our order.
2. Vishal fills `would_open_1to5` (1 = would never open there, 5 = would open tomorrow), plus an
   optional comment.
3. Compare his ratings with the frozen `demand_score`, and read the comments for the factors the
   model misses (land availability, rent, local knowledge).

## Stage 2: scoring new Tier 1 / Tier 2 locations

1. **Choose candidate points** in each target city. Either list localities the team already has in
   mind, or lay a grid over the built-up area: about 2 km spacing, which is roughly 150 points for a
   600 km² city.
2. **Run the team's existing pipeline on those points instead of the PlayAll sites.** Two changes
   make this cheaper:
   - Scrape Playo **once per city**, not once per point; each point's 5 km numbers are then
     computed from the city list.
   - Download OSM **once per state** (Geofabrik extract) instead of querying per point.
3. **Score** each point with the calibrated weights from stage 1, and subtract the pull of any
   existing PlayAll venue nearby. The app already does this.
4. **Rank within each city first, then across cities.** Booking rates on Playo partly measure how
   much a city uses Playo: Delhi 6%, Noida 17%, Chennai 31%. Within a city that bias cancels;
   between cities it doesn't.

**Transfer risk.** Training is 28 Delhi NCR venues plus 4 elsewhere (Chennai, Coimbatore, Jaipur,
Raipur). The three Tier 2 venues are a small but real check on whether NCR-trained weights work in
Tier 2. If the model ranks them badly, treat Tier 2 scores as a shortlist for site visits, not a
decision.

## Why not a neural network (yet)

How much a model can learn is limited by how many labelled examples it has. Here that is about 30
PlayAll venues; with 1–5 ratings, each label carries even less information.

- **Neural network:** even a small one with 6 inputs has hundreds of parameters. With 30 rows it
  memorises the venues and predicts new ones worse than a weighted sum.
- **Gradient-boosted trees** (the usual winner on tables like this) have the same problem at this
  size.
- **What fits about 30 rows:** a regularised linear model (what `validate` fits), checked by
  leaving each venue out in turn.

**Where a more advanced model does fit: the rival venues.** The scrape already has about 500 rival
venues with a measured booking rate, rating counts and Google reviews, and city-wide scrapes for
stage 2 would add thousands. A model trained on them would predict how busy any venue at a given
location will be. Its prediction then becomes one input to the PlayAll model, so the 30 PlayAll
venues only need to calibrate a few weights instead of learning everything.

The order:

1. **Now:** the linear model on 30 PlayAll venues.
2. **When rival venues get their own location features** (population, schools, offices around
   each rival, which needs the city-wide stage 2 runs): gradient-boosted trees on about 500–5,000
   rival venues.
3. **A neural network** only past roughly 10,000 venues, or if adding images (satellite or street
   view) as inputs. Even then, gradient boosting usually matches it on tabular data.

A useful middle step for the cross-city problem is a **hierarchical model**. It pools what is
learned in Delhi NCR but lets each city shift its baseline, which suits Tier 2 cities with only one
or two venues.

## Data collection, in priority order

| # | What | Who | Unblocks |
|---|---|---|---|
| 1 | **PlayAll actuals or 1–5 ratings per venue** (above) | CEO | Stage 1 check — everything else waits on this |
| 2 | **Scrape PlayAll's own 23 Playo listings** with the rival pricing scraper. The scrape skipped them (`is_playall_network = Y` rows have no slot data). | Team | An outcome proxy available within days, and a check that Playo booked share tracks real revenue |
| 3 | **Population and young population inside the 96 isochrones** (WorldPop, PILOT_PLAN.md §2) | Team | The biggest missing signal. The site model has no population term yet, and population is uniform satellite data, unlike OSM. |
| 4 | **Fill OSM gaps:** Google Places counts of schools and offices for the 6 flagged sites, and re-snap the Gaurcity 1 and Noida 105 pins to the gate | Team | Restores the catchment signals for a fifth of the sample |
| 5 | **Repeat slot scrapes** over 2–3 weeks, recording the dates | Team | Steadier booking-rate signal |
| 6 | **Target city list and candidate points** for stage 2 | You / CEO | Stage 2 |
| 7 | **City-wide Playo + OSM + WorldPop runs** for those cities | Team | Stage 2 |

Items 1–4 can run in parallel. Item 7 should wait until the stage 1 check shows which signals are
worth collecting.
