# Scraped Market Data: Review and Usage

Review of the files in [data/pilot/scraped_data/](data/pilot/scraped_data/), added November 2026.
Covers what each file contains, how reliable it is, how the model now uses it, and what to collect next.
The code that reads the data is [market.py](market.py).

## The short version

- **Scope:** everything was collected *around the 32 existing PlayAll sites*: 28 in Delhi NCR,
  plus Chennai, Coimbatore, Jaipur and Raipur. Rivals were scraped within 5 km of each site, and
  POIs inside 5, 10 and 15-minute drive isochrones. It is not a citywide census.
- **Most valuable data:**
  1. Rival supply (602 Playo venues with coordinates and sports).
  2. Rival rate cards and slot bookings (487 venue × sport rows).
  3. Verified venue pins and court inventory.
- **The hand estimates were wrong.** Among the 14 neighbourhoods fully inside the scraped area,
  hand-estimated `competitor_courts` has a rank correlation of **0.06** with the measured supply,
  which means no relationship. Hand peak rates were also too high: ₹1,000–2,800 estimated vs
  ₹1,000–1,800 measured for turfs.
- **The data has two weak spots:**
  - Slot bookings cover only 4 sampled dates and only Playo bookings.
  - Four candidate neighbourhoods are barely covered: Vasant Kunj, New Gurgaon, Raj Nagar Extension
    and Ballabgarh.

## File by file

| File | Rows | What it is | Usable? | Issues |
|---|---|---|---|---|
| `playall_sites_master` | 32 | Venue pins + courts per sport | **Yes.** Replaces the app's pins. | 22 of 32 pins sit within 200 m of PlayAll's own Playo listing (median gap 25 m). The other 10 aren't on Playo, so they can't be cross-checked. Faridabad 82 has only its 2 basketball courts listed, although the venue sells 4 sports. |
| `competitor_supply` | 1,830 | Every Playo venue × sport within 5 km of a site | **Yes.** The backbone of rival supply. | `courts_or_turfs` is 100% empty (filled from pricing). 30 raw sport labels map to 7 groups, of which "Other" covers tennis, nets, padel and so on. Playo rating counts are tiny (median 1; 43% are 0). |
| `competitor_supply_pricing` | 1,248 | Rate cards + weekday/weekend slots listed and booked | **Yes, with care.** | Only 39% of rows are `ok`; the rest aren't bookable on Playo or weren't scraped. Of `ok` rows, 73% show zero evening bookings and 18 venues show 100% (small listings, possibly blocked slots). `offers_visible` is empty. The 4 capture dates aren't recorded. |
| `pois_and_reviews` | 96 | OSM schools, offices, housing, rival Google stats in 5/10/15-min isochrones | **Yes, for venue benchmarking.** | Exists only for the 32 sites, not for candidate neighbourhoods. `coworking` is almost always 0. Rival rating columns are blank (26%) where no rated rival exists. |
| `rival_google_reviews` | 635 | Google match per rival (rating, review count) | **Yes, as a validation signal.** | 546 matched, 77 unmatched, 12 matched to a non-sports listing (e.g. the host school). `site_id` is blank for the 349 rivals outside every 15-min isochrone, by design. |
| `catchment_polygons.geojson` | 96 | Valhalla car isochrones, 5/10/15 min | **Yes.** | Free-flow speeds, with no traffic. A few are suspiciously small: Gaurcity 1 covers 2.1 km² and Noida 105 3.2 km² at 15 min, probably because the pin snaps inside a gated campus. |
| `competitor_counts_by_site`, `pricing_scarcity_by_site` | 32, 172 | Site-level aggregates | Cross-check only | Counts include all 30 sports. Recounting from the raw rows reproduces them exactly (32/32), so the pipeline is consistent. |

Files saved as `name (1).csv` are fine: the loader picks the newest `name*.csv` copy.

## What the numbers say

**Prices** (median weekday 6–10 pm rate, rivals with a rate card):

| Sport | ₹/hr | Evening slots booked on Playo | ₹ per court-hour | ₹ per 100 m²-hour |
|---|---|---|---|---|
| Badminton | 400 | 34% | 137 | 94 |
| Futsal / football | 1,275 | 14% | 179 | 30 |
| Box cricket | 1,300 | 12% | 156 | 26 |
| Pickleball | 700 | 1% | 6 | 4 |
| Basketball | ~900 | 0% (8 rivals) | 0 | 0 |
| Table tennis | ~375 | 0% (20 rivals) | 0 | 0 |

*All cities; the app's Sport mix tab narrows this to the cities shown.*

- **Badminton is the busiest sport by far.** It also earns the most per square metre, but it needs a
  covered hall.
- **Pickleball looks oversupplied.** About 250 listings show almost no Playo bookings, which matters
  because 59% of PlayAll venues sell it.

**Is booked share a real signal?** Mostly yes:

- Rivals with more Google reviews show higher booked shares. By review-count quartile, the booked
  share rises 8% → 19% → 20% → 31% (Spearman 0.37, 201 venues). Google reviews are an independent
  source, so this supports the scrape.
- Weekday and weekend booking rates agree (Spearman 0.89).

It is, however, a **Playo-channel** measure. Delhi's pooled rate is 6%, against Noida's 17% and
Chennai's 31%. That partly reflects how much each area books through Playo rather than demand alone.
So compare areas within a city, and treat absolute values as a lower bound.

**Drive-time reach:** the median isochrone covers 0.7, 5.2 and 15.5 km² at 5, 10 and 15 min, under
free-flow conditions. The app assumed 18 km/h, which gives 37.6 km² at 15 min, about 2.4 times too
much. The default is now **12 km/h**, which matches the isochrones; evening-peak traffic would be
slower still.

## How the model uses it now

1. **Venue pins and strength.** The master file overrides the pins in `playall_venues.csv`; some old
   pins were up to 2.9 km off (AHS Rohini). Overlap strength now comes from the court inventory:
   `√(turf-equivalent courts ÷ 4)`, clipped to 0.3–1.0. Box cricket and futsal count as one shared
   turf. The old format-class rule is still available in the sidebar.
2. **Rival supply** = turf-equivalent courts within 4 km of each neighbourhood. Each court is
   weighted by its sport's peak rate relative to a turf: badminton 0.31, pickleball 0.54,
   basketball 0.69, table tennis 0.29. The part of the 4 km disc outside the scraped area is filled
   with the city's median density. Every neighbourhood is labelled *measured* (≥ 90% covered),
   *partly measured* or *city average*.
3. **New score component: revealed demand** (default weight 15) = the share of rival weekday-evening
   slots booked within 4 km. Where few slots were observed, it is pulled toward the city rate
   (prior weight 48 slots).
4. **Turf peak ₹/hr** = the measured median, replacing `avg_peak_rate_inr`. It is displayed, not
   scored.
5. **New tabs and map layers:**
   - **Sport mix tab:** per-sport yield for each neighbourhood.
   - **PlayAll venues tab:** a catchment benchmark for the 32 sites.
   - **Map layers:** rival venues coloured by booking rate, and the drive-time isochrones.

A sidebar switch, *Use measured market data*, returns to the hand estimates for comparison.

**Effect on the shortlist (blended catchment, default settings):** rankings within each city
mostly hold.

- **Moved up:** Noida Sector 18 and Sector 62, where 36% and 24% of rival evening slots are booked.
  Both move from Low Priority to Watchlist, as do Vaishali and Dwarka (Dwarka mostly because of the
  slower drive speed).
- **Moved down:** NIT Faridabad drops from Watchlist to Low Priority, and Ballabgarh falls. The
  Ballabgarh drop is partly an artefact: only 16% of its disc is scraped, so it inherits dense
  Greater Faridabad's rival density.

## Still not covered by the scrape

- **Population, young share and affluence** are still hand-estimated for every neighbourhood. They
  carry about 60% of the default score weight, which makes them now the biggest source of error. WorldPop zonal
  sums (PILOT_PLAN.md §2) remain the top data task.
- **PlayAll's own bookings.** The *PlayAll venues* tab is ready to become the calibration set as
  soon as `monthly_bookings` / `occupancy_pct` are filled.

## Asks for the team

1. **Extend the scrape around the four thin neighbourhoods**: Vasant Kunj, New Gurgaon
   (Sec 82–90), Raj Nagar Extension and Ballabgarh. Do the same for any new candidate neighbourhood.
   List the extra centres in `data/pilot/scraped_data/scrape_centres_extra.csv` (columns `lat`,
   `lon`) so the coverage calculation knows they were scraped.
2. **Re-run the slot scrape on more dates**, ideally 2–3 weeks including weekends, and record the
   dates. Four dates is thin, especially for basketball and table tennis.
3. **Fix Faridabad 82's court inventory** in the master.
4. **Confirm "PlayAll MRIS Charmwood"** (Faridabad). It is listed on Playo under the PlayAll brand
   but isn't among the 32 sites.
5. **Check the three smallest isochrones** (Gaurcity 1, Noida 105, Bisrakh) for pin-snapping. If the
   tool supports it, add an evening-peak run with traffic.
