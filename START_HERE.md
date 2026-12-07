# PlayAll dashboard: how to run it

You need **Python 3.12 or newer** (python.org; on Windows tick "Add python.exe to PATH" in the installer).

1. Unzip this folder somewhere, e.g. `C:\playall`.
2. Open a terminal in that folder (Windows: open the folder in File Explorer, click the address bar, type `powershell`, press Enter).
3. Run these once:

   **Windows (PowerShell)**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

   **Mac / Linux**
   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```

4. Start the dashboard (this is the only step you need next time):

   **Windows:** `.\.venv\Scripts\python.exe -m streamlit run app.py`
   **Mac / Linux:** `.venv/bin/python -m streamlit run app.py`

   It opens at <http://localhost:8501>. Stop it with `Ctrl+C`.

If Streamlit asks for an email on first run, press Enter to skip.

## What works out of the box

- **① Existing venues** and **② New locations** work fully.
- **③ Location lookup** needs about 1.3 GB of population and building rasters that are not in this zip.
  To turn it on:
  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r requirements-pipelines.txt
  .\.venv\Scripts\python.exe -m pipelines population
  .\.venv\Scripts\python.exe -m pipelines affluence
  ```
  (On Mac / Linux use `.venv/bin/python`.) These download public WorldPop and GHSL data once.

## What's in this folder

**Code**

| File | What it does |
|---|---|
| `app.py` | The Streamlit dashboard (sections ① ② ③) |
| `market.py`, `site_model.py` | Read the scraped market data; rank the 32 existing venues |
| `revenue.py` | Venue revenue and utilisation from the playall.in slot scrape |
| `demand_model.py` | Predicts utilisation from location features (32-fold cross-validation) |
| `pipelines/` | Public-data pipelines: drive time, WorldPop population, competitors, affluence, discovery grid, location lookup (`python -m pipelines <name>`) |
| `playall_scraper.py`, `scrape_historical_full.py`, `scrape_hudle.py` | The scrapers that produced the data below |
| `pilot_predictions.py`, `generate_audit_pdf.py` | Pilot prediction snapshot; builds the scrapability audit PDF |

**Data**

| Folder / file | What it holds |
|---|---|
| `data/pilot/` | The 32 PlayAll venues, neighbourhoods, Playo / Google scrape, predictions |
| `data/features/` | Pipeline outputs: venue performance, population, competitors, affluence, demand predictions |
| `data/pipelines/` | Hand-fill templates and worklists (locality prices, extra candidates) |
| `data/cache/` | Cached replies from public APIs (Valhalla, OSM, Nominatim), so re-runs don't re-query |
| `playall_scrape_output/` | playall.in scrape: venues, court × slot × day prices and bookings (`price_points_all.csv`, 30 days forward), history checkpoints |
| `hudle_scrape_output/` | Hudle Delhi NCR scrape. **Partial:** 313 of 790 venues are in `checkpoints/`; the summary CSVs only hold the first 5 test venues |

Not included: `data/raw/` (1.3 GB of public WorldPop and GHSL rasters, needed only by ③; see above) and the `.env` API keys.

**Docs:** `README.md` explains the model and the data. `MODEL_MATHS.md` covers every formula, and `PIPELINES.md` covers the pipelines. `PILOT_PLAN.md`, `PREDICTION_PLAN.md` and `DATA_PLAN.md` set out the plans. `SCRAPED_DATA_REVIEW.md` covers caveats on the scraped data.
