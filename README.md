# Scotland fire danger forecast v0.1 (5 days): FFMC, ISI, DMC, DC, GSI and iGSI from ECMWF, Met Office UKV 2 km and EFFIS

A gridded 5-day fire danger forecast for Scotland. The same five indices are calculated from two weather forecasts and
compared with EFFIS's own values, and everything is shown together in **one interactive page and one series of daily images**.
Prototype, not for operational use. Version 0.1.0 (pre-release), 29 Nov 2026 (`config.VERSION`).

**Raspberry Pi (daily unattended runs, e-mail, automatic updates from git, retention): see `deploy/README.md`.**

```
past weather (ERA5-Land, ~60 days) ──┐
recent days (ECMWF IFS 0-24 h)    ───┼─► continuous series ─┬─► ECMWF IFS forecast (0.1°, 5 days) ─► FFMC ISI DMC DC GSI
                                     │                      └─► Met Office UKV 2 km forecast (5 days) ─► FFMC ISI DMC DC GSI
EFFIS (public WMS): FFMC, ISI, DMC, DC, as published ──────────────────────────────────────────────────┘
```
History and gap-fill days are the same for both forecasts; only the forecast days differ. The UKV days carry real 2 km
detail; the history before the forecast is ERA5-Land (about 9 km), spread onto the 2 km grid.

## One-off setup
1. **Python packages** (conda env): `conda install -c conda-forge xarray netcdf4 pandas numpy scipy matplotlib cartopy shapely pyproj cfgrib eccodes rasterio requests`
   and `pip install cdsapi ecmwf-opendata` (see `requirements.txt`).
2. **CDS key** for ERA5-Land / ERA5: put your token on one line in `cds_key.txt` here (or use `~/.cdsapirc`). Accept the
   licences for *ERA5-Land hourly data* and *ERA5 hourly data on single levels* once on the CDS site.
3. **Font:** the maps and page use Liberation Sans (open licence). On the Mac: `brew install --cask font-liberation` (otherwise DejaVu Sans is used). The Pi installer adds it.
4. Nothing is needed for ECMWF open data, the Met Office UKV bucket (public, no account) or EFFIS.

## Run
```
cd forecast
python3 run_forecast.py                       # latest run (the 00 UTC IFS is out about 08:00 UTC; UKV 03 UTC run a few hours later)
python3 run_forecast.py --date 2026-11-19     # a past or specific day
python3 run_forecast.py --no-effis            # skip EFFIS
python3 run_forecast.py --no-ukv-2km          # ECMWF-only outputs, as before UKV was added
python3 run_forecast.py --no-ukv              # no Met Office data at all
python3 run_forecast.py --maps-only           # redraw from the saved grids (no downloads, no recalculation)
python3 notify.py --test                      # check run alerts
python3 notify.py --test-report 2026-11-29    # e-mail the report of a finished run
python3 run_forecast.py --fresh               # recalculate even if this date was already done (default: reuse)
```
A rerun of a date that already finished reuses its saved grids (unless the calculation code changed or a newer UKV run is out).
`--maps-only` redraws only what is in the saved UKV 2 km grids, so the page loses its ECMWF and EFFIS layers.
Use a normal run when you need all three.

## Outputs: one set in `outputs/<run date>/`
| File | What |
|---|---|
| `interactive_<date>.html` | one page with ECMWF, UKV 2 km and EFFIS layers (self-contained; open in a browser) |
| `day0_<date>.png` ... `day4_<date>.png` | one image per forecast day: a row per source (ECMWF IFS, Met Office UKV 2 km, EFFIS), a column per index (FFMC, ISI, DMC, DC, GSI, iGSI), drawn like the page layers. EFFIS has no GSI/iGSI. DMC and DC are left out before 1 March |
| `summary_<date>.csv` | per-day Scotland statistics (UKV 2 km calculation) |
| `fire_danger_grids_<date>.nc` | UKV 2 km grids (0.02°), history and forecast |
| `data/ecmwf_grids_<date>.nc` | ECMWF grids (0.1°) |

If UKV is unavailable the run falls back to the normal ECMWF-only outputs (per-day sheets, overview, regional table, page), so
there is always a result. A UKV problem never stops the ECMWF calculation.

## Settings (`config.py`)
- `FORECAST_DAYS = 5`, `SHOW_DAYS = 5`: days downloaded and shown.
- `UKV_ENABLED`, `UKV_2KM_ENABLED`: Met Office UKV on/off; `NOTIFY_ENABLED`: run alerts on/off.
- UKV: `UKV_RUN_HOURS`, `UKV_ISSUE_HOUR`, `UKV_MAX_GB`, `UKV_MAX_DIFF_C` (a UKV forecast more than 8 °C from the IFS on average is rejected),
  `UKV_RAW_KEEP_HOURS = 48`.
- Classes: FFMC 50/70/80/85, ISI 0.5/1.5/2.5/4.5 (draft Scottish bands, supported by the calibration); DMC 15/30/45/60 and DC
  100/200/300/400 are placeholders.
- GSI and iGSI use the thresholds calibrated on Scottish **summer** fires (`claude/scottish-calibration-results.md`):
  GSI ≤ 0.6 (83% of fires on 20% of days) and ≤ 0.5; iGSI = 0 (78% of fires on 10% of days) and ≤ 0.5. Low values are drawn
  brown (dry or stressed), high values green. Neither has skill in spring (the modelled green-up is too early for moorland).
  Settings: `GSI_CLASSES`, `GSI_FLAGS`, `IGSI_CLASSES`, `IGSI_FLAGS`.
- `GRID_RES = 0.1` (ECMWF grid), `RETENTION` and `RETENTION_AUTO` (cache and output cleanup; `python retention.py` is a dry run).

## Weather sources
- **ECMWF IFS open data**, 00 UTC, 0.1° (0.25° fallback), steps 0-120 h in 3-hourly steps, CC BY 4.0.
- **Met Office UKV 2 km** (deterministic Medium run, 03 and 15 UTC, to T+120 h), public S3 bucket, CC BY-SA 4.0, free but unsupported
  (beta). Each 0.02° cell takes its single nearest UKV point (no averaging). Needs `pyproj`. Contains Met Office data; share-alike
  applies to products you pass on.
- **ERA5-Land** (history, 0.1°), via CDS.
- **EFFIS** WMS: FFMC, ISI, DMC, DC as published, classed with the same Scottish bands.

## Caching (`cache/`)
- `era5/`: one file per month. `opendata/`: each IFS run cropped to Scotland. `effis/`: tiffs by issue and valid date.
- `ukv_2km/full_nearest/`: processed UKV (Scotland values on the 0.02° grid), about 50-100 MB per run, reused on later runs.
- `ukv_raw/<run>/`: the original Met Office files (about 0.2 GB per run), kept for debugging and deleted after 48 hours.
- Cleanup is manual (`python retention.py`) unless `RETENTION_AUTO = True`. `cache/` can be deleted at any time; it rebuilds.

## Method notes
- **FFMC and ISI**: Van Wagner (1987) equations at 12 UTC temperature, RH and wind, noon-to-noon rain; started from 85 sixty days back.
- **DMC and DC**: Van Wagner and Pickett (1985), started on 1 March each year (DMC 6, DC 15), so they do not exist before then.
- **GSI**: NFDRS v4 maths, run on every cell with each cell's own latitude. The VPD brake uses Scottish thresholds: it starts at the 75th
  and is fully on at the 95th percentile of each cell's daily maximum VPD (`cache/vpd_percentiles_0.10deg.nc`; rebuild with
  `python build_vpd_climatology.py`). Without that file it falls back to the US defaults with a warning.
- **Daily max and min temperature** come from 3-hourly samples (hourly for ERA5), so extremes can be slightly underestimated.
- **Day boundaries are UTC.**
- **Rain accumulations** in the UKV files cover the period ending at their timestamp.

## Run alerts
`notify.py` sends an iMessage or email when a run finishes, fails or stalls. Copy `notify_config.example.json` to `notify_config.json`
and fill it in (otherwise `hindcast/notify_config.json` is used if present). For cron, use the full path to your conda python, and
`~/.cdsapirc`/`cds_key.txt` must be readable.

## Boundary overlays (interactive page)

The "Display" panel has two toggles, both off by default: **Council area boundaries** (solid dark line) and **Catchment boundaries**
(dashed blue line). With one on, clicking a cell also names the council area or catchment under it. The lines are embedded in the page,
so it still works offline and "Save view as PNG" includes them.

The lines come from GeoJSON files in `boundaries/` (longitude / latitude, WGS84, polygons; the area name is read from the `name` property):

| Toggle | File | Status |
| --- | --- | --- |
| Council area boundaries | `boundaries/scotland_council_areas.geojson` | 32 Scottish council areas, copied from `climate/data/`. Record its source and licence here. |
| Catchment boundaries | `boundaries/scotland_catchments.geojson` | Not supplied yet. The toggle is greyed out until the file exists. |

To add the catchments, save the file under that name and re-run (`python run_forecast.py --replot` redraws the page from saved grids).
If the source is in British National Grid, convert it first, for example `ogr2ogr -t_srs EPSG:4326 out.geojson in.shp -f GeoJSON`.
A file in the wrong projection is skipped with a warning. Other file names or name properties: edit `BOUNDARY_FILES` in `interactive.py`.

## Files
`run_forecast.py` (entry point) · `config.py` · `weather_sources.py` (IFS, ERA5, history) · `ukv_source.py` (Met Office UKV download and
reading) · `ukv_2km.py` (the 2 km calculation and day sheets) · `indices.py` (FFMC, ISI, DMC, DC, GSI) · `maps.py` · `interactive.py` ·
`regions.py` · `effis_compare.py` · `notify.py` · `retention.py` · `ukv_probe.py` (read-only Met Office bucket check) ·
`build_vpd_climatology.py` · `compact_cache.py` · `deploy/` (Raspberry Pi package: `make_seed_pack.py`, `check_install.py`, `pi/install.sh`, `pi/run_daily.sh`, systemd timer)
