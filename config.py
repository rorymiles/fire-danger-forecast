"""
Shared configuration for the Scotland fire danger FORECAST pipeline.
Edit values here rather than in the individual modules.
"""
import os
from pathlib import Path

VERSION = "0.1.0"            # shown on the page, the images and in the e-mail; bump when a release changes the numbers or outputs

# ---------------------------------------------------------------------------
# Paths. The code lives in BASE_DIR. Data (caches, outputs) live in DATA_DIR, which is this folder unless the
# environment variable SFDRS_DATA_DIR says otherwise (the Raspberry Pi keeps its data outside the git checkout).
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("SFDRS_DATA_DIR") or BASE_DIR).expanduser()
PROFILE = os.environ.get("SFDRS_PROFILE", "").strip().lower()      # "pi" = Raspberry Pi settings (see the end of this file)
CACHE_DIR = DATA_DIR / "cache"
ERA5_CACHE = CACHE_DIR / "era5"          # monthly ERA5 hourly files from CDS
OPENDATA_CACHE = CACHE_DIR / "opendata"  # cropped ECMWF IFS runs
EFFIS_CACHE = CACHE_DIR / "effis"        # EFFIS FFMC GeoTIFFs
OUTPUT_DIR = DATA_DIR / "outputs"        # one sub-folder per forecast run date

# ---------------------------------------------------------------------------
# Domain: Scotland box. All inputs are put onto this one target grid.
# [North, West, South, East]
# GRID_RES 0.1 (~9 km) matches ECMWF IFS 0.1 open data and ERA5-Land.
# Set to 0.25 to go back to the original coarser (and lighter) setup.
# ---------------------------------------------------------------------------
AREA = [61.5, -8.5, 54.2, -0.5]
GRID_RES = 0.1

# ---------------------------------------------------------------------------
# Forecast settings
# ---------------------------------------------------------------------------
FORECAST_DAYS = 5          # day 0 (run date) .. day 4; IFS steps 0-120 h are downloaded (the hindcast sets its own 7)
SHOW_DAYS = 5              # days drawn in the maps, tables and interactive page (never more than FORECAST_DAYS)
REGIONAL_DAYS = 5          # (no longer used: the regional table follows SHOW_DAYS)
RUN_HOUR = 0               # use the 00 UTC IFS run
NOON_UTC_HOUR = 12         # FFMC "noon" observation hour (UTC)

# History needed before the forecast starts:
#   GSI = 28-day precip sum feeding a 28-day running mean -> 56 days
#   FFMC spin-up from default 85 needs ~2-3 weeks; covered by the above
HISTORY_DAYS = 60


def history_days(d):
    """Days of history needed before date `d`: HISTORY_DAYS, or back to 1 March of that year when that is longer
    (the DMC and DC are started on 1 March)."""
    from datetime import date as _date
    dd = _date(d.year, d.month, d.day)
    if not OWN_DC:                      # without our own DC only ~60 days are needed (FFMC, ISI, GSI, DMC spin-up)
        return HISTORY_DAYS
    return max(HISTORY_DAYS, (dd - _date(dd.year, 3, 1)).days + 2)


# History datasets on CDS, tried in order for each month. ERA5-Land is 0.1
# degree (land only - sea/coast cells are filled from neighbouring land);
# ERA5 single levels (0.25 degree) is the fallback.
# NOTE: each dataset needs its licence accepted once on the CDS website.
HISTORY_DATASETS = ["reanalysis-era5-land", "reanalysis-era5-single-levels"]

# ERA5T usually lags real time by ~5 days. Days newer than this are filled
# from ECMWF Open Data (00 UTC runs, steps 0-24h).
ERA5_LAG_DAYS = 6

# ---------------------------------------------------------------------------
# CDS (ERA5) access. ERA5 lives on the Climate Data Store, which is a
# DIFFERENT site from EWDS (used by the historic FFMC script).
# The key is read, in order of preference, from:
#   1. environment variable CDS_API_KEY
#   2. file  forecast/cds_key.txt  (one line: your Personal Access Token)
#   3. the "key:" line of ~/.cdsapirc  (usually the same token works)
# The URL is always forced to the CDS address below so your ~/.cdsapirc
# can stay pointed at EWDS for the historic scripts.
# ---------------------------------------------------------------------------
CDS_URL = "https://cds.climate.copernicus.eu/api"
CDS_KEY_FILE = DATA_DIR / "cds_key.txt" if (DATA_DIR / "cds_key.txt").exists() else BASE_DIR / "cds_key.txt"
# Show the CDS client's own messages (request ID, queue status, progress bar)
CDS_VERBOSE = True

# ---------------------------------------------------------------------------
# ECMWF Open Data. Sources are tried in this order. "azure" has been the most
# reliable, so it goes first; "ecmwf" keeps only the last few days; "aws" keeps a
# long archive and is the fallback for older gap-fill days.
# ---------------------------------------------------------------------------
OPENDATA_SOURCES = ["azure", "ecmwf", "google", "aws"]
# IFS open-data resolutions, tried in order. 0p1 (~9 km, since 20 Oct 2026) is
# published ~2 h after 0p25; if it isn't available the 0p25 run is used and
# interpolated to the target grid. Needs ecmwf-opendata >= 0.3.35.
OPENDATA_RESOLS = ["0p1", "0p25"] if GRID_RES < 0.25 else ["0p25"]
# Give up on a source quickly instead of the library default (500 retries x 120 s)
OPENDATA_MAX_RETRIES = 3
OPENDATA_RETRY_AFTER = 20  # seconds

# ---------------------------------------------------------------------------
# EFFIS comparison (public WMS - no login). Same request style as
# OLD/EFFIS_ECMWF_FFMC_Download_Extract.py
# ---------------------------------------------------------------------------
EFFIS_ENABLED = True
EFFIS_WMS_URL = "https://maps.effis.emergency.copernicus.eu/gwis"
EFFIS_LAYER = "ecmwf.ffmc"
EFFIS_LAYER_DMC = "ecmwf.dmc"   # EFFIS Duff Moisture Code and Drought Code layers, named by the same pattern (if EFFIS names them differently they are skipped)
EFFIS_LAYER_DC = "ecmwf.dc"
EFFIS_LAYER_ISI = "ecmwf.isi"   # assumed by analogy with the FFMC layer; if EFFIS names it differently the ISI comparison is skipped
EFFIS_PIXELS = (400, 362)   # width, height requested for the Scotland box

# ---------------------------------------------------------------------------
# GSI parameters (unchanged from lfmc_analysis_scotland.py)
# ---------------------------------------------------------------------------
GSI_PARAMS = {
    "temp": {"alpha": -2.0, "beta": 5.0},          # Tmin, degC
    # VPD brake. mode "percentile" = Scottish recalibration (see VPD_* below);
    # alpha/beta are the US defaults, used if mode is "us_default" or the
    # percentile file is missing.
    "vpd": {"mode": "percentile", "alpha": 900, "beta": 4100},   # Pa
    "dayl": {"alpha": 36000, "beta": 39600},       # seconds
    "prcp": {"alpha": 0, "beta": 10.0, "days": 28},  # mm over 28 days
    "gsi_smooth": 28,
    "woody": {"min": 60, "max": 200, "gu": 0.2},
    "herb": {"min": 30, "max": 250, "gu": 0.2},
}
GSI_GREENUP = 0.2

# Scottish VPD brake: the brake starts at the P_low and is fully on at the
# P_high percentile of each cell's daily max VPD [es(Tmax) - ea(mean Td)] in a
# fixed ERA5-Land reference period. Same settings as climate/climate_config.py.
# Build/refresh the file with:  python build_vpd_climatology.py
VPD_PERCENTILES = (75, 95)
VPD_SCOPE = "cell"          # "cell" = each grid cell's own climate; "scotland" = one pair for all
VPD_MONTHS = None           # None = all days; e.g. (4, 5, 6, 7, 8, 9) = growing season only
VPD_REFERENCE_DIR = BASE_DIR.parent / "climate" / "cache" / "era5land_daily"
VPD_CLIM_FILE = CACHE_DIR / f"vpd_percentiles_{GRID_RES:.2f}deg.nc"

# ---------------------------------------------------------------------------
# FFMC
# ---------------------------------------------------------------------------
# OWN_DC = False: do not calculate our own Drought Code. DC is the only index that needs the history back to 1 March;
# without it the history is HISTORY_DAYS (60) long, several times less memory and time. DMC is then started from
# DMC_START at the beginning of the 60 days (it settles within a few weeks). EFFIS's DC is still shown.
OWN_DC = True
DMC_START = 6.0                   # standard spring start-up values, applied on 1 March each year
DC_START = 15.0
DMC_DC_DAYLENGTH_ADJUST = True    # scale the (46 degN) day-length factors to each cell's latitude; False = published factors
FFMC_START = 85.0                 # standard start-up value
FFMC_THRESHOLDS = (80.0, 85.0)    # Very High / Extreme - used for the "% of Scotland" statistics
# Named map classes: (lower edge, label) - draft Scottish fire danger class bands
FFMC_CLASSES = [(0.0, "Low"), (50.0, "Moderate"), (70.0, "High"), (80.0, "Very High"), (85.0, "Extreme")]
# Colours follow the Wildfire Danger Assessment key: greens for Low-High,
# yellow for Very High, brown for Extreme
FFMC_CLASS_COLOURS = ["#e8f3df", "#bfdfa8", "#86bf6b", "#f5e04f", "#a8874a"]

# Draft Scottish Initial Spread Index (ISI) classes (same draft class table as the FFMC bands):
# Low <0.5 | Moderate 0.5-<1.5 | High 1.5-<2.5 | Very High 2.5-<4.5 | Extreme >=4.5
ISI_THRESHOLDS = (2.5, 4.5)       # Very High / Extreme - used for the "% of Scotland" statistics
ISI_CLASSES = [(0.0, "Low"), (0.5, "Moderate"), (1.5, "High"), (2.5, "Very High"), (4.5, "Extreme")]
ISI_CLASS_COLOURS = FFMC_CLASS_COLOURS
# Draft DMC and DC classes. PLACEHOLDERS (a round-number ladder, not tuned to Scotland): they are to be replaced by bands
# set from the Scottish fire record in the calibration session. Same five colours as FFMC/ISI.
DMC_THRESHOLDS = (45.0, 60.0)     # Very High / Extreme - used for the "% of Scotland" statistics
DMC_CLASSES = [(0.0, "Low"), (15.0, "Moderate"), (30.0, "High"), (45.0, "Very High"), (60.0, "Extreme")]
DC_THRESHOLDS = (300.0, 400.0)
DC_CLASSES = [(0.0, "Low"), (100.0, "Moderate"), (200.0, "High"), (300.0, "Very High"), (400.0, "Extreme")]
DMC_CLASS_COLOURS = FFMC_CLASS_COLOURS
DC_CLASS_COLOURS = FFMC_CLASS_COLOURS

# GSI and iGSI map classes: (lower edge, label). LOW values = cured / stressed live fuel = more danger.
# Thresholds from the Scottish calibration (claude/scottish-calibration-results.md, 23 Nov 2026), SUMMER (Jun-Sep) fires:
#   smoothed GSI <= 0.6 (max skill 0.59): 83% of fires on 20% of days;  GSI <= 0.5: 50% of fires on 10% of days
#   daily iGSI = 0 (max skill): 78% of fires on 10% of days;            iGSI <= 0.5: 89% of fires on 23% of days
# In SPRING neither has skill (the modelled green-up is too early for Scottish moorland): read them as summer guidance only.
GSI_CLASSES = [(0.0, "< 0.2 dormant"), (0.2, "0.2–0.5 stressed"), (0.5, "0.5–0.6 stressed"), (0.6, "0.6–0.8 active"),
               (0.8, "≥ 0.8 active")]
GSI_FLAGS = (0.6, 0.5)       # (flag, stronger flag): share of Scotland below these is reported
IGSI_CLASSES = [(0.0, "0 (brake fully on)"), (0.005, "0–0.2"), (0.2, "0.2–0.5"), (0.5, "0.5–0.8"), (0.8, "≥ 0.8")]
IGSI_FLAGS = (0.5, 0.005)    # iGSI <= 0.5, and iGSI = 0 (anything below 0.005 counts as 0)
# brown = dry / stressed (the calibrated flags), green = actively growing
GSI_CLASS_COLOURS = ["#8c510a", "#d8b365", "#f6e8c3", "#80cdc1", "#01665e"]
IGSI_CLASS_COLOURS = GSI_CLASS_COLOURS

# ---------------------------------------------------------------------------
# Data retention (see retention.py). NOTHING is deleted unless you run
#     python retention.py --apply
# or set RETENTION_AUTO = True (then run_forecast.py applies the policy after each run).
# `python retention.py` on its own is a dry run: it lists what would go and why.
#
# Rule of thumb: keep what is slow or impossible to get again (ERA5 months that
# take 30-80 min each in the CDS queue; archived IFS runs and EFFIS maps that
# the hindcast cases use) and age out what is cheap to regenerate (maps, old
# forecast runs). The forecast itself only needs the last HISTORY_DAYS of ERA5
# and the newest IFS runs.
# ---------------------------------------------------------------------------
RETENTION = {
    "outputs_images_days": 30,   # day sheets, overview, EFFIS comparison PNGs, interactive HTML
    "outputs_grids_days": 90,    # fire_danger_grids_*.nc - the big file in each run folder
                                 # (summary_*.csv is tiny and is always kept)
    "opendata_days": 14,         # cached IFS runs; the forecast only needs the latest few
    "effis_days": 14,            # cached EFFIS maps (by the date they were issued)
    "era5_months": 6,            # monthly ERA5 history files; never less than 3 (forecast needs 60 days)
    "stale_partial_days": 2,     # leftovers of interrupted downloads (*.part, *.new, _download_*)
    "stale_grib_days": 7,        # _dl_*.grib2 are kept a bit longer: they are re-used if decoding failed
    "keep_dates": [],
    "ukv_days": 14,              # processed UKV files (cache/ukv, cache/ukv_2km/*) by UKV run date
    "min_free_gb": 0,            # 0 = off. Otherwise, after the normal rules, delete the oldest outputs/caches until this much is free            # extra dates to protect, e.g. ["2026-08-02"]: treated like a hindcast fire date
    # Protected windows around each hindcast fire date (days before, days after). These are minimums:
    # retention.py widens them to match hindcast_config (LEAD_DAYS, CONTEXT_DAYS_*) if those are larger.
    "hindcast_window_ifs": (7, 1),     # IFS runs the hindcast issues
    "hindcast_window_effis": (21, 4),  # EFFIS 'actual' maps shown as context
    "hindcast_window_era5": (75, 3),   # ERA5 months (60 days of history before the earliest issue)
}
RETENTION_AUTO = False

# ---------------------------------------------------------------------------
# Met Office UKV 2 km (ADDITIONAL forecast source; the ECMWF forecast is unchanged)
# Public AWS open-data bucket, no account needed. CC BY-SA 4.0, free but "unsupported".
# Only the Medium runs (03 and 15 UTC) reach T+120 h, which covers the 5-day window.
# Run  python ukv_probe.py  once to check the bucket layout before relying on this.
# ---------------------------------------------------------------------------
UKV_ENABLED = True
UKV_BUCKET_URL = "https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com"
UKV_PREFIX = "uk-deterministic-2km/"      # folder in the bucket (check with ukv_probe.py)
UKV_CACHE = CACHE_DIR / "ukv"             # only the small Scotland-cropped result is kept
UKV_RUN_HOURS = (15, 3)                   # Medium runs, tried newest first
UKV_ISSUE_HOUR = 10                       # forecast is 'issued' about this hour UTC; later runs are not used
UKV_MIN_RUN_AGE_H = 4                     # a run is usually on the bucket 3-6 h after its start time
UKV_MAX_GB = 15                           # refuse to download more than this for one run
UKV_MAX_DIFF_C = 8.0                      # sanity check against IFS: refuse UKV if mean |dT| is larger

# ---------------------------------------------------------------------------
# Brought across from the hindcast work (23 Nov): each can be switched off here
# ---------------------------------------------------------------------------
UKV_COMBINED_PAGE = True   # the main interactive page also carries the Met Office UKV layers (ECMWF + UKV + EFFIS on one page)
UKV_2KM_ENABLED = True     # a second set of sheets and a page from UKV at its native 2 km (0.02 degree cells) -> outputs/<date>/ukv_2km/
                           # (adds a few minutes per run and about 50-100 MB of cache per day; retention clears old files)
NOTIFY_ENABLED = True      # iMessage / email when a run finishes, fails or stalls (see notify.py and notify_config.json)

# Raw Met Office UKV files (about 0.2 GB per run) are kept for debugging and removed after this many hours.
UKV_RAW_DIR = CACHE_DIR / "ukv_raw"
UKV_RAW_KEEP_HOURS = 0   # 0 = keep the raw Met Office files for ever (no clean-up); set e.g. 48 to delete run folders older than that many hours

# The 2 km calculation is split into latitude bands. Each band runs on its own process; memory use is roughly
# (workers x size of one band). More bands = smaller bands = less memory per process. If the machine slows down, lower
# UKV_WORKERS first (1 = one band at a time) or raise UKV_BANDS.
UKV_WORKERS = 2
UKV_BANDS = 16


# ---------------------------------------------------------------------------
# E-mail report when a forecast finishes (notify.send_report). Uses the "email" block of notify_config.json.
# ---------------------------------------------------------------------------
REPORT_EMAIL = False         # the Raspberry Pi profile turns this on
REPORT_ATTACH_HTML = True    # the interactive page, zipped (about 1 MB; .html attachments are blocked by some mail servers)
REPORT_ATTACH_DAYS = 1       # how many day images to attach (0-5; each is about 0.9 MB)
REPORT_MAX_MB = 15           # never attach more than this in total

# ---------------------------------------------------------------------------
# Raspberry Pi profile (SFDRS_PROFILE=pi, set by deploy/pi/install.sh). Kept here so it travels with the code.
# ---------------------------------------------------------------------------
if PROFILE == "pi":
    UKV_WORKERS = 1               # one band at a time: memory is the limit on a Pi
    UKV_BANDS = 64                # small bands (about a quarter of the memory of 16)
    OWN_DC = False                # Pi: no own DC, so 60 days of history instead of back to 1 March (EFFIS DC still shown)
    UKV_RAW_KEEP_HOURS = 48       # raw Met Office files: about 0.2 GB a day, so do not keep them for ever
    RETENTION_AUTO = True         # apply the retention policy after every run
    RETENTION.update({
        "outputs_images_days": 30,   # page + day images
        "outputs_grids_days": 14,    # grids files (about 70 MB a day)
        "opendata_days": 10,
        "effis_days": 10,
        "era5_months": 3,            # never deletes a month the current history still needs (see retention.py)
        "ukv_days": 7,
        "min_free_gb": 5,            # emergency brake: keep at least 5 GB free
    })
    REPORT_EMAIL = True
    VPD_REFERENCE_DIR = DATA_DIR / "climate_era5land_daily"     # not needed: the percentile file comes in the seed pack

# ---------------------------------------------------------------------------
# Low-memory mode (for small machines, e.g. a 2 GB Raspberry Pi; harmless elsewhere):
#  - the weather series is held in float32, and turned into daily values a month at a time;
#  - for the 2 km UKV step the HISTORY is interpolated to 2 km as daily values (about 24x less memory than hourly).
#    Forecast days are unchanged. Daily max/min temperature of the history days can differ by a few hundredths of a
#    degree from interpolating hourly values first, so the 2 km FFMC/GSI history moves by a tiny amount.
# ---------------------------------------------------------------------------
LOW_MEMORY = True

# Machine-specific overrides that are not in git (e.g. a different e-mail setting): config_local.py next to this file
try:
    from config_local import *  # noqa: F401,F403
except ImportError:
    pass
