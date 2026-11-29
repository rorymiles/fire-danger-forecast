#!/usr/bin/env python3
"""
Check that a machine (normally the Raspberry Pi) is ready to run the forecast unattended. Changes nothing.

    ~/sfdrs/.venv/bin/python ~/sfdrs/deploy/check_install.py           # all checks
    ~/sfdrs/.venv/bin/python ~/sfdrs/deploy/check_install.py --email   # ...and send a test e-mail

Run it with the same settings the timer uses (the script reads ~/.config/sfdrs/sfdrs.env if they are not set).
"""
from __future__ import annotations

import os
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

ENV = Path(os.environ.get("SFDRS_ENV_FILE", "~/.config/sfdrs/sfdrs.env")).expanduser()
if not os.environ.get("SFDRS_DATA_DIR") and ENV.exists():
    for line in ENV.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ok = True


def check(name, good, detail="", fatal=True):
    global ok
    print(f"  {'✓' if good else ('✗' if fatal else '⚠')} {name}" + (f": {detail}" if detail else ""))
    if fatal and not good:
        ok = False


print("Python packages")
for mod in ("numpy", "pandas", "xarray", "netCDF4", "scipy", "matplotlib", "cartopy", "shapely", "pyproj", "rasterio",
            "requests", "cdsapi", "ecmwf.opendata", "cfgrib", "eccodes"):
    try:
        m = __import__(mod, fromlist=["x"])
        check(mod, True, getattr(m, "__version__", ""))
    except Exception as ex:  # noqa: BLE001
        check(mod, False, f"{type(ex).__name__}: {ex}")

print("Settings")
import config as C  # noqa: E402

check("version", True, C.VERSION)
check("profile", C.PROFILE == "pi", C.PROFILE or "(none - Mac/default settings)", fatal=False)
check("data folder", C.DATA_DIR.exists() and os.access(C.DATA_DIR, os.W_OK), str(C.DATA_DIR))
free = shutil.disk_usage(C.DATA_DIR).free / 1e9 if C.DATA_DIR.exists() else 0
check("free disk", free > 10, f"{free:.0f} GB (the Pi uses about 3-5 GB in steady state)", fatal=free < 5)
try:
    mem = int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1]) / 1e6
    swap = int(next(l for l in open("/proc/meminfo") if l.startswith("SwapTotal")).split()[1]) / 1e6
    check("memory", mem > 3.5, f"{mem:.1f} GB RAM + {swap:.1f} GB swap (8 GB Pi recommended)", fatal=False)
except Exception:  # noqa: BLE001
    pass
check("UKV workers / bands", True, f"{C.UKV_WORKERS} / {C.UKV_BANDS}")
check("retention", C.RETENTION_AUTO, "applied after every run" if C.RETENTION_AUTO else "OFF (report only)", fatal=False)

print("History (so the Pi never has to build it)")
import retention  # noqa: E402

need = retention.era5_months_needed(date.today())
have = set()
for f in C.ERA5_CACHE.rglob("*.nc"):
    m = retention.ERA5_NAME.match(f.name)
    if m:
        have.add((int(m.group(1)), int(m.group(2))))
miss = sorted(need - have)
recent = {(date.today().year, date.today().month),
          ((date.today() - timedelta(days=C.ERA5_LAG_DAYS + 31)).year, (date.today() - timedelta(days=C.ERA5_LAG_DAYS + 31)).month)}
old_miss = [m for m in miss if m not in recent]
check("ERA5-Land months", not old_miss,
      f"{len(need) - len(miss)} of {len(need)} needed months cached" + (
          f"; missing {', '.join(f'{y}-{m:02d}' for y, m in old_miss)} (seed pack?)" if old_miss else
          (" (the newest month is fetched from CDS by the run)" if miss else "")))
check("VPD brake file", C.VPD_CLIM_FILE.exists(), str(C.VPD_CLIM_FILE.name) + ("" if C.VPD_CLIM_FILE.exists()
                                                                             else " MISSING - GSI would use US limits"))
import weather_sources as W  # noqa: E402

check("CDS key (ERA5-Land)", bool(W._cds_key()), "set" if W._cds_key() else "missing: CDS_API_KEY in sfdrs.env")

print("Internet sources")
import requests  # noqa: E402

for name, url in (("ECMWF open data", "https://data.ecmwf.int/forecasts/"),
                  ("ECMWF open data (AWS mirror)", "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/"),
                  ("Met Office UKV bucket", f"{C.UKV_BUCKET_URL}/?list-type=2&max-keys=1&prefix={C.UKV_PREFIX}"),
                  ("EFFIS", "https://maps.effis.emergency.copernicus.eu/effis?service=WMS&request=GetCapabilities"),
                  ("CDS", "https://cds.climate.copernicus.eu/api/catalogue/v1/collections/reanalysis-era5-land"),
                  ("git remote", None)):
    if url is None:
        import subprocess
        r = subprocess.run(["git", "-C", str(C.BASE_DIR), "ls-remote", "--heads", "origin"], capture_output=True, text=True)
        check(name, r.returncode == 0, "reachable" if r.returncode == 0 else r.stderr.strip()[:120], fatal=False)
        continue
    try:
        r = requests.get(url, timeout=30, stream=True)
        check(name, r.status_code < 500, f"HTTP {r.status_code}", fatal=False)
    except Exception as ex:  # noqa: BLE001
        check(name, False, f"{type(ex).__name__}", fatal=False)

print("Maps")
import maps  # noqa: E402

check("coastline (Natural Earth)", maps.geography() is not None, "", fatal=False)

print("E-mail")
import notify  # noqa: E402

cfg = notify._config()
em = cfg.get("email") or {}
check("notify config", bool(cfg), str(notify.CONFIG))
check("e-mail enabled", bool(em.get("enabled") and em.get("to")), em.get("to", ""))
check("SMTP password", bool(os.environ.get(em.get("password_env") or "", "")), em.get("password_env", ""))
if "--email" in sys.argv:
    r = notify.send("Test message from the Pi", "If you can read this, the forecast e-mail works.")
    check("test e-mail sent", r.get("email") == "ok", str(r))

print("\nREADY" if ok else "\nNOT READY - fix the ✗ items above")
sys.exit(0 if ok else 1)
