"""
Redraw the day sheets (one image per forecast day: rows ECMWF / UKV 2 km / EFFIS, columns FFMC ISI DMC DC GSI) from a finished run,
without recalculating or downloading weather. Uses outputs/<date>/fire_danger_grids_<date>.nc (UKV 2 km) and
outputs/<date>/data/ecmwf_grids_<date>.nc; EFFIS comes from cache/effis (downloaded if missing).

    python3 make_day_sheets.py --date 2026-11-19
"""
import argparse
from pathlib import Path

import pandas as pd
import xarray as xr

import config as C
import ukv_2km


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True, help="run date YYYY-MM-DD")
    ap.add_argument("--no-effis", action="store_true")
    a = ap.parse_args()
    rd = pd.Timestamp(a.date)
    out = C.OUTPUT_DIR / f"{rd:%Y-%m-%d}"
    u = xr.open_dataset(out / f"fire_danger_grids_{rd:%Y%m%d}.nc").load()
    dts = pd.DatetimeIndex([d for d in u.date.values if pd.Timestamp(d) >= rd][:C.SHOW_DAYS])
    lats, lons = u.latitude.values, u.longitude.values
    ec = ukv_2km._ecmwf_fine(out, rd, lats, lons, dts)
    ef = ({}, {}, {}, {}) if a.no_effis else ukv_2km._effis_fine(dts, lats, lons, rd.date())
    have_dd = bool(u["DMC"].notnull().any() and u["DC"].notnull().any())
    ukv = {v: u[v].sel(date=dts) for v in ("FFMC", "ISI", "DMC", "DC", "GSI") if v in u and (have_dd or v not in ("DMC", "DC"))}
    stash = {"dts": dts, "ec": ec, "ukv": ukv, "effis": {"FFMC": ef[0], "ISI": ef[1], "DMC": ef[2], "DC": ef[3]}}
    ukv_2km._day_sheets(stash, out, rd, None)


if __name__ == "__main__":
    main()
