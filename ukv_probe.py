"""
Check the Met Office UKV bucket before relying on it. Read-only; downloads two small files and deletes them.

    python ukv_probe.py                 # newest Medium run
    python ukv_probe.py --date 2026-11-21

Prints: which copy of ukv_source.py is being used, top-level folders, how the files of a run are named,
which of the five needed parameters are found (and how many lead times), the size of the download, and
what one temperature file and one rain file look like inside (dimensions, coordinates, units, time
bounds) and whether they can be read onto the 0.1 degree cells. Paste the whole output back if anything
looks different from what ukv_source.py expects.
"""
import argparse
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import config as C
import ukv_source as U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="forecast date YYYY-MM-DD (default: today UTC)")
    a = ap.parse_args()
    d = pd.Timestamp(a.date) if a.date else pd.Timestamp(datetime.now(timezone.utc).date())

    src = Path(U.__file__)
    print(f"Using {src}  ({src.stat().st_size} bytes)  grid-conversion code present: {hasattr(U, '_projected_index')}")
    print(f"Bucket: {C.UKV_BUCKET_URL}\nPrefix: {C.UKV_PREFIX}\n")
    _k, _s, top = U._list("", delimiter="/")
    print("Top-level folders:", top[:30] or "(none listed)")
    k, s, sub = U._list(C.UKV_PREFIX, delimiter="/")
    print(f"Under '{C.UKV_PREFIX}': {len(k)} files, {len(sub)} sub-folders; last sub-folders: {sub[-4:]}\n")

    rt, sel = U.find_run(d)
    if rt is None:
        print("No usable Medium run found:", sel)
        print("If the folder name is different, set UKV_PREFIX in config.py to the folder shown above.")
        sys.exit(1)
    pairs = U.run_keys(rt)
    print(f"Run found: {U.run_id(rt)}  ({len(pairs)} files in the run)")
    print("\nNeeded parameters (files selected for 3-hourly use):")
    total = 0
    for p, fs in sel.items():
        gb = sum(s for _k, s in fs) / 1e9
        total += gb
        leads = sorted({U._lead(k) for k, _ in fs if U._lead(k) is not None})
        print(f"  {p:48s} {len(fs):4d} files  {gb:5.2f} GB  leads {leads[:3]}..{leads[-3:] if leads else ''}")
    print(f"  Total download for one run: about {total:.1f} GB (limit {C.UKV_MAX_GB} GB)\n")

    tmp = Path(tempfile.mkdtemp(prefix="_probe_", dir=C.CACHE_DIR if C.CACHE_DIR.exists() else None))
    try:
        for p in (U.P_T, U.P_R1, U.P_R3):
            fs = sorted(sel[p], key=lambda x: x[0])
            if not fs:
                continue
            key = fs[len(fs) // 2][0]          # a file from the middle of the range
            print(f"--- {p}: {key}")
            try:
                path = U._download(key, tmp / "probe.nc")
                ds = xr.open_dataset(path)
                print(ds)
                v = U._main_var(ds)
                print("main variable:", v, dict(ds[v].attrs))
                print("bounds variables:", [x for x in ds.variables if "bnds" in x or "bounds" in x])
                if "time_bnds" in ds.variables or "time_bounds" in ds.variables:
                    print("time bounds:", ds[[x for x in ds.variables if x in ("time_bnds", "time_bounds")][0]].values)
                gm = ds[v].attrs.get("grid_mapping")
                if gm in ds.variables:
                    print("grid mapping:", dict(ds[gm].attrs))
                ds.close()
                f, units = U.read_fields(path, rt, U._lead(key))
                t = sorted(f)[0]
                print(f"read OK: valid time {t}, units '{units}', {int(np.isfinite(f[t]).sum())} of {f[t].size} cells filled, "
                      f"range {np.nanmin(f[t]):.3f} to {np.nanmax(f[t]):.3f}\n")
            except Exception as ex:  # noqa: BLE001  keep going so the other files are still checked
                print(f"  !! could not read this file: {type(ex).__name__}: {ex}\n")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
