#!/usr/bin/env python3
"""
One-off (and safe to re-run): convert the existing forecast cache files to float32 + zlib.

    python compact_cache.py             # convert in place
    python compact_cache.py --dry-run   # just list what would be converted

New cache files are written compact automatically (ncio.save_nc); this brings the files
that were written before that change into line. For every file it:
  1. reads it, and skips it if it is already float32 + compressed;
  2. writes a compact copy next to it (as '<name>.new');
  3. re-reads the copy and checks it against the original - same shape, NaNs in
     the same places, every value within 1e-6 relative (float32 rounding is ~6e-8);
  4. only then swaps it in. A failed check leaves the original untouched.

Files that can't be read (e.g. OneDrive 'online-only' files that aren't downloaded to this
machine) are skipped and listed at the end - mark the folder 'Always keep on this device'
and run it again. Files changed in the last 10 minutes are skipped (a run may be writing them).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import warnings

import numpy as np
import xarray as xr

import config as C
import ncio

TOL_REL, TOL_ABS = 1e-6, 1e-7
warnings.filterwarnings("ignore", message=".*fails while guessing.*")


def targets() -> list[Path]:
    files = sorted(C.ERA5_CACHE.rglob("*.nc")) + sorted(C.OPENDATA_CACHE.glob("*.nc"))
    return [f for f in files if not f.name.startswith("_")]


def needs_converting(ds: xr.Dataset) -> bool:
    for v in ncio._float_vars(ds):
        da = ds[v]
        if da.dtype != np.float32 or not da.encoding.get("zlib", False):
            return True
    return False


def verify(orig: xr.Dataset, new: xr.Dataset) -> tuple[bool, float, str]:
    if set(orig.data_vars) != set(new.data_vars):
        return False, np.nan, "variables differ"
    worst = 0.0
    for v in orig.data_vars:
        a, b = orig[v], new[v]
        if a.shape != b.shape or a.dims != b.dims:
            return False, np.nan, f"{v}: shape differs"
        a, b = a.values, b.values
        if a.dtype.kind != "f":
            if not np.array_equal(a, b):
                return False, np.nan, f"{v}: non-float variable changed"
            continue
        na = np.isnan(a)
        if not np.array_equal(na, np.isnan(b)):
            return False, np.nan, f"{v}: NaN pattern changed"
        ok = ~na
        diff = np.abs(a[ok].astype("float64") - b[ok].astype("float64"))
        lim = TOL_REL * np.abs(a[ok].astype("float64")) + TOL_ABS
        if (diff > lim).any():
            return False, float(diff.max()), f"{v}: value error above tolerance"
        if diff.size:
            worst = max(worst, float((diff / np.maximum(np.abs(a[ok]), 1e-3)).max()))
    for c in orig.coords:
        if c in new.coords and orig[c].dtype.kind == "f" and not np.allclose(orig[c].values, new[c].values, equal_nan=True):
            return False, worst, f"coordinate {c} changed"
    return True, worst, ""


def convert(path: Path) -> tuple[str, int, int]:
    before = path.stat().st_size
    with xr.open_dataset(path) as o:
        orig = o.load()
        enc_ok = not needs_converting(o)
    if enc_ok:
        return "already compact", before, before
    tmp = path.with_name(path.name + ".new")
    try:
        enc = {v: dict(ncio.NC_ENCODING) for v in ncio._float_vars(orig)}
        orig.to_netcdf(tmp, encoding=enc)
        with xr.open_dataset(tmp) as n:
            ok, worst, why = verify(orig, n.load())
        if not ok:
            return f"KEPT ORIGINAL - check failed ({why})", before, before
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return f"converted (max rel error {worst:.1e})", before, path.stat().st_size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="list what would be converted, change nothing")
    a = ap.parse_args()

    files = targets()
    print(f"{len(files)} cache files under {C.CACHE_DIR}")
    tot_b = tot_a = 0
    skipped = []
    for f in files:
        rel = f.relative_to(C.CACHE_DIR)
        if time.time() - f.stat().st_mtime < 600:
            print(f"  skip   {rel}  (changed in the last 10 min)")
            skipped.append((rel, "recently changed"))
            continue
        try:
            if a.dry_run:
                with xr.open_dataset(f) as o:
                    todo = needs_converting(o)
                print(f"  {'would convert' if todo else 'compact     '}  {rel}  ({f.stat().st_size / 1e6:.1f} MB)")
                continue
            msg, b, n = convert(f)
        except (OSError, ValueError) as e:
            # An online-only OneDrive file shows up here: it has a size but no data on this machine.
            hint = " (online-only OneDrive file?)" if f.stat().st_blocks == 0 else ""
            print(f"  SKIP   {rel}  cannot read{hint}")
            skipped.append((rel, "cannot read" + hint))
            continue
        except Exception as e:  # noqa: BLE001
            print(f"  SKIP   {rel}  {type(e).__name__}: {str(e)[:120]}")
            skipped.append((rel, "error"))
            continue
        tot_b += b
        tot_a += n
        print(f"  {rel}: {b / 1e6:7.1f} -> {n / 1e6:6.1f} MB   {msg}")
    if not a.dry_run:
        print(f"\nTotal {tot_b / 1e6:.0f} MB -> {tot_a / 1e6:.0f} MB  (saved {(tot_b - tot_a) / 1e6:.0f} MB)")
    if skipped:
        print(f"{len(skipped)} file(s) skipped - run again when they are available:")
        for r, why in skipped:
            print(f"   {r}  [{why}]")


if __name__ == "__main__":
    sys.exit(main())
