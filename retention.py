#!/usr/bin/env python3
"""
Keep the forecast's caches and outputs a sensible size.

    python retention.py                       # DRY RUN: what would be deleted, by rule, with sizes
    python retention.py --list                # ...and every file
    python retention.py --apply               # delete it
    python retention.py --today 2027-03-01    # dry-run as if it were that day (to see the policy in action)

The policy is in config.RETENTION. In short:

  outputs/<date>/   PNGs + interactive HTML after 30 days, the big grids .nc after 90 days;
                    summary CSVs are kept for good (tiny, and the record of what was forecast).
  cache/opendata    cached IFS runs after 14 days.
  cache/effis       cached EFFIS maps after 14 days (by issue date).
  cache/era5        monthly ERA5 history older than 6 months.
  leftovers         *.part / *.new / _download_* from interrupted runs after 2 days
                    (_dl_*.grib2 after 7).

NEVER touched, whatever their age:
  - anything inside the protected windows around the hindcast cases (hindcast_config.CASES, widened
    to match its LEAD_DAYS / CONTEXT_DAYS) and config.RETENTION["keep_dates"]. Those IFS runs / EFFIS
    maps / ERA5 months are what the hindcast re-reads, and ECMWF's own portal only keeps the last few days of runs.
  - everything outside this folder: calibration/ and climate/ caches (slow to get, used for
    research, not for the daily forecast), hindcast/outputs, your code.

OneDrive note: a deletion here is a deletion on every machine the folder syncs to
(it goes to OneDrive's recycle bin, which usually holds files for a while).
"""
from __future__ import annotations

import argparse
import calendar
import importlib.util
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import config as C

DATE_DIR = re.compile(r"^\d{4}-\d{2}-\d{2}$")
IFS_RUN = re.compile(r"^ifs_(\d{8})\d{2}_")
EFFIS_NAME = re.compile(r"issued(\d{8})_valid(\d{8})")
ERA5_NAME = re.compile(r"^(?:era5land|era5)_(\d{4})_(\d{2})_d\d{2}\.nc$")


@dataclass
class Item:
    path: Path
    size: int
    rule: str
    why: str


# ---------------------------------------------------------------------------
# Protection
# ---------------------------------------------------------------------------
def hindcast_info() -> tuple[list[date], int, int, int]:
    """(fire dates to protect, LEAD_DAYS, CONTEXT_DAYS_BEFORE, CONTEXT_DAYS_AFTER).

    Read from hindcast/hindcast_config.py so the protected windows follow whatever the hindcast
    actually reads (it issues a forecast LEAD_DAYS before each fire and shows CONTEXT days
    either side). config.RETENTION["keep_dates"] are added as extra 'fire dates'."""
    fires: list[date] = []
    lead, cb, ca = 5, 14, 2
    hc = C.BASE_DIR.parent / "hindcast" / "hindcast_config.py"
    if hc.exists():
        try:
            spec = importlib.util.spec_from_file_location("_hindcast_config_for_retention", hc)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            fires += [c["fire_date"] for c in mod.CASES.values()]
            lead = int(getattr(mod, "LEAD_DAYS", lead))
            cb = int(getattr(mod, "CONTEXT_DAYS_BEFORE", cb))
            ca = int(getattr(mod, "CONTEXT_DAYS_AFTER", ca))
        except Exception as e:  # noqa: BLE001
            print(f"  ⚠ could not read the hindcast cases ({type(e).__name__}: {e}). Stopping so that nothing is "
                  f"deleted without knowing what the hindcast needs.")
            raise
    fires += [datetime.strptime(s, "%Y-%m-%d").date() for s in C.RETENTION.get("keep_dates", [])]
    return fires, lead, cb, ca


def protected_fire_dates() -> list[date]:
    return hindcast_info()[0]


def windows(fire_dates, before_after) -> list[tuple[date, date]]:
    b, a = before_after
    return [(d - timedelta(days=b), d + timedelta(days=a)) for d in fire_dates]


def in_any(d: date, wins) -> bool:
    return any(a <= d <= b for a, b in wins)


def month_touches(y: int, m: int, wins) -> bool:
    first, last = date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1])
    return any(a <= last and b >= first for a, b in wins)


def _d(s: str) -> date:
    return datetime.strptime(s, "%Y%m%d").date()


def _size(p: Path) -> int:
    try:
        if p.is_dir():
            return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return p.stat().st_size
    except OSError:
        return 0


UKV_NAME = re.compile(r"^ukv_(\d{8})T\d{2}Z_grid")


def era5_months_needed(today: date) -> set[tuple[int, int]]:
    """(year, month) of every ERA5 month the forecast issued today still reads: the history back to 1 March (DMC/DC start-up)
    or HISTORY_DAYS, whichever is longer. These are never deleted, whatever era5_months says."""
    start = today - timedelta(days=C.history_days(today) + 2)
    out, d = set(), date(start.year, start.month, 1)
    while d <= today:
        out.add((d.year, d.month))
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return out


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------
def plan(today: date | None = None) -> list[Item]:
    R = C.RETENTION
    today = today or date.today()
    fires, lead, ctx_b, ctx_a = hindcast_info()
    b, a_ = R["hindcast_window_ifs"]
    w_ifs = windows(fires, (max(b, lead + 2), a_))                      # runs issued up to LEAD_DAYS before
    b, a_ = R["hindcast_window_effis"]
    w_eff = windows(fires, (max(b, lead + ctx_b + 2), max(a_, ctx_a + 2)))   # EFFIS 'actual' maps shown as context
    w_era = windows(fires, R["hindcast_window_era5"])
    keep = {datetime.strptime(s, "%Y-%m-%d").date() for s in R.get("keep_dates", [])}
    items: list[Item] = []

    def add(p, rule, why):
        items.append(Item(p, _size(p), rule, why))

    # 1. leftovers of interrupted runs
    if C.CACHE_DIR.exists():
        for p in C.CACHE_DIR.rglob("*"):
            if not p.is_file():
                continue
            n = p.name
            age_days = (today - date.fromtimestamp(p.stat().st_mtime)).days
            if n.endswith((".part", ".new")) or n.startswith("_download_") or n.endswith(".idx"):
                if age_days > R["stale_partial_days"]:
                    add(p, "leftover", f"unfinished download/write, {age_days} days old")
            elif n.startswith("_dl_") and n.endswith(".grib2"):
                if age_days > R["stale_grib_days"]:
                    add(p, "leftover", f"downloaded GRIB never decoded, {age_days} days old")

    # 2. forecast outputs, per run date
    if C.OUTPUT_DIR.exists():
        for d in sorted(C.OUTPUT_DIR.iterdir()):
            if not (d.is_dir() and DATE_DIR.match(d.name)):
                continue
            run = datetime.strptime(d.name, "%Y-%m-%d").date()
            age = (today - run).days
            if run in keep:
                continue
            for f in sorted(x for x in d.rglob("*") if x.is_file()):
                ext = f.suffix.lower()
                if ext in (".png", ".html", ".zip") and age > R["outputs_images_days"]:
                    add(f, "outputs: images", f"run of {run}, {age} days old (> {R['outputs_images_days']})")
                elif ext == ".nc" and age > R["outputs_grids_days"]:
                    add(f, "outputs: grids", f"run of {run}, {age} days old (> {R['outputs_grids_days']})")

    # 3. cached IFS runs
    if C.OPENDATA_CACHE.exists():
        for f in sorted(C.OPENDATA_CACHE.glob("ifs_*.nc")):
            m = IFS_RUN.match(f.name)
            if not m:
                continue
            run = _d(m.group(1))
            age = (today - run).days
            if age > R["opendata_days"] and not in_any(run, w_ifs) and run not in keep:
                add(f, "cache: IFS runs", f"run of {run}, {age} days old (> {R['opendata_days']})")

    # 4. cached EFFIS maps
    if C.EFFIS_CACHE.exists():
        for f in sorted(C.EFFIS_CACHE.glob("*.tif*")):
            m = EFFIS_NAME.search(f.name)
            if not m:
                continue
            issued, valid = _d(m.group(1)), _d(m.group(2))
            age = (today - issued).days
            if age > R["effis_days"] and not (in_any(issued, w_eff) or in_any(valid, w_eff)) \
                    and issued not in keep and valid not in keep:
                add(f, "cache: EFFIS maps", f"issued {issued}, {age} days old (> {R['effis_days']})")

    # 5. monthly ERA5 history
    keep_months = max(int(R["era5_months"]), 3)
    era5_needed = era5_months_needed(today)
    if C.ERA5_CACHE.exists():
        for f in sorted(C.ERA5_CACHE.rglob("*.nc")):
            m = ERA5_NAME.match(f.name)
            if not m:
                continue
            y, mo = int(m.group(1)), int(m.group(2))
            months_ago = (today.year * 12 + today.month) - (y * 12 + mo)
            if months_ago > keep_months and not month_touches(y, mo, w_era) and (y, mo) not in era5_needed \
                    and not any(k.year == y and k.month == mo for k in keep):
                add(f, "cache: ERA5 months", f"{y}-{mo:02d}, {months_ago} months ago (> {keep_months})")

    # 6. processed Met Office UKV (0.1 and 0.02 degree), by UKV run date
    ukv_days = int(R.get("ukv_days", 14))
    for root in (C.CACHE_DIR / "ukv", C.CACHE_DIR / "ukv_2km"):
        if not root.exists():
            continue
        for f in sorted(root.rglob("ukv_*.nc")):
            m = UKV_NAME.match(f.name)
            if not m:
                continue
            run = _d(m.group(1))
            age = (today - run).days
            if age > ukv_days and not in_any(run, w_ifs) and run not in keep:
                add(f, "cache: UKV processed", f"UKV run of {run}, {age} days old (> {ukv_days})")

    # 7. raw Met Office files kept for debugging (config.UKV_RAW_KEEP_HOURS; 0 = keep)
    hrs = float(getattr(C, "UKV_RAW_KEEP_HOURS", 0) or 0)
    raw = getattr(C, "UKV_RAW_DIR", C.CACHE_DIR / "ukv_raw")
    if hrs > 0 and Path(raw).exists():
        for dd in sorted(Path(raw).iterdir()):
            if dd.is_dir() and (datetime.now().timestamp() - dd.stat().st_mtime) > hrs * 3600:
                add(dd, "cache: UKV raw", f"raw files older than {hrs:g} h")
    return items


def disk_guard(today: date | None = None) -> list[Item]:
    """Emergency brake for an unattended machine: if free space is below RETENTION['min_free_gb'], pick the oldest outputs
    (images, then grids; never the last 3 runs or the summary CSVs) and then the oldest IFS/EFFIS/UKV caches (never the last
    3 days, never an ERA5 month the history needs) until enough would be freed. Returns the extra items (not yet deleted)."""
    import shutil
    need_gb = float(C.RETENTION.get("min_free_gb", 0) or 0)
    if need_gb <= 0:
        return []
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(C.DATA_DIR).free
    short = need_gb * 1e9 - free
    if short <= 0:
        return []
    today = today or date.today()
    cands = []
    if C.OUTPUT_DIR.exists():
        runs = sorted(d for d in C.OUTPUT_DIR.iterdir() if d.is_dir() and DATE_DIR.match(d.name))
        for d in runs[:-3]:
            for f in d.rglob("*"):
                if f.is_file() and f.suffix.lower() != ".csv":
                    cands.append((0 if f.suffix.lower() in (".png", ".html", ".zip") else 1, d.name, f))
    lim = today - timedelta(days=3)
    for root, pat in ((C.OPENDATA_CACHE, "ifs_*.nc"), (C.EFFIS_CACHE, "*.tif*"), (C.CACHE_DIR / "ukv_2km", "ukv_*.nc"),
                      (C.CACHE_DIR / "ukv", "ukv_*.nc")):
        if root.exists():
            for f in root.rglob(pat):
                if date.fromtimestamp(f.stat().st_mtime) < lim:
                    cands.append((2, f"{f.stat().st_mtime:015.0f}", f))
    out, got = [], 0
    for _, _, f in sorted(cands, key=lambda x: (x[0], x[1])):
        sz = _size(f)
        out.append(Item(f, sz, "disk guard", f"free space below {need_gb:g} GB"))
        got += sz
        if got >= short:
            break
    return out


# ---------------------------------------------------------------------------
def summarise(items: list[Item], list_all=False) -> str:
    if not items:
        return "Nothing to tidy."
    by = defaultdict(list)
    for it in items:
        by[it.rule].append(it)
    lines = []
    for rule, its in sorted(by.items()):
        mb = sum(i.size for i in its) / 1e6
        lines.append(f"  {rule:20s} {len(its):4d} files  {mb:9.1f} MB   e.g. {its[0].path.name}  [{its[0].why}]")
        if list_all:
            for i in its:
                lines.append(f"       {i.path}  ({i.size / 1e6:.1f} MB)")
    tot = sum(i.size for i in items) / 1e6
    lines.append(f"  {'TOTAL':20s} {len(items):4d} files  {tot:9.1f} MB")
    return "\n".join(lines)


def apply(items: list[Item]) -> tuple[int, int, list[str]]:
    freed = n = 0
    errs = []
    dirs = set()
    for it in items:
        try:
            if it.path.is_dir():
                import shutil
                shutil.rmtree(it.path)
            else:
                it.path.unlink()
            freed += it.size
            n += 1
            dirs.add(it.path.parent)
        except OSError as e:
            errs.append(f"{it.path.name}: {e.strerror or e}")
    for d in dirs:      # drop run folders that are now empty
        if d.parent == C.OUTPUT_DIR:
            try:
                d.rmdir()
            except OSError:
                pass
    return n, freed, errs


def after_run() -> None:
    """Called at the end of run_forecast.py. Dry-run summary unless RETENTION_AUTO is on."""
    items = plan()
    if not items and not (C.RETENTION_AUTO and disk_guard()):
        print("\n[Retention] nothing to tidy.")
        return
    tot = sum(i.size for i in items) / 1e6
    if C.RETENTION_AUTO:
        n, freed, errs = apply(items)
        extra = disk_guard()
        if extra:
            n2, f2, e2 = apply(extra)
            n, freed, errs = n + n2, freed + f2, errs + e2
            print(f"[Retention] disk guard: removed {n2} more files ({f2 / 1e6:.0f} MB) to keep {C.RETENTION['min_free_gb']} GB free")
        print(f"\n[Retention] removed {n} old files, freed {freed / 1e6:.0f} MB" + (f" ({len(errs)} failed)" if errs else ""))
    else:
        print(f"\n[Retention] {len(items)} files ({tot:.0f} MB) are past their keep-time. "
              f"See them with:  python retention.py   (delete with --apply)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="actually delete (default is a dry run)")
    ap.add_argument("--list", action="store_true", help="list every file, not just a summary")
    ap.add_argument("--today", help="pretend today is YYYY-MM-DD (dry-run what the policy will do later)")
    a = ap.parse_args(argv)
    today = datetime.strptime(a.today, "%Y-%m-%d").date() if a.today else date.today()
    if a.apply and a.today:
        sys.exit("--today is for dry runs only; drop it to apply.")

    items = plan(today)
    fires = protected_fire_dates()
    print(f"Retention check for {today}  (protecting hindcast/keep dates: {', '.join(map(str, sorted(fires))) or 'none'})")
    print(summarise(items, a.list))
    if not items:
        return
    if not a.apply:
        print("\nDry run - nothing deleted. Add --apply to delete these.")
        return
    n, freed, errs = apply(items)
    print(f"\nDeleted {n} files, freed {freed / 1e6:.0f} MB.")
    for e in errs:
        print("  could not delete", e)


if __name__ == "__main__":
    main()
