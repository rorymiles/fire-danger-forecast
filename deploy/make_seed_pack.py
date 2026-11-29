#!/usr/bin/env python3
"""
Seed pack: everything a new Raspberry Pi needs so that it NEVER has to build the weather history itself.

Run on the Mac (or any machine that already has the caches), from the forecast folder:

    python3 deploy/make_seed_pack.py                 # history needed for forecasts issued in the next 45 days
    python3 deploy/make_seed_pack.py --days 120      # ...or longer

It writes  seed_pack_<date>.tar.gz  (typically 100-400 MB) containing:
  cache/era5/<grid>/...            the ERA5-Land months the forecast history reads (back to 1 March / 60 days)
  cache/vpd_percentiles_*.nc       the Scottish VPD brake (built from 1991-1995 ERA5-Land; slow to rebuild)
  cache/scotland_mask*.npy         land masks (quick to rebuild, but saves a step)
  cache/opendata/ifs_*_gap_*.nc    recent IFS gap-fill days (ECMWF's own portal only keeps a few days)
  cartopy/shapefiles/...           the Natural Earth coastline the maps use

Copy it to the Pi (e.g. scp seed_pack_*.tar.gz pi@<pi>:~) and give it to deploy/pi/install.sh, or unpack it yourself
into the data folder:  tar -xzf seed_pack_*.tar.gz -C ~/sfdrs-data
After that the Pi only ever downloads the NEW days (ERA5-Land from CDS, IFS, UKV, EFFIS) - a few MB a day.
"""
from __future__ import annotations

import argparse
import re
import sys
import tarfile
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402

ERA5_NAME = re.compile(r"^(?:era5land|era5)_(\d{4})_(\d{2})_d(\d{2})\.nc$")


def months_needed(first_issue: date, last_issue: date) -> set[tuple[int, int]]:
    start = first_issue - timedelta(days=C.history_days(first_issue) + 2)
    out, d = set(), date(start.year, start.month, 1)
    while d <= last_issue:
        out.add((d.year, d.month))
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    # a forecast issued in the next window may start a new season on 1 March: it then needs only that March onwards,
    # which is covered; a forecast after 1 March of next year needs months from that March (not yet in the cache anyway)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=45, help="cover forecasts issued from today for this many days (default 45)")
    ap.add_argument("--out", default=".", help="folder for the .tar.gz (default: current folder)")
    a = ap.parse_args()
    today = date.today()
    need = months_needed(today, today + timedelta(days=a.days))
    files: list[tuple[Path, str]] = []

    era = C.ERA5_CACHE
    for f in sorted(era.rglob("*.nc")):
        m = ERA5_NAME.match(f.name)
        if m and (int(m.group(1)), int(m.group(2))) in need:
            # keep only the most complete file of each month
            others = [g for g in f.parent.glob(f"*_{m.group(1)}_{m.group(2)}_d*.nc")]
            best = max(others, key=lambda g: int(ERA5_NAME.match(g.name).group(3)) if ERA5_NAME.match(g.name) else 0)
            if f == best:
                files.append((f, f"cache/{f.relative_to(C.CACHE_DIR)}"))
    got = {(int(ERA5_NAME.match(f.name).group(1)), int(ERA5_NAME.match(f.name).group(2))) for f, _ in files}
    missing = sorted(need - got - {(today.year, today.month)})
    if missing:
        print("  ⚠ ERA5 months not in the cache (the Pi will download them from CDS): "
              + ", ".join(f"{y}-{m:02d}" for y, m in missing))

    for f in sorted(C.CACHE_DIR.glob("vpd_percentiles_*.nc")) + sorted(C.CACHE_DIR.glob("scotland_mask*.npy")):
        files.append((f, f"cache/{f.name}"))
    if not any("vpd_percentiles" in n for _, n in files):
        print("  ⚠ no VPD percentile file in the cache: the GSI would fall back to the US VPD limits on the Pi!")

    lim = today - timedelta(days=14)
    for f in sorted(C.OPENDATA_CACHE.glob("ifs_*_gap_*.nc")):
        m = re.match(r"ifs_(\d{8})", f.name)
        if m and date(int(m.group(1)[:4]), int(m.group(1)[4:6]), int(m.group(1)[6:])) >= lim:
            files.append((f, f"cache/{f.relative_to(C.CACHE_DIR)}"))

    try:
        import cartopy.io.shapereader as shpreader
        shp = Path(shpreader.natural_earth(resolution="10m", category="cultural", name="admin_0_map_units"))
        for f in sorted(shp.parent.glob(shp.stem + ".*")):
            files.append((f, f"cartopy/shapefiles/natural_earth/cultural/{f.name}"))
    except Exception as ex:  # noqa: BLE001
        print(f"  ⚠ Natural Earth coastline not packed ({ex}); the Pi will download it on first use")

    out = Path(a.out) / f"seed_pack_{today:%Y%m%d}.tar.gz"
    total = sum(f.stat().st_size for f, _ in files)
    print(f"Packing {len(files)} files ({total / 1e6:.0f} MB before compression) into {out}")
    with tarfile.open(out, "w:gz") as t:
        for f, name in files:
            t.add(f, arcname=name)
    print(f"✓ {out}  ({out.stat().st_size / 1e6:.0f} MB). ERA5 months: "
          + ", ".join(f"{y}-{m:02d}" for y, m in sorted(got)))


if __name__ == "__main__":
    main()
