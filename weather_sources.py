"""
Weather data acquisition with local caching.

Every source is converted to ONE common sub-daily format on the target grid
(config.AREA / config.GRID_RES) so the index calculations never need to know
where the data came from:

    xarray.Dataset, dims (time, latitude, longitude)
        t2m     2 m temperature            degC
        d2m     2 m dewpoint temperature   degC
        ws      10 m wind speed            km/h
        tp_inc  precipitation that fell in the interval ENDING at `time`, mm

Sources
-------
1. ERA5-Land hourly (CDS, 0.1 deg) .... history up to ~6 days ago, cached by month
   (falls back to ERA5 single levels, 0.25 deg, if ERA5-Land is unavailable)
2. ECMWF Open Data IFS 00 UTC ......... gap days (steps 0-24 h), cached per day
3. ECMWF Open Data IFS 00 UTC ......... the 7-day forecast, cached per run
   IFS is fetched at 0.1 deg when available, otherwise 0.25 deg + interpolation.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import config as C
from ncio import load_nc as _load_nc, save_nc as _save_nc

VARS = ["t2m", "d2m", "ws", "tp_inc"]
_MARGIN = 0.5  # degrees of extra data kept around AREA before interpolation


# ===========================================================================
# Grid helpers
# ===========================================================================
def target_grid():
    n, w, s, e = C.AREA
    lats = np.round(np.arange(n, s - 1e-6, -C.GRID_RES), 4)
    lons = np.round(np.arange(w, e + 1e-6, C.GRID_RES), 4)
    return lats, lons


def _res_tag() -> str:
    return f"{C.GRID_RES:.2f}".replace(".", "p")


def _fill_from_neighbours(da: xr.DataArray, max_iter: int = 12) -> xr.DataArray:
    """
    Fill NaN cells (e.g. sea cells in ERA5-Land) with the mean of their valid
    neighbours, repeated so values creep a few cells out from the coast.
    """
    a = da.values.astype(float)
    if not np.isnan(a).any():
        return da
    for _ in range(max_iter):
        nan = np.isnan(a)
        if not nan.any():
            break
        pad = np.pad(a, [(0, 0)] * (a.ndim - 2) + [(1, 1), (1, 1)], constant_values=np.nan)
        stack = [pad[..., 1 + di:pad.shape[-2] - 1 + di, 1 + dj:pad.shape[-1] - 1 + dj]
                 for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]
        with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            nb = np.nanmean(np.stack(stack), axis=0)
        a = np.where(nan & np.isfinite(nb), nb, a)
    return da.copy(data=a)


def _crop(ds: xr.Dataset) -> xr.Dataset:
    """Rename coords, put longitudes in -180..180 and crop to AREA + margin (lazy)."""
    ren = {}
    if "lat" in ds.coords:
        ren["lat"] = "latitude"
    if "lon" in ds.coords:
        ren["lon"] = "longitude"
    ds = ds.rename(ren)
    if float(ds.longitude.max()) > 180:
        ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180))
    ds = ds.sortby("longitude").sortby("latitude", ascending=False)
    n, w, s, e = C.AREA
    return ds.sel(latitude=slice(n + _MARGIN, s - _MARGIN), longitude=slice(w - _MARGIN, e + _MARGIN))


def _to_target_grid(ds: xr.Dataset, fill_sea=False) -> xr.Dataset:
    """Crop, optionally fill sea gaps from land neighbours, interpolate to target grid."""
    ds = _crop(ds)
    if fill_sea:
        ds = ds.map(_fill_from_neighbours)
    lats, lons = target_grid()
    out = ds.interp(latitude=lats, longitude=lons, method="linear")
    # anything still missing (edge of a fill) -> nearest available value
    if fill_sea and any(bool(out[v].isnull().any()) for v in out.data_vars):
        near = ds.sel(latitude=lats, longitude=lons, method="nearest").assign_coords(
            latitude=lats, longitude=lons)
        out = out.fillna(near)
    return out


def _drop_extra_dims(ds: xr.Dataset) -> xr.Dataset:
    for d in ["number", "expver", "surface", "heightAboveGround"]:
        if d in ds.dims:
            ds = ds.isel({d: 0}) if ds.sizes[d] > 1 else ds.squeeze(d, drop=True)
    drop = [c for c in ["number", "expver", "surface", "heightAboveGround"] if c in ds.coords]
    return ds.drop_vars(drop)


# ===========================================================================
# 1. ERA5-Land / ERA5 from CDS
# ===========================================================================
def _cds_key() -> str | None:
    if os.environ.get("CDS_API_KEY"):
        return os.environ["CDS_API_KEY"].strip()
    if C.CDS_KEY_FILE.exists():
        return C.CDS_KEY_FILE.read_text().strip()
    rc = Path.home() / ".cdsapirc"
    if rc.exists():
        for line in rc.read_text().splitlines():
            if line.strip().startswith("key:"):
                return line.split(":", 1)[1].strip()
    return None


def _open_cds_download(path: Path) -> xr.Dataset:
    """CDS returns a zip when instant + accumulated variables are mixed."""
    if zipfile.is_zipfile(path):
        tmp = Path(tempfile.mkdtemp())
        with zipfile.ZipFile(path) as z:
            z.extractall(tmp)
        parts = [xr.open_dataset(p).load() for p in sorted(tmp.glob("*.nc"))]
        shutil.rmtree(tmp, ignore_errors=True)
        parts = [_drop_extra_dims(p) for p in parts]
        return xr.merge(parts, compat="override", join="outer")
    return _drop_extra_dims(xr.open_dataset(path).load())


def _cds_to_common(ds: xr.Dataset, dataset: str) -> xr.Dataset:
    tname = "valid_time" if "valid_time" in ds.dims else "time"
    ds = ds.rename({tname: "time"}).sortby("time")
    tp_mm = ds["tp"] * 1000.0
    if "land" in dataset:
        # ERA5-Land: tp at hour H = accumulation since 00 UTC of that day,
        # and the 00 UTC value holds the whole previous day. Hour 01 restarts.
        inc = tp_mm.diff("time", label="upper")
        inc = xr.concat([tp_mm.isel(time=[0]), inc], dim="time")
        hour1 = ds["time"].dt.hour == 1
        inc = xr.where(hour1, tp_mm, inc)
        first_is_h1 = int(ds["time"].dt.hour[0]) == 1
        if not first_is_h1:
            inc[0] = np.nan
    else:
        # ERA5: tp at hour H = accumulation over (H-1, H]
        inc = tp_mm
    out = xr.Dataset(
        {
            "t2m": ds["t2m"] - 273.15,
            "d2m": ds["d2m"] - 273.15,
            "ws": np.hypot(ds["u10"], ds["v10"]) * 3.6,
            "tp_inc": inc.clip(min=0),
        }
    )
    return _to_target_grid(out, fill_sea=("land" in dataset))


def _cds_request(dataset: str, year: int, month: int, last_day: int, first_day: int = 1) -> dict:
    n, w, s, e = C.AREA
    m = 0.3
    req = {
        "variable": [
            "2m_temperature",
            "2m_dewpoint_temperature",
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
            "total_precipitation",
        ],
        "year": [f"{year}"],
        "month": [f"{month:02d}"],
        "day": [f"{d:02d}" for d in range(first_day, last_day + 1)],
        "time": [f"{h:02d}:00" for h in range(24)],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": [n + m, w - m, s - m, e + m],
    }
    if dataset == "reanalysis-era5-single-levels":
        req["product_type"] = ["reanalysis"]
    return req


def _short(dataset: str) -> str:
    return "era5land" if "land" in dataset else "era5"


def _append_new(base: xr.Dataset, new: xr.Dataset) -> xr.Dataset:
    """Add to `base` the part of `new` that is later than everything in `base`."""
    new = new.sel(time=new.time > base.time.values[-1])
    out = xr.concat([base, new], dim="time").sortby("time")
    return out.sel(time=~out.get_index("time").duplicated())


def _last_day_wanted(per: pd.Period, end: date, today: date | None = None) -> int:
    """Last day of month `per` to request. A month that has finished (and is past ERA5's
    publication lag) is always fetched WHOLE, whatever `end` is, so that a later run that
    needs more of it (another module, another fire) finds it complete instead of
    downloading it again. The current month is fetched up to `end` only."""
    today = today or date.today()
    month_end = per.end_time.date()
    if month_end <= today - timedelta(days=C.ERA5_LAG_DAYS):
        return month_end.day
    return min(month_end, end).day


def _open_month(path, lazy):
    """A cached month: opened lazily (data stays on disk until it is copied) in low-memory mode, else loaded."""
    if lazy and getattr(C, "LOW_MEMORY", False):
        return xr.open_dataset(path, cache=False)
    return _load_nc(path)


def fetch_era5(start: date, end: date, as_parts=False, verbose=True) -> xr.Dataset | None:
    """
    Hourly history for [start, end] (inclusive). Cached as one file per month
    and grid:  cache/era5/<res>/<era5land|era5>_YYYY_MM_dDD.nc
    Complete months are never re-downloaded. For the current month only the NEW days are requested
    (plus the last cached day, which is needed to work out the first hour of rain on the new days)
    and added to the cached file.
    For each month ERA5-Land is tried first, then ERA5 single levels.
    Returns None if CDS is unavailable and nothing is cached.
    """
    cache_dir = C.ERA5_CACHE / _res_tag()
    cache_dir.mkdir(parents=True, exist_ok=True)
    months = pd.period_range(start, end, freq="M")
    parts = []
    client = None
    cds_dead = False

    for per in months:
        y, m = per.year, per.month
        want_last = _last_day_wanted(per, end)
        cached = sorted(cache_dir.glob(f"*_{y}_{m:02d}_d*.nc"),
                        key=lambda p: int(p.stem.split("_d")[-1]))
        have_last = int(cached[-1].stem.split("_d")[-1]) if cached else 0

        if have_last >= want_last or cds_dead:
            if cached:
                if verbose:
                    print(f"  History {y}-{m:02d}: cached {cached[-1].name}")
                parts.append(_open_month(cached[-1], as_parts))
            continue

        if client is None:
            key = _cds_key()
            if key is None:
                print("  ⚠ No CDS key found - see README. History download skipped.")
                cds_dead = True
                if cached:
                    parts.append(_open_month(cached[-1], as_parts))
                continue
            try:
                import cdsapi
                client = cdsapi.Client(url=C.CDS_URL, key=key,
                                       quiet=not C.CDS_VERBOSE, progress=C.CDS_VERBOSE)
            except Exception as e:  # noqa: BLE001
                print(f"  ⚠ cdsapi unavailable ({e}). History download skipped.")
                cds_dead = True
                if cached:
                    parts.append(_open_month(cached[-1], as_parts))
                continue

        got = None
        for dataset in C.HISTORY_DATASETS:
            # Cached month from the same dataset? Then only the new days are needed.
            base = None
            if cached and have_last > 0 and cached[-1].stem.startswith(_short(dataset) + "_"):
                base = _load_nc(cached[-1])
            first_day = max(1, have_last) if base is not None else 1
            # ERA5T latency varies; step back a day at a time if the newest
            # days are not yet published.
            for last in range(want_last, max(have_last, 0), -1):
                if last < want_last - 4:
                    break
                tmp = cache_dir / f"_download_{y}_{m:02d}.nc"
                try:
                    if verbose:
                        what = (f"new days {have_last + 1}-{last} (plus day {have_last} as overlap)"
                                if base is not None else f"days 1-{last}")
                        print(f"  History {y}-{m:02d}: requesting {what} of {dataset} from CDS ...")
                    client.retrieve(dataset, _cds_request(dataset, y, m, last, first_day), str(tmp))
                    ds = _cds_to_common(_open_cds_download(tmp), dataset)
                    if base is not None:
                        ds = _append_new(base, ds)
                    got = (last, dataset, ds)
                    break
                except Exception as e:  # noqa: BLE001
                    msg = str(e)
                    print(f"    request failed ({msg[:300]})")
                    if any(k in msg.lower() for k in ["licence", "license", "terms", "403", "not authorised", "unauthorized"]):
                        print(f"    → accept the {dataset} licence on the CDS website, or it will be skipped")
                        break  # no point stepping back days
                finally:
                    if tmp.exists():
                        tmp.unlink()
            if got:
                break

        if got is None:
            if cached:
                parts.append(_open_month(cached[-1], as_parts))
            continue
        last, dataset, ds = got
        out = cache_dir / f"{_short(dataset)}_{y}_{m:02d}_d{last:02d}.nc"
        _save_nc(ds, out)
        for old in cached:
            if old != out:
                old.unlink(missing_ok=True)
        parts.append(ds)

    if not parts:
        return None
    lo, hi = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23)
    parts = [p[[v for v in VARS if v in p]].sel(time=slice(lo, hi)) for p in parts]
    parts = [p for p in parts if p.sizes.get("time", 0)]
    if not parts:
        return None
    if as_parts:
        return parts                     # build_series joins these with the gap and forecast days in one go
    return _join(parts)


# ===========================================================================
# 2 & 3. ECMWF Open Data (IFS, 00 UTC run)
# ===========================================================================
OD_PARAMS = ["2t", "2d", "10u", "10v", "tp"]


def _od_steps(max_hour: int):
    steps = list(range(0, min(max_hour, 144) + 1, 3))
    steps += list(range(150, max_hour + 1, 6))
    return steps


def _open_grib(path: Path) -> xr.Dataset:
    import cfgrib
    parts = cfgrib.open_datasets(str(path), backend_kwargs={"indexpath": ""})
    clean = []
    for p in parts:
        p = _drop_extra_dims(p)
        clean.append(p.drop_vars([c for c in ["heightAboveGround", "surface"] if c in p.coords]))
    return xr.merge(clean, compat="override", join="outer")


def _od_to_common(ds: xr.Dataset, run_time: pd.Timestamp) -> xr.Dataset:
    # Crop to Scotland BEFORE loading - a global 0.1 deg run would need GBs of RAM
    ds = _crop(ds).load()
    # cfgrib: scalar 'time' = run time, dim 'step' = lead time
    vt = run_time + pd.to_timedelta(ds["step"].values)
    ds = ds.drop_vars([c for c in ["time", "valid_time"] if c in ds.coords])
    ds = ds.assign_coords(step=vt).rename({"step": "time"})
    tp_cum = ds["tp"] * 1000.0  # accumulated from step 0, metres -> mm
    tp_inc = tp_cum.diff("time", label="upper").clip(min=0)
    tp_inc = xr.concat([xr.zeros_like(tp_cum.isel(time=0)), tp_inc], dim="time")
    out = xr.Dataset(
        {
            "t2m": ds["t2m"] - 273.15,
            "d2m": ds["d2m"] - 273.15,
            "ws": np.hypot(ds["u10"], ds["v10"]) * 3.6,
            "tp_inc": tp_inc,
        }
    )
    return _to_target_grid(out)


def _opendata_ready() -> bool:
    missing = []
    for mod, pipname in [("ecmwf.opendata", "ecmwf-opendata"), ("cfgrib", "cfgrib eccodes")]:
        try:
            __import__(mod)
        except Exception as e:  # noqa: BLE001
            missing.append(f"{pipname} ({type(e).__name__}: {str(e)[:80]})")
    if missing:
        print("  ✗ Cannot use ECMWF Open Data - missing/broken packages:")
        for m in missing:
            print(f"      {m}")
        print("    Fix with:  python -m pip install -U ecmwf-opendata cfgrib eccodes")
        return False
    if "0p1" in C.OPENDATA_RESOLS:
        try:
            from ecmwf.opendata import client as _c
            if "0p1" not in getattr(_c, "SPLIT_RESOLUTIONS", set()):
                print("  ⚠ ecmwf-opendata is too old for 0.1° data - using 0.25° only.")
                print("    Upgrade with:  python -m pip install -U ecmwf-opendata")
                C.OPENDATA_RESOLS = ["0p25"]
        except Exception:  # noqa: BLE001
            pass
    return True


def _download_one(run_date: date, max_step: int, resol: str, grib: Path, tag: str, verbose: bool) -> bool:
    from ecmwf.opendata import Client
    req = dict(
        date=run_date.strftime("%Y-%m-%d"),
        time=C.RUN_HOUR,
        stream="oper",
        type="fc",
        step=_od_steps(max_step),
        param=OD_PARAMS,
    )
    if resol == "0p1":
        req["levtype"] = "sfc"  # 0.1 deg is split into -sfc / -pl files; we only need sfc
    for src in C.OPENDATA_SOURCES:
        part = grib.with_suffix(".part")
        try:
            if verbose:
                print(f"  IFS {run_date} 00Z ({tag}, {resol}): downloading steps 0-{max_step} h from '{src}' ...")
            Client(source=src, model="ifs", resol=resol,
                   maximum_retries=C.OPENDATA_MAX_RETRIES,
                   retry_after=C.OPENDATA_RETRY_AFTER).retrieve(target=str(part), **req)
            part.rename(grib)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"    '{src}' ({resol}) download failed: {str(e)[:150]}")
            part.unlink(missing_ok=True)
    return False


def fetch_opendata_run(run_date: date, max_step: int, tag: str, verbose=True) -> xr.Dataset | None:
    """
    Download (or load from cache) one 00 UTC IFS run on the target grid.
    tag: 'gap' (steps 0-24) or 'fc' (full forecast) - part of the cache name.
    Tries each resolution in config.OPENDATA_RESOLS (finest first). A GRIB that
    downloads but fails to decode is kept so the run can be repeated.
    """
    C.OPENDATA_CACHE.mkdir(parents=True, exist_ok=True)
    run_time = pd.Timestamp(run_date) + pd.Timedelta(hours=C.RUN_HOUR)
    grid = _res_tag()
    # A cached run needs no download packages
    for resol in C.OPENDATA_RESOLS:
        cache = C.OPENDATA_CACHE / f"ifs_{run_date:%Y%m%d}00_{tag}_s{max_step:03d}_{resol}_grid{grid}.nc"
        if cache.exists() and resol == C.OPENDATA_RESOLS[0]:
            if verbose:
                print(f"  IFS {run_date} 00Z ({tag}, {resol}): cached")
            return _load_nc(cache)
    if tag == "fc":   # a run cached earlier with MORE steps (e.g. the old 7-day file) already contains what we need
        for bigger in (168, 240):
            if bigger <= max_step:
                continue
            for resol in C.OPENDATA_RESOLS:
                cache = C.OPENDATA_CACHE / f"ifs_{run_date:%Y%m%d}00_{tag}_s{bigger:03d}_{resol}_grid{grid}.nc"
                if cache.exists():
                    if verbose:
                        print(f"  IFS {run_date} 00Z ({tag}, {resol}): using the cached {bigger} h file")
                    return _load_nc(cache)
    if tag == "gap":   # the first 24 h of a full forecast run of that day (any size, any resolution) are the gap-fill data: no download needed
        for steps in (120, 168, 240):
            for resol in C.OPENDATA_RESOLS:
                cache = C.OPENDATA_CACHE / f"ifs_{run_date:%Y%m%d}00_fc_s{steps:03d}_{resol}_grid{grid}.nc"
                if cache.exists():
                    try:
                        ds = _load_nc(cache)
                        ds = ds.sel(time=ds.time <= run_time + pd.Timedelta(hours=max_step))
                    except Exception:  # noqa: BLE001
                        continue
                    if verbose:
                        print(f"  IFS {run_date} 00Z (gap, {resol}): taken from the cached {steps} h forecast file (no download)")
                    return ds
    if not _opendata_ready():
        for resol in C.OPENDATA_RESOLS:   # offline: fall back to any cached resolution
            cache = C.OPENDATA_CACHE / f"ifs_{run_date:%Y%m%d}00_{tag}_s{max_step:03d}_{resol}_grid{grid}.nc"
            if cache.exists():
                print(f"  IFS {run_date} 00Z ({tag}, {resol}): cached")
                return _load_nc(cache)
        return None

    for i, resol in enumerate(C.OPENDATA_RESOLS):
        stem = f"ifs_{run_date:%Y%m%d}00_{tag}_s{max_step:03d}_{resol}_grid{grid}"
        cache = C.OPENDATA_CACHE / f"{stem}.nc"
        if cache.exists():
            if verbose:
                print(f"  IFS {run_date} 00Z ({tag}, {resol}): cached")
            return _load_nc(cache)

        # Finer resolution not cached: try to download it, but if a coarser
        # version is already cached and the finer download fails, use that.
        grib = C.OPENDATA_CACHE / f"_dl_{stem}.grib2"
        if not grib.exists():
            if not _download_one(run_date, max_step, resol, grib, tag, verbose):
                continue
        elif verbose:
            print(f"  IFS {run_date} 00Z ({tag}, {resol}): re-using downloaded GRIB {grib.name}")

        try:
            ds = _od_to_common(_open_grib(grib), run_time)
        except Exception as e:  # noqa: BLE001
            print(f"    ✗ Downloaded {grib.name} but could not decode it: {type(e).__name__}: {str(e)[:200]}")
            print("      The file is kept; fix the error and re-run (no re-download needed).")
            continue
        _save_nc(ds, cache)
        grib.unlink(missing_ok=True)
        for idx in C.OPENDATA_CACHE.glob("*.idx"):
            idx.unlink(missing_ok=True)
        if i > 0 and verbose:
            print(f"    (used {resol} - finer data not available for this run)")
        return ds
    return None


def latest_available_run(today: date, max_step: int) -> tuple[date, xr.Dataset] | tuple[None, None]:
    """Today's 00Z run is published ~07-08 UTC (0.1 deg ~2 h later); fall back to yesterday."""
    for back in range(0, 3):
        d = today - timedelta(days=back)
        ds = fetch_opendata_run(d, max_step, "fc")
        if ds is not None:
            return d, ds
    return None, None


# ===========================================================================
# Assemble one continuous series: history -> gap runs -> forecast run
# ===========================================================================
def _join(parts):
    """Join datasets along time. Normal mode: concat. Low-memory mode: ONE output array per variable is allocated and
    each part (which may still be lazy, i.e. on disk) is copied into it and released, so the peak is the result plus one
    month, not two full copies. Times already covered by an earlier part are skipped (same as keeping the first)."""
    if not getattr(C, "LOW_MEMORY", False):
        ds = xr.concat(parts, dim="time") if len(parts) > 1 else parts[0]
        t = ds.get_index("time")
        if not t.is_monotonic_increasing:
            ds = ds.sortby("time")
            t = ds.get_index("time")
        return ds.sel(time=~t.duplicated()) if t.has_duplicates else ds
    keep, times, last = [], [], None
    for p in parts:                                   # decide which times of each part are used (reads coordinates only)
        t = p.get_index("time")
        sel = t > last if last is not None else np.ones(len(t), bool)
        keep.append(np.asarray(sel))
        if sel.any():
            times.append(t[sel])
            last = t[sel].max() if last is None else max(last, t[sel].max())
    times = times[0].append(times[1:]) if len(times) > 1 else times[0]
    ref = parts[0]
    lat, lon = ref["latitude"].values, ref["longitude"].values
    out = {v: np.empty((len(times), len(lat), len(lon)), dtype=np.float32) for v in VARS}
    off = 0
    while parts:
        p, sel = parts.pop(0), keep.pop(0)
        n = int(sel.sum())
        if n:
            for v in VARS:
                a = p[v].transpose("time", "latitude", "longitude")
                out[v][off:off + n] = np.asarray(a.values, dtype=np.float32)[sel]
            off += n
        if hasattr(p, "close"):
            p.close()
        del p
    ds = xr.Dataset({v: (("time", "latitude", "longitude"), out[v]) for v in VARS},
                    coords={"time": times, "latitude": lat, "longitude": lon})
    return ds.sortby("time") if not times.is_monotonic_increasing else ds


def build_series(run_date: date, fc: xr.Dataset, history_days=None):
    """
    Returns (series, provenance) where provenance is a per-date Series saying
    which source supplied each day ('ERA5', 'IFS gap', 'IFS forecast').
    """
    if history_days is None:
        history_days = C.history_days(run_date)      # back to 1 March (DMC/DC start-up), at least HISTORY_DAYS
    hist_start = run_date - timedelta(days=history_days)
    era5_end = run_date - timedelta(days=C.ERA5_LAG_DAYS)

    print("\n[History: ERA5-Land / ERA5 from CDS]")
    low = getattr(C, "LOW_MEMORY", False)
    era5 = fetch_era5(hist_start - timedelta(days=1), era5_end, as_parts=low)

    pieces, prov = [], {}
    last_time = pd.Timestamp(hist_start) - pd.Timedelta(days=1)
    if low and era5:                                   # list of (lazy) months
        pieces.extend(era5)
        last_time = max(pd.Timestamp(p.time.values[-1]) for p in era5)
        era5 = None
    elif era5 is not None and era5.sizes.get("time", 0):
        pieces.append(era5)
        last_time = pd.Timestamp(era5.time.values[-1])
    if pieces:
        for d in pd.date_range(hist_start, last_time.normalize()):
            prov[d.date()] = "ERA5"

    print("\n[Gap fill: ECMWF IFS 00Z, steps 0-24 h]")
    d = (last_time + pd.Timedelta(hours=1)).date()
    while d < run_date:
        g = fetch_opendata_run(d, 24, "gap")
        if g is not None:
            g = g.sel(time=g.time > last_time)
            if g.sizes["time"]:
                pieces.append(g)
                last_time = pd.Timestamp(g.time.values[-1])
                prov[d] = "IFS gap"
        else:
            print(f"  ⚠ No data for {d}; this day will be missing")
        d += timedelta(days=1)

    fc = fc.sel(time=fc.time > last_time)
    pieces.append(fc)
    for dd in pd.date_range(run_date, run_date + timedelta(days=C.FORECAST_DAYS - 1)):
        prov[dd.date()] = "IFS forecast"

    series = _join([p[VARS] for p in pieces])
    del pieces
    return series, pd.Series(prov).sort_index()
