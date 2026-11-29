"""
Met Office UKV 2 km deterministic forecast as an ADDITIONAL forecast source.

The ECMWF pipeline is untouched. This module turns the UKV Medium run (03 or 15 UTC, T+0..T+120 h)
into the same sub-daily series the pipeline already uses (t2m degC, d2m degC, ws km/h, tp_inc mm,
on the 0.1 degree target grid), so FFMC, ISI and GSI are calculated exactly as for ECMWF.

Data: public AWS bucket (no account). Layout is not documented on the Met Office pages, so the reader
accepts either "one file per parameter per lead time" or "one file per parameter per run" and works out
the files from their names. Run  python ukv_probe.py  first to check it against the real bucket.

What is used (UKV names): temperature_at_screen_level, temperature_of_dew_point_at_screen_level,
wind_speed_at_10m, precipitation_accumulation-PT01H (T+1..54) and -PT03H (T+57..120).
Everything is put on a 3-hourly clock (UKV is 3-hourly after T+54 for dew point and wind); 12 UTC is
a 3-hourly step for both Medium runs. Daily max/min temperature therefore come from 3-hourly samples.
"""
from __future__ import annotations

import re
import shutil
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import config as C
import weather_sources as W
from ncio import load_nc, save_nc

P_T, P_TD, P_WS = "temperature_at_screen_level", "temperature_of_dew_point_at_screen_level", "wind_speed_at_10m"
P_R1, P_R3 = "precipitation_accumulation-PT01H", "precipitation_accumulation-PT03H"
REQUIRED = (P_T, P_TD, P_WS, P_R1, P_R3)
MAX_LEAD = 120


# ---------------------------------------------------------------------------------------------
# bucket access (plain HTTPS; no AWS account or boto3 needed)
# ---------------------------------------------------------------------------------------------
def _list(prefix: str, delimiter: str | None = None, max_pages: int = 30):
    """Return (keys, sizes, common_prefixes) for a bucket prefix."""
    import requests
    import xml.etree.ElementTree as ET
    keys, sizes, prefixes, token = [], [], [], None
    for _ in range(max_pages):
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if delimiter:
            params["delimiter"] = delimiter
        if token:
            params["continuation-token"] = token
        r = requests.get(C.UKV_BUCKET_URL, params=params, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        token = None
        for el in root:
            tag = el.tag.split("}")[-1]
            if tag == "Contents":
                d = {c.tag.split("}")[-1]: c.text for c in el}
                keys.append(d["Key"])
                sizes.append(int(d.get("Size", 0)))
            elif tag == "CommonPrefixes":
                prefixes.append([c.text for c in el][0])
            elif tag == "NextContinuationToken":
                token = el.text
        if not token:
            break
    return keys, sizes, prefixes


def _download(key: str, dest: Path, tries: int = 3) -> Path:
    import requests
    import time
    last = None
    for k in range(tries):
        try:
            with requests.get(f"{C.UKV_BUCKET_URL}/{key}", stream=True, timeout=120) as r:
                r.raise_for_status()
                part = dest.with_name(dest.name + ".part")
                with open(part, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                part.replace(dest)
            return dest
        except Exception as ex:  # noqa: BLE001
            last = ex
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"download failed for {key}: {last}")


# ---------------------------------------------------------------------------------------------
# finding a run and its files
# ---------------------------------------------------------------------------------------------
def run_id(run_time: pd.Timestamp) -> str:
    return f"{run_time:%Y%m%dT%H00Z}"


def run_keys(run_time: pd.Timestamp):
    """All (key, size) for one run, whichever way the bucket organises them."""
    rid = run_id(run_time)
    keys, sizes, _ = _list(C.UKV_PREFIX + rid)
    if not keys:   # maybe grouped by date first
        k2, s2, _ = _list(C.UKV_PREFIX + f"{run_time:%Y%m%d}")
        pairs = [(k, s) for k, s in zip(k2, s2) if rid in k]
    else:
        pairs = list(zip(keys, sizes))
    return pairs


def _basename(key: str) -> str:
    return key.rsplit("/", 1)[-1]


def _lead(key: str):
    m = re.search(r"PT(\d{4})H(\d{2})M", key)
    return int(m.group(1)) + int(m.group(2)) / 60 if m else None


def files_for(pairs, param: str):
    out = []
    for k, s in pairs:
        bn = _basename(k)
        if bn == param + ".nc" or bn.endswith("-" + param + ".nc"):
            out.append((k, s))
    return out


def wanted(param: str, lead):
    """Keep only the lead times we use (None = per-run file: keep it)."""
    if lead is None:
        return True
    if param in (P_T, P_TD, P_WS):
        return 0 <= lead <= MAX_LEAD and abs(lead % 3) < 1e-6
    if param == P_R1:
        return 1 <= lead <= 54
    if param == P_R3:
        return 57 <= lead <= MAX_LEAD and abs(lead % 3) < 1e-6
    return False


def select_files(pairs):
    sel = {}
    for p in REQUIRED:
        fs = [(k, s) for k, s in files_for(pairs, p) if wanted(p, _lead(k))]
        sel[p] = fs
    return sel


def find_run(run_date, now=None):
    """Newest complete Medium run for this forecast date: (run_time, selected files) or (None, why)."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)
    d0 = pd.Timestamp(run_date)
    # A forecast "issued" on run_date can only use runs available by about UKV_ISSUE_HOUR UTC that day.
    # Matters for --date on a past day: otherwise the 15 UTC run of that day (issued later) would be picked.
    now = min(now, d0 + pd.Timedelta(hours=C.UKV_ISSUE_HOUR))
    cands = []
    for back in (0, 1):
        for h in C.UKV_RUN_HOURS:
            rt = d0 - pd.Timedelta(days=back) + pd.Timedelta(hours=h)
            if rt + pd.Timedelta(hours=C.UKV_MIN_RUN_AGE_H) <= now:
                cands.append(rt)
    cands = sorted(set(cands), reverse=True)
    why = []
    for rt in cands:
        pairs = run_keys(rt)
        if not pairs:
            why.append(f"{run_id(rt)}: nothing under '{C.UKV_PREFIX}'")
            continue
        sel = select_files(pairs)
        missing = [p for p, fs in sel.items() if not fs]
        if missing:
            why.append(f"{run_id(rt)}: files not found for {', '.join(missing)}")
            continue
        return rt, sel
    return None, "; ".join(why) or "no Medium run old enough yet"


# ---------------------------------------------------------------------------------------------
# reading one NetCDF file -> {valid time: array on the 0.1 degree cells}
# ---------------------------------------------------------------------------------------------
def _find_coord(ds, names, std):
    for n in names:
        if n in ds.variables:
            return ds[n]
    for v in ds.variables:
        if ds[v].attrs.get("standard_name") == std:
            return ds[v]
    return None


def _main_var(ds):
    best, size = None, -1
    for v, da in ds.data_vars.items():
        if any(s in v.lower() for s in ("bnds", "bounds", "crs", "projection", "grid_mapping")):
            continue
        if da.ndim >= 2 and da.size > size:
            best, size = v, da.size
    if best is None:
        raise ValueError("no 2-D data variable found in file")
    return best


def _cell_index(lat2d, lon2d):
    lats, lons = W.target_grid()
    lon2d = ((lon2d + 180) % 360) - 180
    i = np.rint((C.AREA[0] - lat2d) / C.GRID_RES).astype(int)
    j = np.rint((lon2d - C.AREA[1]) / C.GRID_RES).astype(int)
    ok = (i >= 0) & (i < len(lats)) & (j >= 0) & (j < len(lons)) & np.isfinite(lat2d) & np.isfinite(lon2d)
    return np.where(ok, i * len(lons) + j, -1)


def _bin(vals2d, idx):
    """Mean of the 2 km points that fall in each 0.1 degree cell."""
    lats, lons = W.target_grid()
    n = len(lats) * len(lons)
    m = (idx >= 0) & np.isfinite(vals2d)
    s = np.bincount(idx[m], weights=vals2d[m].astype("float64"), minlength=n)
    c = np.bincount(idx[m], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return out.reshape(len(lats), len(lons))


_IDX_CACHE: dict = {}


def _projected_index(ds, da):
    """
    Cell index for every point of a projected grid (Lambert azimuthal equal area for the UKV files).
    Reads the CF grid-mapping variable, converts x/y (metres) to latitude/longitude with pyproj, and caches
    the result because every UKV file shares one grid.
    """
    gm_name = da.attrs.get("grid_mapping")
    if not gm_name or gm_name not in ds.variables:
        raise ValueError("file has no latitude/longitude and no grid_mapping variable")
    ydim = next((d for d in da.dims if "y_coord" in d or ds[d].attrs.get("standard_name") == "projection_y_coordinate"), None)
    xdim = next((d for d in da.dims if "x_coord" in d or ds[d].attrs.get("standard_name") == "projection_x_coordinate"), None)
    if ydim is None or xdim is None:
        raise ValueError(f"cannot find projection x/y dimensions in {list(da.dims)}")
    y = ds[ydim].values.astype("float64")
    x = ds[xdim].values.astype("float64")
    scale = 1000.0 if str(ds[ydim].attrs.get("units", "m")).lower().startswith("km") else 1.0
    gm = dict(ds[gm_name].attrs)
    key = (repr(sorted(gm.items())), ydim, xdim, y[0], y[-1], x[0], x[-1], len(y), len(x))
    if key not in _IDX_CACHE:
        try:
            from pyproj import CRS, Transformer
        except ImportError as ex:   # pyproj comes with cartopy, which the maps already need
            raise RuntimeError("pyproj is needed to read the UKV grid: pip install pyproj") from ex
        crs = CRS.from_cf(gm)
        tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        xx, yy = np.meshgrid(x * scale, y * scale)
        lo, la = tr.transform(xx, yy)
        _IDX_CACHE[key] = _cell_index(np.asarray(la), np.asarray(lo))
    return _IDX_CACHE[key], [ydim, xdim]


def read_fields(path: Path, run_time: pd.Timestamp, lead_hint=None):
    """Returns ({valid_time: 2-D cell array}, units string)."""
    ds = xr.open_dataset(path)
    try:
        var = _main_var(ds)
        da = ds[var]
        units = str(da.attrs.get("units", ""))
        lat = _find_coord(ds, ("latitude", "lat"), "latitude")
        lon = _find_coord(ds, ("longitude", "lon"), "longitude")
        idx = None
        if lat is None or lon is None:   # the Met Office UKV files: projected x/y in metres + a grid-mapping variable
            idx, hdims = _projected_index(ds, da)
        elif lat.ndim == 1 and lon.ndim == 1:
            la, lo = np.meshgrid(lat.values, lon.values, indexing="ij")
            hdims = [lat.dims[0], lon.dims[0]]
        else:
            la, lo = lat.values, lon.values
            hdims = list(lat.dims)
        tdim = None
        for d in list(da.dims):
            if d in hdims:
                continue
            if d == "time" or ("time" in da.coords and da.coords["time"].dims == (d,)):
                tdim = d
            elif da.sizes[d] == 1:
                da = da.isel({d: 0})
            else:
                raise ValueError(f"unexpected extra dimension '{d}' of size {da.sizes[d]}")
        if tdim is not None:
            times = pd.to_datetime(da.coords["time"].values if "time" in da.coords else ds["time"].values).tolist()
        elif "time" in da.coords:
            times = [pd.Timestamp(da.coords["time"].values)]
        elif lead_hint is not None:
            times = [run_time + pd.Timedelta(hours=lead_hint)]
        else:
            raise ValueError("cannot work out the valid time of this file")
        if idx is None:
            idx = _cell_index(la, lo)
        arr = da.transpose(*([tdim] if tdim else []), *hdims).values
        if tdim is None:
            arr = arr[None]
        out = {pd.Timestamp(t): _bin(arr[k], idx) for k, t in enumerate(times)}
        return out, units
    finally:
        ds.close()


def _prefetch(sel, tmp: Path, workers: int = 8):
    """Download every file of the run that is not already on disk, several at a time (the ~200 small files are slow one by one
    because each request waits for the Met Office server). Failures are left for _gather, which retries them one at a time."""
    from concurrent.futures import ThreadPoolExecutor
    todo = []
    for fs in sel.values():
        for k, _s in fs:
            path = tmp / re.sub(r"[^A-Za-z0-9._-]", "_", k)
            if not (path.exists() and path.stat().st_size > 0):
                todo.append((k, path))
    if not todo:
        return

    def one(kp):
        try:
            _download(kp[0], kp[1], tries=2)
        except Exception:  # noqa: BLE001
            pass

    print(f"    downloading {len(todo)} files, {workers} at a time")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))


def _gather(sel_files, param, run_time, tmp: Path, keep=lambda t: True):
    fields, units = {}, ""
    for k, _s in sel_files:
        path = tmp / re.sub(r"[^A-Za-z0-9._-]", "_", k)
        if not (path.exists() and path.stat().st_size > 0):       # kept from an earlier run in the last 48 h: no new download
            path = _download(k, path)
        f, u = read_fields(path, run_time, _lead(k))
        units = units or u
        for t, a in f.items():
            if keep(t):
                fields[t] = a
    return fields, units


# ---------------------------------------------------------------------------------------------
# assemble the series
# ---------------------------------------------------------------------------------------------
def _clean_raw():
    """Delete kept raw UKV run folders older than config.UKV_RAW_KEEP_HOURS (default 48), and any old temporary folders."""
    import time
    root = Path(C.UKV_RAW_DIR)
    if not root.exists() or not float(getattr(C, "UKV_RAW_KEEP_HOURS", 0) or 0) > 0:
        return                                   # 0 / unset: keep everything
    limit = time.time() - float(getattr(C, "UKV_RAW_KEEP_HOURS", 48)) * 3600
    for d in root.iterdir():
        try:
            if d.is_dir() and d.stat().st_mtime < limit:
                shutil.rmtree(d, ignore_errors=True)
                print(f"  (removed raw UKV files older than {C.UKV_RAW_KEEP_HOURS} h: {d.name})")
        except Exception:  # noqa: BLE001
            pass


def build_ukv(run_time: pd.Timestamp, sel, verbose=True) -> xr.Dataset:
    total = sum(s for fs in sel.values() for _k, s in fs) / 1e9
    nfiles = sum(len(fs) for fs in sel.values())
    if verbose:
        print(f"  UKV {run_id(run_time)}: {nfiles} files, about {total:.1f} GB to download (only Scotland is kept)")
    if total > C.UKV_MAX_GB:
        raise RuntimeError(f"UKV download would be {total:.0f} GB (limit config.UKV_MAX_GB = {C.UKV_MAX_GB})")
    C.UKV_CACHE.mkdir(parents=True, exist_ok=True)
    _clean_raw()
    tmp = Path(C.UKV_RAW_DIR) / run_id(run_time)       # the original Met Office files are kept here for debugging (see _clean_raw)
    tmp.mkdir(parents=True, exist_ok=True)
    on3 = lambda t: abs(((t - run_time) / pd.Timedelta(hours=1)) % 3) < 1e-6 and 0 <= (t - run_time) / pd.Timedelta(hours=1) <= MAX_LEAD
    try:
        _prefetch(sel, tmp)
        f_t, u_t = _gather(sel[P_T], P_T, run_time, tmp, on3)
        if verbose:
            print(f"    temperature: {len(f_t)} times")
        f_d, u_d = _gather(sel[P_TD], P_TD, run_time, tmp, on3)
        f_w, u_w = _gather(sel[P_WS], P_WS, run_time, tmp, on3)
        r1, ur1 = _gather(sel[P_R1], P_R1, run_time, tmp)
        r3, ur3 = _gather(sel[P_R3], P_R3, run_time, tmp)
    finally:
        pass          # raw files stay on disk until UKV_RAW_KEEP_HOURS have passed

    times = sorted(set(f_t) & set(f_d) & set(f_w))
    if not times:
        raise RuntimeError("no common valid times for temperature, dew point and wind")
    lats, lons = W.target_grid()
    nan = np.full((len(lats), len(lons)), np.nan)

    def kelvin(a, u):   # Kelvin -> degC (units attr, else guess from the values)
        return a - 273.15 if (u.lower().startswith("k") or np.nanmean(a) > 150) else a

    t2m = np.stack([kelvin(f_t[t], u_t) for t in times])
    d2m = np.stack([kelvin(f_d[t], u_d) for t in times])
    ws = np.stack([f_w[t] * 3.6 for t in times])          # m/s -> km/h

    def to_mm(a, u):    # metres (or kg m-2) -> mm
        return a * 1000.0 if u.strip() in ("m", "metre", "meter", "metres") else a

    tp, miss = [], 0
    for k, t in enumerate(times):
        if k == 0:
            tp.append(np.zeros_like(nan))               # same convention as the IFS series: nothing before step 0
        elif t in r3:
            tp.append(to_mm(r3[t], ur3))
        else:
            parts = [r1.get(t - pd.Timedelta(hours=h)) for h in (0, 1, 2)]
            if all(p is not None for p in parts):
                tp.append(to_mm(sum(parts), ur1))
            else:
                tp.append(nan.copy())
                miss += 1
    if miss and verbose:
        print(f"    ⚠ rain missing for {miss} of {len(times)} times")
    ds = xr.Dataset(
        {"t2m": (("time", "latitude", "longitude"), t2m), "d2m": (("time", "latitude", "longitude"), d2m),
         "ws": (("time", "latitude", "longitude"), ws), "tp_inc": (("time", "latitude", "longitude"), np.stack(tp))},
        coords={"time": pd.DatetimeIndex(times), "latitude": lats, "longitude": lons})
    cover = float(np.isfinite(ds["t2m"].isel(time=0).values).mean())
    if verbose:
        print(f"    {len(times)} times, {pd.Timestamp(times[0]):%d %b %H}Z to {pd.Timestamp(times[-1]):%d %b %H}Z; "
              f"{100 * cover:.0f}% of Scotland-box cells have data")
    if cover < 0.7:
        raise RuntimeError(f"UKV covers only {100 * cover:.0f}% of the Scotland box - grid not read as expected")
    return ds


def _derive_from_2km(rt, verbose=True):
    """0.1 degree dataset made from an already-cached full-Scotland 0.02 degree (2 km) file of the same run, so the run is not
    downloaded a second time. Each 0.1 degree cell is the mean of the 5 x 5 cells of 0.02 degrees it contains (these nest
    exactly). The result is very close to, but not bit-for-bit the same as, averaging the raw 2 km points directly.
    Returns None if there is no suitable 2 km file."""
    if abs(C.GRID_RES - 0.1) > 1e-9:
        return None
    name = f"ukv_{rt:%Y%m%dT%H}Z_grid0p02.nc"
    lats, lons = W.target_grid()
    for p in sorted((C.CACHE_DIR / "ukv_2km").glob(f"*/{name}")):
        try:
            ds = load_nc(p)
        except Exception:  # noqa: BLE001
            continue
        la, lo = ds["latitude"].values, ds["longitude"].values
        if len(la) != 5 * (len(lats) - 1) + 1 or len(lo) != 5 * (len(lons) - 1) + 1:
            continue                                   # a small test window, not the whole Scotland box
        if abs(la[0] - lats[0]) > 1e-6 or abs(lo[0] - lons[0]) > 1e-6:
            continue
        out = {}
        for v in W.VARS:
            a = ds[v].transpose("time", "latitude", "longitude").values
            a = np.pad(a, ((0, 0), (2, 2), (2, 2)), constant_values=np.nan)
            nt, nlat, nlon = a.shape[0], len(lats), len(lons)
            acc = np.zeros((nt, nlat, nlon))
            cnt = np.zeros((nt, nlat, nlon))
            for di in range(5):
                for dj in range(5):
                    blk = a[:, di:di + 5 * (nlat - 1) + 1:5, dj:dj + 5 * (nlon - 1) + 1:5]
                    ok = np.isfinite(blk)
                    acc += np.where(ok, blk, 0.0)
                    cnt += ok
            with np.errstate(invalid="ignore", divide="ignore"):
                out[v] = (("time", "latitude", "longitude"), np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan))
        res = xr.Dataset(out, coords={"time": ds["time"].values, "latitude": lats, "longitude": lons})
        if verbose:
            print(f"  UKV {run_id(rt)}: made from the cached 2 km file (no new download)")
        return res
    return None


def fetch_ukv(run_date, verbose=True):
    """Cached UKV dataset on the target grid, or (None, reason). Returns (run_time, ds)."""
    rt, sel = find_run(run_date)
    if rt is None:
        return None, sel
    cache = C.UKV_CACHE / f"ukv_{rt:%Y%m%dT%H}Z_grid{W._res_tag()}.nc"
    if cache.exists():
        if verbose:
            print(f"  UKV {run_id(rt)}: cached")
        return rt, load_nc(cache)
    ds = _derive_from_2km(rt, verbose)
    if ds is not None:
        C.UKV_CACHE.mkdir(parents=True, exist_ok=True)
        save_nc(ds, cache)
        return rt, ds
    ds = build_ukv(rt, sel, verbose)
    C.UKV_CACHE.mkdir(parents=True, exist_ok=True)
    save_nc(ds, cache)
    return rt, ds


def ukv_series(series: xr.Dataset, run_date, verbose=True):
    """
    Swap the forecast part of the ECMWF series for UKV. Returns (series_ukv, run_time) or (None, reason).
    History and gap-fill days are exactly those of the ECMWF run; the hours between 00 UTC and the UKV
    run start (03 UTC run) are kept from the IFS so no rain is lost.
    """
    rt, ds = fetch_ukv(run_date, verbose)
    if rt is None:
        return None, ds
    cut = pd.Timestamp(run_date)
    hist = series.sel(time=series.time <= cut)
    ifs = series.sel(time=series.time > cut)
    t0 = pd.Timestamp(ds.time.values[0])
    head = ifs.sel(time=(ifs.time <= t0))   # 03Z run: IFS 03 UTC step carries the 00-03 UTC rain; empty for a 15Z run
    ukv_part = ds[W.VARS].sel(time=ds.time > max(cut, t0))
    # sanity check against the IFS over the overlap
    both = np.intersect1d(ukv_part.time.values, ifs.time.values)
    if both.size:
        a = ukv_part["t2m"].sel(time=both).mean("time")
        b = ifs["t2m"].sel(time=both).mean("time")
        diff = float(np.nanmean(np.abs(a - b)))
        if verbose:
            print(f"    check: mean |UKV - IFS| 2 m temperature over the overlap = {diff:.1f} degC")
        if not np.isfinite(diff) or diff > C.UKV_MAX_DIFF_C:
            return None, f"UKV temperature differs from IFS by {diff:.1f} degC on average - not used"
    out = xr.concat([hist[W.VARS], head[W.VARS], ukv_part], dim="time").sortby("time")
    return out, rt
