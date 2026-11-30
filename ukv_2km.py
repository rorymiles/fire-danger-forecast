"""
Live forecast at the Met Office UKV's native ~2 km (0.02 degree cells) -> the single set of outputs in outputs/<date>/ (sheets, page, grids).
Ported from hindcast/ukv_2km_hindcast.py. Same method: history (ERA5-Land) and IFS gap-fill are interpolated to 0.02 degrees, only
the forecast days carry 2 km weather; FFMC/ISI/DMC/DC/GSI use the normal code, in latitude bands to keep memory down.
Called from run_forecast.run_ukv_2km(); switch off with config.UKV_2KM_ENABLED = False or --no-ukv-2km.
UKV is Met Office data under CC BY-SA 4.0.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import config as C
import indices
import maps
import ncio
import weather_sources as W
import ukv_source as U

NBANDS = 8
MARGIN = 0.25
HIST_KEEP = 14
FINE = 0.02


@contextlib.contextmanager
def _coarse_grid():
    saved = (list(C.AREA), C.GRID_RES)
    C.AREA, C.GRID_RES = list(C.AREA), 0.1
    try:
        yield
    finally:
        C.AREA, C.GRID_RES = saved


@contextlib.contextmanager
def fine_grid():
    """Point the pipeline at the 0.02 degree grid (own cache), then put everything back.
    NO averaging or smoothing of the UKV: each 0.02 degree cell takes the value of its single NEAREST UKV 2 km point, so every
    value shown is a real UKV value. (The 2 km points are about 1.7 cells wide east-west, so neighbouring cells can share a
    point; every point is used.)"""
    saved = (list(C.AREA), C.GRID_RES, C.UKV_CACHE, U._bin, U._cell_index, maps._MASK_CACHE)
    C.GRID_RES = FINE
    C.UKV_CACHE = C.CACHE_DIR / "ukv_2km" / "full_nearest"
    maps._MASK_CACHE = C.CACHE_DIR / "scotland_mask_0p02_full.npy"

    def cell_idx(lat2d, lon2d):
        from scipy.spatial import cKDTree
        lats, lons = W.target_grid()
        la = np.asarray(lat2d, dtype="float64").ravel()
        lo = (((np.asarray(lon2d, dtype="float64") + 180) % 360) - 180).ravel()
        ok = np.isfinite(la) & np.isfinite(lo)
        k = np.cos(np.radians(57.5))
        ids = np.flatnonzero(ok)
        tree = cKDTree(np.c_[la[ok], lo[ok] * k])
        LA, LO = np.meshgrid(lats, lons, indexing="ij")
        d, j = tree.query(np.c_[LA.ravel(), LO.ravel() * k], k=1)
        j = ids[j]
        j[d > 0.06] = -1                         # more than about 6 km from any UKV point: leave empty
        return j

    def bin_idw(vals2d, idx):
        lats, lons = W.target_grid()
        v = np.asarray(vals2d, dtype="float64").ravel()[np.maximum(idx, 0)]
        v[idx < 0] = np.nan
        return v.reshape(len(lats), len(lons))

    U._bin, U._cell_index = bin_idw, cell_idx
    U._IDX_CACHE.clear()
    try:
        yield
    finally:
        C.AREA, C.GRID_RES, C.UKV_CACHE, U._bin, U._cell_index, maps._MASK_CACHE = saved
        U._IDX_CACHE.clear()


def _band_series(series, ds, rows, lats, lons, cut):
    la = lats[rows]
    sub = series.sel(latitude=slice(la.max() + MARGIN, la.min() - MARGIN)).sortby("latitude")
    fine = sub.interp(latitude=np.sort(la), longitude=np.sort(lons), method="linear",
                      kwargs={"fill_value": "extrapolate"}).sortby("latitude", ascending=False)
    hist = fine.sel(time=fine.time <= cut)
    after = fine.sel(time=fine.time > cut)
    t0 = pd.Timestamp(ds.time.values[0])
    head = after.sel(time=after.time <= t0)
    ukv = ds[W.VARS].isel(latitude=rows).sel(time=ds.time > max(cut, t0))
    both = np.intersect1d(ukv.time.values, after.time.values)
    diff = float(np.nanmean(np.abs(ukv["t2m"].sel(time=both).mean("time").values -
                                   after["t2m"].sel(time=both).mean("time").values))) if both.size else 0.0
    return xr.concat([hist[W.VARS], head[W.VARS], ukv], dim="time").sortby("time"), diff


def _has(da):
    """True if `da` exists and holds at least one value (an index switched off, e.g. own DC, is all NaN)."""
    return da is not None and bool(np.isfinite(np.asarray(da.values)).any())


def _band_daily(series_short, daily_hist, ds, rows, lats, lons, cut):
    """Low-memory version of _band_series: DAILY inputs for one band.
    History days (before the issue day) come from the coarse daily inputs interpolated to 2 km; the issue day and the
    forecast days are built from hourly values (the last 2 coarse days interpolated, the IFS head, then UKV), exactly
    as in the full method."""
    la = np.sort(lats[rows])
    sub = daily_hist.sel(latitude=slice(la.max() + MARGIN, la.min() - MARGIN)).sortby("latitude")
    hist = sub.interp(latitude=la, longitude=np.sort(lons), method="linear",
                      kwargs={"fill_value": "extrapolate"}).sortby("latitude", ascending=False)
    s_b, diff = _band_series(series_short, ds, rows, lats, lons, cut)
    fc = indices.daily_inputs(s_b)
    fc = fc.sel(date=fc.date >= cut)
    hist = hist.sel(date=hist.date < cut)
    for v in fc.data_vars:                                   # same variables, same order of dimensions
        if v not in hist:
            hist[v] = fc[v].isel(date=0, drop=True).expand_dims(date=hist.date) * np.nan
    hist = hist[list(fc.data_vars)].transpose(*[d for d in fc["t_noon"].dims])
    return xr.concat([hist, fc], dim="date"), diff


def _effis_fine(dates, lats, lons, run_date):
    out = ({}, {}, {}, {})
    if not C.EFFIS_ENABLED:
        return out
    try:
        import effis_compare as E
    except ImportError:
        return out
    with _coarse_grid():
        for d in dates:
            for fn, store in ((E.fetch_effis_ffmc, out[0]), (E.fetch_effis_isi, out[1]),
                              (E.fetch_effis_dmc, out[2]), (E.fetch_effis_dc, out[3])):
                try:
                    a = fn(d.date(), run_date)
                except Exception as ex:  # noqa: BLE001
                    print(f"    EFFIS {d.date()}: skipped ({str(ex)[:70]})")
                    a = None
                if a is not None:
                    store[d.date()] = a.sel(latitude=lats, longitude=lons, method="nearest").assign_coords(latitude=lats, longitude=lons)
    return out


def _ecmwf_fine(main_out, run_date, lats, lons, dates):
    p = Path(main_out) / "data" / f"ecmwf_grids_{run_date:%Y%m%d}.nc"
    if not p.exists():
        return None
    try:
        g = xr.open_dataset(p).load()
        out = {}
        for v in ("FFMC", "ISI", "DMC", "DC", "GSI", "iGSI"):
            if v in g:
                da = g[v].sortby("latitude").sortby("longitude")
                out[v] = da.sel(latitude=lats, longitude=lons, method="nearest").sel(date=dates).assign_coords(latitude=lats, longitude=lons)
        return out
    except Exception as ex:  # noqa: BLE001
        print(f"    ⚠ ECMWF grids not read ({str(ex)[:80]}); the 2 km page will show UKV layers only")
        return None


_CTX = {}      # what the band workers need; set before they start (they inherit it by fork)


def _band_job(b):
    """One latitude band: weather series -> FFMC, ISI, DMC, DC, GSI. Returns plain arrays so it can cross a process boundary."""
    c = _CTX
    if c.get("daily_hist") is not None:                      # low-memory mode: history as daily values
        d_b, diff = _band_daily(c["series"], c["daily_hist"], c["ds"], c["bands"][b], c["lats"], c["lons"], c["cut"])
        daily, ffmc, g, isi = c["rf"].compute_daily(d_b)
        s_b = d_b
    else:
        s_b, diff = _band_series(c["series"], c["ds"], c["bands"][b], c["lats"], c["lons"], c["cut"])
        daily, ffmc, g, isi = c["rf"].compute(s_b)
    k = c["keep"]
    out = tuple(x.load() for x in (ffmc.sel(date=k), isi.sel(date=k), g["GSI"].sel(date=k), daily["DMC"].sel(date=k), daily["DC"].sel(date=k), g["iGSI"].sel(date=k))) + (diff,)
    del s_b, daily, ffmc, isi, g
    import gc
    gc.collect()                       # hand the band's memory back before the next band starts
    return out


def _n_workers(nbands):
    n = int(getattr(C, "UKV_WORKERS", 2))
    if n <= 0:
        n = 2
    return max(1, min(n, nbands, (os.cpu_count() or 2)))


def _run_bands(nbands, workers):
    """All bands, in parallel when workers > 1 (separate processes, fork). If the parallel run fails for any reason it says so and
    redoes the bands one at a time, so the result is the same either way."""
    if workers > 1:
        try:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            print(f"    calculating {nbands} bands on {workers} processes")
            out = [None] * nbands
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
                futs = {ex.submit(_band_job, b): b for b in range(nbands)}
                done = 0
                from concurrent.futures import as_completed
                for f in as_completed(futs):
                    out[futs[f]] = f.result()
                    done += 1
                    print(f"    band {done} of {nbands} done")
            return out
        except Exception as ex:  # noqa: BLE001
            print(f"    ⚠ parallel calculation failed ({type(ex).__name__}: {str(ex)[:120]}); doing the bands one at a time")
    out = []
    for b in range(nbands):
        out.append(_band_job(b))
        print(f"    band {b + 1} of {nbands} done")
    return out


def _day_sheets(stash, out, run_date, mask):
    """The one series of static images: for each of the forecast days, ECMWF / UKV 2 km / EFFIS rows by index columns."""
    if "dts" not in stash:
        print("  ⚠ day sheets skipped: the page was not built")
        return
    print("\n[Day sheets: ECMWF, UKV 2 km, EFFIS]")
    dts, ec, ukv, ef = stash["dts"], stash.get("ec"), stash["ukv"], stash.get("effis", {})
    for i, d in enumerate(dts):
        src = {}
        if ec is not None:
            src["ECMWF IFS"] = {v: ec[v].sel(date=d) for v in ("FFMC", "ISI", "DMC", "DC", "GSI", "iGSI") if v in ec and _has(ec[v])}
        src["Met Office UKV 2 km"] = {v: da.sel(date=d) for v, da in ukv.items() if _has(da)}
        eff = {v: ef.get(v, {}).get(d.date()) for v in ("FFMC", "ISI", "DMC", "DC")}
        eff = {v: x for v, x in eff.items() if x is not None}
        if eff:                                  # EFFIS has no GSI, so that cell is left empty
            src["EFFIS"] = eff
        png = Path(out) / f"day{i}_{d:%Y%m%d}.png"
        try:
            maps.plot_day_sources(src, d, run_date, i, png,
                                  weather="Also: Met Office UKV 2 km forecast (CC BY-SA 4.0, contains Met Office data) and EFFIS. "
                                          "ECMWF and EFFIS cells are about 9 km, shown on the 2 km grid; UKV cells are about 2 km.")
            print(f"  ✓ {png.name}")
        except Exception as ex:  # noqa: BLE001
            print(f"  ⚠ {png.name} skipped ({type(ex).__name__}: {str(ex)[:120]})")


def _code_hash():
    """Fingerprint of everything that changes the NUMBERS (index maths, weather handling, GSI settings), not the drawing code."""
    import hashlib
    h = hashlib.sha1()
    for name in ("indices.py", "weather_sources.py", "ukv_source.py"):
        try:
            h.update((Path(__file__).resolve().parent / name).read_bytes())
        except OSError:
            pass
    h.update(repr(getattr(C, "GSI_PARAMS", "")).encode())
    h.update(repr((C.FORECAST_DAYS, C.GRID_RES)).encode())
    return h.hexdigest()[:16]


def can_reuse(out, run_date):
    """True if outputs/<date> already holds finished grids for this date that are still valid: same calculation code and settings,
    and the newest UKV run for this date is the one they were made from. Costs one small bucket listing (skipped if offline)."""
    import re
    p = Path(out) / f"fire_danger_grids_{run_date:%Y%m%d}.nc"
    ecp = Path(out) / "data" / f"ecmwf_grids_{run_date:%Y%m%d}.nc"
    if not (p.exists() and ecp.exists()):
        return False
    try:
        with xr.open_dataset(p) as g:
            attrs = dict(g.attrs)
        m = re.search(r"\((\d{4}-\d\d-\d\d) (\d\d)Z run\)", attrs.get("note", ""))
        if not m or attrs.get("code_hash") != _code_hash():
            print("  Saved grids are from different calculation code or settings: recalculating")
            return False
        saved = pd.Timestamp(f"{m.group(1)} {m.group(2)}:00")
        try:
            with fine_grid():
                rt, _ = U.find_run(run_date)
            if rt is not None and pd.Timestamp(rt) != saved:
                print(f"  A newer UKV run is available ({rt:%Y-%m-%d %H}Z, saved grids use {saved:%Y-%m-%d %H}Z): recalculating")
                return False
        except Exception:  # noqa: BLE001 - offline: trust the saved grids
            pass
        return True
    except Exception:  # noqa: BLE001
        return False


def prepare_low_memory(series, run_date):
    """Low-memory mode, called BEFORE the 2 km step so the caller can drop the full hourly history:
    returns (the last 2 days hourly, the history as daily values on the 0.1 degree grid)."""
    cut = pd.Timestamp(run_date)
    print("    low-memory mode: history as daily values, a month at a time")
    hist = series.sel(time=series.time <= cut + pd.Timedelta(hours=12))
    daily_hist = indices.daily_inputs_chunked(hist, verbose=True)
    daily_hist = daily_hist.sel(date=daily_hist.date < cut)
    short = series.sel(time=series.time > cut - pd.Timedelta(days=2)).load().copy(deep=True)
    return short, daily_hist


def _compute(series, run_date, out, rf, cut, daily_hist=None):
    """Fetch UKV, run all bands, save fire_danger_grids_<date>.nc. Returns (rt, ffmc, isi, gsi, dmc, dcode, have_dd) or None."""
    rt, ds = U.fetch_ukv(run_date)
    if rt is None:
        print(f"  ⚠ UKV 2 km not available: {ds}")
        return None
    lats, lons = W.target_grid()
    rows_min = 4 if getattr(C, "LOW_MEMORY", False) else 20        # low-memory: allow small bands (at least 4 rows)
    bands = np.array_split(np.arange(len(lats)), min(int(getattr(C, "UKV_BANDS", NBANDS)), max(1, len(lats) // rows_min)))
    keep = slice(cut - pd.Timedelta(days=HIST_KEEP), None)
    if getattr(C, "LOW_MEMORY", False) and daily_hist is None:
        series, daily_hist = prepare_low_memory(series, cut.date())
    _CTX.update(series=series, ds=ds, lats=lats, lons=lons, cut=cut, rf=rf, keep=keep, bands=bands, daily_hist=daily_hist)
    res = _run_bands(len(bands), _n_workers(len(bands)))
    F, I, G, M, Dc, IG, diffs = ([r[i] for r in res] for i in range(7))
    d = float(np.mean(diffs))
    print(f"    check: mean |UKV - IFS| 2 m temperature over the overlap = {d:.1f} degC")
    if not np.isfinite(d) or d > C.UKV_MAX_DIFF_C:
        raise RuntimeError(f"UKV temperature differs from IFS by {d:.1f} degC - not used")
    ffmc, isi, gsi, dmc, dcode, igsi = (xr.concat(x, dim="latitude") for x in (F, I, G, M, Dc, IG))
    have_dd = (bool(np.isfinite(dmc.values).any()), bool(np.isfinite(dcode.values).any()))     # (DMC, DC) present
    mask = maps.scotland_mask(lats, lons)
    grid = xr.Dataset({"FFMC": ffmc, "ISI": isi, "DMC": dmc, "DC": dcode, "GSI": gsi, "iGSI": igsi})
    grid.attrs.update(note=f"Met Office UKV 2 km ({rt:%Y-%m-%d %H}Z run), 0.02 degree grid; dates >= {run_date} are forecast",
                      code_hash=_code_hash())
    if mask is not None:
        grid["scotland_mask"] = (("latitude", "longitude"), mask.astype("int8"))
    ncio.save_nc(grid, out / f"fire_danger_grids_{run_date:%Y%m%d}.nc")
    return rt, ffmc, isi, gsi, dmc, dcode, have_dd, igsi


def _load_saved(out, run_date):
    """The grids of an earlier run of this date, or None. The UKV run time is read back from the file's note."""
    import re
    p = Path(out) / f"fire_danger_grids_{run_date:%Y%m%d}.nc"
    if not p.exists():
        return None
    try:
        g = xr.open_dataset(p).load()
        m = re.search(r"\((\d{4}-\d\d-\d\d) (\d\d)Z run\)", g.attrs.get("note", ""))
        if not m or not all(v in g for v in ("FFMC", "ISI", "GSI", "DMC", "DC", "iGSI")):
            return None
        rt = pd.Timestamp(f"{m.group(1)} {m.group(2)}:00")
        have_dd = (bool(np.isfinite(g["DMC"].values).any()), bool(np.isfinite(g["DC"].values).any()))
        return rt, g["FFMC"], g["ISI"], g["GSI"], g["DMC"], g["DC"], have_dd, g["iGSI"]
    except Exception as ex:  # noqa: BLE001
        print(f"    (saved grids not usable: {str(ex)[:80]})")
        return None


def run(series, run_date, main_out, rf, reuse=False, daily_hist=None):
    """rf = the run_forecast module (compute, produce_outputs, n_show). Returns the output folder or None."""
    import interactive
    out = Path(main_out)          # one set of outputs: everything goes in the run folder itself
    out.mkdir(parents=True, exist_ok=True)
    cut = pd.Timestamp(run_date)
    true_wi = interactive.write_interactive
    with fine_grid():
        res = _load_saved(out, run_date) if reuse else None
        if res is not None:
            print("  Using the saved UKV 2 km grids from the earlier run of this date (no download, no recalculation)")
        else:
            res = _compute(series, run_date, out, rf, cut, daily_hist)
        if res is None:
            return None
        rt, ffmc, isi, gsi, dmc, dcode, have_dd, igsi = res
        igsi_fc = igsi.sel(date=[d for d in igsi.date.values if pd.Timestamp(d) >= cut][:rf.n_show()])
        prov = pd.Series({dd.date(): f"UKV 2 km ({rt:%H}Z run)" for dd in pd.DatetimeIndex(ffmc.date.values)})

        stash = {}

        def _wi(*a, **k):
            k.setdefault("title", "Scotland Fire Danger Forecast: ECMWF and Met Office UKV 2 km")
            k.setdefault("subtitle", f"Issued {pd.Timestamp(run_date):%-d %b %Y} 00 UTC. Layers: ECMWF IFS (0.1° cells), Met Office UKV 2 km ({rt:%H}Z run), EFFIS")
            f_u, g_u, i_u = a[0], a[1], a[2]
            dts = pd.DatetimeIndex(f_u.date.values)
            ec = _ecmwf_fine(main_out, run_date, f_u.latitude.values, f_u.longitude.values, dts)
            ig_u = igsi_fc.sel(date=dts)
            stash["ec"], stash["dts"], stash["ukv"] = ec, dts, {"FFMC": f_u, "ISI": i_u, "GSI": g_u, "iGSI": ig_u, "DMC": k.get("dmc"), "DC": k.get("dc")}
            nm = {"FFMC": "FFMC (ignition potential)", "ISI": "ISI (fire spread)", "DMC": "DMC (duff moisture)",
                  "DC": "DC (drought)", "GSI": "GSI (live fuel, 28-day mean)", "iGSI": "iGSI (live fuel, daily)"}
            lay = ([("FFMC", f_u), ("ISI", i_u)] + [(v, k.get(v.lower())) for v in ("DMC", "DC") if _has(k.get(v.lower()))]
                   + [("GSI", g_u), ("iGSI", ig_u)])
            if ec is not None:
                k["extra_layers"] = [(f"u{v}", f"UKV {v}", v, f"Met Office UKV 2 km: {nm[v]}, same Scottish class bands",
                                      {x: da.sel(date=x) for x in dts}) for v, da in lay]
                k["primary_short"] = {v: f"ECMWF {v}" for v in ("FFMC", "ISI", "DMC", "DC", "GSI", "iGSI")}
                a = (ec["FFMC"], ec["GSI"], ec["ISI"]) + tuple(a[3:])
                k["igsi"] = ec.get("iGSI")
                k["dmc"] = ec.get("DMC") if _has(ec.get("DMC")) else None
                k["dc"] = ec.get("DC") if _has(ec.get("DC")) else None
            else:
                k["primary_short"] = {v: f"UKV {v}" for v in ("FFMC", "ISI", "DMC", "DC", "GSI", "iGSI")}
                k["igsi"] = ig_u
            ef, ei, em, ecd = _effis_fine(dts, f_u.latitude.values, f_u.longitude.values, run_date)
            k["effis_ffmc"], k["effis_isi"] = ef or None, ei or None
            k["effis_dmc"], k["effis_dc"] = em or None, ecd or None
            stash["effis"] = {"FFMC": ef, "ISI": ei, "DMC": em, "DC": ecd}
            p = true_wi(*a, **k)
            t = Path(p).read_text(encoding="utf-8")
            t = t.replace("Data: ECMWF IFS 00 UTC open data (CC BY 4.0) and ERA5-Land",
                          "Data: ECMWF IFS 00 UTC open data (CC BY 4.0), Met Office UKV 2 km forecast (CC BY-SA 4.0; contains Met Office data), EFFIS and ERA5-Land")
            Path(p).write_text(t, encoding="utf-8")
            return p

        interactive.write_interactive = _wi
        saved_prog, rf.PROGRESS = rf.PROGRESS, None
        try:
            rf.produce_outputs(None, prov, run_date, do_effis=False, show_days=rf.n_show(),
                               precomputed=(ffmc, gsi, isi, dmc if have_dd[0] else None, dcode if have_dd[1] else None), out_dir=out,
                               sheets=False)
            _day_sheets(stash, out, run_date, None)
        finally:
            interactive.write_interactive = true_wi
            rf.PROGRESS = saved_prog
    return out
