"""
Scotland fire danger FORECAST - FFMC, ISI and GSI, 5 days ahead (config.SHOW_DAYS; the 7-day IFS file is still cached).

    python run_forecast.py                 # latest available 00 UTC run
    python run_forecast.py --date 2026-11-17
    python run_forecast.py --no-effis      # skip the EFFIS comparison
    python run_forecast.py --maps-only     # redraw maps/table/page from the saved grids (no downloads)

A progress bar for the whole run is printed at the start of each stage (rough; cached stages pass quickly).

Pipeline
--------
1. ECMWF Open Data IFS 00 UTC forecast (0-168 h) .......... cached per run
2. ERA5 hourly history from CDS (~60 days) ................ cached per month
3. Days between the end of ERA5 and the run date are filled
   with IFS 00 UTC steps 0-24 h ........................... cached per day
4. One continuous series -> daily inputs
5. FFMC spun up from 85 over the history, then run through the forecast
   ISI = f(FFMC, noon wind) (Van Wagner 1987)
   GSI (NFDRS v4, 28-day mean) over the same series
6. Maps (one PNG per day + overview), EFFIS comparison, grids + summary CSV
   -> outputs/<run date>/
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="invalid value encountered in buffer")  # cartopy/shapely coastline noise
warnings.filterwarnings("ignore", message="Downloading:")  # cartopy Natural Earth first-run notice
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import xarray as xr

import config as C
import indices
import maps
import ncio
from progress import Progress

# Whole-run progress bar (set in main(); produce_outputs also works without it, e.g. when the hindcast calls it)
PROGRESS = None
W_FC, W_HIST, W_CALC, W_DAY, W_OV, W_INT, W_EFFIS = 6.0, 4.0, 2.0, 1.0, 1.0, 1.0, 0.5


def _show(label):
    if PROGRESS is not None:
        PROGRESS.show(label)


def _step(w):
    if PROGRESS is not None:
        PROGRESS.step(w)


def compute(series: xr.Dataset):
    if getattr(C, "LOW_MEMORY", False):
        return compute_daily(indices.daily_inputs_chunked(series, verbose=series.sizes.get("latitude", 0) > 50))
    return compute_daily(indices.daily_inputs(series))


def compute_daily(daily: xr.Dataset):
    """The indices from daily inputs (tmin, tmax, td_mean, prcp, noon values, noon-to-noon rain)."""
    ffmc = indices.ffmc_series(daily)
    g = indices.gsi(daily)
    isi = indices.isi(ffmc, daily["ws_noon"]).rename("ISI")
    dmc, dc = indices.dmc_dc_series(daily)        # from 1 March; carried on `daily` so existing callers keep their 4 values
    daily = daily.assign(DMC=dmc, DC=dc)
    return daily, ffmc, g, isi


def summarise(ffmc_d, gsi_d, isi_d, mask, dmc_d=None, dc_d=None):
    f = maps.apply_mask(ffmc_d, mask).values
    g = maps.apply_mask(gsi_d, mask).values
    s = maps.apply_mask(isi_d, mask).values
    f, g, s = f[np.isfinite(f)], g[np.isfinite(g)], s[np.isfinite(s)]
    hi, vhi = C.FFMC_THRESHOLDS
    ihi, ivhi = C.ISI_THRESHOLDS
    extra = {}
    for nm, da, thr in (("DMC", dmc_d, C.DMC_THRESHOLDS), ("DC", dc_d, C.DC_THRESHOLDS)):
        if da is not None:
            v = maps.apply_mask(da, mask).values
            v = v[np.isfinite(v)]
            extra.update({f"{nm}_mean": round(float(v.mean()), 1) if v.size else np.nan,
                          f"{nm}_max": round(float(v.max()), 1) if v.size else np.nan,
                          f"{nm}_pct_cells_ge_{thr[0]:g}": round(100 * float(np.mean(v >= thr[0])), 1) if v.size else np.nan,
                          f"{nm}_pct_cells_ge_{thr[1]:g}": round(100 * float(np.mean(v >= thr[1])), 1) if v.size else np.nan})
    return {
        **extra,
        "FFMC_mean": round(float(f.mean()), 2) if f.size else np.nan,
        "FFMC_max": round(float(f.max()), 2) if f.size else np.nan,
        f"FFMC_pct_cells_ge_{hi:.0f}": round(100 * float(np.mean(f >= hi)), 1) if f.size else np.nan,
        f"FFMC_pct_cells_ge_{vhi:.0f}": round(100 * float(np.mean(f >= vhi)), 1) if f.size else np.nan,
        "ISI_mean": round(float(s.mean()), 2) if s.size else np.nan,
        "ISI_max": round(float(s.max()), 2) if s.size else np.nan,
        f"ISI_pct_cells_ge_{ihi:g}": round(100 * float(np.mean(s >= ihi)), 1) if s.size else np.nan,
        f"ISI_pct_cells_ge_{ivhi:g}": round(100 * float(np.mean(s >= ivhi)), 1) if s.size else np.nan,
        "GSI_mean": round(float(g.mean()), 3) if g.size else np.nan,
        "GSI_max": round(float(g.max()), 3) if g.size else np.nan,
        f"GSI_pct_cells_ge_{C.GSI_GREENUP}": round(100 * float(np.mean(g >= C.GSI_GREENUP)), 1) if g.size else np.nan,
        f"GSI_pct_cells_le_{C.GSI_FLAGS[0]:g}": round(100 * float(np.mean(g <= C.GSI_FLAGS[0])), 1) if g.size else np.nan,
        f"GSI_pct_cells_le_{C.GSI_FLAGS[1]:g}": round(100 * float(np.mean(g <= C.GSI_FLAGS[1])), 1) if g.size else np.nan,
    }


LAST_RUN = {}     # date / out / ukv of the run just finished (for the e-mail report)
_LAST_PAGE = {}   # inputs of the interactive page most recently written by produce_outputs


def n_show(show_days=None):
    """Number of forecast days to draw: config.SHOW_DAYS (never more than FORECAST_DAYS)."""
    return min(C.FORECAST_DAYS, show_days or getattr(C, "SHOW_DAYS", C.FORECAST_DAYS))


def produce_outputs(series, provenance, run_date: date, do_effis=True, points=None, regional_days=None,
                    precomputed=None, show_days=None, out_dir=None, grids_only=False, grids_path=None, sheets=True):
    """points: optional [(name, lat, lon)] marked with a star on the maps.
    precomputed: optional (ffmc, gsi, isi) read back from a saved grids file (--maps-only): skips the calculation."""
    if precomputed is None:
        _show("Calculating FFMC, ISI and GSI")
        print("\n[Calculating FFMC, ISI and GSI]")
        daily, ffmc, g, isi = compute(series)
        dmc_all, dc_all = daily["DMC"], daily["DC"]
        _step(W_CALC)
    else:
        print("\n[Using the saved grids - no recalculation]")
        ffmc, gsi_saved, isi, *_rest = precomputed        # optionally followed by DMC and DC
        dmc_all, dc_all = (_rest + [None, None])[:2]
        daily, g = None, {"GSI": gsi_saved}

    fc_dates = pd.date_range(run_date, periods=n_show(show_days))
    fc_dates = [d for d in fc_dates if d in ffmc.get_index("date")]
    ffmc_fc = ffmc.sel(date=fc_dates)
    gsi_fc = g["GSI"].sel(date=fc_dates)
    isi_fc = isi.sel(date=fc_dates)
    dmc_fc = dc_fc = None            # DMC and DC are drawn when they exist for the forecast days (not before the first 1 March)
    if dmc_all is not None:
        _m = dmc_all.sel(date=fc_dates)
        dmc_fc = _m if np.isfinite(_m.values).any() else None
    if dc_all is not None:
        _c = dc_all.sel(date=fc_dates)
        dc_fc = _c if np.isfinite(_c.values).any() else None

    lats, lons = ffmc.latitude.values, ffmc.longitude.values
    mask = maps.scotland_mask(lats, lons)

    out_dir = Path(out_dir) if out_dir is not None else C.OUTPUT_DIR / f"{run_date:%Y-%m-%d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if precomputed is None:
        # Gridded output (whole box, unmasked) incl. the recent history for context
        grid = xr.Dataset({"FFMC": ffmc, "ISI": isi, "DMC": dmc_all, "DC": dc_all, "GSI": g["GSI"], "iGSI": g["iGSI"],
                           "LFMC_woody": g["LFMC_woody"], "LFMC_herb": g["LFMC_herb"],
                           "t_noon": daily["t_noon"], "rh_noon": daily["rh_noon"],
                           "ws_noon": daily["ws_noon"], "rain_noon": daily["rain_noon"],
                           "tmin": daily["tmin"], "tmax": daily["tmax"], "prcp": daily["prcp"]})
        grid.attrs.update(run_date=str(run_date), created=datetime.now(timezone.utc).isoformat(),
                          note="Dates >= run_date are forecast; earlier dates are history/spin-up.")
        if mask is not None:
            grid["scotland_mask"] = (("latitude", "longitude"), mask.astype("int8"))
        gp = Path(grids_path) if grids_path else out_dir / f"fire_danger_grids_{run_date:%Y%m%d}.nc"
        gp.parent.mkdir(parents=True, exist_ok=True)
        ncio.save_nc(grid, gp)   # float32 + zlib: ~5x smaller
        if grids_only:
            print(f"  ✓ grids saved: {gp.name}")
            return out_dir, None

    print("\n[Maps]")
    rows = []
    run_ts = pd.Timestamp(run_date)
    for i, d in enumerate(fc_dates):
        _show(f"Day sheet {i + 1} of {len(fc_dates)}")
        f_d = ffmc_fc.sel(date=d)
        g_d = gsi_fc.sel(date=d)
        i_d = isi_fc.sel(date=d)
        src = provenance.get(d.date(), "?")
        png = out_dir / f"day{i}_{d:%Y%m%d}_FFMC_ISI_GSI.png"
        m_d = dmc_fc.sel(date=d) if dmc_fc is not None else None
        c_d = dc_fc.sel(date=d) if dc_fc is not None else None
        if sheets:
            maps.plot_day(f_d, g_d, i_d, d, run_ts, i, src, png, mask=mask, points=points, dmc=m_d, dc=c_d)
            print(f"  ✓ {png.name}")
        row = {"date": d.date(), "lead_day": i, "weather_source": src}
        row.update(summarise(f_d, g_d, i_d, mask, m_d, c_d))
        rows.append(row)
        _step(W_DAY)

    if sheets:
        _show("Overview sheet")
        ov = out_dir / f"overview_{run_date:%Y%m%d}.png"
        maps.plot_overview(ffmc_fc, gsi_fc, isi_fc, run_ts, ov, points=points, dmc=dmc_fc, dc=dc_fc)
        print(f"  ✓ {ov.name}")
    _step(W_OV)


    eff_f, eff_i, eff_m, eff_c = {}, {}, {}, {}     # EFFIS FFMC / ISI / DMC / DC by date, also shown in the interactive page
    if do_effis and C.EFFIS_ENABLED:
        _show("EFFIS comparison")
        print("\n[EFFIS comparison]")
        try:
            import effis_compare
            try_isi = True
            for i, d in enumerate(fc_dates):
                _step(W_EFFIS)
                if try_isi:
                    try:
                        ei = effis_compare.fetch_effis_isi(d.date(), run_date)
                    except Exception as ex:  # noqa: BLE001
                        ei = None
                        print(f"  EFFIS ISI {d.date()}: skipped ({str(ex)[:80]})")
                    if ei is None:
                        try_isi = False   # layer missing or no network: do not repeat for every day
                    else:
                        eff_i[d.date()] = ei
                for _fn, _store, _on in ((effis_compare.fetch_effis_dmc, eff_m, dmc_fc), (effis_compare.fetch_effis_dc, eff_c, dc_fc)):
                    if _on is None:
                        continue
                    try:
                        _v = _fn(d.date(), run_date)
                    except Exception as ex:  # noqa: BLE001
                        _v = None
                        print(f"  EFFIS DMC/DC {d.date()}: skipped ({str(ex)[:80]})")
                    if _v is not None:
                        _store[d.date()] = _v
                e = effis_compare.fetch_effis_ffmc(d.date(), run_date)
                if e is None:
                    rows[i].update({"EFFIS_available": False})
                    continue
                eff_f[d.date()] = e
                png = out_dir / f"effis_compare_day{i}_{d:%Y%m%d}.png"
                maps.plot_effis_comparison(ffmc_fc.sel(date=d), e, d, i, png, mask=mask)
                ours = maps.apply_mask(ffmc_fc.sel(date=d), mask)
                e = maps.apply_mask(e, mask)
                diff = (ours - e).values
                diff = diff[np.isfinite(diff)]
                rows[i].update({"EFFIS_available": True,
                                "EFFIS_FFMC_mean": round(float(np.nanmean(e.values)), 2),
                                "FFMC_minus_EFFIS_bias": round(float(diff.mean()), 2) if diff.size else np.nan,
                                "FFMC_minus_EFFIS_MAE": round(float(np.abs(diff).mean()), 2) if diff.size else np.nan,
                                "FFMC_EFFIS_cells_compared": int(diff.size)})
                print(f"  ✓ {png.name}")
        except ImportError as ex:
            print(f"  ⚠ EFFIS comparison skipped ({ex}); pip install requests rasterio")

    _show("Regional table")
    try:   # regional day-by-day table
        if not sheets:
            raise RuntimeError("not drawn in the single-set run")
        import regions
        rp = regions.plot_regional(ffmc_fc, isi_fc, gsi_fc, run_ts, out_dir / f"regional_{run_date:%Y%m%d}.png", mask=mask,
                                  days=regional_days or len(fc_dates), dmc=dmc_fc, dc=dc_fc)
        print(f"  ✓ {rp.name}")
    except Exception as ex:  # noqa: BLE001
        if sheets:
            print(f"  ⚠ Regional table skipped ({ex})")

    _show("Interactive page")
    try:   # interactive page for experienced users; never lets a problem stop the PNG outputs
        import interactive
        _pa = (ffmc_fc, gsi_fc, isi_fc, run_date, out_dir / f"interactive_{run_date:%Y%m%d}.html")
        _pk = dict(points=points, effis_ffmc=eff_f or None, effis_isi=eff_i or None,
                   dmc=dmc_fc, dc=dc_fc, effis_dmc=eff_m or None, effis_dc=eff_c or None,
                   igsi=(g["iGSI"].sel(date=fc_dates) if "iGSI" in g else None))
        _LAST_PAGE.clear(); _LAST_PAGE.update(args=_pa, kwargs=_pk)     # kept so run_ukv can add the UKV layers to this page
        ip = interactive.write_interactive(*_pa, **_pk)
        print(f"  ✓ {ip.name}  (open in a browser)")
    except Exception as ex:  # noqa: BLE001
        print(f"  ⚠ Interactive page skipped ({ex})")
    _step(W_INT)

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / f"summary_{run_date:%Y%m%d}.csv", index=False)
    print(f"\n✓ Outputs written to {out_dir}")
    return out_dir, summary


def run_ukv(series, provenance, run_date, main_out):
    """Second, separate set of outputs from the Met Office UKV 2 km forecast -> <run folder>/ukv/.
    History and gap-fill are the same as the ECMWF run; only the forecast days differ."""
    global PROGRESS
    print("\n" + "=" * 64 + "\nAdditional forecast: Met Office UKV 2 km\n" + "=" * 64)
    import ukv_source as U
    s_ukv, rt = U.ukv_series(series, run_date)
    if s_ukv is None:
        print(f"  ⚠ UKV not used: {rt}")
        return None
    label = f"UKV 2 km ({rt:%H}Z run)"
    prov = provenance.map(lambda v: label if v == "IFS forecast" else v)
    saved, PROGRESS = PROGRESS, None
    ecmwf_page = dict(_LAST_PAGE)          # the ECMWF run's page inputs (empty with --ukv-only)
    try:
        _out, summ = produce_outputs(s_ukv, prov, run_date, do_effis=False, out_dir=Path(main_out) / "ukv")
        ukv_page = dict(_LAST_PAGE)
    finally:
        PROGRESS = saved
    if getattr(C, "UKV_COMBINED_PAGE", False):
        combined_page(ecmwf_page, ukv_page, rt, main_out, run_date)
    base = Path(main_out) / f"summary_{run_date:%Y%m%d}.csv"
    if base.exists():   # day-by-day UKV minus ECMWF, in one small table
        try:
            e = pd.read_csv(base)
            e["date"] = e["date"].astype(str)
            summ = summ.assign(date=summ["date"].astype(str))
            cols = [c for c in ("FFMC_mean", "FFMC_max", "ISI_mean", "ISI_max", "GSI_mean") if c in e and c in summ]
            m = e[["date"] + cols].merge(summ[["date"] + cols], on="date", suffixes=("_ECMWF", "_UKV"))
            for c in cols:
                m[c + "_UKV_minus_ECMWF"] = (m[c + "_UKV"] - m[c + "_ECMWF"]).round(2)
            m.to_csv(Path(main_out) / f"ukv_vs_ecmwf_{run_date:%Y%m%d}.csv", index=False)
            print("\n[UKV minus ECMWF, Scotland mean]")
            print(m[["date"] + [c + "_UKV_minus_ECMWF" for c in cols]].to_string(index=False))
        except Exception as ex:  # noqa: BLE001
            print(f"  (comparison table skipped: {ex})")
    return summ


def combined_page(ecmwf_page, ukv_page, rt, main_out, run_date):
    """Rewrite the main interactive page so it carries ECMWF, Met Office UKV (0.1 degree) and EFFIS layers together.
    Never raises: if anything is missing the existing ECMWF page is left untouched."""
    try:
        if not ecmwf_page or not ukv_page:
            print("  (combined page skipped: needs the ECMWF outputs from the same run)")
            return
        import interactive
        a, k = ecmwf_page["args"], dict(ecmwf_page["kwargs"])
        ua, uk = ukv_page["args"], ukv_page["kwargs"]
        f_u, g_u, i_u = ua[0], ua[1], ua[2]
        dts = [pd.Timestamp(d) for d in f_u.date.values]
        nm = {"FFMC": "FFMC (ignition potential)", "ISI": "ISI (fire spread)", "DMC": "DMC (duff moisture)",
              "DC": "DC (drought)", "GSI": "GSI (live fuel)"}
        layers = [("FFMC", f_u), ("ISI", i_u)]
        if uk.get("dmc") is not None and uk.get("dc") is not None and k.get("dmc") is not None:
            layers += [("DMC", uk["dmc"]), ("DC", uk["dc"])]
        layers.append(("GSI", g_u))
        k["extra_layers"] = [(f"u{v}", f"UKV {v}", v, f"Met Office UKV 2 km: {nm[v]}, same Scottish class bands",
                              {d: da.sel(date=d) for d in dts}) for v, da in layers]
        k["primary_short"] = {v: f"ECMWF {v}" for v in ("FFMC", "ISI", "DMC", "DC", "GSI")}
        k["title"] = "Scotland Fire Danger Forecast: ECMWF and Met Office UKV"
        k["subtitle"] = f"Issued {pd.Timestamp(run_date):%-d %b %Y} 00 UTC. Layers: ECMWF IFS, Met Office UKV ({rt:%H}Z run), EFFIS"
        p = interactive.write_interactive(*a, **k)
        t = Path(p).read_text(encoding="utf-8")
        t = t.replace("Data: ECMWF IFS 00 UTC open data (CC BY 4.0) and ERA5-Land",
                      "Data: ECMWF IFS 00 UTC open data (CC BY 4.0), Met Office UKV forecast (CC BY-SA 4.0; contains Met Office data), EFFIS and ERA5-Land")
        t = t.replace("EFFIS rows are EFFIS's own values classed with the same Scottish bands.",
                      "UKV rows are the same indices calculated from the Met Office UKV forecast (averaged to the same 0.1 degree cells). EFFIS rows are EFFIS's own values classed with the same Scottish bands.")
        Path(p).write_text(t, encoding="utf-8")
        print(f"  ✓ {Path(p).name} now carries ECMWF + UKV + EFFIS layers (the separate ukv/ page is kept too)")
    except Exception as ex:  # noqa: BLE001
        print(f"  ⚠ Combined page skipped ({type(ex).__name__}: {str(ex)[:160]}); the ECMWF page is unchanged")


def _load_grids(nc):
    """(FFMC, ISI, GSI, DMC, DC) back as float64; DMC and DC are None for files made before they existed."""
    with xr.open_dataset(nc) as ds:
        return tuple(ds[v].load().astype("float64") if v in ds else None for v in ("FFMC", "ISI", "GSI", "DMC", "DC"))


def _prov_from_csv(csv):
    if csv.exists():   # keep the weather-source label (ERA5-Land / IFS / UKV) shown on each day sheet
        try:
            old = pd.read_csv(csv)
            return {pd.Timestamp(r["date"]).date(): r["weather_source"] for _, r in old.iterrows()}
        except Exception:  # noqa: BLE001
            pass
    return {}


def maps_only(a):
    """Redraw every picture from outputs/<run date>/fire_danger_grids_*.nc - nothing is downloaded or recalculated."""
    if a.date:
        run_date = datetime.strptime(a.date, "%Y-%m-%d").date()
    else:
        found = sorted(p.parent.name for p in C.OUTPUT_DIR.glob("*/fire_danger_grids_*.nc"))
        if not found:
            print(f"✗ No saved grids found under {C.OUTPUT_DIR}. Run the full forecast once first.")
            sys.exit(1)
        run_date = datetime.strptime(found[-1], "%Y-%m-%d").date()
    out_dir = C.OUTPUT_DIR / f"{run_date:%Y-%m-%d}"
    nc = out_dir / f"fire_danger_grids_{run_date:%Y%m%d}.nc"
    if not nc.exists():
        print(f"✗ {nc} not found. Run the full forecast for that date first.")
        sys.exit(1)
    print("=" * 64)
    print(f"Maps only - redrawing {run_date} from the saved grids (no downloads)")
    print("=" * 64)
    ffmc, isi, gsi, dmc_s, dc_s = _load_grids(nc)
    prov = _prov_from_csv(out_dir / f"summary_{run_date:%Y%m%d}.csv")
    n = len([d for d in pd.date_range(run_date, periods=n_show()) if d in ffmc.get_index("date")])
    use_effis = (not a.no_effis) and C.EFFIS_ENABLED
    global PROGRESS
    PROGRESS = Progress(n * W_DAY + W_OV + W_INT + (n * W_EFFIS if use_effis else 0))
    produce_outputs(None, prov, run_date, do_effis=not a.no_effis, precomputed=(ffmc, gsi, isi, dmc_s, dc_s))
    uk = out_dir / "ukv"
    unc = uk / f"fire_danger_grids_{run_date:%Y%m%d}.nc"
    if unc.exists() and not getattr(a, "no_ukv", False):   # the additional UKV outputs, if a run made them
        print("\n[Redrawing the UKV outputs]")
        PROGRESS = None
        uf, ui, ug, um, uc = _load_grids(unc)
        produce_outputs(None, _prov_from_csv(uk / f"summary_{run_date:%Y%m%d}.csv"), run_date, do_effis=False,
                        precomputed=(uf, ug, ui, um, uc), out_dir=uk)
        return
    PROGRESS.show("finished")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="IFS run date YYYY-MM-DD (default: latest available)")
    ap.add_argument("--no-effis", action="store_true", help="skip EFFIS comparison")
    ap.add_argument("--wait-for-today", action="store_true",
                    help="only use today's 00 UTC IFS run; if it is not published yet, stop quietly with exit code 75 so a later "
                         "scheduled attempt can try again (used by the Raspberry Pi runner)")
    ap.add_argument("--no-ukv", action="store_true", help="skip the additional Met Office UKV 2 km forecast")
    ap.add_argument("--fresh", action="store_true",
                    help="recalculate even if valid grids for this date are already saved (by default a rerun of the same date reuses them "
                         "and only rebuilds the page and sheets)")
    ap.add_argument("--reuse", action="store_true", help=argparse.SUPPRESS)      # old name: now the default
    ap.add_argument("--no-ukv-2km", action="store_true", help="skip the native 2 km UKV sheets and page")
    ap.add_argument("--ukv-only", action="store_true", help="only the UKV forecast (the ECMWF outputs are left as they are)")
    ap.add_argument("--maps-only", action="store_true",
                    help="redraw maps, regional table and interactive page from the saved grids file "
                         "(no downloads, no recalculation); uses --date or the latest run in outputs/")
    a = ap.parse_args(argv)

    if a.maps_only:
        return maps_only(a)

    import weather_sources as W

    print("=" * 64)
    print(f"Scotland fire danger forecast v{C.VERSION} (FFMC, ISI, DMC, DC, GSI, iGSI: ECMWF, Met Office UKV 2 km, EFFIS)")
    print("=" * 64)
    max_step = 24 * C.FORECAST_DAYS

    global PROGRESS
    use_effis = (not a.no_effis) and C.EFFIS_ENABLED
    PROGRESS = Progress(W_FC + W_HIST + W_CALC + n_show() * W_DAY + W_OV + W_INT
                        + (n_show() * W_EFFIS if use_effis else 0))

    PROGRESS.show("ECMWF forecast download")
    print("\n[ECMWF IFS forecast]")
    if a.wait_for_today and not a.date:
        run_date = datetime.now(timezone.utc).date()
        fc = W.fetch_opendata_run(run_date, max_step, "fc")
        if fc is None:
            print(f"  Today's ({run_date}) IFS run is not available yet - stopping; a later attempt will try again.")
            sys.exit(75)
    elif a.date:
        run_date = datetime.strptime(a.date, "%Y-%m-%d").date()
        fc = W.fetch_opendata_run(run_date, max_step, "fc")
    else:
        run_date, fc = W.latest_available_run(datetime.now(timezone.utc).date(), max_step)
    if fc is None:
        print("✗ Could not obtain an IFS forecast run.")
        sys.exit(1)
    print(f"  Using run: {run_date} 00 UTC")
    PROGRESS.step(W_FC)

    PROGRESS.show("History: ERA5-Land and gap-fill days")
    series, provenance = W.build_series(run_date, fc)
    if getattr(C, "LOW_MEMORY", False):        # half the memory; the indices are computed in float64 anyway
        series = series.astype("float32")
    missing = [d for d in pd.date_range(run_date - timedelta(days=C.history_days(run_date)), run_date)
               if d.date() not in provenance.index]
    if missing:
        print(f"  ⚠ {len(missing)} history day(s) missing - FFMC/GSI spin-up is shorter than intended")

    PROGRESS.step(W_HIST)

    root = C.OUTPUT_DIR / f"{run_date:%Y-%m-%d}"
    single = (C.UKV_ENABLED and not a.no_ukv and getattr(C, "UKV_2KM_ENABLED", False) and not a.no_ukv_2km)
    if single:
        # ONE set of outputs in outputs/<date>/: sheets, regional table, summary and grids from UKV 2 km, and ONE interactive page
        # with ECMWF (0.1 degree), UKV 2 km and EFFIS layers. ECMWF grids are kept in data/. If UKV is not available the
        # normal ECMWF outputs are written instead, so there is always a result.
        ok2 = False
        try:
            ecp = root / "data" / f"ecmwf_grids_{run_date:%Y%m%d}.nc"
            import ukv_2km
            reuse = (not a.fresh) and ukv_2km.can_reuse(root, run_date)
            if reuse:
                print("  Using the saved ECMWF grids from the earlier run of this date")
            else:
                produce_outputs(series, provenance, run_date, do_effis=False, out_dir=root, grids_only=True, grids_path=ecp)
            print("\n" + "=" * 64 + "\nForecast from Met Office UKV at native 2 km (with ECMWF and EFFIS on the page)\n" + "=" * 64)
            import ukv_2km
            daily_hist = None
            if getattr(C, "LOW_MEMORY", False) and not reuse:
                # drop the full hourly history before the 2 km step: keep only its daily values and the last 2 days
                series, daily_hist = ukv_2km.prepare_low_memory(series, run_date)
                import gc
                gc.collect()
            ok2 = ukv_2km.run(series, run_date, root, sys.modules[__name__], reuse=reuse, daily_hist=daily_hist) is not None
        except Exception as ex:  # noqa: BLE001
            print(f"  ⚠ UKV 2 km failed ({type(ex).__name__}: {str(ex)[:200]})")
        if not ok2:
            print("  ⚠ Falling back to the ECMWF-only outputs")
            if getattr(C, "LOW_MEMORY", False):              # the full history was dropped: load it again
                series, provenance = W.build_series(run_date, fc)
            produce_outputs(series, provenance, run_date, do_effis=not a.no_effis, out_dir=root)
        LAST_RUN.update(date=run_date, out=root, ukv=ok2)
        PROGRESS.show("finished")
        try:
            import retention
            retention.after_run()
        except Exception as ex:  # noqa: BLE001
            print(f"  (retention check skipped: {type(ex).__name__}: {ex})")
        return
    if not a.ukv_only:
        produce_outputs(series, provenance, run_date, do_effis=not a.no_effis)
    if C.UKV_ENABLED and not a.no_ukv:
        try:   # additional source: never lets a problem with it affect the ECMWF outputs
            run_ukv(series, provenance, run_date, C.OUTPUT_DIR / f"{run_date:%Y-%m-%d}")
        except Exception as ex:  # noqa: BLE001
            print(f"  ⚠ UKV skipped ({type(ex).__name__}: {str(ex)[:200]})")
    PROGRESS.show("finished")

    try:   # old caches/outputs: a dry-run summary, or tidy up if config.RETENTION_AUTO is on
        import retention
        retention.after_run()
    except Exception as ex:  # noqa: BLE001
        print(f"  (retention check skipped: {type(ex).__name__}: {ex})")


if __name__ == "__main__":
    notifier = None
    if getattr(C, "NOTIFY_ENABLED", False):
        try:
            import notify as notifier
            notifier.start("forecast " + " ".join(sys.argv[1:]))
        except Exception as _ex:  # noqa: BLE001 - alerts must never stop a run
            print(f"  (alerts not started: {_ex})")
            notifier = None
    try:
        main()
        if notifier:
            if getattr(C, "REPORT_EMAIL", False) and LAST_RUN:
                notifier.finish_report(LAST_RUN)      # e-mail with the page and a short summary; short text by iMessage
            else:
                notifier.finish("Forecast finished", "Outputs are in the outputs/ folder.")
    except KeyboardInterrupt:
        raise
    except SystemExit as ex:
        if notifier and ex.code not in (None, 0, 75):     # 75 = "not published yet, try later": not a failure
            notifier.failed(ex)
        raise
    except BaseException as ex:  # noqa: BLE001
        if notifier:
            notifier.failed(ex)
        raise
