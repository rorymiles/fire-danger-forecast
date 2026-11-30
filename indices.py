"""
Daily aggregation, FFMC (Van Wagner 1987) and GSI (NFDRS v4) on a grid.
Pure numpy/xarray - no downloads here, so this module is easy to test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

import config as C


# ===========================================================================
# Sub-daily series -> daily inputs
# ===========================================================================
def daily_inputs(series: xr.Dataset) -> xr.Dataset:
    """
    From the common sub-daily series build, per calendar date (UTC):
        tmin, tmax   degC   min / max of available samples in the day
        td_mean      degC   mean dewpoint
        prcp         mm     00-24 UTC total (GSI)
        t_noon, rh_noon, ws_noon   at NOON_UTC_HOUR (FFMC)
        rain_noon    mm     noon-to-noon total ending at noon (FFMC)
        n_samples           number of temperature samples in the day
    """
    t = series.get_index("time")
    one_s = pd.Timedelta(seconds=1)

    day_of_sample = xr.DataArray(t.floor("D"), dims="time", coords={"time": t})
    day_ending = xr.DataArray((t - one_s).floor("D"), dims="time", coords={"time": t})
    noon_day = xr.DataArray(
        (t - pd.Timedelta(hours=C.NOON_UTC_HOUR) - one_s).floor("D") + pd.Timedelta(days=1),
        dims="time", coords={"time": t},
    )

    g = series.groupby(day_of_sample.rename("date"))
    tmin = g.min()["t2m"]
    tmax = g.max()["t2m"]
    td_mean = g.mean()["d2m"]
    nsamp = series["t2m"].isel(latitude=0, longitude=0).groupby(day_of_sample.rename("date")).count()

    prcp = series["tp_inc"].groupby(day_ending.rename("date")).sum(min_count=1)
    rain_noon = series["tp_inc"].groupby(noon_day.rename("date")).sum(min_count=1)

    noon = series.sel(time=t[t.hour == C.NOON_UTC_HOUR])
    noon = noon.assign_coords(time=noon.get_index("time").floor("D")).rename(time="date")

    ds = xr.Dataset(
        {
            "tmin": tmin,
            "tmax": tmax,
            "td_mean": td_mean,
            "prcp": prcp,
            "t_noon": noon["t2m"],
            "rh_noon": relative_humidity(noon["t2m"], noon["d2m"]),
            "ws_noon": noon["ws"],
            "rain_noon": rain_noon,
            "n_samples": nsamp,
        }
    )
    # Drop the partial first day created by the 'interval ending' groupings
    first_full = pd.Timestamp(t[0]).ceil("D") if pd.Timestamp(t[0]).hour else pd.Timestamp(t[0])
    return ds.sel(date=slice(first_full, None))


def daily_inputs_chunked(series: xr.Dataset, days: int = 31, verbose: bool = False) -> xr.Dataset:
    """Same result as daily_inputs(series), worked out a month at a time so the temporary copies stay small
    (the low-memory mode for small machines such as a 2 GB Raspberry Pi). Each window reads 2 days before and 1 day
    after its own dates, so the noon-to-noon and day-ending sums are complete."""
    t = series.get_index("time")
    if len(t) == 0:
        return daily_inputs(series)
    first_full = pd.Timestamp(t[0]).ceil("D") if pd.Timestamp(t[0]).hour else pd.Timestamp(t[0])
    last_day = pd.Timestamp(t[-1]).floor("D")
    parts, start = [], first_full
    while start <= last_day:
        end = start + pd.Timedelta(days=days)
        sub = series.sel(time=slice(start - pd.Timedelta(days=2), end + pd.Timedelta(days=1)))
        d = daily_inputs(sub)
        d = d.sel(date=(d.date >= start) & (d.date < end))
        if d.sizes.get("date", 0):
            parts.append(d.load())
            if verbose:
                print(f"      daily values {start:%d %b} to {min(end, last_day + pd.Timedelta(days=1)) - pd.Timedelta(days=1):%d %b}", flush=True)
        start = end
    return xr.concat(parts, dim="date")


def sat_vp_pa(t_c):
    """Saturation vapour pressure, Pa (same form as lfmc_analysis_scotland.py)."""
    return 610.78 * np.exp((17.2694 * t_c) / (t_c + 238.3))


def relative_humidity(t_c, td_c):
    return (100.0 * sat_vp_pa(td_c) / sat_vp_pa(t_c)).clip(0, 100)


# ===========================================================================
# FFMC - Van Wagner (1987) / Van Wagner & Pickett (1985) standard equations
# ===========================================================================
def ffmc_step(ffmc_prev, temp, rh, wind_kmh, rain_mm):
    """One daily FFMC update. All inputs are numpy arrays (broadcastable)."""
    ffmc_prev = np.asarray(ffmc_prev, dtype=float)
    T = np.asarray(temp, dtype=float)
    H = np.clip(np.asarray(rh, dtype=float), 0, 100)
    W = np.maximum(np.asarray(wind_kmh, dtype=float), 0)
    ro = np.maximum(np.asarray(rain_mm, dtype=float), 0)

    mo = 147.2 * (101.0 - ffmc_prev) / (59.5 + ffmc_prev)

    # --- rain phase
    rf = ro - 0.5
    wet = ro > 0.5
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        rf_safe = np.where(wet, rf, 1.0)
        base = 42.5 * rf_safe * np.exp(-100.0 / (251.0 - mo)) * (1.0 - np.exp(-6.93 / rf_safe))
        extra = np.where(mo > 150.0, 0.0015 * (mo - 150.0) ** 2 * np.sqrt(rf_safe), 0.0)
    mo = np.where(wet, np.minimum(mo + base + extra, 250.0), mo)

    # --- drying / wetting phase
    ed = 0.942 * H**0.679 + 11.0 * np.exp((H - 100.0) / 10.0) + 0.18 * (21.1 - T) * (1.0 - np.exp(-0.115 * H))
    ew = 0.618 * H**0.753 + 10.0 * np.exp((H - 100.0) / 10.0) + 0.18 * (21.1 - T) * (1.0 - np.exp(-0.115 * H))

    ko = 0.424 * (1.0 - (H / 100.0) ** 1.7) + 0.0694 * np.sqrt(W) * (1.0 - (H / 100.0) ** 8)
    kd = ko * 0.581 * np.exp(0.0365 * T)
    k1 = 0.424 * (1.0 - ((100.0 - H) / 100.0) ** 1.7) + 0.0694 * np.sqrt(W) * (1.0 - ((100.0 - H) / 100.0) ** 8)
    kw = k1 * 0.581 * np.exp(0.0365 * T)

    m = np.where(
        mo > ed,
        ed + (mo - ed) * 10.0 ** (-kd),
        np.where(mo < ew, ew - (ew - mo) * 10.0 ** (-kw), mo),
    )
    ffmc = 59.5 * (250.0 - m) / (147.2 + m)
    return np.clip(ffmc, 0.0, 101.0)


def isi(ffmc, wind_kmh):
    """
    Initial Spread Index (Van Wagner 1987): ISI = 0.208 * f(W) * f(F), from the FFMC and the
    10 m wind speed (km/h) at the same time (noon). Works on numpy arrays or xarray objects.
    """
    m = 147.2 * (101.0 - ffmc) / (59.5 + ffmc)                       # fine-fuel moisture, %
    f_f = 91.9 * np.exp(-0.1386 * m) * (1.0 + m ** 5.31 / 4.93e7)    # moisture function
    f_w = np.exp(0.05039 * np.maximum(wind_kmh, 0.0))                # wind function
    return 0.208 * f_w * f_f


def ffmc_series(daily: xr.Dataset, start_value=C.FFMC_START) -> xr.DataArray:
    """
    Run FFMC forward through every date in `daily`, starting from
    `start_value` on the first date (spin-up). Days with missing weather keep
    yesterday's moisture state and are returned as NaN.
    """
    dates = daily["date"].values
    shape = (daily.sizes["latitude"], daily.sizes["longitude"])
    state = np.full(shape, float(start_value))
    out = np.full((len(dates),) + shape, np.nan)

    for i in range(len(dates)):
        d = daily.isel(date=i)
        args = [d[v].values for v in ["t_noon", "rh_noon", "ws_noon", "rain_noon"]]
        new = ffmc_step(state, *args)
        ok = np.isfinite(new)
        state = np.where(ok, new, state)
        out[i] = np.where(ok, new, np.nan)

    return xr.DataArray(out, dims=("date", "latitude", "longitude"),
                        coords={"date": dates, "latitude": daily.latitude, "longitude": daily.longitude},
                        name="FFMC")


# ===========================================================================
# DMC and DC - Duff Moisture Code and Drought Code (Van Wagner & Pickett 1985; Van Wagner 1987)
# Same noon weather as the FFMC. They have long memory (DMC ~2 weeks, DC ~2 months), so they are run
# from a start-up on 1 March each year (config.DMC_START / DC_START) and are not defined before that date.
# ===========================================================================
# Day-length adjustment factors of the standard system (they are for about 46 degN)
_LE46 = np.array([6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.2, 8.0, 7.0, 6.0])      # DMC, by month
_LF46 = np.array([-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6])      # DC, by month
_MID_DOY = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])


def _daylight_hours(lat_deg, doy):
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))
    decl = 0.409 * np.sin((2 * np.pi / 365) * np.asarray(doy, dtype=float) - 1.39)
    return (24 / np.pi) * np.arccos(np.clip(-np.tan(lat) * np.tan(decl), -1, 1))


def daylength_factors(lat_deg, month):
    """(Le, Lf) for one month on every latitude. With C.DMC_DC_DAYLENGTH_ADJUST the standard 46 degN factors are scaled by
    the ratio of the day length at the cell's latitude to that at 46 degN in mid-month (positive Lf only; the winter
    values of -1.6 are kept). Switch it off in config to use the published factors unchanged."""
    le, lf = _LE46[month - 1], _LF46[month - 1]
    lat = np.asarray(lat_deg, dtype=float)
    if not getattr(C, "DMC_DC_DAYLENGTH_ADJUST", True):
        return np.full_like(lat, le), np.full_like(lat, lf)
    ratio = _daylight_hours(lat, _MID_DOY[month - 1]) / _daylight_hours(46.0, _MID_DOY[month - 1])
    return le * ratio, (lf * ratio if lf > 0 else np.full_like(lat, lf))


def dmc_step(dmc_prev, temp, rh, rain_mm, le):
    """One daily DMC update (arrays; `le` broadcastable)."""
    po = np.maximum(np.asarray(dmc_prev, dtype=float), 0.0)
    T = np.maximum(np.asarray(temp, dtype=float), -1.1)
    H = np.clip(np.asarray(rh, dtype=float), 0, 100)
    ro = np.maximum(np.asarray(rain_mm, dtype=float), 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        wet = ro > 1.5
        re = 0.92 * np.where(wet, ro, 2.0) - 1.27
        mo = 20.0 + np.exp(5.6348 - po / 43.43)
        pos = np.maximum(po, 1e-6)
        b = np.where(po <= 33.0, 100.0 / (0.5 + 0.3 * pos),
                     np.where(po <= 65.0, 14.0 - 1.3 * np.log(pos), 6.2 * np.log(pos) - 17.2))
        mr = mo + 1000.0 * re / (48.77 + b * re)
        pr = np.maximum(244.72 - 43.43 * np.log(np.maximum(mr - 20.0, 1e-6)), 0.0)
        po = np.where(wet, pr, po)
    rk = 1.894 * (T + 1.1) * (100.0 - H) * le * 1e-4
    return np.maximum(po + rk, 0.0)


def dc_step(dc_prev, temp, rain_mm, lf):
    """One daily DC update (arrays; `lf` broadcastable)."""
    do = np.maximum(np.asarray(dc_prev, dtype=float), 0.0)
    T = np.maximum(np.asarray(temp, dtype=float), -2.8)
    ro = np.maximum(np.asarray(rain_mm, dtype=float), 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        wet = ro > 2.8
        rd = 0.83 * np.where(wet, ro, 3.0) - 1.27
        qo = 800.0 * np.exp(-do / 400.0)
        qr = qo + 3.937 * rd
        dr = np.maximum(400.0 * np.log(800.0 / np.maximum(qr, 1e-6)), 0.0)
        do = np.where(wet, dr, do)
    pe = np.maximum(0.36 * (T + 2.8) + lf, 0.0)
    return do + 0.5 * pe


def dmc_dc_series(daily: xr.Dataset, dmc_start=None, dc_start=None):
    """
    DMC and DC for every date in `daily`, restarted from the start values on 1 March of each year. Dates before the
    first 1 March are NaN (the codes are not defined without a start-up), and if the series begins after 1 March
    they start at the first date and the result is flagged in attrs["started_late"]. Days with missing weather keep
    the previous state and are returned as NaN.
    """
    dmc0 = C.DMC_START if dmc_start is None else dmc_start
    dc0 = C.DC_START if dc_start is None else dc_start
    dates = pd.DatetimeIndex(daily["date"].values)
    lat = daily["latitude"].values[:, None]
    shape = (daily.sizes["latitude"], daily.sizes["longitude"])
    out_m = np.full((len(dates),) + shape, np.nan)
    out_c = np.full_like(out_m, np.nan)
    sm = sc = None
    late = False
    for i, d in enumerate(dates):
        if d.month < 3 and sm is None:
            continue                                   # winter before the first start-up: undefined
        if sm is None or (d.month == 3 and d.day == 1):
            if sm is None and not (d.month == 3 and d.day == 1) and i == 0 and d.month >= 3:
                late = True                            # series begins mid-season: start from the defaults here
            sm, sc = np.full(shape, float(dmc0)), np.full(shape, float(dc0))
        x = daily.isel(date=i)
        le, _ = daylength_factors(lat, d.month)
        _, lf = daylength_factors(lat, d.month)
        nm = dmc_step(sm, x["t_noon"].values, x["rh_noon"].values, x["rain_noon"].values, le)
        nc = dc_step(sc, x["t_noon"].values, x["rain_noon"].values, lf)
        ok = np.isfinite(nm) & np.isfinite(nc)
        sm, sc = np.where(ok, nm, sm), np.where(ok, nc, sc)
        out_m[i], out_c[i] = np.where(ok, nm, np.nan), np.where(ok, nc, np.nan)
    co = {"date": daily["date"].values, "latitude": daily.latitude, "longitude": daily.longitude}
    dims = ("date", "latitude", "longitude")
    dm, dcx = xr.DataArray(out_m, dims=dims, coords=co, name="DMC"), xr.DataArray(out_c, dims=dims, coords=co, name="DC")
    if not getattr(C, "OWN_DC", True):
        dcx[:] = np.nan
        dcx.attrs["note"] = "own DC switched off (config.OWN_DC = False)"
    if late:
        dm.attrs["started_late"] = dcx.attrs["started_late"] = "series began after 1 March: start-up values used on its first day"
    return dm, dcx


# ===========================================================================
# GSI - NFDRS v4, as in lfmc_analysis_scotland.py, but gridded and using
# each cell's own latitude for daylength
# ===========================================================================
def _ramp(val, a, b):
    return ((val - a) / (b - a)).clip(0, 1)


def daylength_seconds(doy: xr.DataArray, lat: xr.DataArray) -> xr.DataArray:
    lat_rad = np.deg2rad(lat)
    decl = 0.409 * np.sin((2 * np.pi / 365) * doy - 1.39)
    arg = (-np.tan(lat_rad) * np.tan(decl)).clip(-1, 1)
    return (24 / np.pi) * np.arccos(arg) * 3600


_VPD_CLIM = None


def vpd_limits(daily: xr.Dataset, P=C.GSI_PARAMS):
    """
    (alpha, beta) for the VPD brake. Fixed numbers from P["vpd"], or - when
    P["vpd"]["mode"] == "percentile" - each cell's P_low / P_high daily max VPD
    from config.VPD_CLIM_FILE (made by build_vpd_climatology.py), picked at the
    nearest reference cell to every point in `daily`.
    """
    global _VPD_CLIM
    pv = P["vpd"]
    if pv.get("mode") != "percentile":
        return pv["alpha"], pv["beta"]
    if _VPD_CLIM is None:
        if not C.VPD_CLIM_FILE.exists():
            print(f"  ⚠ {C.VPD_CLIM_FILE.name} not found - GSI uses the US default VPD brake "
                  f"({pv['alpha']}-{pv['beta']} Pa). Run: python build_vpd_climatology.py")
            _VPD_CLIM = False
        else:
            _VPD_CLIM = xr.open_dataset(C.VPD_CLIM_FILE).load()
            a = _VPD_CLIM.attrs
            print(f"  GSI VPD brake: P{a.get('p_low')}-P{a.get('p_high')} of daily max VPD "
                  f"({a.get('reference')}, scope={a.get('scope')})")
    if _VPD_CLIM is False:
        return pv["alpha"], pv["beta"]
    sel = dict(latitude=daily["latitude"], longitude=daily["longitude"], method="nearest")
    lo = _VPD_CLIM["vpd_low"].sel(**sel).assign_coords(latitude=daily["latitude"], longitude=daily["longitude"])
    hi = _VPD_CLIM["vpd_high"].sel(**sel).assign_coords(latitude=daily["latitude"], longitude=daily["longitude"])
    return lo, hi


def gsi(daily: xr.Dataset, P=C.GSI_PARAMS) -> xr.Dataset:
    vpd = (sat_vp_pa(daily["tmax"]) - sat_vp_pa(daily["td_mean"])).clip(min=0)
    vpd_lo, vpd_hi = vpd_limits(daily, P)
    doy = daily["date"].dt.dayofyear
    dayl = daylength_seconds(doy, daily["latitude"])
    prcp_sum = daily["prcp"].rolling(date=P["prcp"]["days"], min_periods=1).sum()

    i_tmin = _ramp(daily["tmin"], P["temp"]["alpha"], P["temp"]["beta"])
    i_vpd = 1.0 - _ramp(vpd, vpd_lo, vpd_hi)
    i_dayl = _ramp(dayl, P["dayl"]["alpha"], P["dayl"]["beta"])
    i_prcp = _ramp(prcp_sum, P["prcp"]["alpha"], P["prcp"]["beta"])

    igsi = (i_tmin * i_vpd * i_dayl * i_prcp).transpose("date", "latitude", "longitude")
    gsi_ = igsi.rolling(date=P["gsi_smooth"], min_periods=1).mean()

    out = xr.Dataset({"iGSI": igsi, "GSI": gsi_, "VPD": vpd, "prcp_28d": prcp_sum})
    for fuel in ["woody", "herb"]:
        p = P[fuel]
        m = (p["max"] - p["min"]) / (1.0 - p["gu"])
        b = p["max"] - m
        out[f"LFMC_{fuel}"] = xr.where(gsi_ < p["gu"], p["min"], m * gsi_ + b)
    return out
