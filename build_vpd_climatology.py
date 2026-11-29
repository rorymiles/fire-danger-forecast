"""
Build the Scottish VPD brake for the GSI: the P_low / P_high percentiles of
daily max VPD [es(Tmax) - ea(mean dewpoint), Pa] for every grid cell, from the
ERA5-Land daily reference that climate/era5_baseline.py downloads
(climate/cache/era5land_daily/era5land_daily_YYYY_MM.nc, 1991-2000).

    python build_vpd_climatology.py              # uses every complete year found
    python build_vpd_climatology.py --years 1991 1995

Writes config.VPD_CLIM_FILE (cache/vpd_percentiles_<grid>deg.nc). Settings
(percentiles, per-cell or Scotland-wide, months) are in config.py (VPD_*).
Re-run when more reference years have downloaded.
"""
from __future__ import annotations

import argparse
import re
from datetime import datetime, timezone

import numpy as np
import xarray as xr

import config as C
import indices
import weather_sources as W


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs=2, type=int, help="first and last year to use")
    a = ap.parse_args(argv)

    files = sorted(C.VPD_REFERENCE_DIR.glob("era5land_daily_*.nc"))
    by_year = {}
    for f in files:
        m = re.match(r"era5land_daily_(\d{4})_(\d{2})\.nc", f.name)
        if m:
            by_year.setdefault(int(m.group(1)), []).append(f)
    years = sorted(y for y, fs in by_year.items() if len(fs) == 12)   # complete years only
    if a.years:
        years = [y for y in years if a.years[0] <= y <= a.years[1]]
    if not years:
        raise SystemExit(f"No complete reference years in {C.VPD_REFERENCE_DIR}")
    print(f"Reference: ERA5-Land daily, complete years {years[0]}-{years[-1]} ({len(years)} years)")

    ds = xr.concat([xr.open_dataset(f).load() for y in years for f in sorted(by_year[y])], dim="date")
    vpd = (indices.sat_vp_pa(ds["tmax"]) - indices.sat_vp_pa(ds["td_mean"])).clip(min=0)
    if C.VPD_MONTHS:
        vpd = vpd.sel(date=vpd["date"].dt.month.isin(C.VPD_MONTHS))
    p_lo, p_hi = C.VPD_PERCENTILES

    if C.VPD_SCOPE == "scotland":
        import maps
        mask = maps.scotland_mask(ds.latitude.values, ds.longitude.values)
        v = vpd.values if mask is None else vpd.values[:, mask]
        lo_v, hi_v = np.nanpercentile(v, [p_lo, p_hi])
        lo = xr.full_like(vpd.isel(date=0), lo_v)
        hi = xr.full_like(vpd.isel(date=0), hi_v)
    else:
        lo = vpd.quantile(p_lo / 100, dim="date", skipna=True).drop_vars("quantile")
        hi = vpd.quantile(p_hi / 100, dim="date", skipna=True).drop_vars("quantile")
        # far-offshore cells have no ERA5-Land data: give them the Scotland-wide median
        lo = lo.fillna(float(lo.median()))
        hi = hi.fillna(float(hi.median()))

    hi = xr.where(hi - lo < 50, lo + 50, hi)   # keep the ramp from collapsing
    # put onto the forecast grid if the reference grid differs
    lats, lons = W.target_grid()
    lo = lo.interp(latitude=lats, longitude=lons, method="nearest", kwargs={"fill_value": "extrapolate"})
    hi = hi.interp(latitude=lats, longitude=lons, method="nearest", kwargs={"fill_value": "extrapolate"})

    out = xr.Dataset({"vpd_low": lo.astype("float32"), "vpd_high": hi.astype("float32")})
    out["vpd_low"].attrs.update(units="Pa", long_name=f"P{p_lo} of daily max VPD")
    out["vpd_high"].attrs.update(units="Pa", long_name=f"P{p_hi} of daily max VPD")
    out.attrs.update(p_low=p_lo, p_high=p_hi, scope=C.VPD_SCOPE,
                     months=str(C.VPD_MONTHS or "all"),
                     reference=f"ERA5-Land {years[0]}-{years[-1]}",
                     vpd_definition="es(Tmax) - ea(mean dewpoint), Pa",
                     created=datetime.now(timezone.utc).isoformat())
    C.VPD_CLIM_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(C.VPD_CLIM_FILE)

    try:
        import maps
        mask = maps.scotland_mask(lats, lons)
    except Exception:  # noqa: BLE001
        mask = None
    def stats(da):
        v = da.values if mask is None else da.values[mask]
        return f"median {np.nanmedian(v):.0f} Pa (range {np.nanmin(v):.0f}-{np.nanmax(v):.0f})"
    print(f"  P{p_lo} (brake starts): {stats(out.vpd_low)}")
    print(f"  P{p_hi} (brake full):   {stats(out.vpd_high)}")
    print(f"✓ Saved {C.VPD_CLIM_FILE}")


if __name__ == "__main__":
    main()
