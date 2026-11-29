"""
EFFIS FFMC for comparison with our calculated FFMC.

Uses the public EFFIS/GWIS WMS (no login), requesting a float GeoTIFF of the
'ecmwf.ffmc' layer - the same request as OLD/EFFIS_ECMWF_FFMC_Download_Extract.py
but cropped to the Scotland box. For future TIME values the server returns its
forecast FFMC if it has one; otherwise we record that it was unavailable.

NOTE: the WMS is queried by the valid date only (TIME=...). `issued` only names the cache file; it does
NOT select an EFFIS forecast run. So the value is whatever EFFIS serves for that date, and is the same
whichever issue day it is compared with.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import xarray as xr

import config as C
from weather_sources import target_grid


def _bbox():
    n, w, s, e = C.AREA
    pad = C.GRID_RES / 2
    return (w - pad, s - pad, e + pad, n + pad)


def fetch_effis(valid: date, issued: date, index: str = "ffmc") -> xr.DataArray | None:
    """Return EFFIS FFMC (index="ffmc") or ISI (index="isi") on our forecast grid for `valid`, or None."""
    import requests
    import rasterio

    C.EFFIS_CACHE.mkdir(parents=True, exist_ok=True)
    layer = {"ffmc": C.EFFIS_LAYER, "isi": getattr(C, "EFFIS_LAYER_ISI", "ecmwf.isi"),
             "dmc": getattr(C, "EFFIS_LAYER_DMC", "ecmwf.dmc"), "dc": getattr(C, "EFFIS_LAYER_DC", "ecmwf.dc")}[index]
    path = C.EFFIS_CACHE / f"effis_{index}_issued{issued:%Y%m%d}_valid{valid:%Y%m%d}.tiff"

    if not path.exists():
        w, s, e, n = _bbox()
        params = {
            "LAYERS": layer,
            "FORMAT": "image/tiff",
            "TRANSPARENT": "true",
            "SINGLETILE": "false",
            "SERVICE": "wms",
            "VERSION": "1.1.1",
            "REQUEST": "GetMap",
            "STYLES": "",
            "SRS": "EPSG:4326",
            "BBOX": f"{w},{s},{e},{n}",
            "WIDTH": C.EFFIS_PIXELS[0],
            "HEIGHT": C.EFFIS_PIXELS[1],
            "TIME": valid.strftime("%Y-%m-%d"),
        }
        try:
            r = requests.get(C.EFFIS_WMS_URL, params=params, timeout=60)
        except Exception as ex:  # noqa: BLE001
            print(f"  EFFIS {index.upper()} {valid}: request failed ({type(ex).__name__}: {str(ex)[:90]})")
            return None
        ctype = r.headers.get("Content-Type", "")
        if r.status_code != 200 or "tiff" not in ctype.lower():
            print(f"  EFFIS {index.upper()} {valid}: not available (layer {layer}, HTTP {r.status_code}, {ctype})")
            return None
        part = path.with_name(path.name + ".part")     # write, then rename: no half files
        part.write_bytes(r.content)
        part.replace(path)

    with rasterio.open(path) as src:
        arr = src.read(1).astype(float)
        nod = src.nodata
        b = src.bounds
        h, w_ = arr.shape
    if nod is not None:
        arr[arr == nod] = np.nan
    hi = {"ffmc": 101, "isi": 150, "dmc": 600, "dc": 2000}[index]   # above this = not a value
    arr[(arr <= 0) | (arr > hi)] = np.nan  # 0 = no data / sea in EFFIS tiffs
    if np.all(np.isnan(arr)):
        print(f"  EFFIS {valid}: file contains no valid {index.upper()}")
        return None

    lats = np.linspace(b.top, b.bottom, h, endpoint=False) - (b.top - b.bottom) / h / 2
    lons = np.linspace(b.left, b.right, w_, endpoint=False) + (b.right - b.left) / w_ / 2
    da = xr.DataArray(arr, dims=("latitude", "longitude"), coords={"latitude": lats, "longitude": lons})

    # Average the EFFIS pixels that fall in each forecast grid cell
    tl, tn = target_grid()
    iy = np.rint((tl[0] - lats) / C.GRID_RES).astype(int)    # row, counted from the north
    ix = np.rint((lons - tn[0]) / C.GRID_RES).astype(int)    # column, counted from the west
    IY, IX = np.meshgrid(iy, ix, indexing="ij")
    ok = np.isfinite(arr) & (IY >= 0) & (IY < len(tl)) & (IX >= 0) & (IX < len(tn))
    tot = np.zeros((len(tl), len(tn)))
    cnt = np.zeros_like(tot)
    np.add.at(tot, (IY[ok], IX[ok]), arr[ok])
    np.add.at(cnt, (IY[ok], IX[ok]), 1)
    out = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    return xr.DataArray(out, dims=("latitude", "longitude"),
                        coords={"latitude": tl, "longitude": tn}, name=f"{index.upper()}_EFFIS")


def fetch_effis_ffmc(valid: date, issued: date) -> xr.DataArray | None:
    return fetch_effis(valid, issued, "ffmc")


def fetch_effis_isi(valid: date, issued: date) -> xr.DataArray | None:
    return fetch_effis(valid, issued, "isi")


def fetch_effis_dmc(valid: date, issued: date) -> xr.DataArray | None:
    return fetch_effis(valid, issued, "dmc")


def fetch_effis_dc(valid: date, issued: date) -> xr.DataArray | None:
    return fetch_effis(valid, issued, "dc")
