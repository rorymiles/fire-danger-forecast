"""
Cache file I/O for the forecast pipeline (and anything that reuses its caches).

Why this exists
---------------
The cache files used to be written exactly as computed: float64, uncompressed.
float32 keeps ~7 significant digits, which is far finer than ERA5/IFS precision
(an ERA5-Land temperature is good to about 0.1 degC), and zlib compression then
shrinks the files several times over (about 140 MB -> 30-40 MB per ERA5-Land month).

  save_nc(ds, path)   write float variables as float32 + zlib, safely
                      (written under '<name>.part', renamed only when complete,
                      so a killed run never leaves a half-written file that
                      later runs mistake for a finished one)
  load_nc(path)       read a cache file fully into memory and hand back float64,
                      so sums and the 60-day FFMC recursion run in double precision
                      exactly as before. The file handle is closed on return.

Only needs xarray + numpy, so tools like compact_cache.py can use it without the
rest of the pipeline.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import xarray as xr

# shuffle reorders bytes before compression, which helps float data noticeably.
NC_ENCODING = {"zlib": True, "complevel": 4, "shuffle": True, "dtype": "float32"}


def _float_vars(ds: xr.Dataset) -> list:
    return [v for v, da in ds.data_vars.items() if np.issubdtype(da.dtype, np.floating)]


def save_nc(ds: xr.Dataset, path) -> None:
    """Write `ds` to `path` as float32 + zlib, via a temporary '.part' file."""
    path = Path(path)
    part = path.with_name(path.name + ".part")
    # An explicit encoding REPLACES whatever encoding the variable carried in from the file it
    # was read from (old chunk sizes, dtype, ...), so appending days to a cached month is safe.
    enc = {v: dict(NC_ENCODING) for v in _float_vars(ds)}
    try:
        ds.to_netcdf(part, encoding=enc)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def load_nc(path) -> xr.Dataset:
    """Load a cache file into memory; float32 variables are returned as float64."""
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    try:
        import config as _C
        if getattr(_C, "LOW_MEMORY", False):
            return ds                       # low-memory mode: keep float32 (half the memory)
    except ImportError:
        pass
    f32 = {v: "float64" for v, da in ds.data_vars.items() if da.dtype == np.float32}
    return ds.astype(f32) if f32 else ds
