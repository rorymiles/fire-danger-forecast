"""
Map products for the Scotland fire danger forecast ("met-service sheet" style).

  plot_day(...)               one page per forecast day: FFMC, ISI and GSI side by side
  plot_overview(...)          all forecast days on one page: FFMC, ISI and GSI rows
  plot_effis_comparison(...)  calculated FFMC vs EFFIS FFMC and their difference

Geography comes from Natural Earth 10 m "admin_0_map_units" (via cartopy's
downloader, cached after the first run). The gridded data are clipped to the
Scotland outline, so cells never spill into the sea. If the download is not
available the maps fall back to a cell mask without coastlines.

Shared building blocks (new_axes, draw_field, draw_towns, ...) are also used by
hindcast/run_hindcast.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath
import xarray as xr

import config as C

plt.rcParams.update({
    "font.family": ["Liberation Sans", "DejaVu Sans"],   # Liberation Sans (open, SIL OFL); DejaVu Sans if it is not installed
    "font.size": 9,
    "axes.linewidth": 0.6,
})

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
NAVY = "#4a4f55"     # header band, panel titles (charcoal grey)
INK = "#222222"      # text
MUTED = "#666666"    # secondary text
SEA = "#e6edf2"
LAND_OTHER = "#f7f7f5"
COAST = "#4a4a4a"
FRAME = "#9aa5ad"

FFMC_EDGES = [e for e, _ in C.FFMC_CLASSES] + [101.0]
FFMC_LABELS = [l for _, l in C.FFMC_CLASSES]
FFMC_CMAP = ListedColormap(C.FFMC_CLASS_COLOURS)
FFMC_NORM = BoundaryNorm(FFMC_EDGES, FFMC_CMAP.N)

ISI_EDGES = [e for e, _ in C.ISI_CLASSES] + [100.0]
ISI_LABELS = [l for _, l in C.ISI_CLASSES]
ISI_CMAP = ListedColormap(C.ISI_CLASS_COLOURS)
ISI_NORM = BoundaryNorm(ISI_EDGES, ISI_CMAP.N)

DMC_EDGES = [e for e, _ in C.DMC_CLASSES] + [10000.0]
DMC_LABELS = [l for _, l in C.DMC_CLASSES]
DMC_CMAP = ListedColormap(C.DMC_CLASS_COLOURS)
DMC_NORM = BoundaryNorm(DMC_EDGES, DMC_CMAP.N)

DC_EDGES = [e for e, _ in C.DC_CLASSES] + [10000.0]
DC_LABELS = [l for _, l in C.DC_CLASSES]
DC_CMAP = ListedColormap(C.DC_CLASS_COLOURS)
DC_NORM = BoundaryNorm(DC_EDGES, DC_CMAP.N)

GSI_EDGES = [e for e, _ in C.GSI_CLASSES] + [1.0001]
GSI_LABELS = [l for _, l in C.GSI_CLASSES]
GSI_CMAP = ListedColormap(C.GSI_CLASS_COLOURS)
GSI_NORM = BoundaryNorm(GSI_EDGES, GSI_CMAP.N)

IGSI_EDGES = [e for e, _ in C.IGSI_CLASSES] + [1.0001]
IGSI_LABELS = [l for _, l in C.IGSI_CLASSES]
IGSI_CMAP = ListedColormap(C.IGSI_CLASS_COLOURS)
IGSI_NORM = BoundaryNorm(IGSI_EDGES, IGSI_CMAP.N)

# Map frame (lon_min, lon_max, lat_min, lat_max): mainland, Western Isles,
# Orkney and Shetland in their true positions
EXTENT = (-8.0, -0.45, 54.55, 61.0)
ASPECT = 1 / np.cos(np.deg2rad(57.8))

TOWNS = [("Lerwick", 60.155, -1.145), ("Kirkwall", 58.98, -2.96), ("Stornoway", 58.21, -6.39),
         ("Ullapool", 57.90, -5.16), ("Inverness", 57.48, -4.22), ("Aberdeen", 57.15, -2.09),
         ("Aviemore", 57.19, -3.83), ("Fort William", 56.82, -5.11), ("Perth", 56.40, -3.43),
         ("Glasgow", 55.86, -4.25), ("Edinburgh", 55.95, -3.19), ("Dumfries", 55.07, -3.61)]
TOWNS_SMALL = ["Inverness", "Aberdeen", "Edinburgh"]

CREDIT = ("Data: ECMWF IFS 00 UTC open data (CC BY 4.0); ERA5-Land, Copernicus Climate Change Service. "
          "FFMC and ISI at 12 UTC (Van Wagner 1987); GSI 28-day mean and daily iGSI (NFDRS v4, Scottish VPD brake; GSI/iGSI flags "
          "calibrated on summer fires only). Prototype – not for operational use. SFDRS v" + C.VERSION + ".")


# ===========================================================================
# Geography (Natural Earth, cached)
# ===========================================================================
_GEO = None


def _geom_to_path(geom) -> MPath:
    verts, codes = [], []
    for g in getattr(geom, "geoms", [geom]):
        if g.geom_type != "Polygon":
            continue
        for ring in [g.exterior] + list(g.interiors):
            xy = np.asarray(ring.coords)[:, :2]
            verts += xy.tolist()
            codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY]
    return MPath(verts, codes)


def geography():
    """{'scotland': Path, 'scotland_geom': shapely, 'others': [Path]} or None."""
    global _GEO
    if _GEO is not None:
        return _GEO or None
    try:
        import cartopy.io.shapereader as shpreader
        from shapely.geometry import box
        shp = shpreader.natural_earth(resolution="10m", category="cultural", name="admin_0_map_units")
        frame = box(EXTENT[0] - 3, EXTENT[2] - 3, EXTENT[1] + 3, EXTENT[3] + 3)
        scot, others = None, []
        for r in shpreader.Reader(shp).records():
            g = r.geometry
            if g is None or not g.intersects(frame):
                continue
            g = g.intersection(frame)
            if r.attributes.get("GEOUNIT") == "Scotland" or r.attributes.get("NAME") == "Scotland":
                scot = g
            else:
                others.append(_geom_to_path(g))
        if scot is None:
            raise RuntimeError("Scotland not found in Natural Earth map units")
        _GEO = {"scotland": _geom_to_path(scot), "scotland_geom": scot, "others": others}
    except Exception as e:  # noqa: BLE001
        print(f"  ⚠ Coastlines unavailable ({str(e)[:80]}); maps drawn without them")
        _GEO = {}
    return _GEO or None


# ===========================================================================
# Scotland cell mask (for statistics and the gridded output)
# ===========================================================================
_MASK_CACHE = C.CACHE_DIR / "scotland_mask.npy"


def scotland_mask(lats, lons) -> np.ndarray | None:
    """Boolean (lat, lon) mask of cells whose centre is in / near Scotland."""
    if _MASK_CACHE.exists():
        m = np.load(_MASK_CACHE)
        if m.shape == (len(lats), len(lons)):
            return m
    geo = geography()
    if geo is None:
        print("  ⚠ Scotland mask unavailable; statistics use the whole box")
        return None
    import shapely
    poly = geo["scotland_geom"].buffer(0.6 * C.GRID_RES)  # keep coastal/island cells
    LON, LAT = np.meshgrid(lons, lats)
    m = shapely.contains_xy(poly, LON, LAT)
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(_MASK_CACHE, m)
    return m


def apply_mask(da: xr.DataArray, mask) -> xr.DataArray:
    if mask is None:
        return da
    return da.where(xr.DataArray(mask, dims=("latitude", "longitude"),
                                 coords={"latitude": da.latitude, "longitude": da.longitude}))


# ===========================================================================
# Building blocks
# ===========================================================================
def new_axes(fig, rect, extent=EXTENT):
    """Plain lon/lat axes with a fixed aspect, sea background and other land drawn."""
    ax = fig.add_axes(rect)
    ax.set_facecolor(SEA)
    geo = geography()
    if geo:
        for p in geo["others"]:
            ax.add_patch(PathPatch(p, fc=LAND_OTHER, ec=COAST, lw=0.3, zorder=1))
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect(ASPECT)
    ax.set_anchor("C")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(FRAME)
    return ax


def draw_field(ax, da: xr.DataArray, cmap, norm, alpha=0.95, outline=True):
    """Draw a gridded field clipped to the Scotland outline."""
    geo = geography()
    vals = da.values
    if not geo:
        mask = scotland_mask(da.latitude.values, da.longitude.values)
        if mask is not None:
            vals = np.where(mask, vals, np.nan)
    m = ax.pcolormesh(da.longitude.values, da.latitude.values, vals, cmap=cmap, norm=norm,
                      shading="nearest", alpha=alpha, zorder=2)
    if geo:
        clip = PathPatch(geo["scotland"], transform=ax.transData, fc="none", ec="none")
        ax.add_patch(clip)
        m.set_clip_path(clip)
        if outline:
            ax.add_patch(PathPatch(geo["scotland"], fc="none", ec=COAST, lw=0.35, zorder=3))
    return m


def draw_contour(ax, da, level, **kw):
    v = da.values
    if not np.isfinite(v).any() or np.nanmax(v) < level or np.nanmin(v) > level:
        return
    cs = ax.contour(da.longitude.values, da.latitude.values, v, levels=[level], zorder=4, **kw)
    geo = geography()
    if geo:
        clip = PathPatch(geo["scotland"], transform=ax.transData, fc="none", ec="none")
        ax.add_patch(clip)
        cs.set_clip_path(clip)


def draw_towns(ax, names=None, fontsize=6.5, extent=EXTENT):
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    for name, la, lo in TOWNS:
        if names is not None and name not in names:
            continue
        if not (extent[2] < la < extent[3] and extent[0] < lo < extent[1]):
            continue
        ax.plot(lo, la, "o", ms=2.2 if fontsize > 6 else 1.6, color=INK, zorder=6)
        ax.text(lo + 0.08, la + 0.04, name, fontsize=fontsize, color=INK, zorder=6, path_effects=halo)


def draw_points(ax, points, size=12):
    """Mark locations (e.g. fires) with a star. points: [(name, lat, lon), ...]"""
    for _, la, lo in points:
        ax.plot(lo, la, marker="*", ms=size, color="white", mec=INK, mew=1.1, zorder=8)


def panel_title(ax, text, size=9.5):
    ax.set_title(text, fontsize=size, loc="left", color=NAVY, fontweight="bold", pad=4)


def header(fig, title, right="", height=0.06):
    fig.add_artist(Rectangle((0, 1 - height), 1, height, transform=fig.transFigure, fc=NAVY, ec="none"))
    fig.text(0.015, 1 - height / 2, title, color="white", fontsize=13, fontweight="bold", va="center")
    if right:
        fig.text(0.985, 1 - height / 2, right, color="white", fontsize=9.5, va="center", ha="right")


def footer(fig, text=CREDIT, y=0.012, width=190):
    import textwrap
    fig.text(0.015, y, "\n".join(textwrap.wrap(text, width)), fontsize=6.5, color=MUTED, va="bottom",
             linespacing=1.35)


def class_legend(fig, x, y, kind, title=None, fontsize=8, ncol=None):
    if kind == "ffmc":
        cols, labels = C.FFMC_CLASS_COLOURS, FFMC_LABELS
        edges = [f"{e:g}" for e in FFMC_EDGES[1:-1]]
        title = title or f"FFMC classes (edges {' · '.join(edges)})"
    elif kind == "isi":
        cols, labels = C.ISI_CLASS_COLOURS, ISI_LABELS
        edges = [f"{e:g}" for e in ISI_EDGES[1:-1]]
        title = title or f"ISI classes (edges {' · '.join(edges)})"
    elif kind == "dmc":
        cols, labels = C.DMC_CLASS_COLOURS, DMC_LABELS
        edges = [f"{e:g}" for e in DMC_EDGES[1:-1]]
        title = title or f"DMC classes, draft (edges {' · '.join(edges)})"
    elif kind == "dc":
        cols, labels = C.DC_CLASS_COLOURS, DC_LABELS
        edges = [f"{e:g}" for e in DC_EDGES[1:-1]]
        title = title or f"DC classes, draft (edges {' · '.join(edges)})"
    elif kind == "igsi":
        cols, labels = C.IGSI_CLASS_COLOURS, IGSI_LABELS
        title = title or f"iGSI, daily (calibrated flags: = 0, ≤ {C.IGSI_FLAGS[0]:g}; summer)"
    else:
        cols, labels = C.GSI_CLASS_COLOURS, GSI_LABELS
        title = title or f"GSI, 28-day mean (calibrated flags: ≤ {C.GSI_FLAGS[0]:g}, ≤ {C.GSI_FLAGS[1]:g}; summer)"
    h = [Rectangle((0, 0), 1, 1, fc=c, ec="#777777", lw=0.4) for c in cols]
    fig.legend(h, labels, loc="lower left", bbox_to_anchor=(x, y), ncol=ncol or len(cols), frameon=False,
               fontsize=fontsize, handlelength=1.3, columnspacing=1.2, title=title,
               title_fontsize=fontsize - 0.5, alignment="left")


def _fmt_day(ts):
    return pd.Timestamp(ts).strftime("%A %-d %B %Y")


def _summary_line(ffmc, gsi, isi, mask, dmc=None, dc=None):
    f = apply_mask(ffmc, mask).values
    g = apply_mask(gsi, mask).values
    s = apply_mask(isi, mask).values
    f, g, s = f[np.isfinite(f)], g[np.isfinite(g)], s[np.isfinite(s)]
    if not f.size:
        return ""
    hi, vhi = C.FFMC_THRESHOLDS
    ihi, ivhi = C.ISI_THRESHOLDS
    extra = ""
    for nm, da, thr in (("DMC", dmc, C.DMC_THRESHOLDS), ("DC", dc, C.DC_THRESHOLDS)):
        if da is not None:
            v = apply_mask(da, mask).values
            v = v[np.isfinite(v)]
            if v.size:
                extra += f" · {nm} ≥{thr[0]:g} in {100*np.mean(v >= thr[0]):.0f}%, highest {nm} {v.max():.0f}"
    return (f"Scotland: FFMC ≥{hi:g} in {100*np.mean(f >= hi):.0f}% of the area, ≥{vhi:g} in "
            f"{100*np.mean(f >= vhi):.0f}% · highest FFMC {f.max():.0f} · ISI ≥{ihi:g} in "
            f"{100*np.mean(s >= ihi):.0f}%, ≥{ivhi:g} in {100*np.mean(s >= ivhi):.0f}% · highest ISI {s.max():.1f} · "
            f"GSI ≥{C.GSI_GREENUP:g} in {100*np.mean(g >= C.GSI_GREENUP):.0f}% of the area" + extra)


# ===========================================================================
# Products
# ===========================================================================
def plot_day(ffmc: xr.DataArray, gsi: xr.DataArray, isi: xr.DataArray, valid, run, lead: int, source: str,
             out_path, mask=None, points=None, dmc=None, dc=None):
    five = dmc is not None and dc is not None
    fig = plt.figure(figsize=(21.5, 8.6) if five else (13.4, 8.9), facecolor="white")
    header(fig, "Scotland Fire Danger Forecast",
           f"Valid {_fmt_day(valid)}  ·  Day {lead}  ·  Issued {pd.Timestamp(run):%-d %b %Y} 00 UTC", height=0.06)
    top, h, w, xs = 0.915, 0.745, 0.325, [0.008, 0.337, 0.666]
    panels = [(ffmc, FFMC_CMAP, FFMC_NORM, "Ignition potential — Fine Fuel Moisture Code"),
              (isi, ISI_CMAP, ISI_NORM, "Fire spread — Initial Spread Index"),
              (gsi, GSI_CMAP, GSI_NORM, "Live fuel — Growing Season Index")]
    kinds = ["ffmc", "isi", "gsi"]
    if five:    # FFMC | ISI | DMC | DC | GSI
        w, xs = 0.194, [0.006, 0.2, 0.394, 0.588, 0.782]
        panels = [panels[0], panels[1],
                  (dmc, DMC_CMAP, DMC_NORM, "Duff layer — Duff Moisture Code"),
                  (dc, DC_CMAP, DC_NORM, "Drought — Drought Code"), panels[2]]
        kinds = ["ffmc", "isi", "dmc", "dc", "gsi"]
    for x, (da, cm, nm, title) in zip(xs, panels):
        ax = new_axes(fig, [x, top - h, w, h])
        draw_field(ax, da, cm, nm)
        draw_towns(ax)
        if points:
            draw_points(ax, points)
        panel_title(ax, title, size=8.8 if five else 9.5)
    if five:
        for x, k in zip(xs, kinds):
            class_legend(fig, x + 0.004, 0.065, k, fontsize=7.2, ncol=3)
    else:
        class_legend(fig, 0.02, 0.07, "ffmc")
        class_legend(fig, 0.35, 0.07, "isi")
        class_legend(fig, 0.68, 0.07, "gsi")
    line = _summary_line(ffmc, gsi, isi, mask, dmc, dc)
    if line:
        fig.text(0.015, 0.052, line, fontsize=7.5, color=INK, va="bottom")
    footer(fig, CREDIT + (f" Weather for this day: {source}." if source else ""), width=200)
    fig.savefig(out_path, dpi=190, facecolor="white")
    plt.close(fig)


_IDX_STYLE = {"FFMC": (FFMC_CMAP, FFMC_NORM, "Ignition: Fine Fuel Moisture Code"),
              "ISI": (ISI_CMAP, ISI_NORM, "Spread: Initial Spread Index"),
              "DMC": (DMC_CMAP, DMC_NORM, "Duff: Duff Moisture Code"),
              "DC": (DC_CMAP, DC_NORM, "Drought: Drought Code"),
              "GSI": (GSI_CMAP, GSI_NORM, "Live fuel: GSI (28-day mean)"),
              "iGSI": (IGSI_CMAP, IGSI_NORM, "Live fuel: iGSI (daily)")}


def plot_day_sources(sources: dict, valid, run, lead: int, out_path, points=None, notes="", weather=""):
    """One sheet per forecast day laid out like the layer grid of the interactive page: one ROW per source
    (ECMWF / UKV / EFFIS ...), one COLUMN per index (FFMC | ISI | DMC | DC | GSI). `sources` is an ordered
    {row label: {index: DataArray(latitude, longitude)}}; a source without an index (EFFIS has no GSI) leaves that cell empty."""
    cols = [v for v in ("FFMC", "ISI", "DMC", "DC", "GSI", "iGSI") if any(v in d for d in sources.values())]
    nr, nc = len(sources), len(cols)
    pw, ph, lab, gx, gy = 3.9, 5.15, 0.55, 0.08, 0.42
    head, legend_h, foot = 0.6, 1.0, 0.5
    W_in = lab + nc * (pw + gx) + 0.1
    H_in = head + nr * (ph + gy) + legend_h + foot
    fig = plt.figure(figsize=(W_in, H_in), facecolor="white")
    header(fig, "Scotland Fire Danger Forecast",
           f"Valid {_fmt_day(valid)}  ·  Day {lead}  ·  Issued {pd.Timestamp(run):%-d %b %Y} 00 UTC", height=head / H_in)
    for r, (label, fields) in enumerate(sources.items()):
        y0 = (foot + legend_h + (nr - 1 - r) * (ph + gy)) / H_in
        fig.text(0.28 / W_in, y0 + ph / H_in / 2, label, rotation=90, fontsize=10.5, fontweight="bold", color=NAVY,
                 ha="center", va="center", linespacing=1.3)
        for c, v in enumerate(cols):
            if v not in fields:
                continue
            cm, nm, title = _IDX_STYLE[v]
            ax = new_axes(fig, [(lab + c * (pw + gx)) / W_in, y0, pw / W_in, ph / H_in])
            draw_field(ax, fields[v], cm, nm)
            draw_towns(ax, names=TOWNS_SMALL, fontsize=5.4)
            if points:
                draw_points(ax, points, size=9)
            if r == 0:
                panel_title(ax, title, size=8.6)
    for c, v in enumerate(cols):
        class_legend(fig, (lab + c * (pw + gx)) / W_in, 0.52 / H_in, v.lower(), fontsize=7, ncol=3)
    if notes:
        fig.text(0.015, 0.33 / H_in, notes, fontsize=7.2, color=INK, va="bottom")
    footer(fig, CREDIT + (f" {weather}" if weather else ""), y=0.01, width=int(W_in * 14))
    fig.savefig(out_path, dpi=110, facecolor="white")
    plt.close(fig)


def plot_overview(ffmc: xr.DataArray, gsi: xr.DataArray, isi: xr.DataArray, run, out_path, points=None, dmc=None, dc=None):
    """All forecast days on one sheet: FFMC row on top, then ISI, (DMC, DC,) then GSI."""
    five = dmc is not None and dc is not None
    days = ffmc.sizes["date"]
    fig_w = 1.95 * days + 0.9
    fig = plt.figure(figsize=(fig_w, 20.0 if five else 12.4), facecolor="white")
    header(fig, f"Scotland Fire Danger Forecast: {days} day outlook",
           f"Issued {pd.Timestamp(run):%-d %b %Y} 00 UTC", height=0.045 * (12.4 / 20.0 if five else 1))
    left, right, gap = 0.6 / fig_w, 0.005, 0.004
    w = (1 - left - right - gap * (days - 1)) / days
    h = 0.255
    rows = [(0.675, ffmc, FFMC_CMAP, FFMC_NORM, "FFMC"), (0.385, isi, ISI_CMAP, ISI_NORM, "ISI"),
            (0.095, gsi, GSI_CMAP, GSI_NORM, "GSI")]
    if five:     # five rows, FFMC | ISI | DMC | DC | GSI from the top, each about the same size as before
        h = 0.155
        ys = [0.795, 0.625, 0.455, 0.285, 0.115]
        rows = [(ys[0], ffmc, FFMC_CMAP, FFMC_NORM, "FFMC"), (ys[1], isi, ISI_CMAP, ISI_NORM, "ISI"),
                (ys[2], dmc, DMC_CMAP, DMC_NORM, "DMC"), (ys[3], dc, DC_CMAP, DC_NORM, "DC"),
                (ys[4], gsi, GSI_CMAP, GSI_NORM, "GSI")]
    for y0, da, cm, nm, lab in rows:
        fig.text(left - 0.12 / fig_w * 2, y0 + h / 2, lab, rotation=90, fontsize=10, fontweight="bold",
                 color=NAVY, va="center", ha="center")
        for i in range(days):
            ax = new_axes(fig, [left + i * (w + gap), y0, w, h])
            draw_field(ax, da.isel(date=i), cm, nm)
            draw_towns(ax, names=TOWNS_SMALL, fontsize=5.2)
            if points:
                draw_points(ax, points, size=7)
            if lab == "FFMC":
                d = pd.Timestamp(da.date.values[i])
                ax.set_title(f"{d:%a %-d %b}", fontsize=9, color=NAVY, fontweight="bold", pad=3)
    if five:
        for x, k in zip((left, left + 0.19, left + 0.38, left + 0.57, left + 0.76), ("ffmc", "isi", "dmc", "dc", "gsi")):
            class_legend(fig, x, 0.035, k, fontsize=6.0, ncol=2)
    else:
        class_legend(fig, left, 0.03, "ffmc", fontsize=7.5)
        class_legend(fig, 0.37, 0.03, "isi", fontsize=7.5)
        class_legend(fig, 0.68, 0.03, "gsi", fontsize=7.5)
    footer(fig, y=0.006)
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_effis_comparison(ours: xr.DataArray, effis: xr.DataArray, valid, lead: int, out_path,
                          mask=None):
    diff = ours - effis
    fig = plt.figure(figsize=(13, 7.6), facecolor="white")
    header(fig, "FFMC check against EFFIS", f"Valid {_fmt_day(valid)}  ·  Day {lead}", height=0.07)
    top, h = 0.86, 0.74
    xs = [0.008, 0.338, 0.668]
    a1 = new_axes(fig, [xs[0], top - h, 0.322, h])
    draw_field(a1, ours, FFMC_CMAP, FFMC_NORM)
    panel_title(a1, "This forecast")
    a2 = new_axes(fig, [xs[1], top - h, 0.322, h])
    draw_field(a2, effis, FFMC_CMAP, FFMC_NORM)
    panel_title(a2, "EFFIS (ecmwf.ffmc)")
    a3 = new_axes(fig, [xs[2], top - h, 0.322, h])
    steps = [-15, -10, -5, -2, 2, 5, 10, 15]
    dcols = ["#2166ac", "#67a9cf", "#d1e5f0", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"]
    dn = BoundaryNorm([-100] + steps[1:-1] + [100], len(dcols))
    draw_field(a3, diff, ListedColormap(dcols), dn, alpha=1.0)
    panel_title(a3, "Difference (this forecast − EFFIS)")
    class_legend(fig, 0.02, 0.04, "ffmc")
    hd = [Rectangle((0, 0), 1, 1, fc=c, ec="#777777", lw=0.4) for c in dcols]
    fig.legend(hd, ["< −10", "−10 to −5", "−5 to −2", "±2", "2 to 5", "5 to 10", "> 10"], loc="lower left",
               bbox_to_anchor=(0.668, 0.04), ncol=7, frameon=False, fontsize=7.5, handlelength=1.2,
               columnspacing=0.9, title="FFMC difference", title_fontsize=7.5, alignment="left")
    v = apply_mask(diff, mask).values
    v = v[np.isfinite(v)]
    if v.size:
        fig.text(0.015, 0.032, f"Across Scotland: mean difference {round(float(v.mean()), 1) + 0.0:+.1f}, mean absolute difference "
                 f"{np.abs(v).mean():.1f}, {100*np.mean(np.abs(v) <= 5):.0f}% of the area within ±5.",
                 fontsize=7.5, color=INK, va="bottom")
    footer(fig, "EFFIS FFMC: European Forest Fire Information System (Copernicus EMS), averaged to the forecast grid. "
                "This forecast: ECMWF IFS open data (CC BY 4.0), ERA5-Land. Prototype – not for operational use.")
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
