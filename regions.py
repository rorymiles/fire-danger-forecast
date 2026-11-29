"""
Regional day-by-day table: one coloured cell per area and day, for FFMC, ISI and GSI.

The areas are PLACEHOLDERS (not official SFRS / Scottish Wildfire Forum warning areas). Each land cell is
given to the nearest "seed" point below, so the areas always cover Scotland with no gaps or overlaps.
To change the areas, edit REGION_SEEDS (several seeds may share one name) - nothing else needs touching.

Each table cell shows one number for the area and day, coloured by the usual class bands:
  FFMC and ISI: the 90th percentile of the grid cells in the area (the high end, ignoring a lone odd cell)
  GSI:          the 10th percentile (the drier, less green end)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import config as C
import maps

# (area name, latitude, longitude). Several seeds can share a name. Order = order in the table.
REGION_SEEDS = [
    ("Orkney & Shetland", 60.3, -1.3), ("Orkney & Shetland", 59.0, -3.1),
    ("Outer Hebrides", 57.7, -7.0),
    ("North Highlands", 58.1, -4.6),
    ("West Highlands & Skye", 57.2, -5.5),
    ("Central Highlands & Cairngorms", 56.95, -4.1), ("Central Highlands & Cairngorms", 57.45, -4.2),
    ("Moray & Aberdeenshire", 57.35, -2.8),
    ("Tayside & Angus", 56.55, -3.2),
    ("Argyll & Inner Hebrides", 56.1, -5.6),
    ("Central Belt & Fife", 56.0, -3.7),
    ("South West", 55.0, -4.5),
    ("Borders", 55.55, -2.8),
]
ALL_NAME = "Scotland (whole)"
PCT_HIGH, PCT_LOW = 90, 10


def region_names():
    out = []
    for n, _, _ in REGION_SEEDS:
        if n not in out:
            out.append(n)
    return out


def assign(lats, lons, mask):
    """Integer area index per cell (-1 = not Scotland). Nearest seed, longitude scaled by cos(latitude)."""
    names = region_names()
    LON, LAT = np.meshgrid(lons, lats)
    cosl = np.cos(np.radians(57.8))
    best = np.full(LAT.shape, np.inf)
    idx = np.full(LAT.shape, -1, dtype=int)
    for n, la, lo in REGION_SEEDS:
        d = np.hypot(LAT - la, (LON - lo) * cosl)
        better = d < best
        best = np.where(better, d, best)
        idx = np.where(better, names.index(n), idx)
    if mask is not None:
        idx = np.where(mask, idx, -1)
    return idx


def _class_index(v, classes):
    edges = [e for e, _ in classes]
    return int(np.searchsorted(edges, v, side="right") - 1)


def _text_colour(hex_):
    r, g, b = (int(hex_[i:i + 2], 16) for i in (1, 3, 5))
    return "#222222" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "#ffffff"


def regional_stats(da, labels, pct):
    """{area name: [value per date]} plus the whole-Scotland row, using the given percentile."""
    names = region_names()
    arr = da.values                                   # (date, lat, lon)
    out = {}
    for k, n in enumerate([ALL_NAME] + names):
        sel = (labels >= 0) if k == 0 else (labels == names.index(n))
        vals = []
        for d in range(arr.shape[0]):
            v = arr[d][sel]
            v = v[np.isfinite(v)]
            vals.append(float(np.percentile(v, pct)) if v.size else np.nan)
        out[n] = vals
    return out


def plot_regional(ffmc, isi, gsi, run, out_path, mask=None, days=None, dmc=None, dc=None, title=None):
    days = days or getattr(C, "REGIONAL_DAYS", 5)
    dates = [pd.Timestamp(d) for d in ffmc.date.values if pd.Timestamp(d) >= pd.Timestamp(run)][:days]
    labels = assign(ffmc.latitude.values, ffmc.longitude.values, mask)
    names = [ALL_NAME] + region_names()
    blocks = [
        ("FFMC – ignition potential", ffmc, C.FFMC_CLASSES, C.FFMC_CLASS_COLOURS, PCT_HIGH, "{:.1f}", "ffmc"),
        ("ISI – fire spread", isi, C.ISI_CLASSES, C.ISI_CLASS_COLOURS, PCT_HIGH, "{:.1f}", "isi"),
    ]
    if gsi is not None:                         # EFFIS has no GSI
        blocks.append(("GSI – live fuel", gsi, C.GSI_CLASSES, C.GSI_CLASS_COLOURS, PCT_LOW, "{:.2f}", "gsi"))
    if dmc is not None and dc is not None:      # FFMC | ISI | DMC | DC | GSI
        blocks.insert(2, ("DMC – duff", dmc, C.DMC_CLASSES, C.DMC_CLASS_COLOURS, PCT_HIGH, "{:.0f}", "dmc"))
        blocks.insert(3, ("DC – drought", dc, C.DC_CLASSES, C.DC_CLASS_COLOURS, PCT_HIGH, "{:.0f}", "dc"))
    nd, nr = len(dates), len(names)
    label_w, cell_w, gap = 3.6, 0.92, 0.55
    panel_w = nd * cell_w
    total_w = label_w + len(blocks) * panel_w + (len(blocks) - 1) * gap
    top_pad, row_h = 2.1, 1.0

    fig_w = 4.6 + len(blocks) * nd * 0.95
    fig_h = 1.9 + 0.44 * (nr + 2.2)
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    maps.header(fig, title or f"Scotland Fire Danger Forecast: {nd} day regional outlook",
                f"Issued {pd.Timestamp(run):%-d %b %Y} 00 UTC", height=0.06 * 7.5 / fig_h * 1.0)
    ax_rect = [0.012, 0.16, 0.976, 0.75]
    ax = fig.add_axes(ax_rect)
    ax.set_xlim(0, total_w)
    ax.set_ylim(nr + top_pad, 0)
    ax.axis("off")

    xs = []
    for b, (title, da, classes, cols, pct, fmt, kind) in enumerate(blocks):
        x0 = label_w + b * (panel_w + gap)
        xs.append(x0)
        da = da.sel(date=dates)
        stats = regional_stats(da, labels, pct)
        ax.text(x0, 0.35, title, fontsize=10.5, fontweight="bold", color=maps.NAVY, va="center")
        for d, dt in enumerate(dates):
            ax.text(x0 + (d + 0.5) * cell_w, 1.35, f"{dt:%a}\n{dt:%-d %b}", fontsize=7.6, color=maps.MUTED,
                    ha="center", va="center", linespacing=1.15)
        for r, n in enumerate(names):
            y = top_pad + r * row_h
            for d in range(nd):
                v = stats[n][d]
                if not np.isfinite(v):
                    col, txt = "#eeeeee", "–"
                else:
                    col, txt = cols[max(0, _class_index(v, classes))], fmt.format(v)
                ax.add_patch(Rectangle((x0 + d * cell_w, y), cell_w, row_h, fc=col, ec="white", lw=1.6))
                ax.text(x0 + (d + 0.5) * cell_w, y + row_h / 2, txt, fontsize=8, ha="center", va="center",
                        color=_text_colour(col) if np.isfinite(v) else "#777777")
    for r, n in enumerate(names):
        ax.text(0.1, top_pad + r * row_h + row_h / 2, n, fontsize=8.6, va="center",
                fontweight="bold" if r == 0 else "normal", color=maps.INK)
    ax.plot([0.1, total_w], [top_pad - 0.08 + row_h, top_pad - 0.08 + row_h], color="white", lw=0)  # spacer
    # a thin rule under the whole-Scotland row
    for x0 in xs:
        ax.plot([x0, x0 + panel_w], [top_pad + row_h + 0.04] * 2, color="#777777", lw=0.8)

    # class legends under each block
    for b, blk in enumerate(blocks):
        fx = ax_rect[0] + ax_rect[2] * xs[b] / total_w
        maps.class_legend(fig, fx, 0.085, blk[-1], fontsize=7.4 if len(blocks) == 3 else 6.4, ncol=None if len(blocks) == 3 else 3)
    note = (f"Each cell shows one value for the area and day, coloured by class: the {PCT_HIGH}th percentile of the "
            f"~9 km grid cells in the area for FFMC, ISI, DMC and DC, and the {PCT_LOW}th percentile for GSI. DMC and DC classes are drafts. "
            "Areas are placeholder groupings, not official SFRS / Scottish Wildfire Forum warning areas. ")
    maps.footer(fig, note + maps.CREDIT, y=0.012, width=int(fig_w * 12))
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    return out_path
