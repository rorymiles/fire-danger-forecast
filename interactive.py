"""
Interactive fire danger page: ONE self-contained HTML file (no internet, no server needed).

    write_interactive(ffmc, gsi, isi, run_date, out_path, points=None)

Features: pan / zoom (wheel, drag, buttons, region presets, place search), day slider + play,
layer toggle (FFMC / ISI / GSI), opacity, class boundary lines, hatching for the top two classes,
a colour-blind-safe palette option, hover / click on any cell for all three indices on every
forecast day, and "save view as PNG". The static PNG sheets stay the at-a-glance product;
this page is for experienced users who want to look closer.

Data are embedded in the file (only Scotland land cells), the outline comes from the same Natural Earth
data as the maps (cached after the first run). If that is unavailable the page still works without an outline.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import copy

import numpy as np
import pandas as pd

import config as C
import maps

# Palette: light-to-dark sequential ramps
# (orange-red-dark for danger, blue for GSI) that keep their order in colour-blind vision and greyscale.
PALETTES = {
    "safe": {"FFMC": ["#ffffb2", "#fecc5c", "#fd8d3c", "#e31a1c", "#5c0a22"],
             "ISI": ["#ffffb2", "#fecc5c", "#fd8d3c", "#e31a1c", "#5c0a22"],
             "DMC": ["#ffffb2", "#fecc5c", "#fd8d3c", "#e31a1c", "#5c0a22"],
             "DC": ["#ffffb2", "#fecc5c", "#fd8d3c", "#e31a1c", "#5c0a22"],
             "GSI": list(C.GSI_CLASS_COLOURS),       # brown = dry / stressed live fuel, green = growing
             "iGSI": list(C.IGSI_CLASS_COLOURS)},
}
REGIONS = {  # name: (lon_min, lon_max, lat_min, lat_max)
    "All Scotland": (-8.0, -0.45, 54.55, 61.0),
    "Highlands & Islands": (-7.9, -2.6, 56.3, 59.2),
    "Cairngorms": (-4.6, -2.9, 56.7, 57.6),
    "Central Belt": (-4.9, -2.6, 55.6, 56.4),
    "Southern Scotland": (-5.4, -1.9, 54.55, 55.9),
    "North-east": (-3.8, -1.6, 56.6, 57.9),
    "Orkney & Shetland": (-3.6, -0.6, 58.6, 60.95),
}


# Optional overlay lines for the page's two toggles. Put GeoJSON files (longitude / latitude, WGS84) in boundaries/ beside this
# file; a missing file just greys its toggle out. Area names come from the first property found in the tuple.
BOUNDARY_FILES = {
    "admin": ("boundaries/scotland_council_areas.geojson", ("name", "NAME", "Name", "LAD23NM", "local_authority")),
    "catch": ("boundaries/scotland_catchments.geojson", ("name", "NAME", "Name", "CATCH_NAME", "catchment")),
}
# PARKED (3 Dec 2026): catchments are off. With False the page has no Catchment checkbox and none of the catchment shapes are
# embedded (the old file had 2,000 shapes: too many, and truncated). To bring them back, make the file small (a few hundred
# shapes, see hindcast/get_sepa_catchments.py) and set this to True.
SHOW_CATCHMENTS = False
if not SHOW_CATCHMENTS:
    BOUNDARY_FILES.pop("catch")
_CATCH_LABEL = '<label class="chk"><input type="checkbox" id="bcatch"> Catchment boundaries</label>'


def _boundaries():
    """{key: {"features": [{"n": name, "r": [ring, ...]}]}} or {key: {"missing": file}} for the page's boundary toggles."""
    out = {}
    base = Path(__file__).resolve().parent
    for key, (rel, name_keys) in BOUNDARY_FILES.items():
        p = base / rel
        if not p.exists():
            out[key] = {"missing": rel}
            continue
        try:
            from shapely.geometry import shape
            gj = json.loads(p.read_text(encoding="utf-8"))
            feats = []
            for f in gj.get("features", []):
                if not f.get("geometry"):
                    continue
                g = shape(f["geometry"])
                x0, y0, x1, y1 = g.bounds
                if max(abs(x0), abs(x1)) > 180 or max(abs(y0), abs(y1)) > 90:
                    raise ValueError("coordinates are not longitude / latitude (WGS84, EPSG:4326)")
                g = g.simplify(0.003, preserve_topology=True)
                props = f.get("properties") or {}
                name = next((str(props[k]) for k in name_keys if props.get(k)), "")
                rings = []
                for poly in getattr(g, "geoms", [g]):
                    if poly.geom_type != "Polygon":
                        continue
                    for ring in [poly.exterior, *poly.interiors]:
                        rings.append([[round(x, 3), round(y, 3)] for x, y in np.asarray(ring.coords)[:, :2]])
                feats.append({"n": name, "r": rings})
            out[key] = {"features": feats}
        except Exception as e:  # noqa: BLE001
            print(f"  ⚠ Boundary file {rel} not used ({e})")
            out[key] = {"missing": rel}
    return out


def _outline():
    geo = maps.geography()
    if not geo:
        return []
    g = geo["scotland_geom"].simplify(0.004, preserve_topology=True)
    rings = []
    for p in getattr(g, "geoms", [g]):
        if p.geom_type == "Polygon":
            rings.append([[round(x, 3), round(y, 3)] for x, y in np.asarray(p.exterior.coords)[:, :2]])
    return rings


def _below(classes, thr):
    """Index of the highest class whose lower edge is below `thr` (classes 0..k are 'at or below thr')."""
    edges = [e for e, _ in classes]
    return max(i for i, e in enumerate(edges) if e < thr) if any(e < thr for e in edges) else 0


def _classes(edges, labels):
    return {"edges": [float(e) for e in edges], "labels": list(labels)}


def _pack(data):
    """Shrink the page: a layer whose cells share values (ECMWF and EFFIS are 0.1 degree blocks drawn on the 0.02 degree grid, so
    about 25 cells carry the same number) is stored once per distinct value, plus a per-cell index. The page expands it when it
    opens, so what is drawn and what the hover shows are exactly the same. Layers with mostly different values (UKV) stay as they are."""
    keys = [k for k in ["FFMC", "ISI", "DMC", "DC", "GSI", "iGSI"] + list(data.get("extra", [])) if k in data]
    pk = {}
    for k in keys:
        rows = data[k]
        if not rows or not rows[0]:
            continue
        a = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype="float64")       # days x cells
        cols = np.where(np.isnan(a), -9999.0, a).T                                                  # cells x days
        u, first, inv = np.unique(cols, axis=0, return_index=True, return_inverse=True)
        if len(u) > 0.6 * cols.shape[0]:
            continue
        sel = a[:, first]                                                                           # days x unique cells
        data[k] = sel
        iv = np.asarray(inv).ravel()
        pk[k] = {"w": 2, "b": _b64(iv.astype("<u2"))} if iv.max() < 65535 else {"w": 4, "b": _b64(iv.astype("<i4"))}
    if pk:
        data["pk"] = pk
    for k in keys:                       # every layer: whole numbers (value x scale) as base64 int16, -32768 = no data
        rows = data[k]
        if isinstance(rows, dict) or not len(rows) or not len(rows[0]):
            continue
        a = rows if isinstance(rows, np.ndarray) else np.array([[np.nan if v is None else v for v in r] for r in rows], dtype="float64")
        top = float(np.nanmax(np.abs(a))) if np.isfinite(a).any() else 0.0
        sc = next(x for x in (100, 10, 1) if top * x < 32000 or x == 1)
        q = np.where(np.isfinite(a), np.rint(a * sc), -32768).astype("<i2")
        data[k] = {"s": sc, "n": int(a.shape[1]), "b": _b64(q)}
    cl = data["cells"]                   # cell centres to 0.001 degree, as offsets from the minimum, int16
    la0, lo0 = min(c[0] for c in cl), min(c[1] for c in cl)
    q = np.array([[round((c[0] - la0) * 1000), round((c[1] - lo0) * 1000)] for c in cl]).astype("<i2")
    data["cells"] = {"la0": la0, "lo0": lo0, "b": _b64(q)}


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def write_interactive(ffmc, gsi, isi, run_date, out_path, points=None, title="Scotland Fire Danger Forecast",
                      subtitle=None, effis_ffmc=None, effis_isi=None, extra_layers=None, primary_short=None,
                      dmc=None, dc=None, effis_dmc=None, effis_dc=None, igsi=None):
    """effis_ffmc / effis_isi: optional {date: DataArray on the forecast grid} - EFFIS values shown for
    comparison and classed with the same Scottish bands.
    extra_layers: optional [(key, short label, base layer 'FFMC'/'ISI'/'GSI', long name, {date: DataArray})] - more layers on the same
    grid, shown after the three main ones (key must end in FFMC, ISI or GSI). primary_short: optional {"FFMC": label, ...} renaming
    the three main layers."""
    lats, lons = ffmc.latitude.values, ffmc.longitude.values
    mask = maps.scotland_mask(lats, lons)
    if mask is None:
        mask = np.ones((len(lats), len(lons)), dtype=bool)
    ii, jj = np.where(mask)
    dates = [pd.Timestamp(d) for d in ffmc.date.values]

    def vals(da, nd):
        out = []
        for k in range(len(dates)):
            a = da.isel(date=k).values[ii, jj]
            out.append([None if not np.isfinite(v) else round(float(v), nd) for v in a])
        return out

    data = {
        "title": title,
        "subtitle": subtitle or f"Issued {pd.Timestamp(run_date):%-d %b %Y} 00 UTC",
        "res": float(C.GRID_RES),
        "cells": [[round(float(lats[i]), 3), round(float(lons[j]), 3)] for i, j in zip(ii, jj)],
        "dates": [f"{d:%Y-%m-%d}" for d in dates],
        "dlabels": [f"{d:%a %-d %b}" for d in dates],
        "FFMC": vals(ffmc, 1), "ISI": vals(isi, 2), "GSI": vals(gsi, 2),
        "layers": ["FFMC", "ISI"] + (["DMC"] if dmc is not None else []) + (["DC"] if dc is not None else []) + ["GSI"]
                  + (["iGSI"] if igsi is not None else []),
        "classes": {"FFMC": _classes([e for e, _ in C.FFMC_CLASSES], [l for _, l in C.FFMC_CLASSES]),
                    "ISI": _classes([e for e, _ in C.ISI_CLASSES], [l for _, l in C.ISI_CLASSES]),
                    "DMC": _classes([e for e, _ in C.DMC_CLASSES], [l for _, l in C.DMC_CLASSES]),
                    "DC": _classes([e for e, _ in C.DC_CLASSES], [l for _, l in C.DC_CLASSES]),
                    "GSI": _classes([e for e, _ in C.GSI_CLASSES], [l for _, l in C.GSI_CLASSES]),
                    "iGSI": _classes([e for e, _ in C.IGSI_CLASSES], [l for _, l in C.IGSI_CLASSES])},
        # calibrated live-fuel flags (summer): share of Scotland below each is reported in the summaries
        "gflag": {"GSI": {"f1": _below(C.GSI_CLASSES, C.GSI_FLAGS[0]), "f2": _below(C.GSI_CLASSES, C.GSI_FLAGS[1]),
                          "n1": f"GSI ≤ {C.GSI_FLAGS[0]:g}", "n2": f"GSI ≤ {C.GSI_FLAGS[1]:g}"},
                  "iGSI": {"f1": _below(C.IGSI_CLASSES, C.IGSI_FLAGS[0]), "f2": _below(C.IGSI_CLASSES, C.IGSI_FLAGS[1]),
                           "n1": f"iGSI ≤ {C.IGSI_FLAGS[0]:g}", "n2": "iGSI = 0"}},
        "version": C.VERSION,
        # indices switched off on this machine: their ECMWF/UKV buttons are shown greyed out, with the reason as a tooltip
        "off": ({} if getattr(C, "OWN_DC", True) else
                {"DC": "Not calculated on this machine: our own Drought Code is switched off to save memory "
                       "(config OWN_DC = False). EFFIS's DC is shown instead."}),
        "names": {"FFMC": "Fine Fuel Moisture Code (ignition potential)",
                  "ISI": "Initial Spread Index (fire spread)",
                  "DMC": "Duff Moisture Code (moisture of loosely compacted organic layers; slow to change)",
                  "DC": "Drought Code (deep organic soil and long-term dryness; very slow to change)",
                  "GSI": "Growing Season Index, 28-day mean (live fuel; low = cured or stressed). Calibrated summer flags: ≤ 0.6 and ≤ 0.5. No skill in spring.",
                  "iGSI": "Daily Growing Season Index (live fuel; 0 = VPD or drought brake fully on). Calibrated summer flags: = 0 and ≤ 0.5. No skill in spring."},
        "palettes": PALETTES,
        "regions": {k: list(v) for k, v in REGIONS.items()},
        "outline": _outline(),
        "bounds": _boundaries(),
        "places": [[n, la, lo, 0] for n, la, lo in maps.TOWNS] + [[n, la, lo, 1] for n, la, lo in (points or [])],
    }
    if dmc is not None:
        data["DMC"] = vals(dmc, 1)
    if dc is not None:
        data["DC"] = vals(dc, 1)
    if igsi is not None:
        data["iGSI"] = vals(igsi, 2)

    def stack(dd):
        if not dd:
            return None
        m = {pd.Timestamp(k).normalize(): v for k, v in dd.items()}
        out, any_ok = [], False
        for d in dates:
            da = m.get(d.normalize())
            if da is None:
                out.append([None] * len(ii))
                continue
            try:
                a = da.reindex(latitude=lats, longitude=lons, method="nearest", tolerance=1e-3).values[ii, jj]
            except Exception:  # noqa: BLE001
                out.append([None] * len(ii))
                continue
            row = [None if not np.isfinite(v) else round(float(v), 2) for v in a]
            any_ok = any_ok or any(v is not None for v in row)
            out.append(row)
        return out if any_ok else None

    extra = {}
    for key, short, dd, base in (("eFFMC", "EFFIS FFMC", effis_ffmc, "FFMC"), ("eISI", "EFFIS ISI", effis_isi, "ISI"),
                                   ("eDMC", "EFFIS DMC", effis_dmc, "DMC"), ("eDC", "EFFIS DC", effis_dc, "DC")):
        arr = stack(dd)
        if arr is not None:
            extra[key] = (short, arr, base, None)
    for key, short, base, nm, dd in (extra_layers or []):
        arr = stack(dd)
        if arr is not None:
            extra[key] = (short, arr, base, nm)
    if extra:
        pal = copy.deepcopy(PALETTES)
        data["extra"] = list(extra)
        data["short"] = {k: v[0] for k, v in extra.items()}
        data["short"].update(primary_short or {})
        for k, (short, arr, base, nm) in extra.items():
            data[k] = arr
            data["classes"][k] = data["classes"][base]
            data["names"][k] = nm or f"{short} (EFFIS), shown with the same Scottish class bands"
            for name in pal:
                pal[name][k] = pal[name][base]
        data["palettes"] = pal
    _pack(data)
    html = _TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":"))).replace("__VERSION__", C.VERSION)
    if not SHOW_CATCHMENTS:      # keep the (unused, hidden) checkbox so the page's script still finds it; nothing is shown or embedded
        html = html.replace(_CATCH_LABEL, _CATCH_LABEL.replace('<label class="chk">', '<label class="chk" style="display:none">'))
    out_path = Path(out_path)
    out_path.write_text(html, encoding="utf-8")
    return out_path


_TEMPLATE = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scotland Fire Danger Forecast – interactive</title>
<link rel="icon" type="image/png" sizes="64x64" href="data:image/png;base64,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">
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2032%2032'%3E%3Crect%20width='32'%20height='32'%20rx='6'%20fill='%234a4f55'/%3E%3Cpath%20d='M16%203C17%209%2024%2012%2024%2019C24%2024.5%2020.5%2028%2016%2028C11.5%2028%208%2024.5%208%2019C8%2015.5%2010%2013.5%2011.5%2011.5C12%2014%2013.5%2015%2014.5%2015C14%2011%2014.5%207%2016%203Z'%20fill='%23fd8d3c'/%3E%3Cpath%20d='M16%2017C17%2019.5%2019.5%2020.5%2019.5%2023.5C19.5%2025.8%2018%2027%2016%2027C14%2027%2012.5%2025.8%2012.5%2023.5C12.5%2020.5%2015%2019.5%2016%2017Z'%20fill='%23ffffb2'/%3E%3C/svg%3E">
<style>
*{box-sizing:border-box}
body{margin:0;font-family:"Liberation Sans",Arial,"DejaVu Sans",sans-serif;color:#222;background:#fff;font-size:13px}
header{background:#4a4f55;color:#fff;padding:12px 18px;display:flex;justify-content:space-between;align-items:baseline}
header h1{margin:0;font-size:19px}header span{font-size:13px}
#app{display:flex;height:calc(100vh - 46px);min-height:560px}
#side{width:310px;padding:12px 14px;overflow-y:auto;border-right:1px solid #ccc;background:#fafafa}
#mapwrap{flex:1;position:relative;background:#e6edf2;min-width:300px}
canvas{display:block;width:100%;height:100%}
h2{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:#555;margin:14px 0 6px}
h2:first-child{margin-top:0}
.row{display:flex;gap:6px;flex-wrap:wrap}
button,select,input[type=search]{font:inherit}
#layers{display:grid;grid-template-columns:repeat(5,1fr);gap:4px}
#layers button{min-width:0;font-size:11px;padding:7px 1px}
#layers .gap{visibility:hidden}
#layers button.off{opacity:.45;cursor:not-allowed;border-style:dashed;background:#f1f1f1;color:#555}
.seg button{flex:1;padding:7px 4px;border:1px solid #9aa5ad;background:#fff;cursor:pointer}
.seg button.on{background:#4a4f55;color:#fff;border-color:#4a4f55}
.days{display:grid!important;grid-template-columns:repeat(auto-fit,minmax(0,1fr));gap:3px}
.days button{padding:5px 0;border:1px solid #9aa5ad;background:#fff;cursor:pointer;font-size:10px;line-height:1.25}
.days button.on{background:#4a4f55;color:#fff;border-color:#4a4f55}
label.chk{display:flex;gap:7px;align-items:center;margin:4px 0;cursor:pointer}
input[type=range]{width:100%}
#legend div{display:flex;align-items:center;gap:8px;margin:3px 0}
#legend i{width:22px;height:14px;border:1px solid #777;display:inline-block}
#info{margin-top:6px;font-size:12px;line-height:1.45}
table.strip{border-collapse:collapse;width:100%;margin-top:6px;table-layout:fixed}
table.strip th{font-weight:normal;font-size:10px;color:#555;padding:0 0 3px}
table.strip td{border:1px solid #fff;text-align:center;font-size:11px;padding:6px 0;cursor:pointer}
table.strip td.cur{outline:2px solid #222;outline-offset:-2px}
table.strip td.rowh{background:none;text-align:left;font-weight:bold;color:#444;cursor:default;font-size:11px;width:38px}
.small{color:#666;font-size:11px;line-height:1.4}
.zoom{position:absolute;right:12px;top:12px;display:flex;flex-direction:column;gap:4px}
.zoom button{width:32px;height:32px;font-size:18px;border:1px solid #9aa5ad;background:#fff;cursor:pointer}
.grow{display:grid;grid-template-columns:40px 1fr 88px;gap:8px;align-items:center;background:#fff;border:1px solid #ddd;padding:6px 8px;margin-top:5px;cursor:pointer}.grow.on{border-color:#222;box-shadow:inset 3px 0 0 #222}.grow .nm{font-weight:bold;font-size:11px;color:#444;line-height:1.2}.grow b{font-size:17px;line-height:1.2}.grow .small{line-height:1.3}.stats{display:grid;grid-template-columns:1fr 1fr;gap:6px}.stat{background:#fff;border:1px solid #ddd;padding:6px 8px}.stat b{display:block;font-size:17px;line-height:1.25}.stat span{font-size:10px;color:#555;line-height:1.3;display:block}.prow{display:flex;align-items:center;gap:8px;background:#fff;border:1px solid #ddd;padding:5px 8px;margin-top:5px}.prow .nm{width:40px;font-weight:bold;font-size:11px;color:#444;line-height:1.2}.prow .vl{flex:1;font-size:12px}.prow .vl i{display:inline-block;width:10px;height:10px;margin-right:4px;vertical-align:-1px;border:1px solid #0003}#tip{position:absolute;pointer-events:none;background:#fffffff2;border:1px solid #888;padding:5px 8px;font-size:12px;display:none;white-space:nowrap}
#hdr2{position:absolute;left:12px;top:10px;background:#ffffffe6;border:1px solid #bbb;padding:5px 9px;font-weight:bold;font-size:13px}
.btn{padding:6px 9px;border:1px solid #9aa5ad;background:#fff;cursor:pointer}
#details h2:first-child{margin-top:14px}
#mleg{position:absolute;left:12px;bottom:12px;background:#ffffffe6;border:1px solid #bbb;padding:6px 9px;font-size:12px;line-height:1.5;box-shadow:0 1px 3px #0002}
#mleg .t{font-weight:bold;color:#444;margin-bottom:2px}
#mleg span.r{display:flex;align-items:center}
#mleg i{display:inline-block;width:18px;height:12px;margin-right:7px;border:1px solid #0003}
#mleg em{font-style:normal;color:#666;font-size:11px;margin-left:6px}
button,select{touch-action:manipulation}
canvas{touch-action:none}
#tip{max-width:calc(100% - 8px)}
@media(max-width:760px){
 body{font-size:14px}
 header{flex-wrap:wrap;gap:2px;padding:8px 12px}header h1{font-size:16px}header span{font-size:12px}
 #app{flex-direction:column;height:auto;min-height:0}
 #side{display:contents}
 #controls{order:1;padding:8px 12px 10px;background:#fafafa;border-bottom:1px solid #ccc}
 #controls h2{margin:8px 0 4px}#controls h2:first-child{margin-top:0}
 #mapwrap{order:2;flex:none;width:100%;height:64vh;min-height:340px;min-width:0}
 #details{order:3;padding:4px 12px 20px;background:#fafafa}
 .keys{display:none}
 .seg button{padding:10px 4px;font-size:14px}
 .days button{padding:8px 0;font-size:11px}
 .btn{padding:9px 12px;font-size:14px}
 select,input[type=search]{font-size:16px;padding:9px}
 .zoom button{width:44px;height:44px;font-size:22px}
 #hdr2{font-size:12px;padding:4px 8px}
 #mleg{display:flex;position:absolute;left:6px;right:62px;bottom:6px;flex-wrap:wrap;gap:2px 10px;background:#ffffffe6;border:1px solid #bbb;padding:4px 7px;font-size:11px}
 #mleg i{display:inline-block;width:11px;height:11px;margin-right:4px;vertical-align:-1px;border:1px solid #0003}
 #mleg .t,#mleg em{display:none}#mleg span.r{display:inline-flex}
 #tip{font-size:13px;white-space:normal;width:max-content}
}
</style></head><body>
<header><h1 id="ttl"></h1><span id="sub"></span></header>
<div id="app">
<div id="side">
<div id="controls">
<h2>Layer</h2><div class="row seg" id="layers"></div>
<div class="small" id="lname" style="margin-top:5px"></div>
<h2>Day</h2><div class="row days" id="days"></div>
<div class="row" style="margin-top:6px;align-items:center"><button class="btn" id="play">&#9654; Play</button><span class="small keys">or use ← → keys</span></div>
</div>
<div id="details">
<h2 id="sumh">Scotland summary</h2>
<div id="summary"></div>
<h2>Selected point</h2>
<div id="info" class="small">Click a cell on the map (or search a place below).</div>
<div id="stripwrap"></div>
<h2>Classes</h2><div id="legend"></div>
<h2>Display</h2>
<label class="chk"><input type="checkbox" id="bound" checked> Class boundary lines</label>
<label class="chk"><input type="checkbox" id="hatch"> Hatching on Very High / Extreme</label>
<label class="chk"><input type="checkbox" id="places" checked> Place labels</label>
<label class="chk"><input type="checkbox" id="badmin"> Council area boundaries</label>
<label class="chk"><input type="checkbox" id="bcatch"> Catchment boundaries</label>
<div class="small" style="margin-top:6px">Fill opacity</div><input type="range" id="op" min="30" max="100" value="90">
<h2>Go to</h2>
<select id="region"></select>
<input type="search" id="search" list="plist" placeholder="Search place…" style="width:100%;margin-top:6px;padding:6px"><datalist id="plist"></datalist>
<div class="row" style="margin-top:12px"><button class="btn" id="save">Save view as PNG</button></div>
<p class="small" style="margin-top:14px">Prototype – not for operational use. SFDRS v__VERSION__. Data: ECMWF IFS 00 UTC open data (CC BY 4.0) and ERA5-Land (Copernicus Climate Change Service). FFMC and ISI at 12 UTC (Van Wagner 1987); GSI 28-day mean and daily iGSI (NFDRS v4 with a Scottish VPD brake). GSI and iGSI classes use the thresholds calibrated on Scottish summer fires (GSI ≤ 0.6 / ≤ 0.5; iGSI = 0 / ≤ 0.5); they showed no skill in spring. Values are for ~9 km grid cells; classes are draft Scottish bands. EFFIS rows (when shown) are EFFIS's own values re-classed with the same Scottish bands. Stars mark fire locations (hindcast).</p>
</div>
</div>
<div id="mapwrap"><canvas id="cv"></canvas><div id="hdr2"></div>
<div class="zoom"><button id="zi" title="Zoom in">+</button><button id="zo" title="Zoom out">&minus;</button><button id="zr" title="Reset view" style="font-size:13px">&#8962;</button></div>
<div id="mleg"></div>
<div id="tip"></div></div>
</div>
<script>
const D=__DATA__;
const b64a=s=>{const b=atob(s),n=b.length,u=new Uint8Array(n);for(let i=0;i<n;i++)u[i]=b.charCodeAt(i);return u.buffer};
{const c=D.cells;if(!Array.isArray(c)){const v=new Int16Array(b64a(c.b)),n=v.length/2,o=new Array(n);for(let i=0;i<n;i++)o[i]=[Math.round((c.la0+v[2*i]/1000)*1000)/1000,Math.round((c.lo0+v[2*i+1]/1000)*1000)/1000];D.cells=o}}
for(const k of ["FFMC","ISI","DMC","DC","GSI","iGSI"].concat(D.extra||[])){const o=D[k];if(!o||Array.isArray(o))continue;const v=new Int16Array(b64a(o.b)),nd=v.length/o.n,rows=[];for(let d=0;d<nd;d++){const r=new Array(o.n);for(let i=0;i<o.n;i++){const x=v[d*o.n+i];r[i]=x===-32768?null:x/o.s}rows.push(r)}D[k]=rows}
if(D.pk){for(const k in D.pk){let inv=D.pk[k];if(!Array.isArray(inv)&&inv.b)inv=D.pk[k]=(inv.w===2?new Uint16Array(b64a(inv.b)):new Int32Array(b64a(inv.b)));D[k]=D[k].map(r=>{const o=new Array(inv.length);for(let i=0;i<inv.length;i++)o[i]=r[inv[i]];return o})}}
const LAYERS=D.layers||["FFMC","ISI","GSI"];
const EXTRA=D.extra||[],ALL=LAYERS.concat(EXTRA),LB=L=>(D.short&&D.short[L])||L;
const baseOf=L=>["iGSI","FFMC","ISI","DMC","DC","GSI"].find(b=>L.endsWith(b));
const GF=L=>(D.gflag&&D.gflag[baseOf(L)])||{f1:1,f2:1,n1:"below 0.4",n2:"below 0.4"};
let layer="FFMC",day=0,pal="safe",sel=-1,timer=null;
const cv=document.getElementById("cv"),ctx=cv.getContext("2d");
const COS=Math.cos(57.8*Math.PI/180);
let W=0,H=0,dpr=1;
const FULL=D.regions["All Scotland"];
let view={cx:(FULL[0]+FULL[1])/2,cy:(FULL[2]+FULL[3])/2,ppd:100}; // ppd = pixels per degree of latitude
const $=id=>document.getElementById(id);
$("ttl").textContent=D.title;$("sub").textContent=D.subtitle;
// ---- helpers
const cls=(L,v)=>{if(v==null)return -1;const e=D.classes[L].edges;let k=0;for(let i=0;i<e.length;i++)if(v>=e[i])k=i;return k};
const col=(L,k)=>D.palettes[pal][L][k];
function textOn(hex){const r=parseInt(hex.slice(1,3),16),g=parseInt(hex.slice(3,5),16),b=parseInt(hex.slice(5,7),16);return (0.299*r+0.587*g+0.114*b)>150?"#222":"#fff"}
const fmt=(L,v)=>v==null?"–":(/(FFMC|DMC|DC)$/.test(L)?v.toFixed(1):v.toFixed(2));
// boundary overlays (council areas, catchments): clip to land, find the area under a point
function clipLand(){if(!D.outline.length)return;ctx.beginPath();D.outline.forEach(ring=>{ring.forEach((p,i)=>{const x=toX(p[0]),y=toY(p[1]);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.closePath()});ctx.clip("evenodd")}
function inRing(ring,lo,la){let c=false;for(let i=0,j=ring.length-1;i<ring.length;j=i++){const a=ring[i],b=ring[j];if((a[1]>la)!==(b[1]>la)&&lo<(b[0]-a[0])*(la-a[1])/(b[1]-a[1])+a[0])c=!c}return c}
function areaAt(k,la,lo){const b=(D.bounds||{})[k];if(!b||!b.features)return null;
 for(const f of b.features){let c=false;for(const r of f.r)if(inRing(r,lo,la))c=!c;if(c)return f.n}return null}
// projection
const toX=lon=>(lon-view.cx)*COS*view.ppd+W/2, toY=lat=>(view.cy-lat)*view.ppd+H/2;
const toLon=x=>(x-W/2)/(COS*view.ppd)+view.cx, toLat=y=>view.cy-(y-H/2)/view.ppd;
function fit(r){const [x0,x1,y0,y1]=r;view.cx=(x0+x1)/2;view.cy=(y0+y1)/2;view.ppd=Math.min(W/((x1-x0)*COS),H/(y1-y0))*0.95;draw()}
// cell lookup
const R=D.res;const cellIndex=new Map();
D.cells.forEach((c,i)=>cellIndex.set(Math.round(c[0]/R)+","+Math.round(c[1]/R),i));
const key=(la,lo)=>Math.round(la/R)+","+Math.round(lo/R);
function cellAt(x,y){const la=toLat(y),lo=toLon(x);const i=cellIndex.get(key(la,lo));return i===undefined?-1:i}
// patterns
function mkPat(kind){const p=document.createElement("canvas");p.width=p.height=8;const c=p.getContext("2d");c.strokeStyle="rgba(0,0,0,.55)";c.lineWidth=1.4;c.beginPath();
 if(kind===1){c.moveTo(0,8);c.lineTo(8,0);c.moveTo(-2,2);c.lineTo(2,-2);c.moveTo(6,10);c.lineTo(10,6)}
 else{c.moveTo(0,8);c.lineTo(8,0);c.moveTo(-2,2);c.lineTo(2,-2);c.moveTo(6,10);c.lineTo(10,6);c.moveTo(0,0);c.lineTo(8,8);c.moveTo(-2,6);c.lineTo(2,10);c.moveTo(6,-2);c.lineTo(10,2)}
 c.stroke();return ctx.createPattern(p,"repeat")}
let patVH=null,patEX=null;
// ---- drawing
function draw(){
 dpr=window.devicePixelRatio||1;const r=cv.getBoundingClientRect();W=r.width;H=r.height;
 if(cv.width!==Math.round(W*dpr)||cv.height!==Math.round(H*dpr)){cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr)}
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);
 ctx.fillStyle="#e6edf2";ctx.fillRect(0,0,W,H);
 // land
 if(D.outline.length){ctx.beginPath();D.outline.forEach(ring=>{ring.forEach((p,i)=>{const x=toX(p[0]),y=toY(p[1]);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.closePath()});ctx.fillStyle="#f7f7f5";ctx.fill()}
 // cells, clipped to the land outline so coastal cells do not spill into the sea
 ctx.save();if(D.outline.length){ctx.beginPath();D.outline.forEach(ring=>{ring.forEach((p,i)=>{const x=toX(p[0]),y=toY(p[1]);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.closePath()});ctx.clip("evenodd")}
 const vals=D[layer][day],ncl=D.classes[layer].edges.length;const half=R/2,cpx=toX(R)-toX(0);   // cpx = width of one cell in pixels
 const op=+$("op").value/100;
 const klass=new Array(D.cells.length);
 // cells are drawn OPAQUE on a hidden canvas, snapped to whole device pixels so neighbours meet exactly (no hairline seams
 // or double-painted lines), and the layer is then laid over the map with the chosen opacity
 if(!window._offc)window._offc=document.createElement("canvas");
 const oc=window._offc;if(oc.width!==cv.width||oc.height!==cv.height){oc.width=cv.width;oc.height=cv.height}
 const octx=oc.getContext("2d");octx.setTransform(1,0,0,1,0,0);octx.clearRect(0,0,oc.width,oc.height);
 for(let i=0;i<D.cells.length;i++){const v=vals[i];const k=cls(layer,v);klass[i]=k;if(k<0)continue;
  const la=D.cells[i][0],lo=D.cells[i][1];
  const X0=Math.floor(toX(lo-half)*dpr),X1=Math.ceil(toX(lo+half)*dpr),Y0=Math.floor(toY(la+half)*dpr),Y1=Math.ceil(toY(la-half)*dpr);
  octx.fillStyle=col(layer,k);octx.fillRect(X0,Y0,X1-X0,Y1-Y0)}
 ctx.globalAlpha=op;ctx.drawImage(oc,0,0,W,H);ctx.globalAlpha=1;
 if($("hatch").checked&&!layer.endsWith("GSI")){if(!patVH){patVH=mkPat(1);patEX=mkPat(2)}
  ctx.globalAlpha=Math.min(1,op+.05);
  for(let i=0;i<D.cells.length;i++){const k=klass[i];if(k<ncl-2)continue;
   const la=D.cells[i][0],lo=D.cells[i][1];const x0=toX(lo-half),x1=toX(lo+half),y0=toY(la+half),y1=toY(la-half);
   ctx.fillStyle=k===ncl-1?patEX:patVH;ctx.fillRect(x0,y0,x1-x0,y1-y0)}ctx.globalAlpha=1}
 // class boundaries
 if($("bound").checked&&cpx>=2.5){   // outlines scale with the cell size: fine and light when cells are small (2 km), as before when large
  ctx.lineJoin="round";ctx.lineCap="round";ctx.strokeStyle=cpx<10?"rgba(20,20,20,.5)":"rgba(20,20,20,.75)";
  ctx.lineWidth=Math.max(.5,Math.min(1.3,cpx*.12));ctx.beginPath();
  for(let i=0;i<D.cells.length;i++){const k=klass[i];if(k<0)continue;const la=D.cells[i][0],lo=D.cells[i][1];
   const e=cellIndex.get(key(la,lo+R)),s=cellIndex.get(key(la-R,lo));
   if(e!==undefined&&klass[e]>=0&&klass[e]!==k){const x=toX(lo+half);ctx.moveTo(x,toY(la+half));ctx.lineTo(x,toY(la-half))}
   if(s!==undefined&&klass[s]>=0&&klass[s]!==k){const y=toY(la-half);ctx.moveTo(toX(lo-half),y);ctx.lineTo(toX(lo+half),y)}}
  ctx.stroke()}
 ctx.restore();
 // coast outline
 if(D.outline.length){ctx.beginPath();D.outline.forEach(ring=>{ring.forEach((p,i)=>{const x=toX(p[0]),y=toY(p[1]);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.closePath()});ctx.strokeStyle="#4a4a4a";ctx.lineWidth=.8;ctx.stroke()}
 // boundary overlays
 [["badmin","admin","#2b2b2b",[],1.3],["bcatch","catch","#1f5fa8",[6,3],1.4]].forEach(([id,k,colr,dash,lw])=>{
  const b=(D.bounds||{})[k];if(!b||!b.features||!$(id).checked)return;
  ctx.save();clipLand();ctx.strokeStyle=colr;ctx.lineWidth=lw;ctx.setLineDash(dash);ctx.lineJoin="round";ctx.beginPath();
  b.features.forEach(f=>f.r.forEach(ring=>{ring.forEach((p,i)=>{const x=toX(p[0]),y=toY(p[1]);i?ctx.lineTo(x,y):ctx.moveTo(x,y)})}));
  ctx.stroke();ctx.restore()});
 // places
 if($("places").checked){ctx.font="11px 'Liberation Sans',Arial,'DejaVu Sans',sans-serif";ctx.textBaseline="middle";
  D.places.forEach(p=>{const x=toX(p[2]),y=toY(p[1]);if(x<0||y<0||x>W||y>H)return;
   if(p[3]){ctx.font="bold 13px 'Liberation Sans',Arial,'DejaVu Sans',sans-serif";ctx.fillStyle="#111";ctx.strokeStyle="#fff";ctx.lineWidth=3;ctx.strokeText("★",x-6,y);ctx.fillText("★",x-6,y);ctx.font="11px 'Liberation Sans',Arial,'DejaVu Sans',sans-serif";ctx.lineWidth=3;ctx.strokeText(p[0],x+9,y);ctx.fillText(p[0],x+9,y)}
   else{ctx.beginPath();ctx.arc(x,y,2.5,0,6.3);ctx.fillStyle="#111";ctx.fill();ctx.lineWidth=3;ctx.strokeStyle="#fff";ctx.strokeText(p[0],x+6,y);ctx.fillStyle="#111";ctx.fillText(p[0],x+6,y)}})}
 // selection
 if(sel>=0){const la=D.cells[sel][0],lo=D.cells[sel][1];ctx.strokeStyle="#000";ctx.lineWidth=2.5;ctx.strokeRect(toX(lo-half),toY(la+half),toX(lo+half)-toX(lo-half),toY(la-half)-toY(la+half));
  ctx.strokeStyle="#fff";ctx.lineWidth=1;ctx.strokeRect(toX(lo-half)+2,toY(la+half)+2,toX(lo+half)-toX(lo-half)-4,toY(la-half)-toY(la+half)-4)}
 $("hdr2").textContent=LB(layer)+" · "+D.dlabels[day];
}
// ---- UI build
function build(){
 // layers are laid out as a grid: one row per source (ECMWF / UKV / EFFIS), one column per index (FFMC / ISI / GSI)
 $("layers").innerHTML="";
 const rows=[LAYERS.slice(),EXTRA.filter(L=>L[0]==="u"),EXTRA.filter(L=>L[0]!=="u")].filter(r=>r.length);
 const OFF=D.off||{};
 const BASES=["FFMC","ISI","DMC","DC","GSI","iGSI"].filter(b=>ALL.some(x=>baseOf(x)===b)||OFF[b]);
 $("layers").style.gridTemplateColumns="repeat("+BASES.length+",1fr)";
 rows.forEach(r=>BASES.forEach(base=>{const L=r.find(x=>baseOf(x)===base);
  const b=document.createElement("button");
  if(!L){b.disabled=true;
   const ri=rows.indexOf(r);
   if(OFF[base]&&ri<2){const pre=LB(r[0]).replace(baseOf(r[0]),"").trim();
    b.textContent=(pre?pre+" ":"")+base;b.className="off";b.title=OFF[base];b.setAttribute("aria-label",b.textContent+": "+OFF[base])}
   else b.className="gap";
   $("layers").appendChild(b);return}
  b.textContent=LB(L);b.className=L===layer?"on":"";b.onclick=()=>{layer=L;build();draw();strip()};$("layers").appendChild(b)}));
 $("lname").textContent=D.names[layer];
 $("days").innerHTML="";D.dlabels.forEach((s,i)=>{const b=document.createElement("button");b.innerHTML=s.replace(" ","<br>");b.className=i===day?"on":"";b.onclick=()=>{day=i;build();draw();strip()};$("days").appendChild(b)});
 const lg=$("legend");lg.innerHTML="";const c=D.classes[layer];
 c.labels.forEach((l,k)=>{const lo=c.edges[k],hi=c.edges[k+1];const rng=k===0?"< "+hi:(hi===undefined?"≥ "+lo:lo+" – <"+hi);
  lg.insertAdjacentHTML("beforeend",`<div><i style="background:${col(layer,k)}"></i><b>${l}</b> <span class="small">${rng}</span></div>`)});
 $("mleg").innerHTML=`<div class="t">${LB(layer)}</div>`+c.labels.map((l,k)=>{const lo=c.edges[k],hi=c.edges[k+1];const rng=k===0?"< "+hi:(hi===undefined?"≥ "+lo:lo+" – <"+hi);return `<span class="r"><i style="background:${col(layer,k)}"></i>${l}<em>${rng}</em></span>`}).join("");
}
const RNG={};ALL.forEach(L=>{let lo=1e9,hi=-1e9;D[L].forEach(a=>a.forEach(v=>{if(v!=null){if(v<lo)lo=v;if(v>hi)hi=v}}));RNG[L]=[lo,hi]});
// sparkline: 7-day trend for one cell, fixed scale per layer so cells are comparable
function spark(L,i,w,h){
 const a=D[L].map(arr=>arr[i]);const lo=RNG[L][0],sp=(RNG[L][1]-lo)||1,n=a.length;
 const px=k=>2+k*(w-4)/Math.max(1,n-1),py=v=>h-3-(v-lo)/sp*(h-6);
 const pts=[];a.forEach((v,k)=>{if(v!=null)pts.push(px(k).toFixed(1)+","+py(v).toFixed(1))});
 let s=`<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="vertical-align:middle;flex:none">`;
 s+=`<polyline points="${pts.join(" ")}" fill="none" stroke="#666" stroke-width="1.3"/>`;
 a.forEach((v,k)=>{if(v==null)return;const c=col(L,cls(L,v)),cur=k===day;
  s+=`<circle cx="${px(k).toFixed(1)}" cy="${py(v).toFixed(1)}" r="${cur?3.6:2.2}" fill="${c}" stroke="${cur?"#000":"#555"}" stroke-width="${cur?1.5:.6}"/>`});
 return s+"</svg>"}
function nearName(la,lo){let nm="",bd=1e9;D.places.forEach(p=>{const d=Math.hypot(p[1]-la,(p[2]-lo)*COS);if(d<bd){bd=d;nm=p[0]}});return bd<0.5?nm:""}
function cov(L,d,fn){let n=0,c=0;D[L][d].forEach(v=>{if(v==null)return;n++;if(fn(cls(L,v)))c++});return n?100*c/n:0}
// Scotland-wide summary for the chosen layer and day
// All three indices at a glance for the chosen day (click a row to switch layer, a bar to switch day)
function glance(){
 if(!$("glance"))return;   // the at-a-glance panel has been removed from the page
 let h="";
 ALL.forEach(L=>{
  const ne=D.classes[L].edges.length,gsi=L.endsWith("GSI"),vals=D[L][day];
  const hv=D.dates.map((_,d)=>D[L][d].some(v=>v!=null));
  const nm=LB(L).replace(" ","<br>");
  if(!hv[day]){h+=`<div class="grow${L===layer?" on":""}" data-l="${L}"><div class="nm">${nm}</div><div class="small">not available for ${D.dlabels[day]}</div><div></div></div>`;return}
  const f1=gsi?(k=>k<=GF(L).f1):(k=>k>=ne-2),f2=gsi?(k=>k<=GF(L).f2):(k=>k>=ne-1);
  const c1=D.dates.map((_,d)=>cov(L,d,f1)),c2=cov(L,day,f2);
  let ex=-1;vals.forEach((v,i)=>{if(v==null)return;if(ex<0||(gsi?v<vals[ex]:v>vals[ex]))ex=i});
  const place=ex>=0?nearName(D.cells[ex][0],D.cells[ex][1]):"";
  const dl=day>0&&hv[day-1]?c1[day]-c1[day-1]:null;
  const arrow=dl==null||Math.abs(dl)<0.5?"":(dl>0?" ▲":" ▼")+Math.abs(dl).toFixed(0);
  const lab=gsi?GF(L).n1:D.classes[L].labels[ne-2].toLowerCase()+" or above";
  const sub=(gsi?`${GF(L).n2}: ${c2.toFixed(0)}%`:`${D.classes[L].labels[ne-1]}: ${c2.toFixed(0)}%`)+
    (ex>=0?` · ${gsi?"lowest":"highest"} ${fmt(L,vals[ex])}${place?" ("+place+")":""}`:"");
  const mx=Math.max(5,...c1),bw=88/c1.length;
  let svg=`<svg width="88" height="36" style="display:block">`;
  c1.forEach((c,d)=>{if(!hv[d])return;const bh=Math.max(1,c/mx*24);
   svg+=`<rect data-d="${d}" x="${(d*bw+1.5).toFixed(1)}" y="${(25-bh).toFixed(1)}" width="${(bw-3).toFixed(1)}" height="${bh.toFixed(1)}" fill="${d===day?"#222":"#9aa5ad"}"><title>${D.dlabels[d]}: ${c.toFixed(0)}% ${lab}</title></rect>`});
  D.dlabels.forEach((s,d)=>{svg+=`<text x="${(d*bw+bw/2).toFixed(1)}" y="34" font-size="8" text-anchor="middle" fill="#666">${s.split(" ")[0][0]}</text>`});
  svg+="</svg>";
  h+=`<div class="grow${L===layer?" on":""}" data-l="${L}"><div class="nm">${nm}</div><div><b>${c1[day].toFixed(0)}%</b><span class="small"> ${lab}${arrow}</span><div class="small">${sub}</div></div>${svg}</div>`});
 h+=`<div class="small" style="margin-top:4px">Share of Scotland's grid cells. ▲/▼ = change in points since the previous day. Bars show the same share for each day of the outlook. EFFIS rows are EFFIS's own values classed with the same Scottish bands. Click a row to show that layer, or a bar to change day.</div>`;
 $("glh").textContent="At a glance – "+D.dlabels[day];
 const w=$("glance");w.innerHTML=h;
 w.querySelectorAll(".grow").forEach(r=>r.onclick=()=>{layer=r.dataset.l;build();draw();strip()});
 w.querySelectorAll("rect[data-d]").forEach(r=>r.onclick=ev=>{ev.stopPropagation();day=+r.dataset.d;build();draw();strip()});
}
function summary(){
 const L=layer,ne=D.classes[L].edges.length,gsi=L.endsWith("GSI"),vals=D[L][day];
 if(!vals.some(v=>v!=null)){$("sumh").textContent="Scotland summary – "+LB(L)+", "+D.dlabels[day];$("summary").innerHTML="<div class='small'>This layer is not available for this day.</div>";return}
 const f1=gsi?(k=>k<=GF(L).f1):(k=>k>=ne-2),f2=gsi?(k=>k<=GF(L).f2):(k=>k>=ne-1);
 const n1=gsi?GF(L).n1:D.classes[L].labels[ne-2]+" or above",n2=gsi?GF(L).n2:D.classes[L].labels[ne-1];
 const c1=D.dates.map((_,d)=>cov(L,d,f1)),c2=cov(L,day,f2);
 let ex=-1;vals.forEach((v,i)=>{if(v==null)return;if(ex<0||(gsi?v<vals[ex]:v>vals[ex]))ex=i});
 let pk=0;c1.forEach((c,d)=>{if(c>c1[pk])pk=d});
 const dl=day>0?c1[day]-c1[day-1]:null;
 const dtxt=dl==null?"first day of outlook":(Math.abs(dl)<0.5?"unchanged on previous day":(dl>0?"▲ ":"▼ ")+Math.abs(dl).toFixed(0)+" points vs previous day");
 let h=`<div class="stats">`;
 h+=`<div class="stat"><span>${n1}</span><b>${c1[day].toFixed(0)}%</b><span>of Scotland · ${dtxt}</span></div>`;
 h+=`<div class="stat"><span>${n2}</span><b>${c2.toFixed(0)}%</b><span>of Scotland</span></div>`;
 if(ex>=0){const nm=nearName(D.cells[ex][0],D.cells[ex][1]);
  h+=`<div class="stat" id="exs" style="cursor:pointer" title="Click to select this cell"><span>${gsi?"Lowest":"Highest"} ${LB(L)}</span><b>${fmt(L,vals[ex])}</b><span>${nm?"near "+nm:D.cells[ex][0].toFixed(2)+"°N"}</span></div>`}
 h+=`<div class="stat"><span>${gsi?"Most area at "+GF(L).n1:"Peak coverage"}</span><b>${D.dlabels[pk].split(" ")[0]} ${D.dlabels[pk].split(" ")[1]}</b><span>${c1[pk].toFixed(0)}% ${gsi?"":n1.toLowerCase()}</span></div></div>`;
 const mx=Math.max(5,...c1),bw=270/c1.length;
 h+=`<svg viewBox="0 0 270 50" width="100%" style="display:block;margin-top:8px;max-width:440px">`;
 c1.forEach((c,d)=>{const bh=Math.max(1,c/mx*32);
  h+=`<rect data-d="${d}" x="${(d*bw+3).toFixed(1)}" y="${(36-bh).toFixed(1)}" width="${(bw-6).toFixed(1)}" height="${bh.toFixed(1)}" fill="${d===day?"#222":"#9aa5ad"}" style="cursor:pointer"><title>${D.dlabels[d]}: ${c.toFixed(0)}%</title></rect>`+
     `<text x="${(d*bw+bw/2).toFixed(1)}" y="47" font-size="9" text-anchor="middle" fill="#555">${D.dlabels[d].split(" ")[0]}</text>`});
 h+=`</svg><div class="small">Share of Scotland at ${n1.toLowerCase()}, by day (click a bar).</div>`;
 $("sumh").textContent="Scotland summary – "+LB(L)+", "+D.dlabels[day];
 const w=$("summary");w.innerHTML=h;
 w.querySelectorAll("rect[data-d]").forEach(r=>r.onclick=()=>{day=+r.dataset.d;build();draw();strip()});
 if(ex>=0)$("exs").onclick=()=>{sel=ex;draw();strip()};
}
function strip(){
 glance();summary();
 const w=$("stripwrap");if(sel<0){w.innerHTML="";return}
 const la=D.cells[sel][0],lo=D.cells[sel][1],nm=nearName(la,lo);
 $("info").innerHTML=`<b>${la.toFixed(2)}°N, ${Math.abs(lo).toFixed(2)}°${lo<0?"W":"E"}</b>`+(nm?` · near ${nm}`:"")+[["badmin","admin","Council area"],["bcatch","catch","Catchment"]].map(([id,k,lab])=>{const n=$(id).checked?areaAt(k,la,lo):null;return n?`<br>${lab}: ${n}`:""}).join("")+`<br>${D.dlabels.length}-day trend at this cell (ringed dot = ${D.dlabels[day]})`;
 let h="";
 ALL.forEach(L=>{const a=D[L].map(x=>x[sel]),v=a[day],k=cls(L,v),ne=D.classes[L].edges.length;
  const ok=a.filter(x=>x!=null);if(!ok.length&&EXTRA.includes(L))return;let pk=-1;a.forEach((x,i)=>{if(x!=null&&(pk<0||x>a[pk]))pk=i});
  let sub="–";
  if(ok.length){sub=L.endsWith("GSI")?`range ${fmt(L,Math.min(...ok))} – ${fmt(L,Math.max(...ok))}`:
    `peak ${fmt(L,a[pk])} on ${D.dlabels[pk].split(" ")[0]} · ${a.filter(x=>x!=null&&cls(L,x)>=ne-2).length} of ${a.length} days ${D.classes[L].labels[ne-2]}+`}
  h+=`<div class="prow"><div class="nm">${LB(L).replace(" ","<br>")}</div><div class="vl"><i style="background:${k<0?"#eee":col(L,k)}"></i><b>${fmt(L,v)}</b> ${k>=0?D.classes[L].labels[k]:""}<div class="small">${sub}</div></div>${spark(L,sel,86,28)}</div>`});
 w.innerHTML=h;
}
// ---- events
let drag=null;
function showTip(i,x,y){const r=cv.getBoundingClientRect(),tip=$("tip");
 const mla=toLat(y),mlo=toLon(x),mnm=nearName(mla,mlo);
 const areas=[["admin","Local authority"],["catch","Catchment"]].map(([k,l])=>{const n=areaAt(k,mla,mlo);return n?`<br>${l}: ${n}`:""}).join("");
 let t=`<b>${D.cells[i][0].toFixed(2)}°N, ${Math.abs(D.cells[i][1]).toFixed(2)}°${D.cells[i][1]<0?"W":"E"}</b>`+(mnm?` · near ${mnm}`:"")+areas+`<br>`;
 LAYERS.forEach(L=>{const v=D[L][day][i],k=cls(L,v);t+=`<div style="display:flex;align-items:center;gap:6px;margin-top:3px"><span style="width:135px">${L}: ${fmt(L,v)}${k>=0?" – "+D.classes[L].labels[k]:""}</span>${spark(L,i,72,20)}</div>`});
 EXTRA.forEach(L=>{const v=D[L][day][i];if(v==null)return;const k=cls(L,v);t+=`<div style="margin-top:3px;padding-top:2px;border-top:1px dotted #bbb;color:#444">${LB(L)}: ${fmt(L,v)}${k>=0?" – "+D.classes[L].labels[k]:""}</div>`});
 t+=`<div style="font-size:10px;color:#666;margin-top:3px">${D.dlabels.length}-day trend ${D.dlabels[0]} → ${D.dlabels[D.dlabels.length-1]}; ringed dot = ${D.dlabels[day]}</div>`;
 tip.innerHTML=t;tip.style.display="block";tip.style.left="0px";tip.style.top="0px";
 const tw=tip.offsetWidth,th=tip.offsetHeight;
 tip.style.left=Math.max(4,Math.min(x+14,r.width-tw-4))+"px";
 tip.style.top=Math.max(4,(y+14+th>r.height-4)?y-th-14:y+14)+"px"}
cv.addEventListener("mousedown",e=>{drag={x:e.clientX,y:e.clientY,cx:view.cx,cy:view.cy,moved:false}});
window.addEventListener("mouseup",e=>{if(drag&&!drag.moved){const r=cv.getBoundingClientRect();const i=cellAt(e.clientX-r.left,e.clientY-r.top);if(i>=0){sel=i;draw();strip()}}drag=null});
window.addEventListener("mousemove",e=>{const r=cv.getBoundingClientRect();
 if(drag){const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)>3)drag.moved=true;if(drag.moved){view.cx=drag.cx-dx/(COS*view.ppd);view.cy=drag.cy+dy/view.ppd;draw();$("tip").style.display="none";return}}
 const x=e.clientX-r.left,y=e.clientY-r.top;const tip=$("tip");
 if(x<0||y<0||x>r.width||y>r.height){tip.style.display="none";return}
 const i=cellAt(x,y);if(i<0){tip.style.display="none";return}
 showTip(i,x,y);});
cv.addEventListener("mouseleave",()=>$("tip").style.display="none");
// touch: one finger pans, two fingers pinch-zoom, a tap selects a cell and shows its details
const ptrs=new Map();let tg=null;
const pxy=e=>{const r=cv.getBoundingClientRect();return {x:e.clientX-r.left,y:e.clientY-r.top}};
function pinfo(){const a=[...ptrs.values()];if(a.length<2)return null;return {d:Math.hypot(a[0].x-a[1].x,a[0].y-a[1].y)||1,mx:(a[0].x+a[1].x)/2,my:(a[0].y+a[1].y)/2}}
cv.addEventListener("pointerdown",e=>{if(e.pointerType==="mouse")return;e.preventDefault();try{cv.setPointerCapture(e.pointerId)}catch(_){}
 const p=pxy(e);ptrs.set(e.pointerId,p);
 if(ptrs.size===1)tg={moved:false,t:Date.now(),x0:p.x,y0:p.y,last:p,info:null};
 else if(tg){tg.moved=true;tg.info=pinfo()}});
cv.addEventListener("pointermove",e=>{if(e.pointerType==="mouse"||!ptrs.has(e.pointerId)||!tg)return;e.preventDefault();
 const p=pxy(e);const prev=ptrs.get(e.pointerId);ptrs.set(e.pointerId,p);
 if(ptrs.size===1){if(Math.abs(p.x-tg.x0)+Math.abs(p.y-tg.y0)>8)tg.moved=true;
  if(tg.moved){view.cx-=(p.x-prev.x)/(COS*view.ppd);view.cy+=(p.y-prev.y)/view.ppd;$("tip").style.display="none";draw()}}
 else if(ptrs.size===2){const n=pinfo(),o=tg.info||n;tg.moved=true;
  const lo=toLon(o.mx),la=toLat(o.my);view.ppd=Math.max(20,Math.min(8000,view.ppd*n.d/o.d));
  view.cx=lo-(n.mx-W/2)/(COS*view.ppd);view.cy=la+(n.my-H/2)/view.ppd;tg.info=n;$("tip").style.display="none";draw()}});
function pend(e){if(e.pointerType==="mouse")return;const was=ptrs.size;const p=ptrs.get(e.pointerId);ptrs.delete(e.pointerId);
 if(was===1&&tg&&!tg.moved&&Date.now()-tg.t<600&&p){const i=cellAt(p.x,p.y);
  if(i>=0){sel=i;draw();strip();showTip(i,p.x,p.y)}else $("tip").style.display="none"}
 if(ptrs.size===0)tg=null;else if(tg)tg.info=pinfo()}
cv.addEventListener("pointerup",pend);cv.addEventListener("pointercancel",pend);
cv.addEventListener("wheel",e=>{e.preventDefault();const r=cv.getBoundingClientRect();const x=e.clientX-r.left,y=e.clientY-r.top;
 const lo=toLon(x),la=toLat(y);const f=Math.exp(-e.deltaY*0.0015);view.ppd=Math.max(20,Math.min(8000,view.ppd*f));
 view.cx=lo-(x-W/2)/(COS*view.ppd);view.cy=la+(y-H/2)/view.ppd;draw()},{passive:false});
function zoomBy(f){view.ppd=Math.max(20,Math.min(8000,view.ppd*f));draw()}
$("zi").onclick=()=>zoomBy(1.5);$("zo").onclick=()=>zoomBy(1/1.5);$("zr").onclick=()=>fit(FULL);
["bound","hatch","places","op"].forEach(id=>$(id).oninput=draw);
[["badmin","admin"],["bcatch","catch"]].forEach(([id,k])=>{const b=(D.bounds||{})[k],el=$(id);
 if(!b||!b.features){el.disabled=true;el.parentElement.style.opacity=".5";el.parentElement.style.cursor="not-allowed";
  el.parentElement.title="Not available: "+(b&&b.missing?"add "+b.missing+" (see README)":"no boundary file")}
 el.oninput=()=>{draw();strip()}});
window.addEventListener("resize",()=>{draw()});
window.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT"||e.target.tagName==="SELECT")return;
 if(e.key==="ArrowRight"){day=Math.min(D.dates.length-1,day+1)}else if(e.key==="ArrowLeft"){day=Math.max(0,day-1)}else return;build();draw();strip()});
$("play").onclick=()=>{if(timer){clearInterval(timer);timer=null;$("play").innerHTML="&#9654; Play";return}
 $("play").innerHTML="&#10074;&#10074; Pause";timer=setInterval(()=>{day=(day+1)%D.dates.length;build();draw();strip()},1100)};
// regions + search
const rs=$("region");Object.keys(D.regions).forEach(k=>rs.insertAdjacentHTML("beforeend",`<option>${k}</option>`));
rs.onchange=()=>fit(D.regions[rs.value]);
D.places.forEach(p=>$("plist").insertAdjacentHTML("beforeend",`<option value="${p[0]}">`));
$("search").onchange=e=>{const p=D.places.find(q=>q[0].toLowerCase()===e.target.value.toLowerCase())||D.places.find(q=>q[0].toLowerCase().startsWith(e.target.value.toLowerCase()));
 if(!p)return;view.cx=p[2];view.cy=p[1];view.ppd=Math.max(view.ppd,900);const i=cellIndex.get(key(p[1],p[2]));if(i!==undefined){sel=i;strip()}draw()};
$("save").onclick=()=>{const c=document.createElement("canvas");c.width=cv.width;c.height=cv.height+Math.round(46*dpr);const x=c.getContext("2d");
 x.fillStyle="#4a4f55";x.fillRect(0,0,c.width,Math.round(46*dpr));x.fillStyle="#fff";x.font=`bold ${16*dpr}px 'Liberation Sans',Arial,'DejaVu Sans',sans-serif`;x.textBaseline="middle";
 x.fillText(D.title+" – "+layer+" – "+D.dlabels[day]+"   ("+D.subtitle+")",12*dpr,23*dpr);x.drawImage(cv,0,Math.round(46*dpr));
 c.toBlob(b=>{const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download=`fire_danger_${layer}_${D.dates[day]}.png`;a.click()})};
build();setTimeout(()=>{draw();fit(FULL);strip()},0);
</script></body></html>'''
