"""Module 6: Soil erosion (RUSLE) and hazards (flood-prone low land)."""
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rasterio.warp import reproject
from rasterio.enums import Resampling

from .common import ModuleResult, plot_raster

EROSION_CLASSES = [(0, 5, "Slight (0–5)", "#1a9850"), (5, 10, "Moderate (5–10)", "#91cf60"),
                   (10, 20, "High (10–20)", "#fee08b"), (20, 40, "Very high (20–40)", "#fc8d59"),
                   (40, 80, "Severe (40–80)", "#d73027"), (80, 1e12, "Very severe (over 80)", "#7f0000")]
HAND_CLASSES = [(0, 2, "0–2 m (very flood-prone)", "#08306b"), (2, 5, "2–5 m (flood-prone)", "#2171b5"),
                (5, 10, "5–10 m", "#6baed6"), (10, 20, "10–20 m", "#c6dbef"), (20, 1e9, "Over 20 m (high ground)", "#f7f7f7")]


def _to_grid(arr, src_grid, dst_grid, method=Resampling.bilinear):
    out = np.full(dst_grid.shape, np.nan, dtype="float32")
    reproject(arr.astype("float32"), out, src_transform=src_grid.transform, src_crs=src_grid.crs,
              dst_transform=dst_grid.transform, dst_crs=dst_grid.crs, resampling=method,
              src_nodata=np.nan, dst_nodata=np.nan)
    return out


def contour_p(slope_pct):
    p = np.ones_like(slope_pct)
    for lo, hi, v in [(0, 2, 0.6), (2, 8, 0.5), (8, 12, 0.6), (12, 16, 0.7), (16, 20, 0.8), (20, 25, 0.9)]:
        p[(slope_pct >= lo) & (slope_pct < hi)] = v
    return p


def run(ct, met=None, soil=None, crops=None, lc=None, terrain=None):
    r = ModuleResult("Erosion and hazards")
    g, m = ct.grid, ct.mask
    res = g.res

    # ---------------- HAND (flood-prone land)
    if ct.hand is not None:
        h = ct.hand
        cls = np.full(h.shape, np.nan)
        rows = []
        for i, (lo, hi, nm, _) in enumerate(HAND_CLASSES):
            sel = (h >= lo) & (h < hi) & m
            cls[sel] = i + 1
            a = sel.sum() * g.cell_area_km2
            rows.append({"Height above nearest drainage": nm, "Area (km²)": round(a, 2),
                         "Share of catchment (%)": round(100 * a / ct.area_km2, 2)})
        r.tables["Height above nearest drainage (HAND)"] = pd.DataFrame(rows)
        low = np.sum((h < 5) & m) * g.cell_area_km2
        r.metric("Low land within 5 m of a stream (HAND)", round(low, 2), f"km² ({100 * low / ct.area_km2:.1f} %)")
        r.fig("Flood-prone low land map (HAND)", plot_raster(cls, g, ct.boundary, "Height above nearest drainage",
                                                             classes=[(i + 1, c[2], c[3]) for i, c in enumerate(HAND_CLASSES)],
                                                             streams=ct.stream_lines))

    # ---------------- RUSLE
    if met is None or soil is None:
        r.notes.append("Soil erosion needs the meteorology and soil modules; switch them on to see RUSLE results.")
        return r
    P = met.extra["mean_P"]
    R = 79 + 0.363 * P
    K = _to_grid(soil.extra["kf"], soil.extra["grid"], g)
    K = np.where(np.isnan(K), np.nanmean(K), K)
    slope_rad = terrain.extra["slope_rad"] if terrain is not None else None
    if slope_rad is None:
        from .terrain import slope_aspect
        slope_rad, _ = slope_aspect(ct.dem, res)
    As = np.minimum((ct.acc + 1) * res, 300.0)
    LS = (As / 22.13) ** 0.4 * (np.sin(slope_rad) / 0.0896) ** 1.3
    # C factor from NDVI (van der Knijff et al., 2000), otherwise from land cover
    if crops is not None and "ndvi_mean" in crops.extra:
        nd = _to_grid(crops.extra["ndvi_mean"], crops.extra["ndvi_grid"], g)
        nd = np.clip(np.where(np.isnan(nd), np.nanmean(nd), nd), 0, 0.95)
        C = np.exp(-2 * nd / (1 - nd))
        c_src = "MODIS NDVI"
    elif lc is not None and "worldcover" in lc.extra:
        wc = _to_grid(lc.extra["worldcover"], lc.extra["lulc_grid"], g, Resampling.nearest)
        cmap = {10: 0.003, 20: 0.05, 30: 0.04, 40: 0.28, 50: 0.0, 60: 0.35, 70: 0, 80: 0, 90: 0, 95: 0.003, 100: 0.05}
        C = np.full(g.shape, 0.1, dtype="float32")
        for k, v in cmap.items():
            C[wc == k] = v
        c_src = "land cover table"
    else:
        C = np.full(g.shape, 0.1, dtype="float32")
        c_src = "a single average value"
    Pf = np.ones(g.shape, dtype="float32")
    if lc is not None and "worldcover" in lc.extra:
        wc = _to_grid(lc.extra["worldcover"], lc.extra["lulc_grid"], g, Resampling.nearest)
        crop = wc == 40
        Pf[crop] = contour_p(np.tan(slope_rad) * 100)[crop]
        C[(wc == 80) | (wc == 50)] = 0
    A = R * K * LS * C * Pf
    A[~m] = np.nan
    A = np.minimum(A, 500)
    mean_A = float(np.nanmean(A))
    total_t = mean_A * ct.area_km2 * 100  # t/year
    Akm2 = ct.area_km2
    sdr = min(1.0, 0.41 * Akm2 ** -0.3)  # Boyce (1975)
    r.extra.update(dict(mean_A=mean_A, R=R, P=P, sdr=sdr))
    r.metric("Rainfall erosivity R", round(R, 0), "MJ·mm/ha·h·year")
    r.metric("Mean soil loss (RUSLE)", round(mean_A, 2), "t/ha/year")
    r.metric("Gross soil erosion", round(total_t / 1000, 1), "thousand t/year")
    r.metric("Sediment delivery ratio (Boyce)", round(sdr, 3), "")
    r.metric("Sediment yield at outlet (estimate)", round(total_t * sdr / 1000, 1), "thousand t/year")
    rows = []
    cls = np.full(A.shape, np.nan)
    for i, (lo, hi, nm, _) in enumerate(EROSION_CLASSES):
        sel = (A >= lo) & (A < hi) & m
        cls[sel] = i + 1
        a = sel.sum() * g.cell_area_km2
        rows.append({"Soil loss class (t/ha/year)": nm, "Area (km²)": round(a, 2),
                     "Share of catchment (%)": round(100 * a / ct.area_km2, 2)})
    r.tables["Soil erosion classes (RUSLE)"] = pd.DataFrame(rows)
    fac = []
    for nm, arr, u in [("R (rainfall erosivity)", np.full(g.shape, R), "MJ·mm/ha·h·year"), ("K (soil erodibility)", K, "t·ha·h/ha·MJ·mm"),
                       ("LS (slope length and steepness)", LS, "-"), ("C (cover)", C, "-"), ("P (support practice)", Pf, "-"),
                       ("A (soil loss)", A, "t/ha/year")]:
        v = arr[m]
        fac.append({"Factor": nm, "Mean": round(float(np.nanmean(v)), 4), "Minimum": round(float(np.nanmin(v)), 4),
                    "Maximum": round(float(np.nanmax(v)), 4), "Unit": u})
    r.tables["RUSLE factors"] = pd.DataFrame(fac)
    r.fig("Soil erosion map (RUSLE)", plot_raster(cls, g, ct.boundary, "Soil loss, t/ha/year (RUSLE)",
                                                  classes=[(i + 1, c[2], c[3]) for i, c in enumerate(EROSION_CLASSES)]))
    r.fig("LS factor map", plot_raster(np.where(m, LS, np.nan), g, ct.boundary, "Slope length and steepness factor (LS)",
                                       cmap="magma_r", vmin=0, vmax=float(np.nanpercentile(LS[m], 98)), label="LS"))
    r.notes.append(f"RUSLE: R from the Indian relation R = 79 + 0.363 × yearly rainfall (Singh et al., 1981); K from SoilGrids "
                   f"texture and carbon (Williams EPIC equation); LS from the DEM (Moore and Burch, 1986; slope length capped at "
                   f"300 m); C from {c_src}; P from contouring values on cropland. Classes follow Singh et al. (1992). "
                   "Sediment yield uses the Boyce (1975) delivery ratio, so it is only a rough guide.")
    r.notes.append("HAND (height above nearest drainage) shows how high each cell sits above the stream it drains to. "
                   "Land within a few metres of the stream is the first to flood. It is a screening map, not a flood model.")
    return r
