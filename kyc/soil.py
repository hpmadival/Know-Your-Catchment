"""Module 3 (soil): SoilGrids 250 m properties, texture, hydrologic soil group, water holding."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .common import ModuleResult, plot_raster, rasterize_mask, warp_to_grid, class_area_table

SOILGRIDS = "https://files.isric.org/soilgrids/latest/data/{p}/{p}_{d}_mean.vrt"
DEPTHS = [("0-5cm", 5), ("5-15cm", 10), ("15-30cm", 15)]
# property: (label, divide by, unit)
PROPS = {"sand": ("Sand", 10, "%"), "silt": ("Silt", 10, "%"), "clay": ("Clay", 10, "%"),
         "soc": ("Soil organic carbon", 10, "g/kg"), "bdod": ("Bulk density", 100, "g/cm³"),
         "phh2o": ("pH in water", 10, ""), "cfvo": ("Coarse fragments", 10, "% by volume")}

TEXTURES = ["Sand", "Loamy sand", "Sandy loam", "Loam", "Silt loam", "Silt", "Sandy clay loam",
            "Clay loam", "Silty clay loam", "Sandy clay", "Silty clay", "Clay"]
TEXTURE_COLOURS = ["#ffffb2", "#fed976", "#feb24c", "#d9a066", "#addd8e", "#78c679", "#fd8d3c",
                   "#bf812d", "#41ab5d", "#e31a1c", "#238443", "#8c2d04"]
HSG = [(1, "A (high infiltration)", "#1a9641"), (2, "B (moderate)", "#a6d96a"),
       (3, "C (slow)", "#fdae61"), (4, "D (very slow, high runoff)", "#d7191c")]


def usda_texture(sand, silt, clay):
    S, Si, C = sand, silt, clay
    conds = [
        Si + 1.5 * C < 15,
        (Si + 1.5 * C >= 15) & (Si + 2 * C < 30),
        ((C >= 7) & (C < 20) & (S > 52) & (Si + 2 * C >= 30)) | ((C < 7) & (Si < 50) & (Si + 2 * C >= 30)),
        (C >= 7) & (C < 27) & (Si >= 28) & (Si < 50) & (S <= 52),
        ((Si >= 50) & (C >= 12) & (C < 27)) | ((Si >= 50) & (Si < 80) & (C < 12)),
        (Si >= 80) & (C < 12),
        (C >= 20) & (C < 35) & (Si < 28) & (S > 45),
        (C >= 27) & (C < 40) & (S > 20) & (S <= 45),
        (C >= 27) & (C < 40) & (S <= 20),
        (C >= 35) & (S > 45),
        (C >= 40) & (Si >= 40),
        (C >= 40) & (S <= 45) & (Si < 40),
    ]
    out = np.select(conds, list(range(1, 13)), default=0).astype("float32")
    out[np.isnan(S) | np.isnan(C)] = np.nan
    out[out == 0] = 4  # border cases: call them loam
    return out


def saxton_rawls(sand, clay, om):
    """Saxton & Rawls (2006): water held at field capacity and wilting point, and Ksat."""
    S, C, OM = sand / 100, clay / 100, np.clip(om, 0, 8)
    t1500t = -0.024 * S + 0.487 * C + 0.006 * OM + 0.005 * S * OM - 0.013 * C * OM + 0.068 * S * C + 0.031
    t1500 = t1500t + (0.14 * t1500t - 0.02)
    t33t = -0.251 * S + 0.195 * C + 0.011 * OM + 0.006 * S * OM - 0.027 * C * OM + 0.452 * S * C + 0.299
    t33 = t33t + (1.283 * t33t ** 2 - 0.374 * t33t - 0.015)
    ts33t = 0.278 * S + 0.034 * C + 0.022 * OM - 0.018 * S * OM - 0.027 * C * OM - 0.584 * S * C + 0.078
    ts33 = ts33t + (0.636 * ts33t - 0.107)
    ts = t33 + ts33 - 0.097 * S + 0.043
    t1500 = np.clip(t1500, 0.01, None)
    t33 = np.clip(t33, t1500 + 0.005, None)
    B = (np.log(1500) - np.log(33)) / (np.log(t33) - np.log(t1500))
    lam = 1 / B
    ksat = 1930 * np.clip(ts - t33, 0, None) ** (3 - lam)  # mm/h
    return t33, t1500, ts, ksat


def hsg_from_ksat(ksat_mmh):
    """USDA NEH Part 630 Chapter 7 limits (no shallow water table assumed)."""
    out = np.full(ksat_mmh.shape, np.nan, dtype="float32")
    out[ksat_mmh > 144] = 1
    out[(ksat_mmh > 36) & (ksat_mmh <= 144)] = 2
    out[(ksat_mmh > 3.6) & (ksat_mmh <= 36)] = 3
    out[ksat_mmh <= 3.6] = 4
    out[np.isnan(ksat_mmh)] = np.nan
    return out


def k_factor_williams(sand, silt, clay, oc_pct):
    """RUSLE soil erodibility (t·ha·h / ha·MJ·mm) from the EPIC equation of Williams (1995)."""
    fcs = 0.2 + 0.3 * np.exp(-0.256 * sand * (1 - silt / 100))
    fcl = (silt / np.maximum(clay + silt, 1e-3)) ** 0.3
    forg = 1 - 0.25 * oc_pct / (oc_pct + np.exp(3.72 - 2.95 * oc_pct))
    sn1 = 1 - sand / 100
    fhs = 1 - 0.7 * sn1 / (sn1 + np.exp(-5.51 + 22.9 * sn1))
    return fcs * fcl * forg * fhs * 0.1317


def fetch_soilgrids(grid, progress=None):
    from .prefetch import pmap
    if progress: progress(f"SoilGrids: {len(PROPS) * len(DEPTHS)} layers, 7 at a time…")
    jobs = [(p, d) for p in PROPS for d, _ in DEPTHS]
    got = dict(zip(jobs, pmap(lambda pd_: warp_to_grid(SOILGRIDS.format(p=pd_[0], d=pd_[1]), grid, "bilinear",
                                                       nodata=-32768), jobs, workers=7)))
    out = {}
    for p, (label, div, unit) in PROPS.items():
        acc, wsum = None, None
        for d, w in DEPTHS:
            a = got[(p, d)]
            if p in ("bdod", "phh2o"):
                a[a <= 0] = np.nan
            v = a / div
            acc = v * w if acc is None else np.nansum([acc, v * w], axis=0)
            wsum = (~np.isnan(v)) * w if wsum is None else wsum + (~np.isnan(v)) * w
        res = acc / np.where(wsum > 0, wsum, np.nan)
        out[p] = res.astype("float32")
    return out


def run(ct, progress=None, soil=None):
    r = ModuleResult("Soil")
    g = ct.grid.coarser(250)
    m = rasterize_mask(ct.boundary, g)
    if m.sum() == 0:
        m = rasterize_mask(ct.boundary.buffer(0.002), g)
    if soil is None:
        from . import prefetch as P
        if progress: progress("SoilGrids (may already be downloading in the background)…")
        soil = P.get(("soil", P.grid_key(g)), fetch_soilgrids, g)
    sand, silt, clay = soil["sand"], soil["silt"], soil["clay"]
    tot = sand + silt + clay
    sand, silt, clay = 100 * sand / tot, 100 * silt / tot, 100 * clay / tot
    oc_pct = soil["soc"] / 10.0
    om = oc_pct * 1.724
    tex = usda_texture(sand, silt, clay)
    fc, wp, sat, ksat = saxton_rawls(sand, clay, om)
    awc = (fc - wp) * 1000  # mm of water per metre of soil
    hsg = hsg_from_ksat(ksat)
    kf = k_factor_williams(sand, silt, clay, oc_pct)

    rows = []
    for p, (label, _, unit) in PROPS.items():
        v = soil[p][m]
        v = v[~np.isnan(v)]
        if len(v):
            rows.append({"Property (0–30 cm)": label, "Mean": round(float(v.mean()), 2), "Minimum": round(float(v.min()), 2),
                         "Maximum": round(float(v.max()), 2), "Unit": unit})
    for label, arr, unit in [("Field capacity (water content)", fc * 100, "% by volume"),
                             ("Wilting point (water content)", wp * 100, "% by volume"),
                             ("Available water capacity", awc, "mm per metre of soil"),
                             ("Saturated hydraulic conductivity", ksat, "mm/h"),
                             ("RUSLE soil erodibility (K factor)", kf, "t·ha·h / ha·MJ·mm")]:
        v = arr[m]; v = v[~np.isnan(v)]
        if len(v):
            rows.append({"Property (0–30 cm)": label, "Mean": round(float(v.mean()), 4 if "K factor" in label else 2),
                         "Minimum": round(float(v.min()), 4 if "K factor" in label else 2),
                         "Maximum": round(float(v.max()), 4 if "K factor" in label else 2), "Unit": unit})
    r.tables["Soil properties (area summary)"] = pd.DataFrame(rows)
    tex_classes = [(i + 1, n, TEXTURE_COLOURS[i]) for i, n in enumerate(TEXTURES)]
    r.tables["Soil texture classes (USDA)"] = class_area_table(tex, m, tex_classes, g.cell_area_km2, "Texture class")
    r.tables["Hydrologic soil groups"] = class_area_table(hsg, m, HSG, g.cell_area_km2, "Hydrologic soil group")

    def mean_of(a):
        return float(np.nanmean(a[m]))
    t = r.tables["Soil texture classes (USDA)"]
    if not t.empty:
        top = t.sort_values("Area (km²)", ascending=False).iloc[0]
        r.metric("Main soil texture", top["Texture class"], f"{top['Share of catchment (%)']} %")
    h = r.tables["Hydrologic soil groups"]
    if not h.empty:
        top = h.sort_values("Area (km²)", ascending=False).iloc[0]
        r.metric("Main hydrologic soil group", top["Hydrologic soil group"].split(" ")[0], f"{top['Share of catchment (%)']} %")
    r.metric("Sand / silt / clay", f"{mean_of(sand):.0f} / {mean_of(silt):.0f} / {mean_of(clay):.0f}", "%")
    r.metric("Soil organic carbon", round(mean_of(soil['soc']), 1), "g/kg")
    r.metric("Available water capacity", round(mean_of(awc), 0), "mm/m")
    r.metric("Soil pH", round(mean_of(soil['phh2o']), 1), "")

    mm = lambda a: np.where(m, a, np.nan)
    r.fig("Soil texture map", plot_raster(mm(tex), g, ct.boundary, "Soil texture (USDA), 0–30 cm", classes=tex_classes))
    r.fig("Hydrologic soil group map", plot_raster(mm(hsg), g, ct.boundary, "Hydrologic soil group (estimated)", classes=HSG))
    r.fig("Clay content map", plot_raster(mm(clay), g, ct.boundary, "Clay content, 0–30 cm", cmap="YlOrBr", label="Clay (%)"))
    r.fig("Sand content map", plot_raster(mm(sand), g, ct.boundary, "Sand content, 0–30 cm", cmap="YlOrRd", label="Sand (%)"))
    r.fig("Soil organic carbon map", plot_raster(mm(soil["soc"]), g, ct.boundary, "Soil organic carbon, 0–30 cm",
                                                 cmap="Greens", label="g/kg"))
    r.fig("Available water capacity map", plot_raster(mm(awc), g, ct.boundary, "Available water capacity",
                                                      cmap="Blues", label="mm per metre of soil"))
    # texture triangle style scatter: sand vs clay
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(sand[m], clay[m], s=3, alpha=0.3, color="#8c510a")
    ax.set_xlabel("Sand (%)"); ax.set_ylabel("Clay (%)"); ax.set_title("Sand and clay of every 250 m cell")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.grid(alpha=0.3)
    r.fig("Sand against clay", fig)

    r.extra.update(dict(grid=g, mask=m, hsg=hsg, kf=kf, texture=tex, awc=awc, sand=sand, clay=clay, silt=silt,
                        oc=oc_pct, ksat=ksat))
    r.notes.append("Soil values are SoilGrids 2.0 predictions (250 m), averaged over the top 30 cm. "
                   "Hydrologic soil groups are estimated from saturated conductivity (Saxton and Rawls, 2006) using the "
                   "USDA NEH-630 limits, not from a field soil survey. For official work, check against NBSS&LUP soil maps.")
    return r
