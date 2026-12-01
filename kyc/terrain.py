"""Module 1: Terrain and shape (morphometry)."""
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .common import ModuleResult, plot_raster, class_area_table
from .catchment import OFFSETS, step_length

SLOPE_CLASSES = [(0, 2, "Nearly level (0–2 %)"), (2, 5, "Gentle (2–5 %)"),
                 (5, 10, "Moderate (5–10 %)"), (10, 15, "Strong (10–15 %)"),
                 (15, 30, "Moderately steep (15–30 %)"), (30, 60, "Steep (30–60 %)"),
                 (60, 1e9, "Very steep (over 60 %)")]
SLOPE_COLOURS = ["#1a9850", "#91cf60", "#d9ef8b", "#fee08b", "#fc8d59", "#d73027", "#7f0000"]
ASPECT_NAMES = ["North", "North-east", "East", "South-east", "South", "South-west", "West", "North-west"]
ASPECT_COLOURS = ["#e41a1c", "#ff7f00", "#ffff33", "#4daf4a", "#00ced1", "#377eb8", "#984ea3", "#f781bf"]


def slope_aspect(dem, res):
    gy, gx = np.gradient(dem.astype("float64"), res)
    slope_rad = np.arctan(np.hypot(gx, gy))
    # aspect = compass direction the slope faces (downhill), clockwise from north.
    # rows run south, so the downhill north component is +gy and the east component is -gx
    aspect = (np.degrees(np.arctan2(-gx, gy)) + 360) % 360
    return slope_rad, aspect


def run(ct):
    r = ModuleResult("Terrain and shape")
    g, m = ct.grid, ct.mask
    res = g.res
    dem = ct.dem.astype("float64")  # raw DEM (not burned or filled) for elevation statistics
    z = dem[m]
    A = ct.area_km2
    bnd = ct.boundary.to_crs(g.crs).geometry.iloc[0]
    P = bnd.length / 1000.0
    # basin length: farthest boundary point from the outlet (straight line)
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", g.crs, always_xy=True)
    ox, oy = tr.transform(*ct.outlet)
    coords = np.array(bnd.exterior.coords) if bnd.geom_type == "Polygon" else \
        np.vstack([np.array(p.exterior.coords) for p in bnd.geoms])
    Lb = float(np.max(np.hypot(coords[:, 0] - ox, coords[:, 1] - oy))) / 1000.0
    L = float(np.nanmax(ct.dist[m])) / 1000.0  # longest flow path
    cen = ct.boundary.geometry.iloc[0].centroid

    # --- stream network numbers by order
    order = ct.order
    steps = step_length(ct.fdir, res)
    rows_out = []
    max_o = int(order.max())
    # downstream order of each cell
    down_order = np.zeros_like(order)
    for code, (dr, dc) in OFFSETS.items():
        sel = (ct.fdir == code) & (order > 0)
        rr, cc = np.nonzero(sel)
        r2, c2 = rr + dr, cc + dc
        ok = (r2 >= 0) & (r2 < order.shape[0]) & (c2 >= 0) & (c2 < order.shape[1])
        down_order[rr[ok], cc[ok]] = order[r2[ok], c2[ok]]
    for u in range(1, max_o + 1):
        cells = order == u
        n_seg = int(np.sum(cells & (down_order != u)))
        length = float(np.sum(steps[cells])) / 1000.0
        rows_out.append({"Stream order": u, "Number of segments": n_seg,
                         "Total length (km)": round(length, 2),
                         "Mean segment length (km)": round(length / n_seg, 3) if n_seg else np.nan})
    so = pd.DataFrame(rows_out, columns=["Stream order", "Number of segments", "Total length (km)",
                                         "Mean segment length (km)"])
    rb = []
    for i in range(len(so) - 1):
        n1, n2 = so.loc[i, "Number of segments"], so.loc[i + 1, "Number of segments"]
        rb.append(n1 / n2 if n2 else np.nan)
    so["Bifurcation ratio"] = rb + [np.nan]
    so["Bifurcation ratio"] = so["Bifurcation ratio"].round(2)
    Nu = so["Number of segments"].sum()
    Lu = so["Total length (km)"].sum()
    Dd = Lu / A
    Fs = Nu / A
    Rbm = float(np.nanmean(rb)) if rb else np.nan

    # --- relief
    H = (z.max() - z.min())
    Hkm = H / 1000.0
    HI = (z.mean() - z.min()) / H if H > 0 else np.nan

    # --- slope and aspect
    slope_rad, aspect = slope_aspect(ct.dem, res)
    slope_pct = np.tan(slope_rad) * 100
    slope_deg = np.degrees(slope_rad)

    # main channel slope (10–85 method) and time of concentration
    fp = ct.flowpath.sort_values("Distance from outlet (km)")
    Lm = fp["Distance from outlet (km)"].max() * 1000
    e10 = np.interp(0.10 * Lm, fp["Distance from outlet (km)"] * 1000, fp["Elevation (m)"])
    e85 = np.interp(0.85 * Lm, fp["Distance from outlet (km)"] * 1000, fp["Elevation (m)"])
    S1085 = max((e85 - e10) / (0.75 * Lm), 1e-5)
    Hfp = max(fp["Elevation (m)"].max() - fp["Elevation (m)"].min(), 0.1)
    S_avg = max(Hfp / Lm, 1e-5)
    tc_kirpich = 0.0195 * (Lm ** 0.77) * (S_avg ** -0.385) / 60.0       # hours
    tc_ccp = (0.87 * (Lm / 1000) ** 3 / Hfp) ** 0.385                   # hours
    tc_giandotti = (4 * math.sqrt(A) + 1.5 * Lm / 1000) / (0.8 * math.sqrt(max(z.mean() - z.min(), 0.1)))

    # --- metrics
    r.metric("Area", round(A, 2), "km²")
    r.metric("Perimeter", round(P, 2), "km")
    r.metric("Basin length", round(Lb, 2), "km")
    r.metric("Longest flow path", round(L, 2), "km")
    r.metric("Centroid", f"{cen.y:.4f} N, {cen.x:.4f} E", "")
    r.metric("Outlet", f"{ct.outlet[1]:.4f} N, {ct.outlet[0]:.4f} E", "")
    r.metric("Minimum elevation", round(float(z.min()), 1), "m")
    r.metric("Mean elevation", round(float(z.mean()), 1), "m")
    r.metric("Maximum elevation", round(float(z.max()), 1), "m")
    r.metric("Mean slope", round(float(np.mean(slope_deg[m])), 2), "degrees")
    r.metric("Highest stream order", max_o, "")
    r.metric("Drainage density", round(Dd, 3), "km/km²")

    def row(group, name, value, unit, meaning):
        return {"Group": group, "Parameter": name, "Value": value, "Unit": unit, "What it tells you": meaning}

    rows = [
        row("Basic", "Area (A)", round(A, 2), "km²", "Size of the land that drains to the outlet"),
        row("Basic", "Perimeter (P)", round(P, 2), "km", "Length of the catchment boundary"),
        row("Basic", "Basin length (Lb)", round(Lb, 2), "km", "Straight distance from outlet to the farthest boundary point"),
        row("Basic", "Longest flow path (L)", round(L, 2), "km", "Path a drop travels from the farthest point to the outlet"),
        row("Shape", "Form factor (Rf = A / Lb²)", round(A / Lb ** 2, 3), "-", "Near 0.79 means round; low means long and narrow"),
        row("Shape", "Circularity ratio (Rc = 4πA / P²)", round(4 * math.pi * A / P ** 2, 3), "-", "1 is a perfect circle; higher means quicker flood peaks"),
        row("Shape", "Elongation ratio (Re)", round((2 / Lb) * math.sqrt(A / math.pi), 3), "-", "Above 0.9 circular, 0.8–0.9 oval, 0.7–0.8 less elongated, below 0.7 elongated"),
        row("Shape", "Compactness coefficient (Cc)", round(P / (2 * math.sqrt(math.pi * A)), 3), "-", "1 is a circle; larger values mean an irregular shape"),
        row("Drainage", "Total stream segments (Nu)", int(Nu), "count", f"Streams drawn where more than {ct.stream_threshold_km2:g} km² drains in"),
        row("Drainage", "Total stream length (Lu)", round(Lu, 2), "km", "Sum of all stream lengths"),
        row("Drainage", "Mean bifurcation ratio (Rbm)", round(Rbm, 2), "-", "3–5 is normal; higher values hint at structural control"),
        row("Drainage", "Drainage density (Dd)", round(Dd, 3), "km/km²", "How closely spaced the streams are"),
        row("Drainage", "Stream frequency (Fs)", round(Fs, 3), "per km²", "Number of streams per unit area"),
        row("Drainage", "Drainage texture (T = Nu / P)", round(Nu / P, 3), "per km", "Below 2 very coarse, 2–4 coarse, 4–6 moderate, 6–8 fine, above 8 very fine"),
        row("Drainage", "Length of overland flow (Lg = 1 / 2Dd)", round(1 / (2 * Dd), 3), "km", "Distance water flows over land before reaching a stream"),
        row("Drainage", "Constant of channel maintenance (1 / Dd)", round(1 / Dd, 3), "km²/km", "Area needed to keep 1 km of stream"),
        row("Relief", "Basin relief (H)", round(H, 1), "m", "Highest point minus outlet height"),
        row("Relief", "Relief ratio (Rh = H / Lb)", round(Hkm / Lb, 4), "-", "Overall steepness of the catchment"),
        row("Relief", "Ruggedness number (Rn = H × Dd)", round(Hkm * Dd, 3), "-", "High values mean steep and well dissected land"),
        row("Relief", "Hypsometric integral (HI)", round(HI, 3), "-", "Above 0.6 young, 0.35–0.6 mature, below 0.35 old (eroded) landscape"),
        row("Relief", "Mean slope", round(float(np.mean(slope_deg[m])), 2), "degrees", "Average steepness of the land"),
        row("Channel", "Main channel slope (10–85 method)", round(S1085 * 1000, 3), "m/km", "Slope between 10 % and 85 % of the main channel length"),
        row("Timing", "Time of concentration, Kirpich", round(tc_kirpich, 2), "hours", "Kirpich (1940) formula"),
        row("Timing", "Time of concentration, California Culvert Practice", round(tc_ccp, 2), "hours", "California Culvert Practice (1942) formula"),
        row("Timing", "Time of concentration, Giandotti", round(tc_giandotti, 2), "hours", "Giandotti (1934) formula, suited to larger basins"),
    ]
    morph = pd.DataFrame(rows)
    r.tables["Morphometric parameters"] = morph
    r.tables["Stream order summary"] = so

    # --- slope classes
    rows_s = []
    for (lo, hi, name) in SLOPE_CLASSES:
        a = np.sum((slope_pct >= lo) & (slope_pct < hi) & m) * g.cell_area_km2
        rows_s.append({"Slope class": name, "Area (km²)": round(a, 2), "Share of catchment (%)": round(100 * a / A, 2)})
    r.tables["Slope classes"] = pd.DataFrame(rows_s)
    asp_cls = (((aspect + 22.5) % 360) // 45).astype(int)
    flat = slope_pct < 1
    rows_a = []
    for i, nm in enumerate(ASPECT_NAMES):
        a = np.sum((asp_cls == i) & m & ~flat) * g.cell_area_km2
        rows_a.append({"Aspect": nm, "Area (km²)": round(a, 2), "Share of catchment (%)": round(100 * a / A, 2)})
    rows_a.append({"Aspect": "Flat (slope under 1 %)", "Area (km²)": round(np.sum(flat & m) * g.cell_area_km2, 2),
                   "Share of catchment (%)": round(100 * np.sum(flat & m) * g.cell_area_km2 / A, 2)})
    r.tables["Aspect classes"] = pd.DataFrame(rows_a)

    # --- hypsometric curve and elevation bands
    zs = np.sort(z)[::-1]
    rel_area = np.arange(1, len(zs) + 1) / len(zs)
    rel_h = (zs - z.min()) / H if H > 0 else zs * 0
    pick = np.linspace(0, len(zs) - 1, 101).astype(int)
    hyp = pd.DataFrame({"Relative area (a/A)": rel_area[pick].round(3),
                        "Relative height (h/H)": rel_h[pick].round(3),
                        "Elevation (m)": zs[pick].round(1)})
    r.tables["Hypsometric curve"] = hyp
    bands = np.linspace(z.min(), z.max(), 11)
    eb = []
    for i in range(10):
        a = np.sum((dem >= bands[i]) & (dem < bands[i + 1] + (1e-6 if i == 9 else 0)) & m) * g.cell_area_km2
        eb.append({"Elevation band (m)": f"{bands[i]:.0f}–{bands[i+1]:.0f}", "Area (km²)": round(a, 2),
                   "Share of catchment (%)": round(100 * a / A, 2)})
    r.tables["Elevation bands"] = pd.DataFrame(eb)

    # --- profile table (thinned)
    prof = fp[["Distance from outlet (km)", "Elevation (m)"]].copy()
    if len(prof) > 400:
        prof = prof.iloc[np.linspace(0, len(prof) - 1, 400).astype(int)]
    r.tables["Longest flow path profile"] = prof.round(3)

    # --- figures
    dm = np.where(m, ct.dem, np.nan)
    r.fig("Elevation map", plot_raster(dm, g, ct.boundary, "Elevation (m)", cmap="terrain",
                                       label="Elevation (m)", streams=ct.stream_lines, points=_outlet_gdf(ct)))
    so_map = np.where(ct.order > 0, ct.order, np.nan)
    blues = ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b", "#041a3d", "#000000", "#000000"]
    r.fig("Stream order map", plot_raster(so_map, g, ct.boundary, "Strahler stream order",
                                          classes=[(i, f"Order {i}", blues[i - 1]) for i in range(1, max_o + 1)]))
    scls = np.full(slope_pct.shape, np.nan)
    for i, (lo, hi, _) in enumerate(SLOPE_CLASSES):
        scls[(slope_pct >= lo) & (slope_pct < hi)] = i + 1
    scls[~m] = np.nan
    r.fig("Slope map", plot_raster(scls, g, ct.boundary, "Slope classes",
                                   classes=[(i + 1, c[2], SLOPE_COLOURS[i]) for i, c in enumerate(SLOPE_CLASSES)]))
    acls = np.where(m, asp_cls + 1, np.nan).astype("float32")
    acls[flat & m] = 9
    r.fig("Aspect map", plot_raster(acls, g, ct.boundary, "Aspect (direction the slope faces)",
                                    classes=[(i + 1, n, ASPECT_COLOURS[i]) for i, n in enumerate(ASPECT_NAMES)] +
                                    [(9, "Flat", "#bdbdbd")]))
    # TWI
    tanb = np.maximum(np.tan(slope_rad), 0.001)
    twi = np.log((ct.acc + 1) * res / tanb)
    twi = np.where(m, twi, np.nan)
    r.fig("Topographic wetness index map", plot_raster(twi, g, ct.boundary, "Topographic wetness index (TWI)",
                                                       cmap="YlGnBu", label="TWI (higher = wetter)",
                                                       vmin=np.nanpercentile(twi, 2), vmax=np.nanpercentile(twi, 98)))
    r.metric("Mean topographic wetness index", round(float(np.nanmean(twi)), 2), "")

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot(rel_area, rel_h, color="#2166ac", lw=2)
    ax.fill_between(rel_area, rel_h, color="#2166ac", alpha=0.12)
    ax.plot([0, 1], [1, 0], ls="--", color="grey", lw=0.8)
    ax.set_xlabel("Relative area (a/A)"); ax.set_ylabel("Relative height (h/H)")
    ax.set_title(f"Hypsometric curve (HI = {HI:.3f})"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    r.fig("Hypsometric curve", fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(fp["Distance from outlet (km)"], fp["Elevation (m)"], color="#8c510a", lw=1.6)
    ax.set_xlabel("Distance from outlet (km)"); ax.set_ylabel("Elevation (m)")
    ax.set_title("Longitudinal profile of the longest flow path"); ax.grid(alpha=0.3)
    ax.invert_xaxis()
    r.fig("Longitudinal profile", fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.semilogy(so["Stream order"], so["Number of segments"].replace(0, np.nan), "o-", label="Number of segments")
    ax.set_xlabel("Stream order"); ax.set_ylabel("Number of segments (log scale)")
    ax.set_title("Horton's law of stream numbers"); ax.grid(alpha=0.3, which="both")
    ax.set_xticks(so["Stream order"])
    r.fig("Stream numbers by order", fig)

    r.extra.update(dict(area=A, perimeter=P, basin_length=Lb, flow_length=L, mean_elev=float(z.mean()),
                        min_elev=float(z.min()), max_elev=float(z.max()), mean_slope_deg=float(np.mean(slope_deg[m])),
                        max_order=max_o, Dd=Dd, HI=HI, Rbm=Rbm, Re=(2 / Lb) * math.sqrt(A / math.pi),
                        Rc=4 * math.pi * A / P ** 2, tc=tc_kirpich, tc_ccp=tc_ccp, tc_giandotti=tc_giandotti, slope_rad=slope_rad.astype("float32")))
    r.notes.append(f"Streams are drawn wherever more than {ct.stream_threshold_km2:g} km² of land drains into a cell. "
                   "Changing this threshold changes stream counts, drainage density and orders, so report it with your results.")
    return r


def _outlet_gdf(ct):
    import geopandas as gpd
    from shapely.geometry import Point
    return gpd.GeoDataFrame(geometry=[Point(*ct.outlet)], crs="EPSG:4326")
