"""Subbasins and stream reaches (SWAT style), shown as their own results tab."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .common import ModuleResult


def run(ct):
    r = ModuleResult("Subbasins and streams")
    if getattr(ct, "subbasins", None) is None or ct.subbasins is None or not len(ct.subbasins):
        r.errors.append("No subbasins were made. Choose a smaller stream threshold in Step 2.")
        return r
    sb = ct.subbasins
    t = ct.sub_table.copy()
    r.metric("Stream threshold", ct.stream_threshold_km2, "km² draining into a cell")
    r.metric("Number of subbasins", len(t), "")
    r.metric("Mean subbasin area", round(t["Area (km²)"].mean(), 2), "km²")
    r.metric("Smallest / largest subbasin", f"{t['Area (km²)'].min():.2f} / {t['Area (km²)'].max():.2f}", "km²")
    r.metric("Total reach length", round(t["Reach length (km)"].sum(), 1), "km")
    r.metric("Highest stream order", int(t["Stream order of reach"].max()), "")
    if getattr(ct, "n_unassigned", 0):
        a = ct.n_unassigned * ct.grid.cell_area_km2
        r.notes.append(f"{a:.2f} km² of the boundary drains out of it somewhere other than the outlet, so it is not in any subbasin.")
    if getattr(ct, "n_merged", 0):
        r.notes.append(f"{ct.n_merged} sliver subbasin(s) smaller than 5 % of the threshold area (where two junctions "
                       "sit next to each other) were merged into the subbasin downstream.")
    r.tables["Subbasin table"] = t

    # map with numbers
    utm = ct.grid.crs
    s = sb.to_crs(utm)
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    cmap = plt.get_cmap("tab20")
    s.plot(ax=ax, color=[cmap(i % 20) for i in range(len(s))], edgecolor="white", linewidth=0.6, alpha=0.85)
    if ct.stream_lines is not None and len(ct.stream_lines):
        sl = ct.stream_lines.to_crs(utm)
        sl.plot(ax=ax, color="#08306b", linewidth=0.4 + 0.35 * sl["Stream order"].clip(upper=7))
    if len(s) <= 300:
        fs = 7 if len(s) < 60 else 5
        for _, row in s.iterrows():
            p = row.geometry.representative_point()
            ax.text(p.x, p.y, str(row["Subbasin"]), fontsize=fs, ha="center", va="center", color="black",
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.6))
    from shapely.geometry import Point
    import geopandas as gpd
    o = gpd.GeoSeries([Point(*ct.outlet)], crs="EPSG:4326").to_crs(utm)
    ax.scatter(o.x, o.y, s=60, c="red", edgecolor="white", zorder=5)
    ax.set_title(f"{len(s)} subbasins (stream threshold {ct.stream_threshold_km2:g} km²)")
    ax.set_axis_off()
    r.fig("Subbasin map", fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(t["Area (km²)"], bins=min(30, max(5, len(t) // 3)), color="#6baed6", edgecolor="white")
    ax.set_xlabel("Subbasin area (km²)"); ax.set_ylabel("Number of subbasins"); ax.set_title("Subbasin sizes")
    ax.grid(alpha=0.3, axis="y")
    r.fig("Subbasin sizes", fig)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    sc = ax.scatter(t["Mean elevation (m)"], t["Mean slope (degrees)"], s=10 + 4 * np.sqrt(t["Area (km²)"]),
                    c=t["Stream order of reach"], cmap="viridis", alpha=0.8)
    fig.colorbar(sc, ax=ax, label="Stream order")
    ax.set_xlabel("Mean elevation (m)"); ax.set_ylabel("Mean slope (degrees)")
    ax.set_title("Subbasins by elevation and slope (dot size = area)"); ax.grid(alpha=0.3)
    r.fig("Subbasin elevation and slope", fig)

    # how the count changes with the threshold
    try:
        from .catchment import estimate_subbasin_count
        A = ct.area_km2
        lo = max(ct.grid.cell_area_km2 * 20, A / 5000)
        ths = np.unique(np.round(np.geomspace(lo, max(lo * 2, A / 4), 12), 3))
        cnt = [estimate_subbasin_count(ct, th) for th in ths]
        r.tables["Threshold and number of subbasins"] = pd.DataFrame(
            {"Stream threshold (km²)": ths, "About this many subbasins": cnt})
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.loglog(ths, cnt, "o-", color="#2171b5")
        ax.axvline(ct.stream_threshold_km2, color="red", ls="--", lw=1, label="Your threshold")
        ax.set_xlabel("Stream threshold (km², log scale)"); ax.set_ylabel("Number of subbasins (log scale)")
        ax.set_title("Choosing a threshold"); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.3, which="both")
        r.fig("Threshold and subbasin count", fig)
    except Exception as e:  # noqa: BLE001
        r.errors.append(f"Threshold curve skipped: {e}")

    r.notes.append("Each subbasin is the land that drains into one stream reach. A reach runs from a stream source or "
                   "junction down to the next junction, as in ArcSWAT and QSWAT. Subbasin 1 is at the outlet; "
                   "numbers grow upstream. 'Flows into subbasin' gives the routing order (0 means it drains out of the catchment at the outlet).")
    r.notes.append("A smaller threshold gives more streams and more, smaller subbasins. For SWAT, people often choose "
                   "a threshold of about 1–5 % of the catchment area, giving roughly 20–100 subbasins.")
    r.extra["n_sub"] = len(t)
    return r
