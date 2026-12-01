"""'Your own layers': any light shapefile, GeoJSON, KML, GeoPackage or Latitude/Longitude CSV the user
uploads (gauges, dams, canals, wells, project points…) is clipped to the catchment and summarised."""
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from .common import ModuleResult

COLOURS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf", "#999999"]


def run(ct, uploads):
    """uploads: list of (layer name, GeoDataFrame in EPSG:4326)."""
    r = ModuleResult("Your own layers")
    poly = ct.boundary.geometry.iloc[0]
    utm = ct.grid.crs
    rows = []
    fig, ax = plt.subplots(figsize=(7, 6))
    ct.boundary.to_crs(utm).boundary.plot(ax=ax, color="black", lw=1.2)
    if ct.stream_lines is not None and len(ct.stream_lines):
        ct.stream_lines.to_crs(utm).plot(ax=ax, color="#9ecae1", lw=0.5)
    from matplotlib.lines import Line2D
    handles = []
    for i, (name, g) in enumerate(uploads):
        g = g[g.geometry.notna() & ~g.geometry.is_empty]
        inside = g[g.intersects(poly)].copy()
        col = COLOURS[i % len(COLOURS)]
        row = {"Layer": name, "Features in the file": len(g), "Features inside the catchment": len(inside)}
        if len(inside):
            kinds = inside.geometry.geom_type.str.replace("Multi", "")
            clip = inside.copy()
            clip["geometry"] = [geom if geom.geom_type == "Point" else geom.intersection(poly) for geom in inside.geometry]
            cu = clip.to_crs(utm)
            if (kinds == "LineString").any():
                row["Length inside (km)"] = round(cu[kinds.values == "LineString"].length.sum() / 1000, 2)
            if (kinds == "Polygon").any():
                row["Area inside (km²)"] = round(cu[kinds.values == "Polygon"].area.sum() / 1e6, 3)
            tab = pd.DataFrame(clip.drop(columns="geometry")).head(1000)
            pts = clip.geometry.representative_point()
            tab["Latitude"], tab["Longitude"] = pts.y.round(5).values[:len(tab)], pts.x.round(5).values[:len(tab)]
            r.tables[f"{name} (inside the catchment)"] = tab.reset_index(drop=True)
            r.layers[name] = clip.assign(Type=name, Name=clip.get("Name", clip.get("name", "")))
            if (kinds == "Point").all():
                ax.scatter(cu.geometry.x, cu.geometry.y, s=22, c=col, edgecolor="k", zorder=5)
                handles.append(Line2D([], [], color=col, marker="o", ls="", label=name))
            else:
                cu.plot(ax=ax, color=col, lw=1.2, alpha=0.8)
                handles.append(Line2D([], [], color=col, lw=2, label=name))
        rows.append(row)
    r.tables["Your layers: summary"] = pd.DataFrame(rows)
    if handles:
        ax.legend(handles=handles, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    ax.set_title("Your own layers in the catchment"); ax.set_axis_off()
    r.fig("Your layers map", fig)
    for row in rows:
        r.metric(row["Layer"], row["Features inside the catchment"], "features inside")
    r.notes.append("Your layers are only used in this session; nothing is stored on the server.")
    return r
