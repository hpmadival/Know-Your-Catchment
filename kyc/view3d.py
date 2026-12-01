"""3D view of the catchment.

* Interactive: deck.gl TerrainLayer (AWS Terrain Tiles, free) draped with satellite or map tiles, with the boundary
  and the streams lifted onto the ground from the app's own DEM.
* Picture: a matplotlib 3D surface from the app's DEM (works without any tiles).
"""
import math

import numpy as np

TERRAIN_TILES = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
TEXTURES = {"Satellite (Esri World Imagery)":
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            "Topographic map (OpenTopoMap)": "https://a.tile.opentopomap.org/{z}/{x}/{y}.png",
            "Street map (OpenStreetMap)": "https://tile.openstreetmap.org/{z}/{x}/{y}.png"}


def _sample_z(ct, xs, ys):
    """DEM height at projected coordinates (nearest cell; NaN-safe)."""
    t = ct.grid.transform
    c = ((np.asarray(xs) - t.c) / t.a).astype(int)
    r = ((np.asarray(ys) - t.f) / t.e).astype(int)
    rows, cols = ct.dem.shape
    c = np.clip(c, 0, cols - 1); r = np.clip(r, 0, rows - 1)
    z = ct.dem[r, c].astype(float)
    if np.isnan(z).any():
        z = np.where(np.isnan(z), np.nanmean(ct.dem), z)
    return z


def _lift(ct, geoms_wgs, exaggeration, lift=15.0, tol_m=None):
    """3D paths [[lon, lat, z], …] for lines or polygon outlines."""
    from pyproj import Transformer
    to_utm = Transformer.from_crs("EPSG:4326", ct.grid.crs, always_xy=True)
    paths = []
    for g in geoms_wgs:
        lines = []
        if g.geom_type in ("Polygon", "MultiPolygon"):
            polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
            lines = [list(p.exterior.coords) for p in polys]
        elif g.geom_type == "LineString":
            lines = [list(g.coords)]
        elif g.geom_type == "MultiLineString":
            lines = [list(x.coords) for x in g.geoms]
        for ln in lines:
            if len(ln) < 2:
                continue
            lon = np.array([p[0] for p in ln]); lat = np.array([p[1] for p in ln])
            x, y = to_utm.transform(lon, lat)
            z = _sample_z(ct, x, y) * exaggeration + lift
            paths.append([[float(a), float(b), float(c)] for a, b, c in zip(lon, lat, z)])
    return paths


def view_state(ct):
    x0, y0, x1, y1 = ct.boundary.total_bounds
    span = max(x1 - x0, (y1 - y0) * 1.3, 0.01)
    zoom = max(5.0, min(14.0, math.log2(360 / span) - 0.6))
    return dict(longitude=(x0 + x1) / 2, latitude=(y0 + y1) / 2 - span * 0.12, zoom=zoom, pitch=55, bearing=-15)


def deck(ct, exaggeration=2.0, texture=list(TEXTURES)[0], streams=True):
    import pydeck as pdk
    e = float(exaggeration)
    layers = [pdk.Layer("TerrainLayer", id="terrain", elevation_data=TERRAIN_TILES, texture=TEXTURES[texture],
                        elevation_decoder={"rScaler": 256 * e, "gScaler": e, "bScaler": e / 256, "offset": -32768 * e},
                        max_zoom=14, strategy="no-overlap")]
    simp = ct.boundary.geometry.simplify(0.0004)
    layers.append(pdk.Layer("PathLayer", id="boundary", data=[{"path": p} for p in _lift(ct, simp, e, 25)],
                            get_path="path", get_color=[232, 163, 61], width_min_pixels=3, get_width=3))
    if streams and ct.stream_lines is not None and len(ct.stream_lines):
        sl = ct.stream_lines.to_crs("EPSG:4326")
        order_col = next((c for c in sl.columns if "order" in c.lower()), None)
        data = []
        for _, row in sl.iterrows():
            o = int(row[order_col]) if order_col else 1
            for p in _lift(ct, [row.geometry.simplify(0.0003)], e, 12):
                data.append({"path": p, "w": 1 + o})
        layers.append(pdk.Layer("PathLayer", id="streams", data=data, get_path="path", get_color=[70, 160, 255],
                                get_width="w", width_units="pixels", width_min_pixels=1))
    o = ct.outlet
    oz = _lift(ct, [__import__("shapely.geometry", fromlist=["Point"]).Point(o).buffer(1e-5)], e, 40)
    if oz:
        layers.append(pdk.Layer("ScatterplotLayer", id="outlet",
                                data=[{"p": oz[0][0]}], get_position="p", get_radius=6, radius_units="pixels",
                                get_fill_color=[214, 39, 40]))
    return pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(**view_state(ct)), map_provider=None,
                    map_style=None, tooltip=False)


def picture(ct, exaggeration=2.0, max_side=220, azim=-60, elev=35):
    """A static 3D surface of the DEM with the catchment outline."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    dem = ct.dem
    step = max(1, int(math.ceil(max(dem.shape) / max_side)))
    z = dem[::step, ::step].astype(float)
    z = np.where(np.isnan(z), np.nanmin(z), z)
    m = ct.mask[::step, ::step]
    t = ct.grid.transform
    xs = (t.c + (np.arange(z.shape[1]) * step + 0.5) * t.a) / 1000
    ys = (t.f + (np.arange(z.shape[0]) * step + 0.5) * t.e) / 1000
    X, Y = np.meshgrid(xs, ys)
    ls = LightSource(azdeg=315, altdeg=45)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("land", plt.get_cmap("terrain")(np.linspace(0.25, 0.95, 256)))
    rgb = ls.shade(z, cmap=cmap, vert_exag=exaggeration, blend_mode="soft",
                   vmin=np.nanpercentile(z, 1), vmax=np.nanpercentile(z, 99))
    rgb[~m] = rgb[~m] * 0.45 + 0.55                       # fade the land outside the catchment
    fig = plt.figure(figsize=(9, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, z * exaggeration / 1000, facecolors=rgb, rstride=1, cstride=1, linewidth=0,
                    antialiased=False, shade=False)
    b = ct.boundary.to_crs(ct.grid.crs).geometry.iloc[0]
    polys = [b] if b.geom_type == "Polygon" else list(b.geoms)
    for p in polys:
        bx, by = np.array(p.exterior.coords).T
        bz = _sample_z(ct, bx, by) * exaggeration / 1000 + 0.02
        ax.plot(bx / 1000, by / 1000, bz, color="#e8a33d", lw=1.8, zorder=10)
    ax.set_box_aspect((np.ptp(xs), np.ptp(ys), max(np.ptp(z) * exaggeration / 1000, 0.05 * np.ptp(xs))), zoom=1.35)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(f"{ct.name}: 3D terrain (heights × {exaggeration:g})", fontsize=10)
    fig.subplots_adjust(0, 0, 1, 0.95)
    return fig
