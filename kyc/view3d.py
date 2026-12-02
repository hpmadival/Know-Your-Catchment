"""3D view of the catchment.

* Interactive: deck.gl TerrainLayer (AWS Terrain Tiles, free) draped with satellite or map tiles, with the boundary
  and the streams lifted onto the ground from the app's own DEM.
* Picture: a matplotlib 3D surface from the app's DEM (works without any tiles).
"""
import math

import numpy as np

TERRAIN_TILES = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
APP_TERRAIN = "Terrain colours, streams and boundary (from the app's DEM)"
TEXTURES = {APP_TERRAIN: None,
            "Satellite (Esri World Imagery)":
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


def _png_url(rgba):
    import base64
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _to_lonlat(ct, max_side):
    """The DEM re-gridded to longitude/latitude around the catchment (for deck.gl, which drapes in lon/lat)."""
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_bounds
    x0, y0, x1, y1 = ct.boundary.total_bounds
    pad = max(x1 - x0, y1 - y0) * 0.12
    w, s_, e, n = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    aspect = (e - w) * math.cos(math.radians((s_ + n) / 2)) / (n - s_)
    nx = int(max_side if aspect >= 1 else max_side * aspect)
    ny = int(max_side if aspect < 1 else max_side / aspect)
    nx, ny = max(nx, 16), max(ny, 16)
    tr = from_bounds(w, s_, e, n, nx, ny)
    out = np.full((ny, nx), np.nan, dtype="float32")
    reproject(ct.dem.astype("float32"), out, src_transform=ct.grid.transform, src_crs=ct.grid.crs,
              dst_transform=tr, dst_crs="EPSG:4326", resampling=Resampling.bilinear, src_nodata=np.nan,
              dst_nodata=np.nan)
    if np.isnan(out).all():
        raise RuntimeError("The DEM does not cover the view.")
    _to_lonlat.empty = np.isnan(out)
    out = np.where(np.isnan(out), np.nanmin(out), out)
    return out, tr, (w, s_, e, n)


def terrain_images(ct, elev_side=512, tex_side=1400, streams=True):
    """Two pictures for deck.gl: the heights (Terrarium colour code) and the ground cover (shaded relief with the
    streams and the boundary painted on), on exactly the same lon/lat box."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource, LinearSegmentedColormap
    from rasterio.features import rasterize
    z, _, bounds = _to_lonlat(ct, elev_side)
    v = z.astype("float64") + 32768.0
    r = np.floor(v / 256); g = np.floor(v - r * 256); b = np.floor((v - np.floor(v)) * 256)
    elev = np.dstack([r, g, b, np.full_like(r, 255)]).astype("uint8")
    zt, tr, _ = _to_lonlat(ct, tex_side)
    cmap = LinearSegmentedColormap.from_list("land", plt.get_cmap("terrain")(np.linspace(0.25, 0.95, 256)))
    ls = LightSource(azdeg=315, altdeg=40)
    lat_m = 111320.0
    dx = abs(tr.a) * lat_m * math.cos(math.radians((bounds[1] + bounds[3]) / 2)); dy = abs(tr.e) * lat_m
    rgb = ls.shade(zt, cmap=cmap, vert_exag=1.5, blend_mode="soft", dx=dx, dy=dy,
                   vmin=float(np.percentile(zt, 1)), vmax=float(np.percentile(zt, 99)))[..., :3]
    shp = zt.shape
    inside = rasterize([(geom, 1) for geom in ct.boundary.to_crs("EPSG:4326").geometry], out_shape=shp,
                       transform=tr, fill=0).astype(bool)
    rgb[~inside] = rgb[~inside] * 0.55 + 0.45                                 # fade the land outside
    img = (rgb * 255).astype("uint8")
    img[_to_lonlat.empty] = (205, 205, 205)                                   # no DEM there
    if streams and ct.stream_lines is not None and len(ct.stream_lines):
        sl = ct.stream_lines.to_crs("EPSG:4326")
        oc = next((c for c in sl.columns if "order" in c.lower()), None)
        width_px = max(1.0, tex_side / 700)
        for o in sorted(sl[oc].unique()) if oc else [1]:
            part = sl[sl[oc] == o] if oc else sl
            buf = part.geometry.buffer(abs(tr.a) * width_px * (0.5 + 0.35 * (o - 1)))
            m = rasterize([(gm, 1) for gm in buf if gm is not None and not gm.is_empty], out_shape=shp,
                          transform=tr, fill=0, all_touched=True).astype(bool)
            img[m] = (40, 120, 235)
    edge = ct.boundary.to_crs("EPSG:4326").boundary.buffer(abs(tr.a) * max(1.5, tex_side / 500))
    m = rasterize([(gm, 1) for gm in edge], out_shape=shp, transform=tr, fill=0, all_touched=True).astype(bool)
    img[m] = (232, 163, 61)
    tex = np.dstack([img, np.full(shp, 255, dtype="uint8")])
    return _png_url(elev), _png_url(tex), list(bounds)


def deck(ct, exaggeration=2.0, texture=APP_TERRAIN, streams=True):
    import pydeck as pdk
    e = float(exaggeration)
    decoder = {"rScaler": 256 * e, "gScaler": e, "bScaler": e / 256, "offset": -32768 * e}
    if TEXTURES.get(texture) is None:
        elev, tex, bounds = terrain_images(ct, streams=streams)
        # pydeck reads plain text as a formula; quotes make it plain text (the pictures are data: addresses)
        layers = [pdk.Layer("TerrainLayer", id="terrain-app", elevation_data=f'"{elev}"', texture=f'"{tex}"', bounds=bounds,
                            elevation_decoder=decoder, mesh_max_error=2)]
    else:
        layers = [pdk.Layer("TerrainLayer", id="terrain-tiles", elevation_data=TERRAIN_TILES, texture=TEXTURES[texture],
                            elevation_decoder=decoder, max_zoom=14, strategy='"no-overlap"')]
        simp = ct.boundary.geometry.simplify(0.0004)
        layers.append(pdk.Layer("PathLayer", id="boundary", data=[{"path": p} for p in _lift(ct, simp, e, 30)],
                                get_path="path", get_color=[232, 163, 61], width_units='"pixels"', get_width=3,
                                width_min_pixels=2))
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
