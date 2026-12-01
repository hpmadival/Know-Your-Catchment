"""Shared helpers: result container, grids, raster fetching and map plotting."""
import io
import math
import warnings

import numpy as np


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

warnings.filterwarnings("ignore")

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
HTTP_HEADERS = {"User-Agent": "KnowYourCatchment/1.0 (hydrology research tool)"}


# ----------------------------------------------------------------------------
# Result container
# ----------------------------------------------------------------------------
class ModuleResult:
    """Holds everything one analysis module produces."""

    def __init__(self, title):
        self.title = title
        self.metrics = {}      # label -> (value, unit)
        self.tables = {}       # title -> DataFrame
        self.figures = {}      # title -> PNG bytes
        self.notes = []        # short plain-English notes
        self.errors = []       # problems the user should know about
        self.layers = {}       # map layers (GeoDataFrames) for the web map
        self.rasters = {}      # title -> raster spec, shown as layers on the interactive map
        self.extra = {}        # numbers other modules can reuse

    def metric(self, label, value, unit=""):
        self.metrics[label] = (value, unit)

    def fig(self, title, fig):
        spec = getattr(fig, "_kyc_raster", None)
        if spec is not None:
            self.rasters[title] = spec
        self.figures[title] = fig_to_png(fig)

    def to_dict(self):
        return self.__dict__


def fig_to_png(fig, dpi=130):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Coordinate systems and grids
# ----------------------------------------------------------------------------
def utm_epsg(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


class Grid:
    """A raster grid in a projected (UTM) coordinate system."""

    def __init__(self, crs, transform, shape):
        self.crs = crs
        self.transform = transform
        self.shape = shape  # (rows, cols)

    @property
    def res(self):
        return abs(self.transform.a)

    @property
    def cell_area_km2(self):
        return self.res * self.res / 1e6

    @property
    def bounds(self):
        t = self.transform
        rows, cols = self.shape
        return (t.c, t.f + rows * t.e, t.c + cols * t.a, t.f)

    @classmethod
    def from_bounds(cls, crs, bounds, res):
        from rasterio.transform import from_origin
        minx, miny, maxx, maxy = bounds
        minx = math.floor(minx / res) * res
        maxy = math.ceil(maxy / res) * res
        cols = int(math.ceil((maxx - minx) / res))
        rows = int(math.ceil((maxy - miny) / res))
        return cls(crs, from_origin(minx, maxy, res, res), (rows, cols))

    def coarser(self, res):
        return Grid.from_bounds(self.crs, self.bounds, res)

    def bounds_wgs84(self):
        from rasterio.warp import transform_bounds
        return transform_bounds(self.crs, "EPSG:4326", *self.bounds, densify_pts=21)


def rasterize_mask(geom_gdf, grid):
    from rasterio.features import rasterize
    g = geom_gdf.to_crs(grid.crs)
    return rasterize([(geom, 1) for geom in g.geometry], out_shape=grid.shape,
                     transform=grid.transform, fill=0, dtype="uint8").astype(bool)


# ----------------------------------------------------------------------------
# Fetching rasters onto a grid
# ----------------------------------------------------------------------------
def warp_to_grid(href, grid, resampling="bilinear", band=1, nodata=None, oversample=2.0):
    """Read only the part of a remote raster we need (using overviews when the
    grid is coarser than the source) and reproject it onto our grid."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import from_bounds, Window
    from rasterio.transform import Affine

    rs = getattr(Resampling, resampling)
    out = np.full(grid.shape, np.nan, dtype="float32")
    env = rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                       CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.tiff,.vrt",
                       GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2",
                       GDAL_HTTP_TIMEOUT="60", VSI_CACHE="TRUE")
    path = href if (href.startswith("/vsi") or not href.startswith("http")) else "/vsicurl/" + href
    with env, rasterio.open(path) as src:
        nd = nodata if nodata is not None else src.nodata
        b = transform_bounds(grid.crs, src.crs, *grid.bounds, densify_pts=21)
        win = from_bounds(*b, transform=src.transform)
        full = Window(0, 0, src.width, src.height)
        try:
            win = win.intersection(full)
        except Exception:  # no overlap
            return out
        win = Window(int(win.col_off), int(win.row_off),
                     int(np.ceil(win.width)) + 1, int(np.ceil(win.height)) + 1).intersection(full)
        if win.width < 1 or win.height < 1:
            return out
        src_res = abs(src.transform.a)
        if src.crs and src.crs.is_geographic:
            src_res *= 111320.0
        factor = max(1.0, grid.res / (src_res * oversample))
        oh = max(1, int(np.ceil(win.height / factor)))
        ow = max(1, int(np.ceil(win.width / factor)))
        data = src.read(band, window=win, out_shape=(oh, ow),
                        resampling=Resampling.nearest if resampling in ("nearest", "mode") else Resampling.average)
        data = data.astype("float32")
        if nd is not None:
            data[data == nd] = np.nan
        wt = src.window_transform(win) * Affine.scale(win.width / ow, win.height / oh)
        reproject(source=data, destination=out, src_transform=wt, src_crs=src.crs,
                  dst_transform=grid.transform, dst_crs=grid.crs, src_nodata=np.nan,
                  dst_nodata=np.nan, resampling=rs)
    return out


def stac_search(collection, bbox, datetime=None, query=None, limit=500):
    import planetary_computer
    import pystac_client
    cat = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    s = cat.search(collections=[collection], bbox=list(bbox), datetime=datetime,
                   query=query, max_items=limit)
    return list(s.items())


def mosaic_collection(collection, asset, grid, datetime=None, resampling="bilinear",
                      items=None, scale=1.0, valid_max=None):
    """Mosaic every STAC item over the grid (first valid value wins)."""
    if items is None:
        items = stac_search(collection, grid.bounds_wgs84(), datetime=datetime)
    if not items:
        raise RuntimeError(f"No {collection} data found for this area.")
    out = np.full(grid.shape, np.nan, dtype="float32")
    for it in items:
        if asset not in it.assets:
            continue
        a = warp_to_grid(it.assets[asset].href, grid, resampling=resampling)
        if valid_max is not None:
            a[a > valid_max] = np.nan
        fill = np.isnan(out) & ~np.isnan(a)
        out[fill] = a[fill]
        if not np.isnan(out).any():
            break
    return out * scale


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
def plot_raster(arr, grid, boundary=None, title="", cmap="viridis", label="",
                vmin=None, vmax=None, classes=None, streams=None, points=None,
                figsize=(6.4, 5.4)):
    """Draw a raster map with the catchment boundary on top.

    classes: list of (value, name, colour) for categorical maps.
    """
    fig, ax = plt.subplots(figsize=figsize)
    fig._kyc_raster = raster_spec(arr, grid, title, cmap, label, vmin, vmax, classes)
    b = grid.bounds
    extent = (b[0] / 1000, b[2] / 1000, b[1] / 1000, b[3] / 1000)
    if classes:
        vals = [c[0] for c in classes]
        cm = ListedColormap([c[2] for c in classes])
        edges = [v - 0.5 for v in vals] + [vals[-1] + 0.5]
        # map class values to 0..n-1 positions so uneven codes still work
        idx = np.full(arr.shape, np.nan)
        for i, v in enumerate(vals):
            idx[arr == v] = i
        norm = BoundaryNorm(np.arange(len(vals) + 1) - 0.5, len(vals))
        ax.imshow(idx, extent=extent, cmap=cm, norm=norm, interpolation="nearest")
        from matplotlib.patches import Patch
        present = [c for c in classes if np.any(arr == c[0])]
        ax.legend(handles=[Patch(color=c[2], label=c[1]) for c in present],
                  loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
    else:
        im = ax.imshow(arr, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax,
                       interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.set_label(label)
    if streams is not None and len(streams):
        streams.to_crs(grid.crs).assign(geometry=lambda d: d.geometry.scale(
            0.001, 0.001, origin=(0, 0))).plot(ax=ax, color="#1f4e9c", linewidth=0.7)
    if boundary is not None:
        bb = boundary.to_crs(grid.crs)
        bb.geometry.scale(0.001, 0.001, origin=(0, 0)).boundary.plot(
            ax=ax, color="black", linewidth=1.2)
    if points is not None and len(points):
        pp = points.to_crs(grid.crs)
        ax.scatter(pp.geometry.x / 1000, pp.geometry.y / 1000, s=28, c="red",
                   edgecolor="white", zorder=5)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")
    ax.tick_params(labelsize=8)
    return fig


MAX_LAYER_CELLS = 1200


def raster_spec(arr, grid, title, cmap="viridis", label="", vmin=None, vmax=None, classes=None):
    """A light copy of a map for the interactive map and GeoTIFF downloads (at most 1200 cells on a side)."""
    from rasterio.transform import Affine
    rows, cols = arr.shape
    f = max(1, int(np.ceil(max(rows, cols) / MAX_LAYER_CELLS)))
    a = np.asarray(arr, dtype="float32")[::f, ::f].copy()
    t = grid.transform * Affine.scale(f, f)
    if not classes:
        fin = a[np.isfinite(a)]
        if vmin is None:
            vmin = float(np.nanpercentile(fin, 2)) if fin.size else 0.0
        if vmax is None:
            vmax = float(np.nanpercentile(fin, 98)) if fin.size else 1.0
    return {"arr": a, "transform": t, "crs": grid.crs, "title": title, "cmap": cmap, "label": label,
            "vmin": vmin, "vmax": vmax, "classes": classes, "res": grid.res * f}


def class_area_table(arr, mask, classes, cell_area_km2, name_col="Class"):
    import pandas as pd
    total = mask.sum() * cell_area_km2
    rows = []
    for v, name, _ in classes:
        a = np.sum((arr == v) & mask) * cell_area_km2
        if a > 0:
            rows.append({name_col: name, "Area (km²)": round(a, 2),
                         "Share of catchment (%)": round(100 * a / total, 2)})
    return pd.DataFrame(rows)


def safe_run(res, label, func, *args, **kwargs):
    """Run a step, and record a friendly error instead of crashing the app."""
    try:
        return func(*args, **kwargs)
    except Exception as e:  # noqa: BLE001
        res.errors.append(f"{label}: {type(e).__name__}: {str(e)[:220]}")
        return None
