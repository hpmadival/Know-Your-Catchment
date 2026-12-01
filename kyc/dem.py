"""Reading the Copernicus DEM and ESA WorldCover straight from their free copies on AWS
(the same way SWAT Saathi does). Only the part of each tile that is needed is downloaded."""
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

GDAL_ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.vrt",
            "GDAL_HTTP_MAX_RETRY": "2", "GDAL_HTTP_RETRY_DELAY": "2", "GDAL_HTTP_TIMEOUT": "45",
            "VSI_CACHE": "TRUE"}


class MapError(Exception):
    """A map could not be read."""


def dem_url(lat0, lon0, res=30):
    """1 × 1 degree Copernicus DEM tile named by its south-west corner."""
    ns = f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}_00"
    ew = f"{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}_00"
    code, bucket = ("10", "copernicus-dem-30m") if res == 30 else ("30", "copernicus-dem-90m")
    name = f"Copernicus_DSM_COG_{code}_{ns}_{ew}_DEM"
    return f"https://{bucket}.s3.eu-central-1.amazonaws.com/{name}/{name}.tif"


def worldcover_url(lat0, lon0, year=2021):
    """3 × 3 degree ESA WorldCover tile named by its south-west corner."""
    tile = f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}"
    version = "v200" if year == 2021 else "v100"
    return (f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/{version}/{year}/map/"
            f"ESA_WorldCover_10m_{year}_{version}_{tile}_Map.tif")


def read_window(url, bounds, out_res_m=None):
    """Read the part of a cloud GeoTIFF that covers bounds (lon/lat). Uses an overview when the
    output grid is much coarser than the file. Returns (array, transform, crs, nodata) or None
    when the tile does not exist (for example over the sea)."""
    import rasterio
    from rasterio.errors import RasterioIOError
    from rasterio.windows import Window, from_bounds
    from rasterio.transform import Affine
    path = url if (url.startswith("/vsi") or os.path.exists(url)) else "/vsicurl/" + url
    try:
        with rasterio.Env(**GDAL_ENV), rasterio.open(path) as src:
            win = from_bounds(*bounds, transform=src.transform)
            c0, r0 = max(int(math.floor(win.col_off)), 0), max(int(math.floor(win.row_off)), 0)
            c1 = min(int(math.ceil(win.col_off + win.width)), src.width)
            r1 = min(int(math.ceil(win.row_off + win.height)), src.height)
            if c1 <= c0 or r1 <= r0:
                return None
            win = Window(c0, r0, c1 - c0, r1 - r0)
            f = 1
            if out_res_m:
                src_m = abs(src.transform.a) * (111320.0 if src.crs.is_geographic else 1.0)
                f = max(1, int(out_res_m / (2 * src_m)))
            oh, ow = max(1, (r1 - r0) // f), max(1, (c1 - c0) // f)
            arr = src.read(1, window=win, out_shape=(oh, ow))
            t = src.window_transform(win) * Affine.scale((c1 - c0) / ow, (r1 - r0) / oh)
            return arr, t, src.crs, src.nodata
    except RasterioIOError as err:
        msg = str(err)
        if any(k in msg for k in ("404", "403", "does not exist", "No such file", "not recognized")):
            return None
        raise MapError(f"Could not read {url.split('/')[-1]}: {msg[:200]}")


def _tiles(bounds, step):
    w, s, e, n = bounds
    lats = range(int(math.floor(s / step) * step), int(math.ceil(n / step) * step), step)
    lons = range(int(math.floor(w / step) * step), int(math.ceil(e / step) * step), step)
    return [(la, lo) for la in lats for lo in lons]


def _paint(dest, pieces, grid, resampling, src_nodata, dst_nodata):
    from rasterio.warp import reproject
    for arr, transform, crs, nod in pieces:
        reproject(arr, dest, src_transform=transform, src_crs=crs,
                  src_nodata=nod if nod is not None else src_nodata, dst_transform=grid.transform,
                  dst_crs=grid.crs, dst_nodata=dst_nodata, resampling=resampling, init_dest_nodata=False)
    return dest


def _fetch(urls, bounds, out_res_m, parallel=4):
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        return [p for p in pool.map(lambda u: read_window(u, bounds, out_res_m), urls) if p is not None]


def _bounds(grid, pad=0.01):
    w, s, e, n = grid.bounds_wgs84()
    return w - pad, s - pad, e + pad, n + pad


def build_dem(grid):
    """Copernicus DEM on the grid (NaN where there is no land data). 30 m tiles for fine grids,
    90 m tiles for coarser ones."""
    from rasterio.enums import Resampling
    b = _bounds(grid)
    src_res = 30 if grid.res < 60 else 90
    pieces = _fetch([dem_url(la, lo, src_res) for la, lo in _tiles(b, 1)], b, grid.res)
    if not pieces:
        raise MapError("No Copernicus DEM tiles were found for this area.")
    dem = np.full(grid.shape, -9999.0, dtype="float32")
    rs = Resampling.average if grid.res >= 1.5 * src_res else Resampling.bilinear
    _paint(dem, [(a.astype("float32"), t, c, n) for a, t, c, n in pieces], grid, rs, -9999.0, -9999.0)
    dem[dem <= -9998] = np.nan
    return dem


def build_worldcover(grid, year=2021):
    """ESA WorldCover classes on the grid (most common class in each cell). 0 = no data."""
    from rasterio.enums import Resampling
    b = _bounds(grid)
    pieces = _fetch([worldcover_url(la, lo, year) for la, lo in _tiles(b, 3)], b, grid.res)
    if not pieces:
        raise MapError("No ESA WorldCover tiles were found for this area.")
    lu = np.zeros(grid.shape, dtype="uint8")
    _paint(lu, pieces, grid, Resampling.mode, 0, 0)
    return lu.astype("float32")
