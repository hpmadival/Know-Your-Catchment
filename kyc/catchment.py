"""Defining the catchment: DEM download, delineation from an outlet, or an uploaded shape."""
import math
import os
import tempfile
import zipfile

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, shape, box
from shapely.ops import unary_union

from .common import Grid, utm_epsg, rasterize_mask, mosaic_collection, stac_search

# D8 direction codes used by pysheds: N, NE, E, SE, S, SW, W, NW
DIRMAP = (64, 128, 1, 2, 4, 8, 16, 32)
OFFSETS = {64: (-1, 0), 128: (-1, 1), 1: (0, 1), 2: (1, 1),
           4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1)}

MAX_SEARCH_RADIUS_KM = 150


class Catchment:
    """Everything we know about the catchment's shape and terrain."""

    def __init__(self):
        self.name = "My catchment"
        self.boundary = None        # GeoDataFrame, EPSG:4326
        self.outlet = None          # (lon, lat)
        self.outlet_given = None    # what the user gave before snapping
        self.snap_distance_m = 0.0
        self.grid = None
        self.dem = None             # raw DEM on grid
        self.dem_filled = None
        self.mask = None
        self.fdir = None
        self.acc = None             # number of upstream cells
        self.streams = None         # boolean stream cells
        self.order = None           # Strahler order raster
        self.stream_lines = None    # GeoDataFrame of stream segments
        self.dist = None            # flow distance to outlet (m)
        self.hand = None
        self.method = ""
        self.warnings = []
        self.stream_threshold_km2 = 1.0
        self.gauge = None           # dict of the CWC gauge, if one was used
        self.flowpath = None        # DataFrame: distance, elevation, x, y

    @property
    def area_km2(self):
        return float(self.mask.sum() * self.grid.cell_area_km2)

    @property
    def utm(self):
        return self.grid.crs


# ----------------------------------------------------------------------------
# Reading user files
# ----------------------------------------------------------------------------
def read_vector_upload(uploaded_files):
    """Read a zipped shapefile, a set of .shp/.shx/.dbf/.prj files, GeoJSON, KML or GPKG."""
    tmp = tempfile.mkdtemp()
    paths = []
    for f in uploaded_files:
        p = os.path.join(tmp, f.name)
        with open(p, "wb") as fh:
            fh.write(f.getbuffer())
        paths.append(p)
        if p.lower().endswith(".zip"):
            with zipfile.ZipFile(p) as z:
                z.extractall(tmp)
    cands = []
    for root, _, files in os.walk(tmp):
        for fn in files:
            if fn.lower().endswith((".shp", ".geojson", ".json", ".kml", ".gpkg")):
                cands.append(os.path.join(root, fn))
    if not cands:
        raise ValueError("No shapefile (.shp), GeoJSON, KML or GeoPackage found in the upload.")
    p = cands[0]
    if p.lower().endswith(".kml"):
        gdf = gpd.read_file(p, driver="KML")
    else:
        gdf = gpd.read_file(p)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
        note = "The file had no coordinate system (.prj missing), so latitude/longitude was assumed."
    else:
        note = ""
    return gdf.to_crs("EPSG:4326"), note


def boundary_from_upload(gdf):
    polys = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    if polys.empty:
        raise ValueError("The uploaded file has no polygon. Please upload the catchment boundary polygon.")
    geom = unary_union(polys.geometry.buffer(0))
    return gpd.GeoDataFrame({"Name": ["Catchment"]}, geometry=[geom], crs="EPSG:4326")


def outlet_from_upload(gdf):
    pts = gdf[gdf.geometry.geom_type.isin(["Point", "MultiPoint"])]
    if pts.empty:
        return None
    g = pts.geometry.iloc[0]
    if g.geom_type == "MultiPoint":
        g = list(g.geoms)[0]
    return (g.x, g.y)


# ----------------------------------------------------------------------------
# CWC gauge list
# ----------------------------------------------------------------------------
GAUGE_COLUMNS = ["Station name", "Station code", "River", "Basin", "State",
                 "Latitude", "Longitude", "Catchment area (km²)"]


def load_gauges(path_or_buffer):
    """Read the CWC gauge list and tidy up the column names."""
    df = pd.read_csv(path_or_buffer, dtype=str)
    rename = {}
    for c in df.columns:
        k = c.strip().lower().replace("_", " ")
        if k in ("lat", "latitude", "gauge lat", "lat dd"):
            rename[c] = "Latitude"
        elif k in ("lon", "long", "longitude", "gauge lon", "lon dd"):
            rename[c] = "Longitude"
        elif k in ("name", "station", "station name", "gauge name", "site name"):
            rename[c] = "Station name"
        elif k in ("code", "station code", "gauge id", "gauge code", "id", "site id"):
            rename[c] = "Station code"
        elif k in ("river", "river name"):
            rename[c] = "River"
        elif k in ("basin", "basin name"):
            rename[c] = "Basin"
        elif k in ("state",):
            rename[c] = "State"
        elif "area" in k:
            rename[c] = "Catchment area (km²)"
    df = df.rename(columns=rename)
    if "Latitude" not in df or "Longitude" not in df:
        raise ValueError("The gauge file needs Latitude and Longitude columns.")
    for c in ["Latitude", "Longitude", "Catchment area (km²)"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in GAUGE_COLUMNS:
        if c not in df:
            df[c] = np.nan if "area" in c.lower() else ""
    df = df.dropna(subset=["Latitude", "Longitude"])
    df["Station name"] = df["Station name"].astype(str)
    df["Label"] = (df["Station name"] + " — " + df["River"].astype(str) +
                   " (" + df["Station code"].astype(str) + ")")
    return df[GAUGE_COLUMNS + ["Label"]].reset_index(drop=True)


# ----------------------------------------------------------------------------
# DEM
# ----------------------------------------------------------------------------
def choose_resolution(side_km):
    """Finer cells for small areas, coarser cells for big ones (keeps memory safe)."""
    res = side_km * 1000 / 3000.0
    res = max(30.0, math.ceil(res / 10.0) * 10.0)
    return res


def fetch_dem(grid):
    """Copernicus GLO-30 DEM, with NASADEM as a backup."""
    try:
        dem = mosaic_collection("cop-dem-glo-30", "data", grid, resampling="bilinear")
        src = "Copernicus GLO-30 DEM"
    except Exception:
        dem = mosaic_collection("nasadem", "elevation", grid, resampling="bilinear")
        src = "NASADEM"
    if np.isnan(dem).all():
        raise RuntimeError("The DEM came back empty for this area.")
    # sea and gaps: fill with the lowest valid value so flow still works
    dem = np.where(np.isnan(dem), np.nanmin(dem), dem).astype("float32")
    return dem, src


def make_grid_around(lon, lat, half_side_km, res=None):
    epsg = utm_epsg(lon, lat)
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    x, y = t.transform(lon, lat)
    h = half_side_km * 1000
    res = res or choose_resolution(2 * half_side_km)
    return Grid.from_bounds(f"EPSG:{epsg}", (x - h, y - h, x + h, y + h), res)


def make_grid_for_polygon(boundary, buffer_km=3.0):
    c = boundary.geometry.iloc[0].centroid
    epsg = utm_epsg(c.x, c.y)
    b = boundary.to_crs(epsg).total_bounds
    side = max(b[2] - b[0], b[3] - b[1]) / 1000 + 2 * buffer_km
    res = choose_resolution(side)
    pad = buffer_km * 1000
    return Grid.from_bounds(f"EPSG:{epsg}", (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad), res)


# ----------------------------------------------------------------------------
# Flow routing with pysheds
# ----------------------------------------------------------------------------
def _pysheds_grid(dem, grid):
    import rasterio
    from pysheds.grid import Grid as PGrid
    path = tempfile.mktemp(suffix=".tif")
    with rasterio.open(path, "w", driver="GTiff", height=dem.shape[0], width=dem.shape[1],
                       count=1, dtype="float32", crs=grid.crs, transform=grid.transform,
                       nodata=-9999) as d:
        d.write(dem.astype("float32"), 1)
    pg = PGrid.from_raster(path)
    r = pg.read_raster(path)
    return pg, r, path


def _R(arr, like):
    """Wrap a numpy array as a pysheds Raster on the same grid as `like`."""
    from pysheds.sview import Raster
    return Raster(np.asarray(arr), viewfinder=like.viewfinder)


def route_flow(dem, grid):
    pg, r, path = _pysheds_grid(dem, grid)
    f = pg.fill_pits(r)
    f = pg.fill_depressions(f)
    f = pg.resolve_flats(f)
    fdir = pg.flowdir(f, dirmap=DIRMAP)
    acc = pg.accumulation(fdir, dirmap=DIRMAP)
    return pg, f, fdir, acc


def flow_distance_to_outlet(fdir, mask, outlet_rc, res, nodes=None):
    """Distance along the flow path from every catchment cell to the outlet (m).

    nodes: cells the flow may pass through (defaults to the catchment itself)."""
    keep = mask
    mask = mask if nodes is None else (nodes | mask)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    rows, cols = np.nonzero(mask)
    idx = -np.ones(mask.shape, dtype=np.int64)
    idx[rows, cols] = np.arange(len(rows))
    fd = fdir[rows, cols]
    src, dst, w = [], [], []
    for code, (dr, dc) in OFFSETS.items():
        sel = fd == code
        r2 = rows[sel] + dr
        c2 = cols[sel] + dc
        ok = (r2 >= 0) & (r2 < mask.shape[0]) & (c2 >= 0) & (c2 < mask.shape[1])
        donors = idx[rows[sel][ok], cols[sel][ok]]
        recv = idx[r2[ok], c2[ok]]
        good = recv >= 0
        step = res * (math.sqrt(2) if dr and dc else 1.0)
        src.append(recv[good]); dst.append(donors[good])
        w.append(np.full(good.sum(), step))
    src = np.concatenate(src); dst = np.concatenate(dst); w = np.concatenate(w)
    n = len(rows)
    graph = coo_matrix((w, (src, dst)), shape=(n, n)).tocsr()
    o = idx[outlet_rc]
    if o < 0:
        raise RuntimeError("Outlet is outside the catchment mask.")
    d = dijkstra(graph, directed=True, indices=o)
    dist = np.full(mask.shape, np.nan, dtype="float32")
    d[np.isinf(d)] = np.nan
    dist[rows, cols] = d
    dist[~keep] = np.nan
    return dist


def step_length(fdir, res):
    out = np.zeros(fdir.shape, dtype="float32")
    for code, (dr, dc) in OFFSETS.items():
        out[fdir == code] = res * (math.sqrt(2) if dr and dc else 1.0)
    return out


def trace_downstream(fdir, start_rc, mask, max_steps=10_000_000):
    r, c = start_rc
    path = [(r, c)]
    for _ in range(max_steps):
        code = int(fdir[r, c])
        if code not in OFFSETS:
            break
        dr, dc = OFFSETS[code]
        r2, c2 = r + dr, c + dc
        if not (0 <= r2 < mask.shape[0] and 0 <= c2 < mask.shape[1]) or not mask[r2, c2]:
            break
        r, c = r2, c2
        path.append((r, c))
    return path


def polygonize(mask, grid, simplify=True):
    from rasterio.features import shapes
    geoms = [shape(g) for g, v in shapes(mask.astype("uint8"), mask=mask,
                                          transform=grid.transform) if v == 1]
    if not geoms:
        raise RuntimeError("Could not turn the catchment into a polygon.")
    geom = max(geoms, key=lambda g: g.area)
    if simplify:
        geom = geom.simplify(grid.res * 0.5)
    from shapely.geometry import Polygon
    geom = Polygon(geom.exterior)  # drop tiny holes
    return gpd.GeoDataFrame({"Name": ["Catchment"]}, geometry=[geom], crs=grid.crs)


def _xy_to_rc(grid, x, y):
    t = grid.transform
    col = int((x - t.c) / t.a)
    row = int((y - t.f) / t.e)
    return row, col


def _rc_to_xy(grid, r, c):
    t = grid.transform
    return t.c + (c + 0.5) * t.a, t.f + (r + 0.5) * t.e


def _to_wgs(grid, x, y):
    from pyproj import Transformer
    t = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    return t.transform(x, y)


def _from_wgs(grid, lon, lat):
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    return t.transform(lon, lat)


# ----------------------------------------------------------------------------
# Main entry points
# ----------------------------------------------------------------------------
def delineate_from_outlet(lon, lat, search_radius_km=30, stream_threshold_km2=1.0,
                          snap_threshold_km2=None, progress=None, dem_override=None, grid_override=None):
    """Download a DEM box around the outlet and trace everything that drains to it."""
    if search_radius_km > MAX_SEARCH_RADIUS_KM:
        raise ValueError(f"Search radius is capped at {MAX_SEARCH_RADIUS_KM} km on the free server.")
    ct = Catchment()
    ct.outlet_given = (lon, lat)
    ct.stream_threshold_km2 = stream_threshold_km2
    grid = grid_override or make_grid_around(lon, lat, search_radius_km)
    if progress: progress("Downloading the DEM (elevation) tiles…")
    if dem_override is not None:
        dem, src = dem_override, "Test DEM"
    else:
        dem, src = fetch_dem(grid)
    if progress: progress("Filling sinks and working out flow directions…")
    pg, filled, fdir, acc = route_flow(dem, grid)
    fdir_np = np.asarray(fdir).astype("int32")
    acc_np = np.asarray(acc).astype("float64")
    snap_km2 = snap_threshold_km2 or max(0.5, stream_threshold_km2 * 0.5)
    snap_cells = max(20, snap_km2 / grid.cell_area_km2)
    x, y = _from_wgs(grid, lon, lat)
    xs, ys = pg.snap_to_mask(_R(acc_np > snap_cells, acc), (x, y))
    ct.snap_distance_m = float(math.hypot(xs - x, ys - y))
    if progress: progress("Tracing the catchment upstream of the outlet…")
    cmask = pg.catchment(x=xs, y=ys, fdir=fdir, dirmap=DIRMAP, xytype="coordinate")
    mask = np.asarray(cmask).astype(bool)
    if mask.sum() < 10:
        raise RuntimeError("The traced catchment is tiny. Try moving the outlet onto the river line.")
    edge = mask[:3, :].any() or mask[-3:, :].any() or mask[:, :3].any() or mask[:, -3:].any()
    if edge:
        ct.warnings.append("The catchment touches the edge of the search box, so it is probably cut off. "
                           "Increase the search radius (or upload the boundary shapefile).")
    ct.grid, ct.dem = grid, dem
    ct.dem_filled = np.asarray(filled).astype("float32")
    ct.fdir, ct.acc, ct.mask = fdir_np, acc_np, mask
    ct.outlet = _to_wgs(grid, xs, ys)
    ct.method = (f"Delineated from the outlet point using the {src} at {grid.res:.0f} m cells "
                 f"(D8 flow directions after filling sinks).")
    ct.boundary = polygonize(mask, grid).to_crs("EPSG:4326")
    _finish_terrain(ct, pg, fdir, filled, progress)
    ct.dem_source = src
    return ct


def catchment_from_polygon(boundary, outlet=None, stream_threshold_km2=1.0, progress=None,
                           dem_override=None, grid_override=None):
    ct = Catchment()
    ct.stream_threshold_km2 = stream_threshold_km2
    grid = grid_override or make_grid_for_polygon(boundary)
    if progress: progress("Downloading the DEM (elevation) tiles…")
    if dem_override is not None:
        dem, src = dem_override, "Test DEM"
    else:
        dem, src = fetch_dem(grid)
    if progress: progress("Working out flow directions inside your boundary…")
    pg, filled, fdir, acc = route_flow(dem, grid)
    mask = rasterize_mask(boundary, grid)
    if mask.sum() < 10:
        raise RuntimeError("The boundary is smaller than a few DEM cells.")
    fdir_np = np.asarray(fdir).astype("int32")
    acc_np = np.asarray(acc).astype("float64")
    # flow collected from inside the boundary only (decides the outlet)
    try:
        acc_in = np.asarray(pg.accumulation(fdir, weights=_R(mask.astype("float64"), fdir), dirmap=DIRMAP))
    except Exception:  # noqa: BLE001
        acc_in = acc_np
    ct.acc_in = acc_in
    if outlet is not None:
        ct.outlet_given = outlet
        x, y = _from_wgs(grid, *outlet)
        r, c = _xy_to_rc(grid, x, y)
        # snap to the highest-flow cell within about 1 km that lies inside the boundary
        k = int(max(5, 1000 / grid.res))
        r0, r1 = max(0, r - k), min(mask.shape[0], r + k + 1)
        c0, c1 = max(0, c - k), min(mask.shape[1], c + k + 1)
        win = np.where(mask[r0:r1, c0:c1], acc_in[r0:r1, c0:c1], -1)
        if win.max() < 0:
            rr, cc = np.unravel_index(np.argmax(np.where(mask, acc_in, -1)), mask.shape)
        else:
            wr, wc = np.unravel_index(np.argmax(win), win.shape)
            rr, cc = r0 + wr, c0 + wc
        xs, ys = _rc_to_xy(grid, rr, cc)
        ct.snap_distance_m = float(math.hypot(xs - x, ys - y))
        ct.outlet_rc_hint = (rr, cc)
    else:
        rr, cc = np.unravel_index(np.argmax(np.where(mask, acc_in, -1)), mask.shape)
        xs, ys = _rc_to_xy(grid, rr, cc)
        ct.outlet_rc_hint = (rr, cc)
        ct.warnings.append("No outlet point was given, so the lowest high-flow cell inside the boundary was used.")
    ct.grid, ct.dem = grid, dem
    ct.dem_filled = np.asarray(filled).astype("float32")
    ct.fdir, ct.acc, ct.mask = fdir_np, acc_np, mask
    ct.outlet = _to_wgs(grid, xs, ys)
    ct.boundary = boundary.copy()
    ct.method = (f"Boundary uploaded by the user; terrain from the {src} at {grid.res:.0f} m cells.")
    _finish_terrain(ct, pg, fdir, filled, progress)
    ct.dem_source = src
    return ct


def _finish_terrain(ct, pg, fdir, filled, progress=None):
    grid = ct.grid
    if progress: progress("Building the stream network and stream orders…")
    thr_cells = max(5, ct.stream_threshold_km2 / grid.cell_area_km2)
    streams = (ct.acc >= thr_cells) & ct.mask
    if streams.sum() < 3:
        thr_cells = max(3, np.percentile(ct.acc[ct.mask], 99))
        streams = (ct.acc >= thr_cells) & ct.mask
        ct.warnings.append("The stream threshold was too high for this catchment, so it was lowered automatically.")
        ct.stream_threshold_km2 = float(thr_cells * grid.cell_area_km2)
    ct.streams = streams
    try:
        order = pg.stream_order(fdir, _R(streams, fdir), dirmap=DIRMAP)
        ct.order = np.where(streams, np.asarray(order), 0).astype("int16")
    except Exception as e:  # noqa: BLE001
        ct.order = streams.astype("int16")
        ct.warnings.append(f"Stream ordering failed ({e}); all streams set to order 1.")
    # vector stream lines
    try:
        net = pg.extract_river_network(fdir, _R(streams, fdir), dirmap=DIRMAP)
        feats = net["features"] if isinstance(net, dict) else net.features
        geoms = [shape(f["geometry"]) for f in feats]
        lines = gpd.GeoDataFrame(geometry=geoms, crs=grid.crs)
        lines = lines[lines.length > 0]
        so = []
        for g in lines.geometry:
            mid = g.interpolate(0.5, normalized=True)
            r, c = _xy_to_rc(grid, mid.x, mid.y)
            r = min(max(r, 0), grid.shape[0] - 1); c = min(max(c, 0), grid.shape[1] - 1)
            so.append(int(ct.order[r, c]) if ct.order[r, c] > 0 else 1)
        lines["Stream order"] = so
        ct.stream_lines = lines.to_crs("EPSG:4326")
    except Exception as e:  # noqa: BLE001
        ct.stream_lines = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
        ct.warnings.append(f"Could not draw stream lines ({e}).")
    if progress: progress("Measuring flow lengths to the outlet…")
    hint = getattr(ct, "outlet_rc_hint", None)
    if hint is not None and ct.mask[hint]:
        orc = tuple(int(v) for v in hint)
    else:
        # the true outlet is the catchment cell with the largest upstream area
        orc = np.unravel_index(np.argmax(np.where(ct.mask, ct.acc, -1)), ct.mask.shape)
    ct.outlet = _to_wgs(grid, *_rc_to_xy(grid, *orc))
    ct.outlet_rc = orc
    acc_in = getattr(ct, "acc_in", None)
    nodes = (acc_in > 0) if acc_in is not None else None
    ct.dist = flow_distance_to_outlet(ct.fdir, ct.mask, orc, grid.res, nodes)
    reach = float(np.mean(~np.isnan(ct.dist[ct.mask])))
    if reach < 0.8:
        ct.warnings.append(f"Only {100 * reach:.0f} % of the boundary drains to the outlet according to the DEM, so the "
                           "boundary and the DEM do not fully agree (or the outlet is not at the lowest point). Flow "
                           "lengths use only the part that drains to the outlet.")
    # longest flow path and its profile
    far = np.unravel_index(np.nanargmax(np.where(ct.mask, ct.dist, -1)), ct.mask.shape)
    path = trace_downstream(ct.fdir, far, ct.mask if nodes is None else (nodes | ct.mask))
    # stop at the outlet
    if orc in [tuple(map(int, p)) for p in path]:
        path = path[:[tuple(map(int, p)) for p in path].index(orc) + 1]
    rows = np.array([p[0] for p in path]); cols = np.array([p[1] for p in path])
    d = np.cumsum(np.r_[0, np.hypot(np.diff(rows), np.diff(cols)) * grid.res])
    d = d.max() - d
    xy = [_rc_to_xy(grid, r, c) for r, c in path]
    ct.flowpath = pd.DataFrame({
        "Distance from outlet (km)": d / 1000.0,
        "Elevation (m)": ct.dem_filled[rows, cols],
        "x": [p[0] for p in xy], "y": [p[1] for p in xy]})
    if progress: progress("Computing height above nearest drainage (HAND)…")
    try:
        hand = pg.compute_hand(fdir, filled, _R((ct.acc >= thr_cells), fdir), dirmap=DIRMAP)
        h = np.asarray(hand).astype("float32")
        h[~ct.mask] = np.nan
        h[h < 0] = np.nan
        ct.hand = h
    except Exception as e:  # noqa: BLE001
        ct.hand = None
        ct.warnings.append(f"HAND could not be computed ({e}).")


def catchment_layers(ct):
    """Small GeoDataFrames for the web map."""
    out = gpd.GeoDataFrame({"Name": ["Outlet"]}, geometry=[Point(*ct.outlet)], crs="EPSG:4326")
    return {"Outlet": out}
