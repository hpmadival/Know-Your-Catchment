"""Defining the catchment, the SWAT Saathi way (pyflwdir, Deltares).

In plain words:
  1. Click an outlet: the Copernicus DEM is read in a 50 km square around it at 90 m. Water is
     routed (D8), the point is moved onto the biggest river within 1 km, and every cell that
     drains to it is collected. If the catchment touches the edge, the square is doubled (up to
     300 km) and it is done again.
  2. The catchment is then re-traced at 30 m inside its own box for a sharp boundary (if it is
     small enough for the free server's memory).
  3. Or upload a boundary: the DEM is read for its box and the same routing is done inside it.
  4. Streams and subbasins are made for a stream threshold (km² of land draining into a cell).
     Each threshold's result is remembered, so moving the slider back is instant.
"""
import math
import os
import tempfile
import zipfile

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, shape, box
from shapely.ops import unary_union

from .common import Grid, utm_epsg, rasterize_mask

# D8 codes (ESRI style, the same in pyflwdir): E, SE, S, SW, W, NW, N, NE
OFFSETS = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}
NODATA = -9999.0
# Memory budget: the largest grid (cells) the app routes. About 6 million cells keeps a whole delineation plus the
# report inside the free Streamlit server's memory. On your own computer you can raise it, for example
#   KYC_CELL_BUDGET=30000000 streamlit run app.py
CELL_BUDGET = int(os.environ.get("KYC_CELL_BUDGET", 4_000_000))
MAX_CELLS = CELL_BUDGET
RES_STEPS = [30, 45, 60, 90, 135, 180, 250, 350, 500, 750, 1000]


def pick_res(width_m, height_m, finest=30):
    """The finest cell size (from RES_STEPS) that keeps the grid inside the memory budget."""
    for r in RES_STEPS:
        if r >= finest and (width_m / r) * (height_m / r) <= CELL_BUDGET:
            return r
    return RES_STEPS[-1]
MAX_SUBBASINS = 400
BURN_DEPTH_M = 10.0
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
RIVERS_FILE = os.path.join(DATA_DIR, "india-wris-rivers.gpkg")
NICE = [0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750,
        1000, 1500, 2000, 3000, 5000]


class TraceError(Exception):
    """The catchment could not be traced."""


class Catchment:
    """Everything known about the catchment's shape and terrain."""

    def __init__(self):
        self.name = "My catchment"
        self.boundary = None        # GeoDataFrame, EPSG:4326
        self.outlet = None          # (lon, lat), on the river
        self.outlet_given = None
        self.snap_distance_m = 0.0
        self.grid = None
        self.dem = None             # raw DEM (NaN = no data)
        self.dem_filled = None
        self.mask = None
        self.flw = None             # pyflwdir flow directions
        self.upa = None             # upstream area (km²)
        self.fdir = None            # D8 codes as an array
        self.acc = None             # upstream cells
        self.outlet_idx = 0
        self.dist = None            # flow distance to the outlet (m)
        self.flowpath = None
        self.method = ""
        self.warnings = []
        self.burned = False
        self.search_km = 0
        self.networks = {}          # stream threshold -> network dict
        self.stream_threshold_km2 = None
        # filled in by set_threshold()
        self.streams = self.order = self.stream_lines = self.hand = None
        self.sub = self.subbasins = self.sub_table = None
        self.n_unassigned = 0

    @property
    def area_km2(self):
        return float(self.mask.sum() * self.grid.cell_area_km2)


# ----------------------------------------------------------------------------
# Reading uploads
# ----------------------------------------------------------------------------
def read_vector_upload(uploaded_files):
    """A zipped shapefile, a set of .shp/.shx/.dbf/.prj files, GeoJSON, KML or GeoPackage, or a
    CSV with Latitude and Longitude columns."""
    tmp = tempfile.mkdtemp()
    for f in uploaded_files:
        p = os.path.join(tmp, f.name)
        with open(p, "wb") as fh:
            fh.write(f.getbuffer())
        if p.lower().endswith(".zip"):
            with zipfile.ZipFile(p) as z:
                z.extractall(tmp)
    cands, csvs = [], []
    for root, _, files in os.walk(tmp):
        for fn in files:
            low = fn.lower()
            if low.endswith((".shp", ".geojson", ".json", ".kml", ".gpkg")):
                cands.append(os.path.join(root, fn))
            elif low.endswith(".csv"):
                csvs.append(os.path.join(root, fn))
    note = ""
    if cands:
        gdf = gpd.read_file(cands[0])
    elif csvs:
        df = pd.read_csv(csvs[0])
        lat = next((c for c in df.columns if c.strip().lower() in ("latitude", "lat", "y", "lat dd")), None)
        lon = next((c for c in df.columns if c.strip().lower() in ("longitude", "lon", "long", "x", "lon dd")), None)
        if lat is None or lon is None:
            raise ValueError("The CSV needs Latitude and Longitude columns.")
        df = df.dropna(subset=[lat, lon])
        gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[lon], df[lat]), crs="EPSG:4326")
    else:
        raise ValueError("No shapefile (.shp), GeoJSON, KML, GeoPackage or CSV found in the upload.")
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
        note = "The file had no coordinate system (.prj missing), so latitude/longitude was assumed."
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
# DEM and routing
# ----------------------------------------------------------------------------
def fetch_dem(grid):
    """Copernicus DEM from its free AWS copy (kept as its own function so tests can swap it)."""
    from .dem import build_dem
    return build_dem(grid), f"Copernicus GLO-{30 if grid.res < 60 else 90} DEM"


def river_burn_mask(grid):
    """Cells crossed by the 110 major India-WRIS rivers (burned into the DEM)."""
    if not os.path.exists(RIVERS_FILE):
        return None
    from rasterio.features import rasterize
    rv = gpd.read_file(RIVERS_FILE, bbox=tuple(grid.bounds_wgs84()))
    if rv.empty:
        return None
    rv = rv.to_crs(grid.crs)
    m = rasterize([(g, 1) for g in rv.geometry if g is not None], out_shape=grid.shape,
                  transform=grid.transform, fill=0, dtype="uint8").astype(bool)
    return m if m.any() else None


def route(dem, grid, burn=True):
    """Fill sinks, D8 flow directions and upstream area (pyflwdir)."""
    import pyflwdir
    d = np.where(np.isnan(dem), NODATA, dem).astype("float32")
    burned = False
    if burn:
        try:
            bm = river_burn_mask(grid)
        except Exception:  # noqa: BLE001
            bm = None
        if bm is not None:
            d = np.where(bm & (d != NODATA), d - BURN_DEPTH_M, d).astype("float32")
            burned = True
    filled, d8 = pyflwdir.dem.fill_depressions(d, outlets="edge", nodata=NODATA)
    flw = pyflwdir.from_array(d8, ftype="d8", transform=grid.transform, latlon=False)
    upa = flw.upstream_area(unit="km2")
    upa = np.where(upa < 0, 0, upa)
    return flw, upa, filled, burned


def _snap(upa, grid, x, y, snap_m, valid=None, target_km2=None):
    """The cell near (x, y) with the biggest drainage area (or the one closest to target_km2)."""
    rows, cols = np.indices(upa.shape)
    cx, cy = grid.transform * (cols + 0.5, rows + 0.5)
    near = (cx - x) ** 2 + (cy - y) ** 2 <= max(snap_m, grid.res) ** 2
    if valid is not None:
        near &= valid
    if not near.any():
        raise TraceError("The point is outside the elevation data.")
    pick = np.where(near, -np.abs(upa - target_km2), -np.inf) if target_km2 else np.where(near, upa, -1.0)
    idx = int(np.argmax(pick))
    r, c = np.unravel_index(idx, upa.shape)
    sx, sy = grid.transform * (c + 0.5, r + 0.5)
    return idx, float(sx), float(sy)


def _touches_edge(mask):
    return bool(mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any())


def _join_corners(mask):
    """D8 cells can touch only at a corner; add a side cell so the outline is one piece."""
    m = mask.copy()
    for _ in range(4):
        a, b, c, d = m[:-1, :-1], m[:-1, 1:], m[1:, :-1], m[1:, 1:]
        d1, d2 = a & d & ~b & ~c, b & c & ~a & ~d
        if not (d1.any() or d2.any()):
            break
        m[:-1, 1:] |= d1
        m[:-1, :-1] |= d2
    return m


def polygonize(mask, grid):
    import shapely
    from rasterio.features import shapes
    from shapely.geometry import Polygon
    m = _join_corners(mask)
    polys = [shape(g) for g, v in shapes(m.astype("uint8"), mask=m, transform=grid.transform) if v == 1]
    if not polys:
        raise TraceError("Could not turn the catchment into a polygon.")
    poly = shapely.union_all(polys).buffer(0)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda p: p.area)
    poly = Polygon(poly.exterior).simplify(grid.res / 2)
    return gpd.GeoDataFrame({"Name": ["Catchment"]}, geometry=[poly], crs=grid.crs)


def _to_wgs(grid, x, y):
    from pyproj import Transformer
    return Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True).transform(x, y)


def _from_wgs(crs, lon, lat):
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)


def _square_grid(lon, lat, half_km, res):
    crs = f"EPSG:{utm_epsg(lon, lat)}"
    x, y = _from_wgs(crs, lon, lat)
    h = half_km * 1000
    return Grid.from_bounds(crs, (x - h, y - h, x + h, y + h), res), x, y


# ----------------------------------------------------------------------------
# Main entry points
# ----------------------------------------------------------------------------
def trace_outlet(lon, lat, progress=None, start_km=25.0, max_km=150.0, snap_m=1000.0, fine=True,
                 burn_rivers=True, stream_km2=None):
    """Trace the catchment draining to (lon, lat).

    1. Search: route the DEM in a square around the point (90 m, coarser for very big squares so the grid stays
       inside the memory budget), doubling the square until the catchment no longer touches its edge.
    2. Final trace: route again only inside the catchment's own box (plus 3 km), at the finest cell size the
       memory budget allows (30 m for most catchments, coarser for big basins)."""
    import gc
    say = progress or (lambda m: None)
    half = float(start_km)
    while True:
        res_s = pick_res(2000 * half, 2000 * half, finest=90)
        grid, x, y = _square_grid(lon, lat, half, res_s)
        say(f"Finding the catchment at {res_s} m in a {2 * half:.0f} km square…")
        dem, src = fetch_dem(grid)
        if np.isnan(dem).all():
            raise TraceError("There is no elevation data around this point.")
        flw, upa, filled, burned = route(dem, grid, burn_rivers)
        idx, sx, sy = _snap(upa, grid, x, y, snap_m)
        mask = flw.basins(idxs=np.array([idx])) > 0
        edge = _touches_edge(mask)
        if not edge or half >= max_km:
            break
        del flw, upa, filled, dem
        gc.collect()
        half = min(half * 2, max_km)
    if mask.sum() < 4:
        raise TraceError("The traced catchment is tiny. Move the point onto the river and try again.")
    area_s = float(mask.sum() * grid.cell_area_km2)
    note = ""
    res_used = res_s
    if not edge:
        poly = polygonize(mask, grid).geometry.iloc[0]
        x0, y0, x1, y1 = poly.bounds
        search = (grid, dem, src, flw, upa, filled, burned, mask, idx, sx, sy)
        del flw, upa, filled, dem          # free the big search square before the final trace
        gc.collect()
        margin = 3000.0
        for _ in range(2):
            bnds = (x0 - margin, y0 - margin, x1 + margin, y1 + margin)
            res_f = pick_res(bnds[2] - bnds[0], bnds[3] - bnds[1], finest=30 if fine else res_s)
            gf = Grid.from_bounds(grid.crs, bnds, res_f)
            say(f"Tracing the catchment at {res_f} m inside its own box…")
            df, srcf = fetch_dem(gf)
            ff, uf, flf, bf = route(df, gf, burn_rivers)
            try:
                i_f, sxf, syf = _snap(uf, gf, sx, sy, max(400.0, 1.5 * res_s), target_km2=area_s)
            except TraceError:
                note = "The final trace did not work here, so the search result is used."
                break
            mf = ff.basins(idxs=np.array([i_f])) > 0
            a_f = mf.sum() * gf.cell_area_km2
            if not (0.7 * area_s <= a_f <= 1.3 * area_s):
                note = (f"At {res_f} m the catchment came out very different ({a_f:,.0f} km² instead of {area_s:,.0f} km²), "
                        "so the search result is used.")
                break
            if _touches_edge(mf):
                margin *= 3
                continue
            search = (gf, df, srcf, ff, uf, flf, bf, mf, i_f, sxf, syf)
            res_used = res_f
            break
        grid, dem, src, flw, upa, filled, burned, mask, idx, sx, sy = search
        del search
        if res_used > 30:
            note = (note + " " if note else "") + (
                f"The catchment is big, so it was traced at {res_used} m cells to stay inside the free server's memory. "
                "For finer cells, run the app on your own computer with a bigger KYC_CELL_BUDGET (see the README).")
    gc.collect()
    ct = Catchment()
    ct.outlet_given = (lon, lat)
    ct.search_km = half
    _fill(ct, grid, dem, flw, upa, filled, mask, idx, sx, sy, x, y, burned)
    ct.boundary = polygonize(mask, grid).to_crs("EPSG:4326")
    ct.method = (f"Delineated from the outlet with the {src} ({res_used} m cells), using D8 flow directions "
                 f"after filling sinks (pyflwdir). The outlet was moved {ct.snap_distance_m:,.0f} m onto the main river.")
    if burned:
        ct.method += f" The 110 major India-WRIS rivers were burned {BURN_DEPTH_M:.0f} m into the DEM."
    if edge:
        ct.warnings.append(f"The catchment still touches the edge of the largest search square ({2 * max_km:.0f} km), "
                           "so it is cut off. For a basin this big, upload its boundary instead.")
    if note:
        ct.warnings.append(note)
    set_threshold(ct, stream_km2 or auto_threshold(ct.area_km2), progress)
    gc.collect()
    return ct


def from_polygon(boundary, outlet=None, progress=None, burn_rivers=True, stream_km2=None):
    """Use an uploaded boundary; route the DEM inside its box."""
    say = progress or (lambda m: None)
    c = boundary.geometry.iloc[0].representative_point()
    crs = f"EPSG:{utm_epsg(c.x, c.y)}"
    b = boundary.to_crs(crs).total_bounds
    pad = 3000.0
    bnds = (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)
    res = pick_res(bnds[2] - bnds[0], bnds[3] - bnds[1], finest=30)
    grid = Grid.from_bounds(crs, bnds, res)
    say(f"Reading the DEM for your boundary at {res} m…")
    dem, src = fetch_dem(grid)
    flw, upa, filled, burned = route(dem, grid, burn_rivers)
    mask = rasterize_mask(boundary, grid) & ~np.isnan(dem)
    if mask.sum() < 10:
        raise TraceError("The boundary is smaller than a few DEM cells.")
    if outlet is not None:
        x, y = _from_wgs(crs, *outlet)
        idx, sx, sy = _snap(upa, grid, x, y, 1000.0, valid=mask)
    else:
        idx = int(np.argmax(np.where(mask, upa, -1)))
        r, cc = np.unravel_index(idx, upa.shape)
        sx, sy = grid.transform * (cc + 0.5, r + 0.5)
        x, y = sx, sy
    ct = Catchment()
    ct.outlet_given = outlet
    _fill(ct, grid, dem, flw, upa, filled, mask, idx, sx, sy, x, y, burned)
    ct.boundary = boundary[["geometry"]].assign(Name="Catchment").to_crs("EPSG:4326")
    ct.method = f"Boundary uploaded by the user; terrain from the {src} at {res} m cells (pyflwdir D8 routing)."
    if res > 30:
        ct.warnings.append(f"The boundary is big, so it was routed at {res} m cells to stay inside the free server's memory.")
    if outlet is None:
        ct.warnings.append("No outlet was given, so the cell with the most flow inside the boundary was used.")
    drains = flw.basins(idxs=np.array([idx])) > 0
    share = float((drains & mask).sum() / mask.sum())
    if share < 0.8:
        ct.warnings.append(f"Only {100 * share:.0f} % of your boundary drains to the outlet according to the DEM, so the "
                           "boundary and the DEM do not fully agree. Flow lengths use only the part that drains to the outlet.")
    set_threshold(ct, stream_km2 or auto_threshold(ct.area_km2), progress)
    return ct


def _fill(ct, grid, dem, flw, upa, filled, mask, idx, sx, sy, x, y, burned):
    upa = upa.astype("float32")
    ct.grid, ct.dem, ct.flw, ct.upa, ct.mask = grid, dem, flw, upa, mask
    ct.dem_filled = np.where(filled == NODATA, np.nan, filled).astype("float32")
    ct.fdir = flw.to_array(ftype="d8").astype("uint8")
    ct.acc = (upa / grid.cell_area_km2).astype("float32")
    ct.outlet_idx = int(idx)
    ct.outlet = _to_wgs(grid, sx, sy)
    ct.snap_distance_m = float(math.hypot(sx - x, sy - y))
    ct.burned = burned
    # flow distance to the outlet, for cells that drain through it
    d = flw.stream_distance(unit="m")
    through = flw.basins(idxs=np.array([idx])) > 0
    ct.dist = np.where(mask & through, d - d.ravel()[idx], np.nan).astype("float32")
    # longest flow path and its profile
    far = int(np.nanargmax(np.where(np.isnan(ct.dist), -1, ct.dist)))
    paths, _ = flw.path(idxs=np.array([far]))
    p = np.asarray(paths[0])
    if idx in p:
        p = p[: int(np.nonzero(p == idx)[0][0]) + 1]
    rr, cc = np.unravel_index(p, mask.shape)
    xs, ys = grid.transform * (cc + 0.5, rr + 0.5)
    ct.flowpath = pd.DataFrame({"Distance from outlet (km)": ct.dist[rr, cc] / 1000.0,
                                "Elevation (m)": dem[rr, cc], "x": xs, "y": ys})


# ----------------------------------------------------------------------------
# Streams and subbasins for a threshold
# ----------------------------------------------------------------------------
def auto_threshold(area_km2):
    """About 1 % of the catchment, between 0.5 and 25 km² (usually 20 to 60 subbasins)."""
    return nice_threshold(min(max(area_km2 / 100.0, 0.5), 25.0))


def nice_threshold(x):
    return float(min(NICE, key=lambda v: abs(math.log(v) - math.log(max(x, 0.05)))))


def threshold_choices(ct):
    A = ct.area_km2
    lo = max(A / 2000.0, 0.1, 20 * ct.grid.cell_area_km2)
    hi = max(A / 3.0, 0.2)
    return [float(v) for v in NICE if lo <= v <= hi] or [auto_threshold(A)]


def estimate_subbasin_count(ct, thr):
    """Number of stream segments (= subbasins) a threshold gives: sources plus junctions."""
    s = ((ct.upa >= thr) & ct.mask).ravel()
    ids = np.nonzero(s)[0]
    ds = ct.flw.idxs_ds[ids]
    ok = (ds != ids) & s[ds]
    up = np.bincount(ds[ok], minlength=s.size)
    return int(np.sum(up[ids] == 0) + np.sum(up[ids] >= 2))


def set_threshold(ct, thr, progress=None):
    """Streams, Strahler orders, subbasins and HAND for one stream threshold (remembered)."""
    thr = float(thr)
    if thr not in ct.networks:
        if progress: progress(f"Drawing streams and subbasins for a {thr:g} km² threshold…")
        ct.networks[thr] = _network(ct, thr)
        # keep only the two most recent thresholds (each holds several full-size grids)
        while len(ct.networks) > 2:
            ct.networks.pop(next(k for k in ct.networks if k != thr))
        import gc
        gc.collect()
    net = ct.networks.pop(thr)
    ct.networks[thr] = net          # move to the end = most recently used
    ct.stream_threshold_km2 = thr
    for k, v in net.items():
        setattr(ct, k, v)
    return ct


def _network(ct, thr):
    from rasterio.features import shapes
    from shapely.geometry import LineString
    import shapely
    flw, upa, mask, grid = ct.flw, ct.upa, ct.mask, ct.grid
    H, W = mask.shape
    smask = (upa >= thr) & mask
    out = {"note": ""}
    n_est = estimate_subbasin_count(ct, thr) if smask.sum() >= 2 else 0
    if n_est > MAX_SUBBASINS:
        raise TraceError(f"A {thr:g} km² threshold would give about {n_est} subbasins; the most this app makes is "
                         f"{MAX_SUBBASINS}. Choose a bigger threshold.")
    feats = flw.streams(mask=smask) if smask.sum() >= 2 else []
    order = flw.stream_order(type="strahler", mask=smask) if len(feats) else np.zeros(mask.shape, "int16")
    order = np.where(smask, order, 0).astype("int16")
    segs = []
    for f in feats:
        coords = f["geometry"]["coordinates"]
        own = coords[:-1] if len(coords) > 1 else coords
        cells, pts = [], []
        for xx, yy in own:
            c, r = (~grid.transform) * (xx, yy)
            r, c = int(r), int(c)
            if not (0 <= r < H and 0 <= c < W) or not mask[r, c]:
                break
            cells.append(r * W + c)
            pts.append((xx, yy))
        if not cells:
            continue
        if len(own) == len(pts) and len(coords) > 1:
            c, r = (~grid.transform) * tuple(coords[-1])
            if 0 <= int(r) < H and 0 <= int(c) < W and mask[int(r), int(c)]:
                pts.append(tuple(coords[-1]))
        segs.append({"outlet": cells[-1], "pts": pts, "order": int(order.ravel()[cells[-1]])})
    # the reach that runs into the catchment outlet should end at the outlet itself,
    # otherwise the outlet cell gets a sliver subbasin of its own
    ids_ds0 = flw.idxs_ds
    seg_outs = {s["outlet"] for s in segs}
    if ct.outlet_idx not in seg_outs:
        for s in segs:
            if int(ids_ds0[s["outlet"]]) == ct.outlet_idx:
                s["outlet"] = ct.outlet_idx
                break
    outlets = list(dict.fromkeys([s["outlet"] for s in segs] + [ct.outlet_idx]))
    basin = flw.basins(idxs=np.array(outlets, dtype="int64"))
    basin = np.where(mask, basin, 0).astype("int32")
    upa_f = upa.ravel()
    rank = sorted(range(len(outlets)), key=lambda k: -upa_f[outlets[k]])
    number = {k + 1: n + 1 for n, k in enumerate(rank)}
    lut = np.zeros(len(outlets) + 1, dtype="int32")
    for bid, num in number.items():
        lut[bid] = num
    sub = lut[basin]
    flat = sub.ravel()
    ids_ds = flw.idxs_ds
    flows_into = {}
    for k, ix in enumerate(outlets):
        ds = int(ids_ds[ix])
        flows_into[number[k + 1]] = int(flat[ds]) if (ds != ix and 0 <= ds < flat.size) else 0
    # streams as lines (UTM), tagged with order and subbasin
    lines, ords, subs_of = [], [], []
    for s in segs:
        if len(s["pts"]) >= 2:
            ln = LineString(s["pts"])
            if ln.length > 0:
                lines.append(ln); ords.append(max(1, s["order"])); subs_of.append(int(flat[s["outlet"]]))
    sl = gpd.GeoDataFrame({"Stream order": ords, "Subbasin": subs_of,
                           "Length (km)": [round(l.length / 1000, 3) for l in lines]}, geometry=lines, crs=grid.crs)
    out["stream_lines"] = sl.to_crs("EPSG:4326")
    out["streams"] = smask
    out["order"] = order
    out["sub"] = sub
    out["n_unassigned"] = int(np.sum(mask & (sub == 0)))
    # numbers for each subbasin
    from .terrain import slope_aspect
    slope_rad, _ = slope_aspect(np.where(np.isnan(ct.dem), np.nanmean(ct.dem), ct.dem), grid.res)
    nb = len(outlets) + 1
    cnt = np.bincount(flat, minlength=nb).astype(float)

    def mean_of(a):
        a = a.astype("float64").ravel()
        ok = (flat > 0) & np.isfinite(a)
        return np.bincount(flat[ok], weights=a[ok], minlength=nb) / np.maximum(np.bincount(flat[ok], minlength=nb), 1)
    z_mean, s_mean = mean_of(ct.dem), mean_of(np.degrees(slope_rad))
    zf = np.nan_to_num(ct.dem.ravel(), nan=np.nan)
    zmin = np.full(nb, np.inf); zmax = np.full(nb, -np.inf)
    okz = np.isfinite(zf) & (flat > 0)
    np.minimum.at(zmin, flat[okz], zf[okz]); np.maximum.at(zmax, flat[okz], zf[okz])
    reach_km = {}
    for ln, sb in zip(lines, subs_of):
        reach_km[sb] = reach_km.get(sb, 0) + ln.length / 1000
    rows = []
    for k, ix in enumerate(outlets):
        num = number[k + 1]
        r, c = divmod(ix, W)
        ox, oy = grid.transform * (c + 0.5, r + 0.5)
        lon, lat = _to_wgs(grid, ox, oy)
        L = reach_km.get(num, 0.0)
        # reach slope: elevation drop along the subbasin's own stream cells
        sc = smask.ravel() & (flat == num)
        fz = ct.dem_filled.ravel()[sc]
        drop = float(np.nanmax(fz) - np.nanmin(fz)) if fz.size else np.nan
        rows.append({"Subbasin": num, "Flows into subbasin (0 = outlet)": flows_into.get(num, 0),
                     "Area (km²)": round(cnt[num] * grid.cell_area_km2, 3),
                     "Upstream area at its outlet (km²)": round(float(upa_f[ix]), 2),
                     "Mean elevation (m)": round(float(z_mean[num]), 1),
                     "Minimum elevation (m)": round(float(zmin[num]), 1) if np.isfinite(zmin[num]) else np.nan,
                     "Maximum elevation (m)": round(float(zmax[num]), 1) if np.isfinite(zmax[num]) else np.nan,
                     "Mean slope (degrees)": round(float(s_mean[num]), 2),
                     "Reach length (km)": round(L, 3),
                     "Reach slope (m/km)": round(drop / L, 3) if L > 0 and np.isfinite(drop) else np.nan,
                     "Stream order of reach": int(order.ravel()[ix]) if smask.ravel()[ix] else 0,
                     "Outlet latitude": round(lat, 5), "Outlet longitude": round(lon, 5)})
    tab = pd.DataFrame(rows).sort_values("Subbasin").reset_index(drop=True)
    tab = tab[tab["Area (km²)"] > 0].reset_index(drop=True)
    pieces = {}
    for geom, v in shapes(sub, mask=sub > 0, transform=grid.transform):
        pieces.setdefault(int(v), []).append(shape(geom))
    ids = [i for i in tab["Subbasin"] if i in pieces]
    geoms = [shapely.union_all(pieces[i]).buffer(0).simplify(grid.res / 2) for i in ids]
    sb = gpd.GeoDataFrame({"Subbasin": ids}, geometry=geoms, crs=grid.crs).merge(tab, on="Subbasin")
    out["subbasins"] = sb.to_crs("EPSG:4326")
    out["sub_table"] = tab
    # HAND: height above the nearest stream cell it drains to
    try:
        h = flw.hand(drain=(upa >= thr), elevtn=np.where(np.isnan(ct.dem_filled), NODATA, ct.dem_filled))
        out["hand"] = np.where(mask & (h >= 0), h, np.nan).astype("float32")
    except Exception:  # noqa: BLE001
        out["hand"] = None
    return out


def step_length(fdir, res):
    out = np.zeros(fdir.shape, dtype="float32")
    for code, (dr, dc) in OFFSETS.items():
        out[fdir == code] = res * (math.sqrt(2) if dr and dc else 1.0)
    return out


def subbasin_outlet_points(ct):
    """Bottom point of every subbasin, as a QSWAT inlets/outlets layout (ID, INLET, RES, PTSOURCE)."""
    t = ct.sub_table
    pts = [Point(lo, la) for lo, la in zip(t["Outlet longitude"], t["Outlet latitude"])]
    return gpd.GeoDataFrame({"ID": t["Subbasin"].astype("int32").values,
                             "INLET": np.zeros(len(t), "int32"), "RES": np.zeros(len(t), "int32"),
                             "PTSOURCE": np.zeros(len(t), "int32"),
                             "Name": [f"Subbasin {i}" for i in t["Subbasin"]]}, geometry=pts, crs="EPSG:4326")


NUMBERS = [
    ("Area", "km²", "Land that drains to the outlet."),
    ("Perimeter", "km", "Length of the boundary."),
    ("Longest flow path", "km", "The longest route water travels to the outlet."),
    ("Basin length", "km", "Straight-line distance from the outlet to the farthest point of the boundary."),
    ("Total stream length", "km", "All streams added together (above the stream threshold)."),
    ("Drainage density", "km per km²", "Stream length per km² of land: higher means more, closer streams."),
    ("Number of subbasins", "", "One per stream segment, as SWAT splits a catchment."),
    ("Highest stream order", "", "Strahler order at the outlet: 1 = small headwater streams."),
    ("Lowest elevation", "m", "Elevation at the outlet."),
    ("Highest elevation", "m", "Elevation at the highest point."),
    ("Relief", "m", "Highest minus lowest elevation."),
    ("Mean slope", "%", "Average steepness of the land."),
    ("Form factor", "", "Area ÷ basin length². Near 0.8 = round; low = long and narrow."),
    ("Circularity ratio", "", "How close the shape is to a circle (1 = a perfect circle)."),
    ("Elongation ratio", "", "1 = round; under 0.7 = elongated."),
    ("Time of concentration", "hours", "Kirpich (1940): time for water from the far end to reach the outlet."),
]


def catchment_numbers(ct):
    """The quick catchment numbers shown in Step 1 (same list as SWAT Saathi)."""
    g = ct.grid
    poly = ct.boundary.to_crs(g.crs).geometry.iloc[0]
    A = ct.area_km2
    P = poly.length / 1000
    lfp = float(ct.flowpath["Distance from outlet (km)"].max())
    ox, oy = _from_wgs(g.crs, *ct.outlet)
    ext = poly.exterior if poly.geom_type == "Polygon" else max(poly.geoms, key=lambda p: p.area).exterior
    bx, by = np.asarray(ext.xy)
    lb = float(np.max(np.hypot(bx - ox, by - oy))) / 1000
    L = float(ct.stream_lines["Length (km)"].sum()) if ct.stream_lines is not None and len(ct.stream_lines) else 0.0
    v = ct.dem[ct.mask & np.isfinite(ct.dem)]
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    gy, gx = np.gradient(np.where(np.isfinite(ct.dem), ct.dem, np.nanmean(ct.dem)).astype("float64"), g.res)
    slope = np.hypot(gx, gy)[ct.mask] * 100
    Lm = max(lfp * 1000, g.res)
    tc = 0.0195 * Lm ** 0.77 * (max(hi - lo, 1.0) / Lm) ** -0.385 / 60
    vals = {"Area": A, "Perimeter": P, "Longest flow path": lfp, "Basin length": lb, "Total stream length": L,
            "Drainage density": L / A if A else 0, "Number of subbasins": len(ct.sub_table),
            "Highest stream order": int(ct.order.max()), "Lowest elevation": lo, "Highest elevation": hi,
            "Relief": hi - lo, "Mean slope": float(np.nanmean(slope)), "Form factor": A / lb ** 2 if lb else 0,
            "Circularity ratio": 4 * math.pi * A / P ** 2, "Elongation ratio": (2 / lb) * math.sqrt(A / math.pi) if lb else 0,
            "Time of concentration": tc}
    rows = []
    for name, unit, what in NUMBERS:
        x = vals[name]
        txt = f"{x:,.0f}" if name in ("Number of subbasins", "Highest stream order") or abs(x) >= 100 else \
            (f"{x:,.2f}" if abs(x) < 10 else f"{x:,.1f}")
        rows.append({"Number": name, "Value": txt, "Unit": unit, "What it means": what})
    return pd.DataFrame(rows), vals
