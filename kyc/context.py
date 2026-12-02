"""Module 8: Context (states, districts, population, towns)."""
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import geopandas as gpd
import requests

from .common import ModuleResult, HTTP_HEADERS

GEOB = "https://www.geoboundaries.org/api/current/gbOpen/IND/{lvl}/"
WORLDPOP = "https://api.worldpop.org/v1/services/stats"
WORLDPOP_TASK = "https://api.worldpop.org/v1/tasks/{}"
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
# Optional files kept in the app's data folder (no download needed, instant): the geoBoundaries "simplified" files
LOCAL = {"ADM2": "india-districts.geojson", "ADM1": "india-states.geojson"}
CACHE = os.path.join(tempfile.gettempdir(), "kyc-cache")


def _get(url, timeout, tries=3, **kw):
    """GET with a short connect time, a few retries and a growing pause between them."""
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, headers=HTTP_HEADERS, timeout=(10, timeout), **kw)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"the server answered {r.status_code}")
        except requests.RequestException as e:
            last = e
        time.sleep(2 + 3 * i)
    raise RuntimeError(f"no answer after {tries} tries ({str(last)[:120]})")


@lru_cache(maxsize=2)
def admin_layer(level="ADM2"):
    """District (ADM2) or state (ADM1) outlines: the app's own copy if present, then a cached download, then
    geoBoundaries itself."""
    local = os.path.join(DATA, LOCAL[level])
    if os.path.exists(local):
        return gpd.read_file(local)
    os.makedirs(CACHE, exist_ok=True)
    cached = os.path.join(CACHE, f"geoboundaries-IND-{level}.geojson")
    if os.path.exists(cached) and os.path.getsize(cached) > 1000:
        return gpd.read_file(cached)
    meta = _get(GEOB.format(lvl=level), 40).json()
    url = meta.get("simplifiedGeometryGeoJSON") or meta["gjDownloadURL"]
    raw = _get(url, 150).content
    with open(cached + ".part", "wb") as f:
        f.write(raw)
    os.replace(cached + ".part", cached)
    return gpd.read_file(cached)


def _pop_geojson(boundary, max_chars=2000):
    """The catchment outline as short GeoJSON. WorldPop takes it inside the web address, and addresses longer
    than a few thousand characters are refused (error 414), so the outline is simplified step by step until it
    is short. The population total hardly changes: the simplified outline adds and removes thin slivers."""
    from shapely.geometry import mapping
    geom = boundary.geometry.iloc[0]
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda g: g.area)
    span = max(geom.bounds[2] - geom.bounds[0], geom.bounds[3] - geom.bounds[1])
    tol = span / 400
    for _ in range(12):
        g = geom.simplify(tol, preserve_topology=True)
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda x: x.area)
        coords = [[round(x, 4), round(y, 4)] for x, y in g.exterior.coords]
        gj = json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                         "geometry": {"type": "Polygon", "coordinates": [coords]}}]}, separators=(",", ":"))
        if len(gj) <= max_chars:
            return gj
        tol *= 1.6
    hull = [[round(x, 4), round(y, 4)] for x, y in geom.convex_hull.simplify(span / 50).exterior.coords]
    return json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                       "geometry": {"type": "Polygon", "coordinates": [hull]}}]}, separators=(",", ":"))


_POP = {}
POP_YEAR = 2025
POP_URL = ("https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/{y}/IND/v1/1km_ua/constrained/"
           "ind_pop_{y}_CN_1km_R2025A_UA_v1.tif")
POP_LOCAL = os.path.join(DATA, "india-population-1km.tif")      # optional copy kept in the app's data folder


def _pop_file(year=POP_YEAR):
    """WorldPop's 1 km population map of India (one 16 MB file): the app's own copy, a cached download, or a
    fresh download (kept for the rest of the server's life)."""
    if os.path.exists(POP_LOCAL):
        return POP_LOCAL
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"worldpop-india-{year}-1km.tif")
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    r = _get(POP_URL.format(y=year), 240, tries=2, stream=False)
    with open(path + ".part", "wb") as f:
        f.write(r.content)
    os.replace(path + ".part", path)
    return path


def population_from_map(boundary, year=POP_YEAR):
    """People inside the catchment: the sum of the 1 km cells, each counted by the share of it that lies inside."""
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import from_bounds
    geom = boundary.to_crs("EPSG:4326").geometry.iloc[0]
    with rasterio.open(_pop_file(year)) as src:
        if geom.is_empty:
            raise RuntimeError("empty outline")
        f = from_bounds(*geom.bounds, transform=src.transform)
        c0, r0 = max(int(np.floor(f.col_off)) - 1, 0), max(int(np.floor(f.row_off)) - 1, 0)
        c1 = min(int(np.ceil(f.col_off + f.width)) + 1, src.width)
        r1 = min(int(np.ceil(f.row_off + f.height)) + 1, src.height)
        if c1 <= c0 or r1 <= r0:
            raise RuntimeError("the catchment is outside the population map")
        w = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        a = src.read(1, window=w, boundless=False).astype("float64")
        tr = src.window_transform(w)
        nod = src.nodata
    a[(a < 0) | ~np.isfinite(a)] = 0
    if nod is not None:
        a[a == nod] = 0
    # share of each cell inside the outline: draw the outline on a 10x finer grid and count
    k = 10
    fine = rasterize([(geom, 1)], out_shape=(a.shape[0] * k, a.shape[1] * k),
                     transform=tr * tr.scale(1 / k, 1 / k), fill=0, all_touched=False, dtype="uint8")
    share = fine.reshape(a.shape[0], k, a.shape[1], k).mean(axis=(1, 3))
    return float((a * share).sum())


def worldpop_total(boundary, year=POP_YEAR, wait_s=150):
    """Total population in the catchment. First from WorldPop's 1 km map of India (reliable, one download);
    if that fails, from WorldPop's older online service."""
    key = ("map", boundary.geometry.iloc[0].wkt[:300], year)
    if key in _POP:
        return _POP[key]
    try:
        pop = population_from_map(boundary, year)
        _POP[key] = pop
        return pop
    except Exception as first:  # noqa: BLE001
        try:
            return worldpop_api_total(boundary, 2020, wait_s)
        except Exception as second:  # noqa: BLE001
            raise RuntimeError(f"map: {str(first)[:80]}; service: {str(second)[:80]}") from second


def worldpop_api_total(boundary, year=2020, wait_s=150):
    """WorldPop's older online service (background mode, checked every few seconds)."""
    gj = _pop_geojson(boundary)
    key = (gj, year)
    if key in _POP:
        return _POP[key]
    r = _get(WORLDPOP, 60, params={"dataset": "wpgppop", "year": year, "geojson": gj, "runasync": "true"})
    js = r.json()
    t0 = time.time()
    while not (js.get("status") == "finished" or "total_population" in (js.get("data") or {})):
        if js.get("error"):
            raise RuntimeError(js.get("error_message", "WorldPop reported an error"))
        tid = js.get("taskid")
        if not tid:
            raise RuntimeError("WorldPop did not start the job")
        if time.time() - t0 > wait_s:
            raise RuntimeError(f"WorldPop is busy (no result after {wait_s} s). Try again later.")
        time.sleep(3)
        try:
            js = _get(WORLDPOP_TASK.format(tid), 30, tries=1).json()
        except RuntimeError:                # the task can take a moment to appear: keep checking
            js = {"taskid": tid}
        js.setdefault("taskid", tid)
    pop = float(js["data"]["total_population"])
    try:                                    # correct for the area the simplified outline gained or lost
        from shapely.geometry import shape
        simple = shape(json.loads(gj)["features"][0]["geometry"])
        ratio = boundary.geometry.iloc[0].area / simple.area
        if 0.7 < ratio < 1.3:
            pop *= ratio
    except Exception:  # noqa: BLE001
        pass
    _POP[key] = pop
    return pop


def admin_figure(r, ct, adm, states, name_col="shapeName"):
    """Map: the catchment with the districts (thin lines, names) and states (thick lines) around it."""
    import matplotlib.pyplot as plt
    from shapely.geometry import box as sbox
    x0, y0, x1, y1 = ct.boundary.total_bounds
    pad = max(x1 - x0, y1 - y0) * 0.35 + 0.05
    view = sbox(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    near = adm[adm.intersects(view)].copy()
    near["geometry"] = near.geometry.intersection(view)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    near.plot(ax=ax, facecolor="#f3f1ea", edgecolor="#8a8a8a", linewidth=0.7)
    ct.boundary.plot(ax=ax, facecolor="#2a78d6", alpha=0.25, edgecolor="#e8a33d", linewidth=2.2)
    if states is not None:
        sn = states[states.intersects(view)].copy()
        sn["geometry"] = sn.geometry.intersection(view)
        sn.boundary.plot(ax=ax, color="#333333", linewidth=1.8)
    for _, row in near.iterrows():
        if row.geometry.is_empty or row.geometry.area < (view.area * 0.01):
            continue
        p = row.geometry.representative_point()
        ax.annotate(str(row[name_col]), (p.x, p.y), ha="center", va="center", fontsize=8, color="#333333",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))
    ax.set_xlim(view.bounds[0], view.bounds[2]); ax.set_ylim(view.bounds[1], view.bounds[3])
    ax.set_aspect(1 / np.cos(np.radians((y0 + y1) / 2)))
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    ax.set_title("Districts (thin lines) and states (thick lines) around the catchment (blue)", fontsize=10)
    fig.tight_layout()
    r.fig("Districts and states", fig)
    lay = gpd.GeoDataFrame({"Name": near[name_col].astype(str).values, "Type": "District"}, geometry=near.geometry.values,
                           crs=near.crs)
    r.layers["Districts (geoBoundaries)"] = lay.to_crs("EPSG:4326")


def run(ct, water=None, progress=None, admin=None):
    r = ModuleResult("Context")
    utm = ct.grid.crs
    A = ct.area_km2
    bnd = ct.boundary.to_crs(utm)
    pool = ThreadPoolExecutor(max_workers=3)
    from . import prefetch as P
    pop_job = pool.submit(P.get, ("pop", ct.boundary.geometry.iloc[0].wkt[:300]), worldpop_total, ct.boundary)
    if admin is None:
        P.start(("adm1",), admin_layer, "ADM1")                 # states too
    try:
        if progress: progress("Finding the districts and states the catchment covers (geoBoundaries)…")
        adm = admin if admin is not None else P.get(("adm2",), admin_layer, "ADM2")
        cand = adm[adm.intersects(ct.boundary.geometry.iloc[0])].to_crs(utm)
        if len(cand):
            cand["Area in catchment (km²)"] = cand.geometry.intersection(bnd.geometry.iloc[0]).area / 1e6
            cand = cand[cand["Area in catchment (km²)"] > 0.01]
            name_col = "shapeName" if "shapeName" in cand else cand.columns[0]
            out = pd.DataFrame({"District": cand[name_col].values,
                                "Area in catchment (km²)": cand["Area in catchment (km²)"].round(2).values})
            out["Share of catchment (%)"] = (100 * out["Area in catchment (km²)"] / A).round(2)
            # state names come from the ADM1 layer
            try:
                st = P.get(("adm1",), admin_layer, "ADM1")
                cen = cand.copy()
                cen["geometry"] = cand.geometry.representative_point()
                j = gpd.sjoin(cen.to_crs("EPSG:4326"), st[["shapeName", "geometry"]].rename(columns={"shapeName": "State"}),
                              how="left", predicate="within")
                out.insert(1, "State", j["State"].values)
                ss = out.groupby("State")["Area in catchment (km²)"].sum().sort_values(ascending=False)
                r.tables["States in the catchment"] = pd.DataFrame({"State": ss.index, "Area in catchment (km²)": ss.round(2).values,
                                                                    "Share of catchment (%)": (100 * ss / A).round(2).values})
                r.metric("States", len(ss), ", ".join(ss.index[:4]))
                r.extra["states"] = list(ss.index)
            except Exception:  # noqa: BLE001
                pass
            out = out.sort_values("Area in catchment (km²)", ascending=False).reset_index(drop=True)
            r.tables["Districts in the catchment"] = out
            try:
                st_layer = P.get(("adm1",), admin_layer, "ADM1")
            except Exception:  # noqa: BLE001
                st_layer = None
            try:
                admin_figure(r, ct, adm, st_layer, name_col)
            except Exception:  # noqa: BLE001
                pass
            r.metric("Districts", len(out), ", ".join(out["District"].head(4)))
            r.extra["districts"] = list(out["District"])
    except Exception as e:  # noqa: BLE001
        r.errors.append("District boundaries could not be downloaded from geoBoundaries this time "
                        f"({str(e)[:120]}). The rest of the report is fine; try again later.")
    try:
        if progress: progress("Waiting for the WorldPop population count…")
        pop = pop_job.result()
        r.metric(f"Population (WorldPop {POP_YEAR})", f"{pop:,.0f}", "people")
        r.metric("Population density", round(pop / A, 0), "people per km²")
        r.extra["population"] = pop
    except Exception as e:  # noqa: BLE001
        r.errors.append("The WorldPop population count did not come back this time "
                        f"({str(e)[:120]}). The rest of the report is fine; try again later.")
    pool.shutdown(wait=False, cancel_futures=True)
    if water is not None:
        if water.extra.get("rivers"):
            r.metric("Main named rivers (OSM)", len(water.extra["rivers"]), ", ".join(water.extra["rivers"][:4]))
        if water.extra.get("towns"):
            r.tables["Towns and cities inside (OpenStreetMap)"] = pd.DataFrame({"Town or city": water.extra["towns"]})
    r.notes.append("District and state outlines come from geoBoundaries (open data) and are for quick reference only: "
                   "they may not match the official Survey of India boundaries. Population is the WorldPop "
                   f"{POP_YEAR} estimate (R2025A, 1 km cells, each counted by the share inside the catchment).")
    return r
