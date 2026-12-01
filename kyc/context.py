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


def _pop_geojson(boundary):
    geom = boundary.geometry.iloc[0]
    tol = 0.002 if geom.area < 1 else 0.01               # simpler outline for big catchments: faster, same total
    geom = geom.simplify(tol)
    return json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                       "geometry": json.loads(gpd.GeoSeries([geom]).to_json())["features"][0]["geometry"]}]})


_POP = {}


def worldpop_total(boundary, year=2020, wait_s=150):
    """WorldPop total population. Uses WorldPop's 'run in the background' mode and checks back every few seconds,
    which is far more reliable for big areas than waiting on one long request."""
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
        js = _get(WORLDPOP_TASK.format(tid), 30).json()
        js.setdefault("taskid", tid)
    pop = float(js["data"]["total_population"])
    _POP[key] = pop
    return pop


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
            r.metric("Districts", len(out), ", ".join(out["District"].head(4)))
            r.extra["districts"] = list(out["District"])
    except Exception as e:  # noqa: BLE001
        r.errors.append("District boundaries could not be downloaded from geoBoundaries this time "
                        f"({str(e)[:120]}). The rest of the report is fine; try again later.")
    try:
        if progress: progress("Waiting for the WorldPop population count…")
        pop = pop_job.result()
        r.metric("Population (WorldPop 2020)", f"{pop:,.0f}", "people")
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
    r.notes.append("District and state outlines come from geoBoundaries (open data). They are for quick reference only and "
                   "may not match the official Survey of India boundaries. Population is the WorldPop 2020 estimate.")
    return r
