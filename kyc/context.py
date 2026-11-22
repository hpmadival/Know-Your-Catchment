"""Module 8: Context (states, districts, population, towns)."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import geopandas as gpd
import requests

from .common import ModuleResult, HTTP_HEADERS

GEOB = "https://www.geoboundaries.org/api/current/gbOpen/IND/{lvl}/"
WORLDPOP = "https://api.worldpop.org/v1/services/stats"


@lru_cache(maxsize=2)
def admin_layer(level="ADM2"):
    meta = requests.get(GEOB.format(lvl=level), headers=HTTP_HEADERS, timeout=60).json()
    url = meta.get("simplifiedGeometryGeoJSON") or meta["gjDownloadURL"]
    gj = requests.get(url, headers=HTTP_HEADERS, timeout=180).json()
    return gpd.GeoDataFrame.from_features(gj["features"], crs="EPSG:4326")


def worldpop_total(boundary, year=2020):
    geom = boundary.geometry.iloc[0].simplify(0.002)
    gj = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                                                    "geometry": json.loads(gpd.GeoSeries([geom]).to_json())["features"][0]["geometry"]}]}
    rr = requests.get(WORLDPOP, params={"dataset": "wpgppop", "year": year, "geojson": json.dumps(gj),
                                        "runasync": "false"}, headers=HTTP_HEADERS, timeout=120)
    rr.raise_for_status()
    js = rr.json()
    if js.get("status") == "finished" or "data" in js:
        return float(js["data"]["total_population"])
    raise RuntimeError(js.get("error_message", "WorldPop did not return a result"))


def run(ct, water=None, progress=None, admin=None):
    r = ModuleResult("Context")
    utm = ct.grid.crs
    A = ct.area_km2
    bnd = ct.boundary.to_crs(utm)
    try:
        if progress: progress("Finding the districts and states the catchment covers…")
        adm = admin if admin is not None else admin_layer("ADM2")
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
                st = admin_layer("ADM1")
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
        r.errors.append(f"District boundaries could not be downloaded: {str(e)[:160]}")
    try:
        if progress: progress("Asking WorldPop for the population…")
        pop = worldpop_total(ct.boundary)
        r.metric("Population (WorldPop 2020)", f"{pop:,.0f}", "people")
        r.metric("Population density", round(pop / A, 0), "people per km²")
        r.extra["population"] = pop
    except Exception as e:  # noqa: BLE001
        r.errors.append(f"WorldPop population could not be read: {str(e)[:160]}")
    if water is not None:
        if water.extra.get("rivers"):
            r.metric("Main named rivers (OSM)", len(water.extra["rivers"]), ", ".join(water.extra["rivers"][:4]))
        if water.extra.get("towns"):
            r.tables["Towns and cities inside (OpenStreetMap)"] = pd.DataFrame({"Town or city": water.extra["towns"]})
    r.notes.append("District and state outlines come from geoBoundaries (open data). They are for quick reference only and "
                   "may not match the official Survey of India boundaries. Population is the WorldPop 2020 estimate.")
    return r
