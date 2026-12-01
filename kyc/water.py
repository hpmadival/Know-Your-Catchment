"""Dams, reservoirs, tanks, canals and rivers.

Sources (all open):
  - Large dams: CWC National Register of Large Dams (a small list kept inside the app)
  - Rivers, canals, reservoirs, lakes, tanks, weirs, towns: OpenStreetMap, asked for live through
    the free Overpass service in pieces of half a degree (as in SWAT Saathi)
  - Surface water history: JRC Global Surface Water (1984–2021)
"""
import math
import os
import time

import numpy as np
import pandas as pd
import geopandas as gpd
import requests
import matplotlib.pyplot as plt
from shapely.geometry import LineString, Polygon, Point, box
from shapely.ops import unary_union
from shapely.prepared import prep

from .common import ModuleResult, plot_raster, rasterize_mask, stac_search, mosaic_collection, HTTP_HEADERS

OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
CHUNK_DEG = 0.5
TIME_LIMIT = 150
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


class OSMError(Exception):
    """OpenStreetMap could not be reached."""


def _query(b):
    w, s, e, n = b
    bb = f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"
    return (f"[out:json][timeout:90];("
            f'way["waterway"~"^(dam|weir|canal|river)$"]{bb};node["waterway"~"^(dam|weir)$"]{bb};'
            f'way["water"~"^(reservoir|lake|pond|basin)$"]{bb};relation["water"~"^(reservoir|lake)$"]{bb};'
            f'way["landuse"="reservoir"]{bb};node["place"~"^(city|town)$"]{bb};'
            f");out tags geom qt;")


def _ask(q, deadline):
    last = "no answer"
    for rnd in range(3):
        for url in OVERPASS:
            if time.time() > deadline:
                raise OSMError(f"OpenStreetMap is too busy right now ({last}). Run the analysis again in a few minutes.")
            try:
                r = requests.post(url, data={"data": q}, headers=HTTP_HEADERS,
                                  timeout=min(100, max(10, deadline - time.time())))
                if r.status_code == 200:
                    return r.json()
                last = f"busy ({r.status_code})"
            except (requests.RequestException, ValueError) as err:
                last = err.__class__.__name__
            time.sleep(1)
        time.sleep(4 * (rnd + 1))
    raise OSMError(f"OpenStreetMap did not answer ({last}). Run the analysis again in a few minutes.")


def _geom(el):
    if el["type"] == "node":
        return Point(el["lon"], el["lat"])
    if el["type"] == "way" and el.get("geometry"):
        pts = [(p["lon"], p["lat"]) for p in el["geometry"]]
        if len(pts) >= 4 and pts[0] == pts[-1]:
            return Polygon(pts)
        return LineString(pts) if len(pts) >= 2 else None
    if el["type"] == "relation":
        polys = []
        for m in el.get("members", []):
            if m.get("role") == "outer" and m.get("geometry"):
                pts = [(p["lon"], p["lat"]) for p in m["geometry"]]
                if len(pts) >= 4 and pts[0] == pts[-1]:
                    polys.append(Polygon(pts))
        return unary_union(polys) if polys else None
    return None


def _kind(t):
    w = t.get("waterway")
    if w == "dam":
        return "Dam"
    if w == "weir":
        return "Weir or anicut"
    if w == "canal":
        return "Canal"
    if w == "river":
        return "River"
    if t.get("water") == "reservoir" or t.get("landuse") == "reservoir":
        return "Reservoir"
    if t.get("water") in ("lake", "pond", "basin"):
        return "Lake, tank or pond"
    if t.get("place") in ("city", "town"):
        return "Town or city"
    return None


def osm_layers(boundary, progress=None, fetch=None):
    """Water features inside the catchment from OpenStreetMap."""
    say = progress or (lambda m: None)
    poly = boundary.geometry.iloc[0]
    pp = prep(poly)
    deadline = time.time() + TIME_LIMIT
    fetch = fetch or (lambda q: _ask(q, deadline))
    w, s, e, n = poly.bounds
    nx, ny = max(1, math.ceil((e - w) / CHUNK_DEG)), max(1, math.ceil((n - s) / CHUNK_DEG))
    dx, dy = (e - w) / nx, (n - s) / ny
    pieces = [(w + i * dx, s + j * dy, w + (i + 1) * dx, s + (j + 1) * dy) for i in range(nx) for j in range(ny)]
    pieces = [c for c in pieces if pp.intersects(box(*c))]
    seen, recs = set(), []
    for k, c in enumerate(pieces, 1):
        say(f"OpenStreetMap: piece {k} of {len(pieces)}…")
        for el in fetch(_query(c)).get("elements", []):
            key = f"{el['type']}/{el['id']}"
            if key in seen:
                continue
            seen.add(key)
            t = el.get("tags", {})
            kind = _kind(t)
            g = _geom(el)
            if kind is None or g is None or g.is_empty or not pp.intersects(g):
                continue
            recs.append({"Type": kind, "Name": t.get("name:en") or t.get("name") or "", "OSM id": key,
                         "Usage": t.get("usage", ""), "geometry": g.intersection(poly) if g.geom_type != "Point" else g})
    if not recs:
        return gpd.GeoDataFrame(columns=["Type", "Name", "OSM id", "Usage", "geometry"], geometry="geometry", crs="EPSG:4326")
    g = gpd.GeoDataFrame(recs, crs="EPSG:4326")
    return g[~g.geometry.is_empty]


def nrld_dams(boundary):
    p = os.path.join(DATA_DIR, "dams.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["Longitude"], df["Latitude"]), crs="EPSG:4326")
    return g[g.within(boundary.geometry.iloc[0])]


def run(ct, progress=None, user_dams=None):
    r = ModuleResult("Dams, reservoirs and irrigation")
    utm = ct.grid.crs
    A = ct.area_km2
    bnd_u = ct.boundary.to_crs(utm).geometry.iloc[0]

    # ---------------- large dams (NRLD)
    nd = nrld_dams(ct.boundary)
    if user_dams is not None and len(user_dams):
        ud = user_dams[user_dams.within(ct.boundary.geometry.iloc[0])]
        nd = ud if nd is None else gpd.GeoDataFrame(pd.concat([nd, ud], ignore_index=True), crs="EPSG:4326")
    if nd is not None and len(nd):
        tab = pd.DataFrame(nd.drop(columns="geometry")).reset_index(drop=True)
        r.tables["Large dams (National Register of Large Dams)"] = tab
        r.metric("Large dams (NRLD)", len(nd), "")
        yrs = pd.to_numeric(tab.get("Year completed", pd.Series(dtype=float)), errors="coerce").dropna()
        if len(yrs):
            r.metric("Dams built", f"{int(yrs.min())}" if yrs.min() == yrs.max() else f"{int(yrs.min())}–{int(yrs.max())}", "")
            dec = (yrs // 10 * 10).astype(int).value_counts().sort_index()
            r.tables["Dams by decade of completion"] = pd.DataFrame({"Decade": [f"{d}s" for d in dec.index],
                                                                     "Number of dams": dec.values})
        if "Type" in tab:
            r.tables["Dams by type"] = tab["Type"].value_counts().rename_axis("Dam type").reset_index(name="Number of dams")
        r.layers["Large dams (NRLD)"] = nd.assign(Name=nd.get("Name", ""), Type="Large dam (NRLD)")
    else:
        r.metric("Large dams (NRLD)", 0, "")

    # ---------------- OpenStreetMap
    osm = None
    try:
        from . import prefetch as P
        if progress: progress("OpenStreetMap water features (may already be downloading in the background)…")
        osm = P.get(("osm", ct.boundary.geometry.iloc[0].wkt[:300], len(ct.boundary.geometry.iloc[0].wkt)),
                    osm_layers, ct.boundary)
    except Exception as e:  # noqa: BLE001
        r.errors.append(str(e)[:220])
    canals_u = res_u = None
    if osm is not None and len(osm):
        u = osm.to_crs(utm)
        rows = []
        for kind in ["Dam", "Weir or anicut", "Reservoir", "Lake, tank or pond", "Canal", "River", "Town or city"]:
            sel = u[u["Type"] == kind]
            if sel.empty:
                continue
            row = {"Feature (OpenStreetMap)": kind, "Count": len(sel)}
            if kind in ("Reservoir", "Lake, tank or pond"):
                row["Water spread (km²)"] = round(sel.area.sum() / 1e6, 3)
            if kind in ("Canal", "River"):
                row["Length inside catchment (km)"] = round(sel.length.sum() / 1000, 2)
            rows.append(row)
        r.tables["Water features from OpenStreetMap"] = pd.DataFrame(rows)
        res_u = u[u["Type"] == "Reservoir"].copy()
        if len(res_u):
            res_u["Water spread (km²)"] = (res_u.area / 1e6).round(3)
            res_u = res_u.sort_values("Water spread (km²)", ascending=False)
            r.tables["Reservoirs"] = pd.DataFrame(res_u[["Name", "Water spread (km²)", "OSM id"]]).reset_index(drop=True)
            r.metric("Reservoirs", len(res_u), f"{res_u['Water spread (km²)'].sum():.2f} km² of water spread")
            r.layers["Reservoirs (OSM)"] = osm[osm["Type"] == "Reservoir"]
        tanks = u[u["Type"] == "Lake, tank or pond"]
        if len(tanks):
            r.metric("Lakes, tanks and ponds", len(tanks), f"{tanks.area.sum() / 1e6:.2f} km²")
            r.layers["Tanks and lakes (OSM)"] = osm[osm["Type"] == "Lake, tank or pond"]
        dams = osm[osm["Type"].isin(["Dam", "Weir or anicut"])].copy()
        if len(dams):
            c = dams.to_crs(utm).geometry.centroid.to_crs("EPSG:4326")
            dams["Latitude"], dams["Longitude"] = c.y.round(5), c.x.round(5)
            r.tables["Dams and weirs in OpenStreetMap"] = pd.DataFrame(
                dams[["Type", "Name", "Latitude", "Longitude", "OSM id"]]).reset_index(drop=True)
            r.metric("Weirs and anicuts", int((dams["Type"] == "Weir or anicut").sum()), "")
            r.layers["Dams and weirs (OSM)"] = dams
        canals_u = u[u["Type"] == "Canal"].copy()
        if len(canals_u):
            canals_u["Length (km)"] = canals_u.length / 1000
            L = canals_u["Length (km)"].sum()
            r.metric("Canal length", round(L, 1), "km")
            r.metric("Canal density", round(L / A, 3), "km per km²")
            cn = canals_u.groupby(canals_u["Name"].replace("", "Unnamed canal"))["Length (km)"].sum()
            r.tables["Canals by name"] = cn.sort_values(ascending=False).round(2).rename_axis("Canal").reset_index()
            r.layers["Canals (OSM)"] = osm[osm["Type"] == "Canal"]
        rv = u[u["Type"] == "River"].copy()
        if len(rv):
            rv["Length (km)"] = rv.length / 1000
            rn = rv[rv["Name"] != ""].groupby("Name")["Length (km)"].sum().sort_values(ascending=False).round(2)
            if len(rn):
                r.tables["Named rivers"] = rn.rename_axis("River").reset_index()
                r.extra["rivers"] = list(rn.index[:6])
            r.layers["Rivers (OSM)"] = osm[osm["Type"] == "River"]
        towns = osm[osm["Type"] == "Town or city"]
        if len(towns):
            r.extra["towns"] = [t for t in towns["Name"] if t][:12]
        r.extra["osm"] = osm
    elif osm is not None:
        r.notes.append("OpenStreetMap has no rivers, canals, reservoirs or tanks mapped inside this catchment.")

    # ---------------- map
    fig, ax = plt.subplots(figsize=(7, 6))
    gpd.GeoSeries([bnd_u], crs=utm).boundary.plot(ax=ax, color="black", lw=1.2)
    if ct.stream_lines is not None and len(ct.stream_lines):
        ct.stream_lines.to_crs(utm).plot(ax=ax, color="#9ecae1", lw=0.5)
    if "Rivers (OSM)" in r.layers:
        r.layers["Rivers (OSM)"].to_crs(utm).plot(ax=ax, color="#2171b5", lw=1.2)
    if canals_u is not None and len(canals_u):
        canals_u.plot(ax=ax, color="#de2d26", lw=0.8)
    if res_u is not None and len(res_u):
        res_u.plot(ax=ax, color="#08519c", alpha=0.85)
    if "Tanks and lakes (OSM)" in r.layers:
        r.layers["Tanks and lakes (OSM)"].to_crs(utm).plot(ax=ax, color="#4292c6", alpha=0.7)
    if "Large dams (NRLD)" in r.layers:
        d = r.layers["Large dams (NRLD)"].to_crs(utm)
        ax.scatter(d.geometry.x, d.geometry.y, marker="^", s=36, c="#d7301f", edgecolor="k", zorder=6)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color="#9ecae1", label="Streams from the DEM"),
                       Line2D([], [], color="#2171b5", lw=1.2, label="River (OSM)"),
                       Line2D([], [], color="#de2d26", lw=0.8, label="Canal (OSM)"),
                       Line2D([], [], color="#08519c", lw=6, label="Reservoir (OSM)"),
                       Line2D([], [], color="#4292c6", lw=6, label="Tank or lake (OSM)"),
                       Line2D([], [], color="#d7301f", marker="^", ls="", label="Large dam (NRLD)")],
              fontsize=7, loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    ax.set_title("Dams, reservoirs, tanks and canals"); ax.set_axis_off()
    r.fig("Water infrastructure map", fig)

    # ---------------- JRC surface water
    try:
        g = ct.grid if ct.grid.res >= 30 else ct.grid.coarser(30)
        m = rasterize_mask(ct.boundary, g)
        if progress: progress("JRC Global Surface Water…")
        items = stac_search("jrc-gsw", g.bounds_wgs84())
        occ = mosaic_collection("jrc-gsw", "occurrence", g, resampling="bilinear", items=items)
        sea = mosaic_collection("jrc-gsw", "seasonality", g, resampling="nearest", items=items)
        occ[occ > 100] = np.nan
        ca = g.cell_area_km2
        ever, perm = np.sum((occ > 0) & m) * ca, np.sum((sea == 12) & m) * ca
        seas = np.sum((sea >= 1) & (sea < 12) & m) * ca
        r.tables["Surface water (JRC, 1984–2021)"] = pd.DataFrame([
            {"Measure": "Ever covered by water", "Area (km²)": round(ever, 3), "Share of catchment (%)": round(100 * ever / A, 3)},
            {"Measure": "Permanent water (all 12 months)", "Area (km²)": round(perm, 3), "Share of catchment (%)": round(100 * perm / A, 3)},
            {"Measure": "Seasonal water (1–11 months)", "Area (km²)": round(seas, 3), "Share of catchment (%)": round(100 * seas / A, 3)}])
        r.metric("Area ever under water (JRC)", round(ever, 2), "km²")
        r.fig("Surface water occurrence map", plot_raster(np.where(m & (occ > 0), occ, np.nan), g, ct.boundary,
                                                          "How often each cell had water, 1984–2021 (JRC)",
                                                          cmap="Blues", vmin=0, vmax=100, label="Water occurrence (%)"))
    except Exception as e:  # noqa: BLE001
        r.errors.append(f"JRC surface water could not be read: {str(e)[:160]}")

    r.notes.append("Large dams come from the CWC National Register of Large Dams (kept inside the app). Rivers, canals, "
                   "reservoirs, tanks and weirs come live from OpenStreetMap, which volunteers map: big features are "
                   "usually there, small tanks and distributaries are often missing. Add your own lists with "
                   "'Your own layers' in Step 3.")
    return r
