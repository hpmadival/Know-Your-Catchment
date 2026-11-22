"""Module 7: Dams, reservoirs, canals, irrigation projects and surface water."""
import os

import numpy as np
import pandas as pd
import geopandas as gpd
import requests
import matplotlib.pyplot as plt
from shapely.geometry import LineString, Polygon, Point
from shapely.ops import unary_union

from .common import ModuleResult, plot_raster, rasterize_mask, stac_search, mosaic_collection, HTTP_HEADERS

OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def overpass_query(bbox, timeout=120):
    s, w, n, e = bbox[1], bbox[0], bbox[3], bbox[2]
    b = f"({s},{w},{n},{e})"
    q = f"""[out:json][timeout:{timeout}][maxsize:200000000];
(
  way["waterway"~"^(dam|weir)$"]{b}; node["waterway"~"^(dam|weir)$"]{b};
  way["water"~"^(reservoir|basin|lake|pond|lagoon)$"]{b}; relation["water"~"^(reservoir|lake)$"]{b};
  way["landuse"="reservoir"]{b}; relation["landuse"="reservoir"]{b};
  way["waterway"~"^(canal|ditch|drain)$"]{b};
  way["waterway"="river"]{b};
  node["place"~"^(city|town)$"]{b};
  node["man_made"~"^(water_works|wastewater_plant)$"]{b};
);
out tags geom;"""
    last = None
    for url in OVERPASS:
        try:
            rr = requests.post(url, data={"data": q}, headers=HTTP_HEADERS, timeout=timeout + 30)
            rr.raise_for_status()
            return rr.json()["elements"]
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"OpenStreetMap (Overpass) did not answer: {last}")


def _geom(el):
    if el["type"] == "node":
        return Point(el["lon"], el["lat"])
    if el["type"] == "way" and "geometry" in el:
        pts = [(p["lon"], p["lat"]) for p in el["geometry"]]
        if len(pts) >= 4 and pts[0] == pts[-1]:
            return Polygon(pts)
        return LineString(pts) if len(pts) >= 2 else None
    if el["type"] == "relation":
        polys = []
        for mbr in el.get("members", []):
            if mbr.get("role") == "outer" and "geometry" in mbr:
                pts = [(p["lon"], p["lat"]) for p in mbr["geometry"]]
                if len(pts) >= 4 and pts[0] == pts[-1]:
                    polys.append(Polygon(pts))
        return unary_union(polys) if polys else None
    return None


def osm_layers(boundary):
    poly = boundary.geometry.iloc[0]
    els = overpass_query(boundary.total_bounds)
    recs = []
    for el in els:
        g = _geom(el)
        if g is None or g.is_empty:
            continue
        t = el.get("tags", {})
        if t.get("waterway") in ("dam", "weir"):
            kind = "Dam" if t["waterway"] == "dam" else "Weir / anicut"
        elif t.get("water") == "reservoir" or t.get("landuse") == "reservoir":
            kind = "Reservoir"
        elif t.get("water") in ("lake", "pond", "basin", "lagoon"):
            kind = "Lake / tank / pond"
        elif t.get("waterway") in ("canal", "ditch", "drain"):
            kind = "Canal" if t["waterway"] == "canal" else "Ditch / drain"
        elif t.get("waterway") == "river":
            kind = "River"
        elif t.get("place") in ("city", "town"):
            kind = "Town / city"
        elif t.get("man_made"):
            kind = "Water or wastewater works"
        else:
            continue
        name = t.get("name:en") or t.get("name") or ""
        recs.append({"Type": kind, "Name": name, "geometry": g,
                     "Usage": t.get("usage", t.get("irrigation", "")), "OSM id": f"{el['type']}/{el['id']}"})
    gdf = gpd.GeoDataFrame(recs, crs="EPSG:4326") if recs else gpd.GeoDataFrame(
        columns=["Type", "Name", "geometry"], geometry="geometry", crs="EPSG:4326")
    if gdf.empty:
        return gdf
    gdf = gdf[gdf.intersects(poly)].copy()
    gdf["geometry"] = gdf.geometry.intersection(poly)
    return gdf[~gdf.geometry.is_empty]


def read_point_csv(path_or_buf, kind):
    df = pd.read_csv(path_or_buf)
    lat = next((c for c in df.columns if c.strip().lower() in ("latitude", "lat", "lat dd", "y")), None)
    lon = next((c for c in df.columns if c.strip().lower() in ("longitude", "lon", "long", "lon dd", "x")), None)
    if lat is None or lon is None:
        raise ValueError(f"{kind} file needs Latitude and Longitude columns.")
    df = df.dropna(subset=[lat, lon])
    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[lon], df[lat]), crs="EPSG:4326")


def bundled_points(boundary, filename, kind, extra=None):
    frames = []
    p = os.path.join(DATA_DIR, filename)
    if os.path.exists(p):
        try:
            g = read_point_csv(p, kind)
            if len(g):
                frames.append(g)
        except Exception:  # noqa: BLE001
            pass
    if extra is not None and len(extra):
        frames.append(extra)
    if not frames:
        return None
    g = pd.concat(frames, ignore_index=True)
    g = gpd.GeoDataFrame(g, geometry="geometry", crs="EPSG:4326")
    return g[g.within(boundary.geometry.iloc[0].buffer(0.005))]


def run(ct, progress=None, user_dams=None, user_projects=None):
    r = ModuleResult("Dams, reservoirs and irrigation")
    utm = ct.grid.crs
    A = ct.area_km2

    # ---------------- OpenStreetMap features
    osm = None
    try:
        if progress: progress("Asking OpenStreetMap for dams, reservoirs, canals and rivers…")
        osm = osm_layers(ct.boundary)
    except Exception as e:  # noqa: BLE001
        r.errors.append(str(e)[:220])
    if osm is not None and len(osm):
        u = osm.to_crs(utm)
        counts = []
        for kind in ["Dam", "Weir / anicut", "Reservoir", "Lake / tank / pond", "Canal", "Ditch / drain", "River",
                     "Town / city", "Water or wastewater works"]:
            sel = u[u["Type"] == kind]
            if sel.empty:
                continue
            row = {"Feature": kind, "Count": len(sel)}
            if kind in ("Reservoir", "Lake / tank / pond"):
                row["Total area (km²)"] = round(sel.area.sum() / 1e6, 3)
            if kind in ("Canal", "Ditch / drain", "River"):
                row["Total length (km)"] = round(sel.length.sum() / 1000, 2)
            counts.append(row)
        r.tables["Water features from OpenStreetMap"] = pd.DataFrame(counts)

        dams = osm[osm["Type"].isin(["Dam", "Weir / anicut"])].copy()
        if len(dams):
            c = dams.to_crs(utm).geometry.centroid.to_crs("EPSG:4326")
            dams["Latitude"], dams["Longitude"] = c.y.round(5), c.x.round(5)
            r.tables["Dams and weirs (OpenStreetMap)"] = dams[["Type", "Name", "Latitude", "Longitude", "OSM id"]].reset_index(drop=True)
        res = u[u["Type"] == "Reservoir"].copy()
        if len(res):
            res["Area (km²)"] = (res.area / 1e6).round(3)
            res = res.sort_values("Area (km²)", ascending=False)
            r.tables["Reservoirs (OpenStreetMap)"] = res[["Name", "Area (km²)", "OSM id"]].reset_index(drop=True)
            r.metric("Reservoirs mapped", len(res), f"{res['Area (km²)'].sum():.2f} km² of water spread")
        tanks = u[u["Type"] == "Lake / tank / pond"]
        if len(tanks):
            r.metric("Lakes, tanks and ponds mapped", len(tanks), f"{tanks.area.sum() / 1e6:.2f} km²")
        can = u[u["Type"].isin(["Canal", "Ditch / drain"])].copy()
        if len(can):
            can["Length (km)"] = can.length / 1000
            cn = can[can["Type"] == "Canal"].groupby(can["Name"].replace("", "Unnamed canal"))["Length (km)"].sum()
            cn = cn.sort_values(ascending=False).round(2)
            r.tables["Canals by name (OpenStreetMap)"] = cn.rename_axis("Canal").reset_index()
            r.metric("Canal length", round(can[can["Type"] == "Canal"]["Length (km)"].sum(), 1), "km")
            r.metric("Canal density", round(can[can["Type"] == "Canal"]["Length (km)"].sum() / A, 3), "km per km²")
        rv = u[u["Type"] == "River"].copy()
        if len(rv):
            rv["Length (km)"] = rv.length / 1000
            rn = rv[rv["Name"] != ""].groupby("Name")["Length (km)"].sum().sort_values(ascending=False).round(2)
            r.tables["Named rivers (OpenStreetMap)"] = rn.rename_axis("River").reset_index()
            r.extra["rivers"] = list(rn.index[:6])
        towns = osm[osm["Type"] == "Town / city"]
        if len(towns):
            r.extra["towns"] = [n for n in towns["Name"] if n][:10]
        r.metric("Dams and weirs mapped", int(osm["Type"].isin(["Dam", "Weir / anicut"]).sum()), "")
        r.layers["Dams and weirs"] = osm[osm["Type"].isin(["Dam", "Weir / anicut"])]
        r.layers["Reservoirs and lakes"] = osm[osm["Type"].isin(["Reservoir", "Lake / tank / pond"])]
        r.layers["Canals"] = osm[osm["Type"].isin(["Canal", "Ditch / drain"])]
        r.layers["Rivers (OSM)"] = osm[osm["Type"] == "River"]
        r.extra["osm"] = osm

        fig, ax = plt.subplots(figsize=(6.6, 5.6))
        bnd = ct.boundary.to_crs(utm)
        bnd.boundary.plot(ax=ax, color="black", lw=1.2)
        if len(rv): rv.plot(ax=ax, color="#4292c6", lw=1.0)
        if ct.stream_lines is not None and len(ct.stream_lines):
            ct.stream_lines.to_crs(utm).plot(ax=ax, color="#9ecae1", lw=0.4)
        if len(can): can.plot(ax=ax, color="#ef6548", lw=0.8)
        wb = u[u["Type"].isin(["Reservoir", "Lake / tank / pond"])]
        if len(wb): wb.plot(ax=ax, color="#08519c", alpha=0.8)
        d = u[u["Type"].isin(["Dam", "Weir / anicut"])]
        if len(d):
            d.assign(geometry=d.geometry.centroid).plot(ax=ax, color="#d7301f", marker="^", markersize=30, edgecolor="k")
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([], [], color="#4292c6", label="River"), Line2D([], [], color="#ef6548", label="Canal"),
                           Line2D([], [], color="#08519c", lw=6, label="Reservoir / tank"),
                           Line2D([], [], color="#d7301f", marker="^", ls="", label="Dam / weir")],
                  fontsize=7, loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
        ax.set_title("Dams, reservoirs, tanks and canals (OpenStreetMap)")
        ax.set_axis_off()
        r.fig("Water infrastructure map", fig)
    else:
        r.notes.append("OpenStreetMap returned no water features for this area.")

    # ---------------- bundled / uploaded lists (NRLD dams, irrigation projects)
    nd = bundled_points(ct.boundary, "dams.csv", "Dams", user_dams)
    if nd is not None and len(nd):
        r.tables["Dams from your dam list (for example NRLD)"] = pd.DataFrame(nd.drop(columns="geometry")).reset_index(drop=True)
        r.metric("Dams in your dam list", len(nd), "")
        r.layers["Dams (your list)"] = nd
    ip = bundled_points(ct.boundary, "irrigation-projects.csv", "Irrigation projects", user_projects)
    if ip is not None and len(ip):
        r.tables["Irrigation projects (your list)"] = pd.DataFrame(ip.drop(columns="geometry")).reset_index(drop=True)
        r.metric("Irrigation projects in your list", len(ip), "")
        r.layers["Irrigation projects"] = ip

    # ---------------- JRC global surface water
    try:
        g = ct.grid if ct.grid.res >= 30 else ct.grid.coarser(30)
        m = rasterize_mask(ct.boundary, g)
        if progress: progress("Reading JRC Global Surface Water…")
        items = stac_search("jrc-gsw", g.bounds_wgs84())
        occ = mosaic_collection("jrc-gsw", "occurrence", g, resampling="bilinear", items=items)
        sea = mosaic_collection("jrc-gsw", "seasonality", g, resampling="nearest", items=items)
        occ[occ > 100] = np.nan
        ca = g.cell_area_km2
        ever = np.sum((occ > 0) & m) * ca
        perm = np.sum((sea == 12) & m) * ca
        seas = np.sum((sea >= 1) & (sea < 12) & m) * ca
        r.tables["Surface water (JRC, 1984–2021)"] = pd.DataFrame([
            {"Measure": "Ever covered by water", "Area (km²)": round(ever, 3), "Share of catchment (%)": round(100 * ever / A, 3)},
            {"Measure": "Permanent water (all 12 months)", "Area (km²)": round(perm, 3), "Share of catchment (%)": round(100 * perm / A, 3)},
            {"Measure": "Seasonal water (1–11 months)", "Area (km²)": round(seas, 3), "Share of catchment (%)": round(100 * seas / A, 3)}])
        r.metric("Area ever under water (JRC)", round(ever, 2), "km²")
        r.metric("Permanent water (JRC)", round(perm, 2), "km²")
        r.fig("Surface water occurrence map", plot_raster(np.where(m & (occ > 0), occ, np.nan), g, ct.boundary,
                                                          "How often each cell had water, 1984–2021 (JRC)",
                                                          cmap="Blues", vmin=0, vmax=100, label="Water occurrence (%)"))
    except Exception as e:  # noqa: BLE001
        r.errors.append(f"JRC surface water could not be read: {str(e)[:160]}")

    r.notes.append("Dams, reservoirs, tanks and canals come from OpenStreetMap, which is built by volunteers. "
                   "Coverage in India is good for big dams and main canals but patchy for small tanks and distributaries. "
                   "For official numbers use the CWC National Register of Large Dams (NRLD) and India-WRIS project lists. "
                   "You can add these as CSV files (see the README).")
    return r
