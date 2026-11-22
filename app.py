"""Know Your Catchment: one-stop catchment analysis for India.

Run with:  streamlit run app.py
"""
import io
import math
import os
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Know Your Catchment", page_icon="💧", layout="wide")

import folium  # noqa: E402
import geopandas as gpd  # noqa: E402
from shapely.geometry import Point  # noqa: E402
from streamlit_folium import st_folium  # noqa: E402

from kyc import catchment as C  # noqa: E402
from kyc.common import ModuleResult, safe_run  # noqa: E402
from kyc.limits import LIMITS  # noqa: E402

APP_DIR = os.path.dirname(os.path.abspath(__file__))
GAUGE_FILE = os.path.join(APP_DIR, "data", "cwc-gauges.csv")
THIS_YEAR = date.today().year
MODULES = ["Terrain and shape", "Meteorology", "Hydrology and water balance", "Land use and land cover",
           "Crops and irrigation", "Soil", "Erosion and hazards", "Dams, reservoirs and irrigation", "Context"]
MODULE_HELP = {
    "Terrain and shape": "Area, shape, streams and orders, slope, aspect, hypsometry, profile, time of concentration",
    "Meteorology": "Rainfall, temperature, PET, seasons, extremes, trends, SPI drought index",
    "Hydrology and water balance": "MODIS ET water balance, Budyko, curve number runoff, your streamflow analysis",
    "Land use and land cover": "ESA WorldCover 2021 and Esri 10 m change since 2017",
    "Crops and irrigation": "NDVI seasons, cropping intensity, likely irrigated cropland",
    "Soil": "SoilGrids texture, carbon, pH, soil groups, water holding, K factor",
    "Erosion and hazards": "RUSLE soil loss, sediment yield, flood-prone low land (HAND)",
    "Dams, reservoirs and irrigation": "Dams, weirs, reservoirs, tanks, canals, surface water history",
    "Context": "States, districts, population, towns",
}

# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
ss = st.session_state
for k, v in {"ct": None, "res": {}, "click": None, "pdf": None, "paragraph": ""}.items():
    ss.setdefault(k, v)


def fmt_value(v):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "–"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:,.2f}".rstrip("0").rstrip(".") if abs(v) < 100 else f"{v:,.1f}"
    if isinstance(v, (np.integer,)):
        return f"{int(v):,}"
    return str(v)


def show_metrics(metrics, ncol=4):
    items = list(metrics.items())
    for i in range(0, len(items), ncol):
        cols = st.columns(ncol)
        for col, (k, (v, u)) in zip(cols, items[i:i + ncol]):
            col.metric(k, fmt_value(v), help=None)
            if u:
                col.caption(u)


def base_map(center=(22.5, 79.0), zoom=5):
    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="Street map").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="Satellite").add_to(m)
    folium.TileLayer(
        tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", attr="OpenTopoMap (CC-BY-SA)",
        name="Topographic").add_to(m)
    return m


def catchment_map(ct, extra_layers=None, height=520):
    b = ct.boundary.total_bounds
    m = base_map(((b[1] + b[3]) / 2, (b[0] + b[2]) / 2), 9)
    folium.GeoJson(ct.boundary.__geo_interface__, name="Catchment boundary",
                   style_function=lambda f: {"color": "#d7301f", "weight": 2.5, "fillOpacity": 0.05}).add_to(m)
    if ct.stream_lines is not None and len(ct.stream_lines):
        sl = ct.stream_lines
        if len(sl) > 2500:
            sl = sl[sl["Stream order"] >= 2]
        fg = folium.FeatureGroup(name="Streams (from DEM)")
        for _, row in sl.iterrows():
            folium.PolyLine([(y, x) for x, y in row.geometry.coords], color="#2171b5",
                            weight=0.6 + 0.6 * row["Stream order"], opacity=0.85,
                            tooltip=f"Stream order {row['Stream order']}").add_to(fg)
        fg.add_to(m)
    folium.Marker((ct.outlet[1], ct.outlet[0]), tooltip="Outlet",
                  icon=folium.Icon(color="red", icon="tint")).add_to(m)
    styles = {"Dams and weirs": "#d7301f", "Reservoirs and lakes": "#08519c", "Canals": "#ef6548",
              "Dams (your list)": "#67000d", "Irrigation projects": "#006d2c"}
    for name, g in (extra_layers or {}).items():
        if g is None or not len(g):
            continue
        col = styles.get(name, "#555555")
        fg = folium.FeatureGroup(name=name, show=name != "Rivers (OSM)")
        for _, row in g.iterrows():
            geom = row.geometry
            tip = f"{row.get('Type', name)}: {row.get('Name', '') or 'no name'}"
            if geom.geom_type == "Point":
                folium.CircleMarker((geom.y, geom.x), radius=5, color=col, fill=True, fill_opacity=0.9,
                                    tooltip=tip).add_to(fg)
            else:
                folium.GeoJson(geom.__geo_interface__, tooltip=tip,
                               style_function=lambda f, c=col: {"color": c, "weight": 1.5, "fillColor": c,
                                                                "fillOpacity": 0.6}).add_to(fg)
        fg.add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
    st_folium(m, height=height, use_container_width=True, returned_objects=[], key=f"map_{id(ct)}_{len(extra_layers or {})}")


@st.cache_data(show_spinner=False)
def load_gauge_file(path, mtime):
    return C.load_gauges(path)


def get_gauges(upload):
    if upload is not None:
        return C.load_gauges(upload)
    if os.path.exists(GAUGE_FILE):
        g = load_gauge_file(GAUGE_FILE, os.path.getmtime(GAUGE_FILE))
        return g
    return pd.DataFrame()


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.title("💧 Know Your Catchment")
    st.write("Everything about a catchment in one place: terrain, weather, water balance, land use, crops, "
             "soil, erosion, dams and more, all from free open data.")
    st.markdown("**How to use**\n1. Define the catchment\n2. Pick the analyses\n3. Read the results and download the report")
    with st.expander("Limits of this app (please read)"):
        for k, v in LIMITS:
            st.markdown(f"**{k}.** {v}")
    st.caption("Data: Copernicus DEM, IMD, NASA POWER, MODIS, ESA WorldCover, Esri land cover, SoilGrids, JRC "
               "surface water, OpenStreetMap, geoBoundaries, WorldPop. Data are downloaded live; nothing is stored.")

st.title("Know Your Catchment")
st.caption("A one-stop tool to learn everything about a catchment in India using free open data.")

# ----------------------------------------------------------------------------
# Step 1: define the catchment
# ----------------------------------------------------------------------------
st.header("Step 1. Define your catchment")
how = st.radio("How do you want to define it?",
               ["Click the outlet on a map", "Start from a CWC gauging station", "Type outlet coordinates",
                "Upload a catchment shapefile"], horizontal=True)

outlet = None
boundary = None
gauge = None
snap_km2 = None
default_radius = 30
name_default = "My catchment"

if how == "Click the outlet on a map":
    st.write("Zoom in and click **on the river** where you want the outlet. Switch to the satellite layer "
             "(top-right icon) to see the river clearly.")
    center = (ss.click[1], ss.click[0]) if ss.click else (15.5, 76.0)
    m = base_map(center, 10 if ss.click else 5)
    if ss.click:
        folium.Marker((ss.click[1], ss.click[0]), tooltip="Chosen outlet", icon=folium.Icon(color="red")).add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    out = st_folium(m, height=460, use_container_width=True, returned_objects=["last_clicked"], key="clickmap")
    if out and out.get("last_clicked"):
        lc = out["last_clicked"]
        new = (round(lc["lng"], 5), round(lc["lat"], 5))
        if new != ss.click:
            ss.click = new
            st.rerun()
    if ss.click:
        st.success(f"Outlet chosen: {ss.click[1]:.5f} N, {ss.click[0]:.5f} E")
        outlet = ss.click

elif how == "Start from a CWC gauging station":
    up = st.file_uploader("Gauge list (CSV with Station name, River, Latitude, Longitude, and optionally "
                          "Catchment area (km²)). Leave empty to use the list built into the app.", type=["csv"])
    try:
        gauges = get_gauges(up)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read the gauge file: {e}")
        gauges = pd.DataFrame()
    if gauges.empty:
        st.warning("No CWC gauges are loaded yet. Add them to data/cwc-gauges.csv in the app's GitHub repo "
                   "(see the README), or upload a CSV above.")
    else:
        c1, c2 = st.columns(2)
        basins = ["All basins"] + sorted([b for b in gauges["Basin"].astype(str).unique() if b and b != "nan"])
        states = ["All states"] + sorted([s for s in gauges["State"].astype(str).unique() if s and s != "nan"])
        bsel = c1.selectbox("Basin", basins)
        ssel = c2.selectbox("State", states)
        g = gauges
        if bsel != "All basins":
            g = g[g["Basin"].astype(str) == bsel]
        if ssel != "All states":
            g = g[g["State"].astype(str) == ssel]
        st.caption(f"{len(g)} gauges match.")
        lab = st.selectbox("Gauging station (type to search)", g["Label"].tolist())
        gauge = g[g["Label"] == lab].iloc[0].to_dict()
        outlet = (float(gauge["Longitude"]), float(gauge["Latitude"]))
        name_default = f"{gauge['Station name']} ({gauge['River']})"
        pub = gauge.get("Catchment area (km²)")
        if pub and not (isinstance(pub, float) and math.isnan(pub)):
            pub = float(pub)
            default_radius = int(min(C.MAX_SEARCH_RADIUS_KM, max(20, 1.6 * math.sqrt(pub))))
            snap_km2 = 0.5 * pub
            st.info(f"Published catchment area: **{pub:,.0f} km²**. The search radius is set to {default_radius} km "
                    f"and the gauge will be snapped to the nearest river cell draining at least {snap_km2:,.0f} km².")
            if pub > 40000:
                st.warning("This basin is very large. Delineation may be cut off or slow on the free server; "
                           "uploading the boundary shapefile is safer.")
        m = base_map((outlet[1], outlet[0]), 9)
        for _, row in g.iterrows():
            folium.CircleMarker((row["Latitude"], row["Longitude"]), radius=4, color="#2171b5", fill=True,
                                tooltip=row["Label"]).add_to(m)
        folium.Marker((outlet[1], outlet[0]), tooltip=lab, icon=folium.Icon(color="red", icon="tint")).add_to(m)
        folium.LayerControl(collapsed=True).add_to(m)
        st_folium(m, height=380, use_container_width=True, returned_objects=[], key="gaugemap")

elif how == "Type outlet coordinates":
    c1, c2 = st.columns(2)
    lat = c1.number_input("Latitude (°N)", value=13.0, min_value=6.0, max_value=37.5, step=0.0001, format="%.5f")
    lon = c2.number_input("Longitude (°E)", value=75.5, min_value=68.0, max_value=98.0, step=0.0001, format="%.5f")
    outlet = (lon, lat)

else:
    files = st.file_uploader("Upload the boundary: a zipped shapefile, or the .shp, .shx, .dbf and .prj files together, "
                             "or GeoJSON / KML / GeoPackage", accept_multiple_files=True,
                             type=["zip", "shp", "shx", "dbf", "prj", "cpg", "geojson", "json", "kml", "gpkg"])
    ofiles = st.file_uploader("Optional: outlet point file (same formats)", accept_multiple_files=True,
                              type=["zip", "shp", "shx", "dbf", "prj", "cpg", "geojson", "json", "kml", "gpkg"],
                              key="outletfile")
    typed = st.checkbox("Or type the outlet coordinates")
    if typed:
        c1, c2 = st.columns(2)
        olat = c1.number_input("Outlet latitude (°N)", value=13.0, step=0.0001, format="%.5f")
        olon = c2.number_input("Outlet longitude (°E)", value=75.5, step=0.0001, format="%.5f")
        outlet = (olon, olat)
    if files:
        try:
            gdf, note = C.read_vector_upload(files)
            boundary = C.boundary_from_upload(gdf)
            if note:
                st.warning(note)
            if outlet is None:
                outlet = C.outlet_from_upload(gdf)
            if ofiles and outlet is None:
                og, _ = C.read_vector_upload(ofiles)
                outlet = C.outlet_from_upload(og)
            a = boundary.to_crs(C.utm_epsg(*boundary.geometry.iloc[0].centroid.coords[0])).area.iloc[0] / 1e6
            st.success(f"Boundary read: about {a:,.1f} km². "
                       + (f"Outlet: {outlet[1]:.5f} N, {outlet[0]:.5f} E" if outlet else
                          "No outlet given: the app will use the cell with the most flow inside the boundary."))
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the upload: {e}")
            boundary = None

with st.expander("Settings for this step", expanded=False):
    c1, c2, c3 = st.columns(3)
    cname = c1.text_input("Catchment name (used in the report)", value=name_default)
    radius = c2.slider("Search radius around the outlet (km)", 5, C.MAX_SEARCH_RADIUS_KM, default_radius,
                       help="The DEM is downloaded for a square box this far from the outlet in every direction. "
                            "If the catchment touches the box edge, make this bigger.",
                       disabled=boundary is not None)
    thr = c3.number_input("Stream threshold (km² of land draining in)", value=1.0, min_value=0.05, max_value=500.0,
                          step=0.25, help="Streams are drawn where at least this much land drains into a cell. "
                                          "Smaller values give a denser network.")
    if snap_km2 is None and boundary is None:
        snap_km2 = st.number_input("Snap the outlet only to rivers draining at least (km²)", value=max(0.5, thr * 0.5),
                                   min_value=0.05, step=0.5,
                                   help="Moves your point onto the nearest river cell this big. Raise it if your outlet "
                                        "jumps onto a small side stream.")
    st.caption(f"Cell size is chosen automatically: 30 m for small areas, coarser for big ones (about 3,000 cells "
               f"across at most). Your search box would use about {C.choose_resolution(2 * radius):.0f} m cells.")

ready = boundary is not None or outlet is not None
if st.button("Delineate / load the catchment", type="primary", disabled=not ready):
    ss.res, ss.pdf, ss.paragraph = {}, None, ""
    with st.status("Working on the catchment…", expanded=True) as status:
        try:
            if boundary is not None:
                ct = C.catchment_from_polygon(boundary, outlet, thr, progress=st.write)
            else:
                ct = C.delineate_from_outlet(outlet[0], outlet[1], radius, thr, snap_threshold_km2=snap_km2,
                                             progress=st.write)
            ct.name = cname
            ct.gauge = gauge
            ss.ct = ct
            status.update(label=f"Catchment ready: {ct.area_km2:,.1f} km²", state="complete", expanded=False)
        except Exception as e:  # noqa: BLE001
            ss.ct = None
            status.update(label="Something went wrong", state="error")
            st.error(f"{type(e).__name__}: {e}")

ct = ss.ct
if ct is not None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Catchment area", f"{ct.area_km2:,.1f} km²")
    c2.metric("Cell size", f"{ct.grid.res:.0f} m")
    c3.metric("Outlet moved by", f"{ct.snap_distance_m:,.0f} m", help="Distance the outlet was snapped to the river")
    if ct.gauge and ct.gauge.get("Catchment area (km²)") and not pd.isna(ct.gauge.get("Catchment area (km²)")):
        pub = float(ct.gauge["Catchment area (km²)"])
        diff = 100 * (ct.area_km2 - pub) / pub
        c4.metric("Published area", f"{pub:,.0f} km²", f"{diff:+.1f} % difference", delta_color="off")
        if abs(diff) > 15:
            st.warning("The delineated area differs from the published area by more than 15 %. Check that the outlet "
                       "sits on the right river, increase the search radius, or upload the official boundary.")
    for w in ct.warnings:
        st.warning(w)
    st.caption(ct.method)
    catchment_map(ct, height=430)

# ----------------------------------------------------------------------------
# Step 2: choose analyses
# ----------------------------------------------------------------------------
if ct is not None:
    st.header("Step 2. Choose the analyses")
    cols = st.columns(3)
    chosen = []
    for i, mod in enumerate(MODULES):
        if cols[i % 3].checkbox(mod, value=True, help=MODULE_HELP[mod], key=f"mod_{mod}"):
            chosen.append(mod)
    with st.expander("Data settings", expanded=True):
        c1, c2, c3 = st.columns(3)
        rain_src = c1.selectbox("Rainfall data", ["IMD 0.25° gridded (best for India, slower)",
                                                  "NASA POWER 0.5° (fast)"], index=1,
                                help="IMD downloads about 25 MB per year of rainfall. Temperature also comes from IMD "
                                     "(1°) when IMD is chosen. Humidity, wind and sunshine always come from NASA POWER.")
        y0, y1 = c2.slider("Weather period", 1981, THIS_YEAR - 1, (max(1981, THIS_YEAR - 31), THIS_YEAR - 2),
                           help="NASA POWER starts in 1981. 30 years is the standard climate period.")
        nd0, nd1 = c3.slider("Greenness (NDVI) years", 2001, THIS_YEAR - 1, (THIS_YEAR - 4, THIS_YEAR - 2),
                             help="Each year adds about 23 MODIS scenes to download. Two or three years is a good balance.")
        if rain_src.startswith("IMD") and (y1 - y0 + 1) > 20:
            st.info(f"IMD for {y1 - y0 + 1} years means downloading about {25 * (y1 - y0 + 1)} MB. "
                    "It can take several minutes. Shorten the period if you are in a hurry.")
        c1, c2, c3 = st.columns(3)
        flow_file = c1.file_uploader("Daily streamflow CSV (Date, Discharge in m³/s), optional", type=["csv"])
        dams_file = c2.file_uploader("Your dam list CSV (Name, Latitude, Longitude…), optional", type=["csv"])
        proj_file = c3.file_uploader("Your irrigation project list CSV, optional", type=["csv"])

    if st.button("Run the analysis", type="primary", disabled=not chosen):
        from kyc import terrain, meteo, hydro, landcover, soil, erosion, water, context
        res = {}
        ss.pdf, ss.paragraph = None, ""
        flow = None
        if flow_file is not None:
            try:
                flow = hydro.read_flow_csv(flow_file)
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not read the streamflow file: {e}")
        udams = uproj = None
        try:
            if dams_file is not None:
                udams = water.read_point_csv(dams_file, "Dams")
            if proj_file is not None:
                uproj = water.read_point_csv(proj_file, "Irrigation projects")
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
        bar = st.progress(0.0, text="Starting…")
        log = st.empty()
        say = lambda t: log.caption(t)  # noqa: E731
        steps = [m for m in MODULES if m in chosen or
                 (m == "Terrain and shape") or
                 (m == "Meteorology" and any(x in chosen for x in ["Hydrology and water balance", "Erosion and hazards"])) or
                 (m == "Soil" and any(x in chosen for x in ["Hydrology and water balance", "Erosion and hazards"])) or
                 (m == "Land use and land cover" and any(x in chosen for x in ["Crops and irrigation", "Hydrology and water balance"]))]
        for i, mod in enumerate(steps):
            bar.progress(i / len(steps), text=f"{mod} ({i + 1} of {len(steps)})")
            r = None
            if mod == "Terrain and shape":
                r = safe_run(ModuleResult(mod), mod, terrain.run, ct)
            elif mod == "Meteorology":
                tr = res.get("Terrain and shape")
                holder = ModuleResult(mod)

                def _met():
                    daily, info = meteo.get_daily(ct, y0, y1, rain_src, progress=say,
                                                  elev=tr.extra["mean_elev"] if tr else None)
                    return meteo.run(ct, daily, info)
                r = safe_run(holder, mod, _met) or holder
            elif mod == "Land use and land cover":
                holder = ModuleResult(mod)
                r = safe_run(holder, mod, landcover.run_landcover, ct, progress=say) or holder
            elif mod == "Soil":
                holder = ModuleResult(mod)
                r = safe_run(holder, mod, soil.run, ct, progress=say) or holder
            elif mod == "Dams, reservoirs and irrigation":
                holder = ModuleResult(mod)
                r = safe_run(holder, mod, water.run, ct, progress=say, user_dams=udams, user_projects=uproj) or holder
            elif mod == "Crops and irrigation":
                holder = ModuleResult(mod)
                wl = res.get("Dams, reservoirs and irrigation")
                r = safe_run(holder, mod, landcover.run_crops, ct, res.get("Land use and land cover"), nd0, nd1,
                             progress=say, water_layers=wl.layers if wl else None) or holder
            elif mod == "Hydrology and water balance":
                holder = ModuleResult(mod)
                r = safe_run(holder, mod, hydro.run, ct, res.get("Meteorology"), res.get("Land use and land cover"),
                             res.get("Soil"), flow, progress=say) or holder
            elif mod == "Erosion and hazards":
                holder = ModuleResult(mod)
                r = safe_run(holder, mod, erosion.run, ct, res.get("Meteorology"), res.get("Soil"),
                             res.get("Crops and irrigation"), res.get("Land use and land cover"),
                             res.get("Terrain and shape")) or holder
            elif mod == "Context":
                holder = ModuleResult(mod)
                r = safe_run(holder, mod, context.run, ct, res.get("Dams, reservoirs and irrigation"), progress=say) or holder
            if r is None:
                r = ModuleResult(mod)
                r.errors.append("This part could not be computed.")
            res[mod] = r
        # keep the order the user sees
        ss.res = {m: res[m] for m in MODULES if m in res}
        bar.progress(1.0, text="Done")
        log.empty()
        from kyc.report import study_area_paragraph
        try:
            ss.paragraph = study_area_paragraph(ct, ss.res)
        except Exception as e:  # noqa: BLE001
            ss.paragraph = f"(Could not write the paragraph: {e})"

# ----------------------------------------------------------------------------
# Step 3: results
# ----------------------------------------------------------------------------
res = ss.res
if ct is not None and res:
    st.header("Step 3. Results")
    tabs = st.tabs(["Overview"] + list(res) + ["Downloads", "Limits"])
    with tabs[0]:
        st.subheader(ct.name)
        key = []
        pick = {"Terrain and shape": ["Area", "Mean elevation", "Mean slope", "Highest stream order", "Drainage density"],
                "Meteorology": ["Mean yearly rainfall", "Monsoon (Jun–Sep) share", "Mean temperature", "Aridity index (P / PET)"],
                "Hydrology and water balance": ["Mean actual ET (MODIS)", "Area-weighted curve number (AMC II)",
                                                "Baseflow index (Lyne-Hollick)"],
                "Land use and land cover": ["Main land cover", "Cropland share", "Built-up share"],
                "Crops and irrigation": ["Cropping intensity (estimated)", "Likely irrigated cropland"],
                "Soil": ["Main soil texture", "Main hydrologic soil group"],
                "Erosion and hazards": ["Mean soil loss (RUSLE)"],
                "Dams, reservoirs and irrigation": ["Dams and weirs mapped", "Reservoirs mapped", "Canal length"],
                "Context": ["Districts", "Population (WorldPop 2020)"]}
        sel = {}
        for mod, names in pick.items():
            if mod in res:
                for n in names:
                    if n in res[mod].metrics:
                        sel[n] = res[mod].metrics[n]
        show_metrics(sel)
        layers = res["Dams, reservoirs and irrigation"].layers if "Dams, reservoirs and irrigation" in res else {}
        catchment_map(ct, layers, height=480)
        st.subheader("Study area paragraph (auto-written)")
        st.caption("Ready to paste into a thesis or paper. Please read and check it first.")
        st.text_area("Paragraph", ss.paragraph, height=220, label_visibility="collapsed")
        errs = [(m, e) for m, r in res.items() for e in r.errors]
        if errs:
            with st.expander(f"{len(errs)} part(s) had problems (click to see)"):
                for m, e in errs:
                    st.markdown(f"- **{m}**: {e}")

    for tab, (mod, r) in zip(tabs[1:], res.items()):
        with tab:
            if r.metrics:
                show_metrics(r.metrics)
            for e in r.errors:
                st.warning(e)
            for n in r.notes:
                st.info(n)
            figs = list(r.figures.items())
            for i in range(0, len(figs), 2):
                cols = st.columns(2)
                for col, (t, png) in zip(cols, figs[i:i + 2]):
                    col.image(png, caption=t, width="stretch")
            for t, df in r.tables.items():
                with st.expander(t, expanded=t in ("Morphometric parameters", "Yearly water balance",
                                                   "ESA WorldCover 2021 land cover", "Soil properties (area summary)")):
                    st.dataframe(df, width="stretch", hide_index=True)
                    st.download_button("Download this table (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                                       file_name=f"{t}.csv", mime="text/csv", key=f"dl_{mod}_{t}")

    with tabs[-2]:
        from kyc import report
        st.subheader("Download everything")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**PDF report (catchment passport)**")
            if st.button("Prepare the PDF report"):
                with st.spinner("Building the PDF…"):
                    try:
                        ss.pdf = report.pdf_bytes(ct, res, ss.paragraph, list(res))
                    except Exception as e:  # noqa: BLE001
                        st.error(f"PDF failed: {e}")
            if ss.pdf:
                st.download_button("Download PDF", ss.pdf, file_name=f"{ct.name} - Know Your Catchment report.pdf",
                                   mime="application/pdf", type="primary")
        with c2:
            st.markdown("**Excel workbook (all tables)**")
            try:
                st.download_button("Download Excel", report.excel_bytes(ct, res),
                                   file_name=f"{ct.name} - catchment tables.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            except Exception as e:  # noqa: BLE001
                st.error(f"Excel failed: {e}")
        with c3:
            st.markdown("**GIS files (boundary, streams, rasters)**")
            try:
                st.download_button("Download GIS zip", report.gis_zip(ct, res), file_name=f"{ct.name} - GIS files.zip",
                                   mime="application/zip")
            except Exception as e:  # noqa: BLE001
                st.error(f"GIS export failed: {e}")
        if "Meteorology" in res and "Daily data" in res["Meteorology"].tables:
            st.download_button("Download daily weather (CSV)",
                               res["Meteorology"].tables["Daily data"].to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"{ct.name} - daily weather.csv", mime="text/csv")
        st.subheader("Methods paragraph")
        st.text_area("Methods", report.methods_paragraph(ct), height=110, label_visibility="collapsed")
        st.subheader("Data sources to cite")
        for mod in res:
            for c in report.DATA_CITATIONS.get(mod, []):
                st.markdown(f"- {c}")

    with tabs[-1]:
        st.subheader("What this app can and cannot do")
        for k, v in LIMITS:
            st.markdown(f"**{k}.** {v}")

st.divider()
st.caption("Know Your Catchment • built with open data and open-source Python (Streamlit, pysheds, rasterio, "
           "geopandas). Results are for exploration and teaching; check key numbers before design use.")
