"""Know Your Catchment: everything about a catchment in India, from open data.

Run with:  streamlit run app.py
"""
import math
import os
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Know Your Catchment", page_icon="💧", layout="wide")

import altair as alt  # noqa: E402
import folium  # noqa: E402
from streamlit_folium import st_folium  # noqa: E402

from kyc import catchment as C  # noqa: E402
from kyc.common import ModuleResult, safe_run  # noqa: E402
from kyc.limits import LIMITS  # noqa: E402

VERSION = "2026-12-01 open-data rebuild (pyflwdir + IMD)"
THIS_YEAR = date.today().year
LAST_YEAR = THIS_YEAR - 1
MODULES = ["Terrain and shape", "Subbasins and streams", "Meteorology", "Hydrology and water balance",
           "Land use and land cover", "Crops and irrigation", "Soil", "Erosion and hazards",
           "Dams, reservoirs and irrigation", "Context", "Your own layers"]
HELP = {
    "Terrain and shape": "Area, shape, stream orders, slope, aspect, hypsometry, profile, time of concentration",
    "Subbasins and streams": "SWAT-style subbasins, routing table, reach lengths and slopes",
    "Meteorology": "IMD rainfall and temperature, NASA POWER humidity, wind, sunshine; PET, extremes, trends, SPI, rainfall by subbasin",
    "Hydrology and water balance": "MODIS ET water balance, Budyko, curve number runoff, and your streamflow if uploaded",
    "Land use and land cover": "ESA WorldCover 2021; Esri 10 m change since 2017 (Full report)",
    "Crops and irrigation": "NDVI seasons, cropping intensity, likely irrigated cropland",
    "Soil": "SoilGrids texture, carbon, pH, soil groups, water holding, K factor",
    "Erosion and hazards": "RUSLE soil loss, sediment yield, flood-prone low land (HAND)",
    "Dams, reservoirs and irrigation": "NRLD large dams; OpenStreetMap reservoirs, tanks, canals, weirs; JRC surface water",
    "Context": "States, districts, population, towns",
}
QUICK = ["Terrain and shape", "Subbasins and streams", "Meteorology", "Land use and land cover", "Soil",
         "Dams, reservoirs and irrigation"]
FULL = [m for m in MODULES if m != "Your own layers"]
LINKS = {"CAMELS-IND Explorer (the 472 gauged catchments)": "https://camels-ind-explorer.streamlit.app",
         "SWAT Saathi (SWAT input files)": "https://swat-saathi.streamlit.app",
         "IMD Data Puller (IMD gridded data)": "https://imd-data-puller-app.streamlit.app"}

ss = st.session_state
for k, v in {"ct": None, "res": {}, "click": None, "pdf": None, "paragraph": "", "user_layers": [],
             "flow": None}.items():
    ss.setdefault(k, v)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def fmt_value(v):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "–"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:,.2f}".rstrip("0").rstrip(".") if abs(v) < 100 else f"{v:,.1f}"
    if isinstance(v, np.integer):
        return f"{int(v):,}"
    return str(v)


def show_metrics(metrics, ncol=4):
    items = list(metrics.items())
    for i in range(0, len(items), ncol):
        cols = st.columns(ncol)
        for col, (k, (v, u)) in zip(cols, items[i:i + ncol]):
            col.metric(k, fmt_value(v))
            if u:
                col.caption(u)


def base_map(center=(22.5, 79.0), zoom=5):
    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="Street map").add_to(m)
    folium.TileLayer(tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri World Imagery", name="Satellite").add_to(m)
    folium.TileLayer(tiles="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", attr="OpenTopoMap (CC-BY-SA)",
                     name="Topographic").add_to(m)
    return m


STYLES = {"Large dams (NRLD)": "#d7301f", "Reservoirs (OSM)": "#08519c", "Canals (OSM)": "#ef6548",
          "Rivers (OSM)": "#2171b5", "Tanks and lakes (OSM)": "#4292c6", "Dams and weirs (OSM)": "#7f2704"}


def catchment_map(ct, layers=None, height=480, show_subbasins=True, key="map"):
    b = ct.boundary.total_bounds
    m = base_map(((b[1] + b[3]) / 2, (b[0] + b[2]) / 2), 9)
    sb = ct.subbasins
    if sb is not None and len(sb):
        pal = ["#8dd3c7", "#ffffb3", "#bebada", "#fb8072", "#80b1d3", "#fdb462", "#b3de69", "#fccde5",
               "#d9d9d9", "#bc80bd", "#ccebc5", "#ffed6f"]
        F = "Flows into subbasin (0 = outlet)"
        sbs = sb[["Subbasin", "Area (km²)", F, "geometry"]].copy()
        sbs["geometry"] = sbs.geometry.simplify(0.0003)
        folium.GeoJson(sbs.__geo_interface__, name="Subbasins", show=show_subbasins,
                       style_function=lambda f: {"color": "#555555", "weight": 0.8, "fillOpacity": 0.35,
                                                 "fillColor": pal[int(f["properties"]["Subbasin"]) % len(pal)]},
                       tooltip=folium.GeoJsonTooltip(["Subbasin", "Area (km²)", F],
                                                     aliases=["Subbasin", "Area (km²)", "Flows into"])).add_to(m)
    folium.GeoJson(ct.boundary.__geo_interface__, name="Catchment boundary",
                   style_function=lambda f: {"color": "#d7301f", "weight": 2.5, "fillOpacity": 0}).add_to(m)
    if ct.stream_lines is not None and len(ct.stream_lines):
        fg = folium.FeatureGroup(name="Streams")
        for _, row in ct.stream_lines.iterrows():
            folium.PolyLine([(y, x) for x, y in row.geometry.coords], color="#08519c",
                            weight=0.6 + 0.7 * row["Stream order"], opacity=0.9,
                            tooltip=f"Stream order {row['Stream order']}, subbasin {row['Subbasin']}").add_to(fg)
        fg.add_to(m)
    folium.Marker((ct.outlet[1], ct.outlet[0]), tooltip="Outlet", icon=folium.Icon(color="red", icon="tint")).add_to(m)
    for i, (name, g) in enumerate((layers or {}).items()):
        if g is None or not len(g):
            continue
        col = STYLES.get(name, ["#e41a1c", "#4daf4a", "#984ea3", "#ff7f00", "#a65628"][i % 5])
        fg = folium.FeatureGroup(name=name, show=name not in ("Rivers (OSM)", "Tanks and lakes (OSM)"))
        for _, row in g.head(3000).iterrows():
            geom = row.geometry
            tip = f"{name}: {row.get('Name', '') or ''}"
            if geom.geom_type == "Point":
                folium.CircleMarker((geom.y, geom.x), radius=5, color=col, fill=True, fill_opacity=0.9, tooltip=tip).add_to(fg)
            else:
                folium.GeoJson(geom.__geo_interface__, tooltip=tip,
                               style_function=lambda f, c=col: {"color": c, "weight": 1.5, "fillColor": c,
                                                                "fillOpacity": 0.6}).add_to(fg)
        fg.add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
    st_folium(m, height=height, use_container_width=True, returned_objects=[],
              key=f"{key}_{id(ct)}_{ct.stream_threshold_km2}_{len(layers or {})}")


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.title("💧 Know Your Catchment")
    st.write("Everything about any catchment in India in one place: terrain, subbasins, IMD weather, water "
             "balance, land use, crops, soil, erosion, dams and more, all from free open data.")
    st.markdown("**Steps**\n1. Find the catchment\n2. Choose streams and subbasins\n3. Make the report\n"
                "4. Read, analyse and download")
    st.markdown("**Related apps**")
    for k, v in LINKS.items():
        st.markdown(f"- [{k}]({v})")
    with st.expander("Limits of this app (please read)"):
        for k, v in LIMITS:
            st.markdown(f"**{k}.** {v}")
    st.caption("Open data: Copernicus DEM, IMD gridded rainfall and temperature, NASA POWER, ESA WorldCover, Esri "
               "land cover, MODIS, SoilGrids, JRC surface water, OpenStreetMap, CWC National Register of Large Dams, "
               "geoBoundaries, WorldPop. Nothing you upload is stored.")
    st.caption(f"Version: {VERSION}")

st.title("Know Your Catchment")
st.caption("Pick an outlet or upload a boundary, and get a full picture of the catchment from open data.")

# ----------------------------------------------------------------------------
# Step 1
# ----------------------------------------------------------------------------
st.header("Step 1. Find the catchment")
how = st.radio("How do you want to define it?", ["Click the outlet on a map", "Type outlet coordinates",
                                                 "Upload a catchment boundary"], horizontal=True)
outlet, boundary = None, None
if how == "Click the outlet on a map":
    st.write("Zoom in and click on or near the river where you want the outlet (a gauge, a dam, a bridge). The point "
             "is moved onto the biggest river within 1 km, so you do not need to be exact. The satellite layer "
             "(top-right icon) helps you see the river.")
    center = (ss.click[1], ss.click[0]) if ss.click else (15.5, 76.0)
    m = base_map(center, 11 if ss.click else 5)
    if ss.click:
        folium.Marker((ss.click[1], ss.click[0]), tooltip="Chosen outlet", icon=folium.Icon(color="red")).add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    out = st_folium(m, height=440, use_container_width=True, returned_objects=["last_clicked"], key="clickmap")
    if out and out.get("last_clicked"):
        new = (round(out["last_clicked"]["lng"], 5), round(out["last_clicked"]["lat"], 5))
        if new != ss.click:
            ss.click = new
            st.rerun()
    if ss.click:
        st.success(f"Outlet chosen: {ss.click[1]:.5f} N, {ss.click[0]:.5f} E")
        outlet = ss.click
elif how == "Type outlet coordinates":
    c1, c2 = st.columns(2)
    lat = c1.number_input("Latitude (°N)", value=14.3, min_value=6.0, max_value=37.5, step=0.0001, format="%.5f")
    lon = c2.number_input("Longitude (°E)", value=75.6, min_value=68.0, max_value=98.0, step=0.0001, format="%.5f")
    outlet = (lon, lat)
else:
    files = st.file_uploader("The boundary: a zipped shapefile, or the .shp, .shx, .dbf and .prj files together, or "
                             "GeoJSON / KML / GeoPackage", accept_multiple_files=True,
                             type=["zip", "shp", "shx", "dbf", "prj", "cpg", "geojson", "json", "kml", "gpkg"])
    typed = st.checkbox("Also give the outlet (optional; otherwise the lowest main-river cell is used)")
    if typed:
        c1, c2 = st.columns(2)
        outlet = (c2.number_input("Outlet longitude (°E)", value=75.6, step=0.0001, format="%.5f"),
                  c1.number_input("Outlet latitude (°N)", value=14.3, step=0.0001, format="%.5f"))
    if files:
        try:
            gdf, note = C.read_vector_upload(files)
            boundary = C.boundary_from_upload(gdf)
            if note:
                st.warning(note)
            if outlet is None:
                outlet = C.outlet_from_upload(gdf)
            a = boundary.to_crs(C.utm_epsg(*boundary.geometry.iloc[0].representative_point().coords[0])).area.iloc[0] / 1e6
            st.success(f"Boundary read: about {a:,.1f} km².")
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the upload: {e}")
            boundary = None

c1, c2 = st.columns([2, 1])
cname = c1.text_input("Catchment name (used in the report)", value="My catchment")
burn = c2.checkbox("Burn the major rivers into the DEM", value=True,
                   help="Lowers the DEM by 10 m along the 110 major rivers of India (India-WRIS river lines kept in "
                        "the app), so flow on flat plains follows the real river. Small streams are not affected.")
ready = boundary is not None or (outlet is not None and how != "Upload a catchment boundary")
if st.button("Find the catchment", type="primary", disabled=not ready):
    ss.res, ss.pdf, ss.paragraph = {}, None, ""
    with st.status("Working on the catchment…", expanded=True) as status:
        try:
            if boundary is not None:
                ct = C.from_polygon(boundary, outlet, progress=st.write, burn_rivers=burn)
            else:
                ct = C.trace_outlet(outlet[0], outlet[1], progress=st.write, burn_rivers=burn)
            ct.name = cname
            ss.ct = ct
            status.update(label=f"Catchment ready: {ct.area_km2:,.1f} km²", state="complete", expanded=False)
        except Exception as e:  # noqa: BLE001
            ss.ct = None
            status.update(label="Something went wrong", state="error")
            st.error(f"{type(e).__name__}: {e}")

ct = ss.ct
if ct is not None:
    ct.name = cname or ct.name
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Catchment area", f"{ct.area_km2:,.1f} km²")
    c2.metric("Cell size", f"{ct.grid.res:.0f} m")
    c3.metric("Outlet moved onto the river by", f"{ct.snap_distance_m:,.0f} m")
    c4.metric("Longest flow path", f"{ct.flowpath['Distance from outlet (km)'].max():,.1f} km")
    for w in ct.warnings:
        st.warning(w)
    st.caption(ct.method)

    # ------------------------------------------------------------------------
    # Step 2
    # ------------------------------------------------------------------------
    st.header("Step 2. Streams and subbasins")
    st.write("A stream starts where at least this much land drains into a cell. Every junction starts a new "
             "subbasin, as in SWAT: a smaller threshold gives more streams and more, smaller subbasins.")
    choices = C.threshold_choices(ct)
    if ct.stream_threshold_km2 not in choices:
        choices = sorted(set(choices) | {ct.stream_threshold_km2})
    counts = {v: C.estimate_subbasin_count(ct, v) for v in choices}
    thr = st.select_slider("Stream threshold", options=choices, value=ct.stream_threshold_km2,
                           format_func=lambda v: f"{v:g} km² → about {counts[v]} subbasins")
    if thr != ct.stream_threshold_km2:
        if counts[thr] > C.MAX_SUBBASINS:
            st.error(f"That gives about {counts[thr]} subbasins; the most this app makes is {C.MAX_SUBBASINS}. "
                     "Choose a bigger threshold.")
        else:
            with st.spinner("Drawing streams and subbasins…"):
                C.set_threshold(ct, thr)
            ss.res, ss.pdf, ss.paragraph = {}, None, ""
            st.rerun()
    c1, c2, c3 = st.columns(3)
    c1.metric("Subbasins", len(ct.sub_table))
    c2.metric("Stream segments", len(ct.stream_lines))
    c3.metric("Highest stream order", int(ct.order.max()))
    catchment_map(ct, key="step2")
    with st.expander(f"Subbasin table ({len(ct.sub_table)} subbasins)"):
        st.dataframe(ct.sub_table, width="stretch", hide_index=True)

    # ------------------------------------------------------------------------
    # Step 3
    # ------------------------------------------------------------------------
    st.header("Step 3. Make the report")
    kind = st.radio("Report", ["Quick (about 1–2 minutes)", "Full (a few minutes more)", "Choose parts myself"],
                    horizontal=True,
                    help="Quick: terrain, subbasins, 10 years of IMD weather, land cover, soil and dams. "
                         "Full adds 30-year trends and drought, crops from NDVI, the water balance, erosion, "
                         "land cover change and population.")
    if kind.startswith("Quick"):
        chosen = list(QUICK)
        st.caption("Parts: " + ", ".join(chosen))
    elif kind.startswith("Full"):
        chosen = list(FULL)
        st.caption("Parts: " + ", ".join(chosen))
    else:
        cols = st.columns(3)
        chosen = [m for i, m in enumerate(FULL) if cols[i % 3].checkbox(m, value=m in QUICK, help=HELP[m], key=f"m_{m}")]
    full = kind.startswith("Full")
    with st.expander("Settings and your own data", expanded=False):
        c1, c2 = st.columns(2)
        y0, y1 = c1.slider("Weather period", 1981, LAST_YEAR, (LAST_YEAR - (29 if full else 9), LAST_YEAR),
                           help="IMD rainfall and temperature, with NASA POWER humidity, wind and sunshine "
                                "(NASA POWER starts in 1981). Each IMD year is downloaded once and kept on the server.")
        nd0, nd1 = c2.slider("Greenness (NDVI) years", 2001, LAST_YEAR, (LAST_YEAR - 2, LAST_YEAR),
                             help="Each year adds about 23 MODIS scenes to read.")
        st.markdown("**Your own layers** (optional): gauges, dams, canals, wells, project points… Each file is one "
                    "layer: a zipped shapefile, GeoJSON, KML, GeoPackage or a CSV with Latitude and Longitude.")
        lay_files = st.file_uploader("Your layers", accept_multiple_files=True,
                                     type=["zip", "geojson", "json", "kml", "gpkg", "csv"], label_visibility="collapsed")
        flow_file = st.file_uploader("Daily streamflow (optional): CSV with Date and Discharge in m³/s", type=["csv"])
    if st.button("Make the report", type="primary", disabled=not chosen):
        from kyc import terrain, subbasins, meteo, hydro, landcover, soil, erosion, water, context, layers
        res = {}
        ss.pdf, ss.paragraph = None, ""
        uploads = []
        for f in lay_files or []:
            try:
                g, _ = C.read_vector_upload([f])
                uploads.append((os.path.splitext(f.name)[0].replace("_", " "), g))
            except Exception as e:  # noqa: BLE001
                st.error(f"{f.name}: {e}")
        flow = None
        if flow_file is not None:
            try:
                flow = hydro.read_flow_csv(flow_file)
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not read the streamflow file: {e}")
        ss.flow = flow
        need = set(chosen)
        if "Hydrology and water balance" in need:
            need |= {"Meteorology", "Land use and land cover", "Soil"}
        if "Erosion and hazards" in need:
            need |= {"Meteorology", "Soil"}
        if "Crops and irrigation" in need:
            need |= {"Land use and land cover"}
        if uploads:
            need.add("Your own layers")
        order = ["Terrain and shape", "Subbasins and streams", "Meteorology", "Land use and land cover",
                 "Dams, reservoirs and irrigation", "Crops and irrigation", "Soil", "Hydrology and water balance",
                 "Erosion and hazards", "Context", "Your own layers"]
        steps = [m for m in order if m in need]
        bar = st.progress(0.0, text="Starting…")
        log = st.empty()
        say = lambda t: log.caption(t)  # noqa: E731
        for i, mod in enumerate(steps):
            bar.progress(i / len(steps), text=f"{mod} ({i + 1} of {len(steps)})")
            h = ModuleResult(mod)
            if mod == "Terrain and shape":
                r = safe_run(h, mod, terrain.run, ct)
            elif mod == "Subbasins and streams":
                r = safe_run(h, mod, subbasins.run, ct)
            elif mod == "Meteorology":
                tr = res.get("Terrain and shape")

                def _met():
                    daily, info = meteo.get_daily(ct, y0, y1, progress=say,
                                                  elev=tr.extra.get("mean_elev") if tr else None,
                                                  power_cells=4 if full else 1)
                    return meteo.run(ct, daily, info)
                r = safe_run(h, mod, _met)
            elif mod == "Land use and land cover":
                r = safe_run(h, mod, landcover.run_landcover, ct, progress=say, io_years=None if full else [])
            elif mod == "Dams, reservoirs and irrigation":
                r = safe_run(h, mod, water.run, ct, progress=say)
            elif mod == "Crops and irrigation":
                wl = res.get("Dams, reservoirs and irrigation")
                r = safe_run(h, mod, landcover.run_crops, ct, res.get("Land use and land cover"), nd0, nd1,
                             progress=say, water_layers=wl.layers if wl else None)
            elif mod == "Soil":
                r = safe_run(h, mod, soil.run, ct, progress=say)
            elif mod == "Hydrology and water balance":
                r = safe_run(h, mod, hydro.run, ct, res.get("Meteorology"), res.get("Land use and land cover"),
                             res.get("Soil"), flow, progress=say)
            elif mod == "Erosion and hazards":
                r = safe_run(h, mod, erosion.run, ct, res.get("Meteorology"), res.get("Soil"),
                             res.get("Crops and irrigation"), res.get("Land use and land cover"),
                             res.get("Terrain and shape"))
            elif mod == "Context":
                r = safe_run(h, mod, context.run, ct, res.get("Dams, reservoirs and irrigation"), progress=say)
            else:
                r = safe_run(h, mod, layers.run, ct, uploads)
            res[mod] = r if r is not None else h
        ss.res = {m: res[m] for m in MODULES if m in res}
        bar.progress(1.0, text="Done")
        log.empty()
        from kyc.report import study_area_paragraph
        try:
            ss.paragraph = study_area_paragraph(ct, ss.res)
        except Exception as e:  # noqa: BLE001
            ss.paragraph = f"(Could not write the paragraph: {e})"


# ----------------------------------------------------------------------------
# Analysis tab
# ----------------------------------------------------------------------------
def analysis_tab(res):
    from kyc import analysis as A
    st.subheader("Explore the data your own way")
    st.write("Pick a data set and the variables, then look at them in different ways. Everything here can be "
             "downloaded as a table.")
    sources = {}
    met = res.get("Meteorology")
    if met is not None and "Daily data" in met.tables:
        d = met.tables["Daily data"].copy()
        d.index = pd.to_datetime(d.pop("Date"))
        sources["Daily weather of the catchment"] = d.select_dtypes("number")
        if met.extra.get("sub_rain") is not None:
            sr = met.extra["sub_rain"].copy()
            sr.columns = [f"{c} rainfall (mm)" for c in sr.columns]
            sources["Daily IMD rainfall of each subbasin"] = sr
    cr = res.get("Crops and irrigation")
    if cr is not None and "NDVI time series (MODIS 250 m)" in cr.tables:
        n = cr.tables["NDVI time series (MODIS 250 m)"].copy()
        n.index = pd.to_datetime(n.pop("Date"))
        sources["Greenness (NDVI, every 16 days)"] = n
    hy = res.get("Hydrology and water balance")
    if hy is not None and "Yearly water balance" in hy.tables:
        w = hy.tables["Yearly water balance"].copy()
        w.index = pd.to_datetime(w.pop("Year").astype(int).astype(str) + "-01-01")
        sources["Yearly water balance"] = w
    if ss.flow is not None:
        sources["Your streamflow (m³/s)"] = ss.flow.to_frame("Discharge (m³/s)")
    up = st.file_uploader("Or analyse your own time series: a CSV with a date column and number columns",
                          type=["csv"], key="an_upload")
    if up is not None:
        try:
            sources["Your own time series"] = A.read_series_csv(up)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file: {e}")
    if not sources:
        st.info("Run a report with Meteorology (or upload a time series above) to analyse data here.")
        return
    c1, c2 = st.columns([1, 2])
    src = c1.selectbox("Data set", list(sources))
    df = sources[src]
    cols = list(df.columns)
    default = [c for c in cols if "Rainfall" in c][:1] or cols[:1]
    var = c2.multiselect("Variables (up to 6)", cols, default=default, max_selections=6)
    if not var:
        st.info("Choose at least one variable.")
        return
    yrs = sorted(set(df.index.year))
    c1, c2, c3 = st.columns(3)
    if len(yrs) > 1:
        ya, yb = c1.select_slider("Period", options=yrs, value=(yrs[0], yrs[-1]))
    else:
        ya = yb = yrs[0]
    step = c2.selectbox("Time step", ["As it is", "Monthly", "Seasonal (each year)", "Yearly"],
                        index=1 if src.startswith("Daily") else 0)
    view = c3.selectbox("View", ["Time series", "Average year (month by month)", "Box plot by month",
                                 "Exceedance (duration) curve", "Difference from the average (anomaly)",
                                 "Trend test (yearly)", "Moving average", "Relationship between two variables",
                                 "Double mass curve"])
    d = df.loc[(df.index.year >= ya) & (df.index.year <= yb), var]
    agg = A.aggregate(d, step)
    st.caption("Amounts in mm (rainfall, PET, runoff) are added up over each time step; everything else is averaged.")

    def long(frame, xname):
        f = frame.copy()
        f.index.name = xname
        return f.reset_index().melt(xname, var_name="Variable", value_name="Value")

    xname = "Season" if step.startswith("Seasonal") else "Date"
    out = agg
    if view == "Time series":
        lf = long(agg, xname)
        x = alt.X(f"{xname}:{'N' if xname == 'Season' else 'T'}", title=xname)
        mark = alt.Chart(lf).mark_bar() if (step in ("Yearly", "Monthly") and len(var) == 1 and any(A.is_total(v) for v in var)) \
            else alt.Chart(lf).mark_line(point=len(lf) < 200)
        st.altair_chart(mark.encode(x, alt.Y("Value:Q"), alt.Color("Variable:N"),
                                    tooltip=[xname, "Variable", alt.Tooltip("Value:Q", format=",.2f")]).interactive(),
                        width="stretch")
    elif view == "Average year (month by month)":
        out = A.average_year(d)
        lf = out.reset_index().melt("Month", var_name="Variable", value_name="Value")
        st.altair_chart(alt.Chart(lf).mark_line(point=True).encode(
            alt.X("Month:N", sort=A.MONTHS), alt.Y("Value:Q"), alt.Color("Variable:N"),
            tooltip=["Month", "Variable", alt.Tooltip("Value:Q", format=",.2f")]), width="stretch")
    elif view == "Box plot by month":
        m = A.aggregate(d, "Monthly") if step == "As it is" and src.startswith("Daily") else agg
        lf = m.copy()
        lf["Month"] = [A.MONTHS[i - 1] for i in lf.index.month]
        lf = lf.melt("Month", var_name="Variable", value_name="Value")
        st.altair_chart(alt.Chart(lf).mark_boxplot().encode(alt.X("Month:N", sort=A.MONTHS), alt.Y("Value:Q"),
                                                            alt.Color("Variable:N"), alt.XOffset("Variable:N")),
                        width="stretch")
        out = m
    elif view == "Exceedance (duration) curve":
        out = A.exceedance(agg)
        log_y = st.checkbox("Log scale", value=False)
        st.altair_chart(alt.Chart(out).mark_line().encode(
            alt.X("Percent of time exceeded:Q"),
            alt.Y("Value:Q", scale=alt.Scale(type="symlog") if log_y else alt.Scale()),
            alt.Color("Variable:N")).interactive(), width="stretch")
    elif view == "Difference from the average (anomaly)":
        out = A.anomalies(agg)
        lf = long(out, xname)
        lf["Sign"] = np.where(lf["Value"] >= 0, "Above average", "Below average")
        st.altair_chart(alt.Chart(lf).mark_bar().encode(
            alt.X(f"{xname}:{'N' if xname == 'Season' else 'T'}"), alt.Y("Value:Q"),
            alt.Color("Sign:N", scale=alt.Scale(range=["#2166ac", "#b2182b"])), alt.Row("Variable:N")),
            width="stretch")
    elif view == "Trend test (yearly)":
        tab, lines = A.trend(d)
        st.dataframe(tab, width="stretch", hide_index=True)
        if len(lines):
            base = alt.Chart(lines).encode(alt.X("Year:O"))
            st.altair_chart(alt.layer(base.mark_bar(opacity=0.6).encode(alt.Y("Value:Q")),
                                      base.mark_line(color="#b2182b").encode(alt.Y("Trend line:Q"))).facet(
                row="Variable:N").resolve_scale(y="independent"), width="stretch")
        st.caption("Mann-Kendall test at the 5 % level; the red line is Sen's slope through the median.")
        out = tab
    elif view == "Moving average":
        w = st.slider("Window (number of time steps)", 2, 60, 12 if step == "Monthly" else 5)
        ma = A.moving_average(agg, w)
        lf = long(agg, xname).assign(Kind="Values")
        lm = long(ma, xname).assign(Kind=f"Moving average ({w})")
        st.altair_chart(alt.Chart(pd.concat([lf, lm])).mark_line().encode(
            alt.X(f"{xname}:{'N' if xname == 'Season' else 'T'}"), alt.Y("Value:Q"), alt.Color("Variable:N"),
            alt.StrokeDash("Kind:N")).interactive(), width="stretch")
        out = ma
    elif view in ("Relationship between two variables", "Double mass curve"):
        if len(var) < 2:
            st.info("Choose two variables above.")
            return
        a, b = var[0], var[1]
        if view.startswith("Relationship"):
            pairs, stt = A.relationship(agg, a, b)
            st.altair_chart(alt.Chart(pairs.reset_index(drop=True)).mark_circle(opacity=0.6).encode(
                alt.X(f"{a}:Q"), alt.Y(f"{b}:Q")) + alt.Chart(pairs.reset_index(drop=True)).transform_regression(
                a, b).mark_line(color="#b2182b").encode(alt.X(f"{a}:Q"), alt.Y(f"{b}:Q")), width="stretch")
            st.dataframe(pd.DataFrame([stt]), width="stretch", hide_index=True)
            out = pairs
        else:
            out = A.double_mass(agg, a, b)
            st.altair_chart(alt.Chart(out).mark_line(point=len(out) < 100).encode(
                alt.X(f"Cumulative {a}:Q"), alt.Y(f"Cumulative {b}:Q"), tooltip=["Date"]), width="stretch")
            st.caption("A straight line means the two records agree over time; a bend shows when one of them changed.")
    st.markdown("**Statistics for the chosen period and time step**")
    st.dataframe(A.stats_table(agg), width="stretch", hide_index=True)
    st.download_button("Download the data behind this view (CSV)",
                       (out if isinstance(out, pd.DataFrame) else agg).to_csv().encode("utf-8-sig"),
                       file_name=f"{src} - {view}.csv", mime="text/csv")


# ----------------------------------------------------------------------------
# Step 4: results
# ----------------------------------------------------------------------------
res = ss.res
if ct is not None and res:
    st.header("Step 4. Results")
    tabs = st.tabs(["Overview"] + list(res) + ["Analysis", "Downloads", "Limits"])
    with tabs[0]:
        st.subheader(ct.name)
        pick = {"Terrain and shape": ["Area", "Mean elevation", "Mean slope", "Highest stream order", "Drainage density"],
                "Subbasins and streams": ["Number of subbasins"],
                "Meteorology": ["Mean yearly rainfall", "Monsoon (Jun–Sep) share", "Mean temperature", "Aridity index (P / PET)"],
                "Hydrology and water balance": ["Mean actual ET (MODIS)", "Area-weighted curve number (AMC II)",
                                                "Baseflow index (Lyne-Hollick)"],
                "Land use and land cover": ["Main land cover", "Cropland share", "Built-up share"],
                "Crops and irrigation": ["Cropping intensity (estimated)", "Likely irrigated cropland"],
                "Soil": ["Main soil texture", "Main hydrologic soil group"],
                "Erosion and hazards": ["Mean soil loss (RUSLE)"],
                "Dams, reservoirs and irrigation": ["Large dams (NRLD)", "Reservoirs", "Canal length"],
                "Context": ["Districts", "Population (WorldPop 2020)"]}
        sel = {n: res[mod].metrics[n] for mod, names in pick.items() if mod in res for n in names
               if n in res[mod].metrics}
        show_metrics(sel)
        layers = {}
        for mod in ("Dams, reservoirs and irrigation", "Your own layers"):
            if mod in res:
                layers.update(res[mod].layers)
        catchment_map(ct, layers, show_subbasins=False, key="overview")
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
                with st.expander(t, expanded=t in ("Morphometric parameters", "Subbasin table",
                                                   "ESA WorldCover 2021 land cover", "Soil properties (area summary)")):
                    st.dataframe(df, width="stretch", hide_index=True)
                    st.download_button("Download this table (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                                       file_name=f"{t}.csv", mime="text/csv", key=f"dl_{mod}_{t}")
    with tabs[-3]:
        analysis_tab(res)
    with tabs[-2]:
        from kyc import report
        st.subheader("Download everything")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**PDF report**")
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
                st.download_button("Download Excel", report.excel_bytes(ct, res), file_name=f"{ct.name} - tables.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            except Exception as e:  # noqa: BLE001
                st.error(f"Excel failed: {e}")
        with c3:
            st.markdown("**GIS files (QSWAT-ready shapefiles, GeoJSON, rasters)**")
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
st.caption("Know Your Catchment • open data and open-source Python (Streamlit, pyflwdir, rasterio, geopandas). "
           "For exploration and teaching; check key numbers before design use.")
