"""Know Your Catchment: delineate any catchment in India and learn everything about it from open data.

Layout (like SWAT Saathi and the IMD Data Puller):
  ① Your catchment  - one map: click or type an outlet, or upload / draw a boundary; streams and subbasins
  ② The report      - Quick, Full or your own choice; your own layers and streamflow
  ③ Results         - Overview, Maps, one section per topic, Weather Lab, Engineering Lab, Streamflow Lab, Explorer, Satellite, 3D view, Compare, Downloads

Run it with:   streamlit run app.py
"""
import datetime
import json
import os

import folium
import numpy as np
import pandas as pd
import shapely
import streamlit as st
from folium.plugins import Draw, Fullscreen, Geocoder, MousePosition
from shapely.geometry import Point, mapping, shape
from streamlit_folium import st_folium

st.set_page_config(page_title="Know Your Catchment · everything about a catchment in India", page_icon="💧",
                   layout="wide", initial_sidebar_state="collapsed")

# Every download button: no page redraw after the download (saves memory and time). Big files are passed
# as functions, so they are only made when the button is clicked.
from streamlit.delta_generator import DeltaGenerator as _DG  # noqa: E402
if not getattr(_DG.download_button, "_kyc", False):
    _orig_dl = _DG.download_button

    def _download_button(self, *a, **k):
        k.setdefault("on_click", "ignore")
        return _orig_dl(self, *a, **k)
    _download_button._kyc = True
    _DG.download_button = _download_button
    st.download_button = _download_button.__get__(st._main)

# Chip rows and button rows wrap onto more lines instead of scrolling sideways (scrolling hid most choices).
def _wrapping(orig):
    def f(self, *a, **k):
        k.setdefault("wrap", True)
        try:
            return orig(self, *a, **k)
        except TypeError:
            k.pop("wrap", None)
            return orig(self, *a, **k)
    f._kyc = True
    return f


for _wname in ("pills", "segmented_control"):
    _o = getattr(_DG, _wname, None)
    if _o is not None and not getattr(_o, "_kyc", False):
        setattr(_DG, _wname, _wrapping(_o))
        setattr(st, _wname, getattr(_DG, _wname).__get__(st._main))

# Charts: column names with dots, like "Rainy days (2.5 mm or more)", no longer give empty charts.
from kyc import altfix as _altfix  # noqa: E402
_altfix.install()

# After an update on Streamlit Cloud, the server can keep old copies of the app's own modules in memory.
# If any file in kyc/ is newer than what is loaded, reload them all (twice, so modules that import each
# other all see the new versions).
import glob as _glob  # noqa: E402
import importlib as _importlib  # noqa: E402
import sys as _sys  # noqa: E402
import kyc as _kyc  # noqa: E402
_stamp = max(os.path.getmtime(p) for p in _glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kyc", "*.py")))
if getattr(_kyc, "_loaded_stamp", None) not in (None, _stamp):
    for _ in range(2):
        for _name in sorted(n for n in list(_sys.modules) if n.startswith("kyc.")):
            try:
                _importlib.reload(_sys.modules[_name])
            except Exception:  # noqa: BLE001
                pass
_kyc._loaded_stamp = _stamp

from kyc import catchment as C  # noqa: E402
from kyc import imd_tools as T  # noqa: E402
from kyc.common import ModuleResult, safe_run  # noqa: E402
from kyc.limits import LIMITS  # noqa: E402
from kyc.tracker import Tracker, took  # noqa: E402
from kyc.jobs import heavy, heavy_job  # noqa: E402

QUEUED = "Another visitor's job is running on the server. Yours starts automatically as soon as it finishes…"

VERSION = "2026-12-01e · fixes: chip rows wrap, charts with dots, 3D view, WorldPop, Context map"
HERE = os.path.dirname(os.path.abspath(__file__))
TODAY = datetime.date.today()
LAST_YEAR = TODAY.year - 1 if TODAY.month >= 6 else TODAY.year - 2   # latest year IMD has usually published
INDIA_CENTRE, INDIA_ZOOM = [22.5, 80.5], 5
ss = st.session_state
for k, v in {"ct": None, "res": {}, "pdf": None, "paragraph": "", "flow": None, "outlet_pt": None,
             "boundary_gdf": None, "map_version": 0, "timing": None, "seen_drawing": None}.items():
    ss.setdefault(k, v)

MODULES = ["Terrain and shape", "Subbasins and streams", "Meteorology", "Hydrology and water balance",
           "Land use and land cover", "Crops and irrigation", "Soil", "Erosion and hazards",
           "Dams, reservoirs and irrigation", "Context", "Your own layers"]
HELP = {
    "Terrain and shape": "Area, shape, stream orders, slope, aspect, hypsometry, profile, time of concentration",
    "Subbasins and streams": "SWAT-style subbasins, routing table, reach lengths and slopes",
    "Meteorology": "IMD rainfall and temperature (both grids), NASA POWER humidity, wind, sunshine; PET, extremes, trends, SPI",
    "Hydrology and water balance": "MODIS ET water balance, Budyko, curve number runoff",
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
# rough seconds per part, for the progress bar's time-left estimate
WEIGHTS = {"Terrain and shape": 6, "Subbasins and streams": 4, "Meteorology": 60, "Land use and land cover": 25,
           "Dams, reservoirs and irrigation": 30, "Crops and irrigation": 120, "Soil": 40,
           "Hydrology and water balance": 40, "Erosion and hazards": 10, "Context": 25, "Your own layers": 3}
LINKS = {"CAMELS-IND Explorer": "https://hpmadival.github.io/CAMELS-IND-Explorer",
         "SWAT Saathi": "https://swat-saathi.streamlit.app",
         "IMD Data Puller": "https://imd-data-puller-app.streamlit.app",
         "Hydro Gap Fill": "https://hpmadival.github.io/Hydro-Gap-Fill/"}
SUB_COLOURS = ["#e57373", "#64b5f6", "#81c784", "#ffb74d", "#ba68c8", "#4db6ac", "#f06292", "#aed581",
               "#ffd54f", "#7986cb", "#a1887f", "#4dd0e1"]

st.markdown("""
<style>
footer {visibility: hidden; height: 0;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 3.6rem; padding-bottom: 2rem; max-width: 1500px;}
div[data-testid="stMetric"] {background: rgba(42,120,214,0.07); border: 1px solid rgba(128,140,155,0.28);
                             border-radius: 10px; padding: 10px 14px;}
div[data-testid="stMetricLabel"] p {font-size: 0.85rem; opacity: 0.75;}
.hint {font-size: 0.92rem; opacity: 0.8; margin-bottom: 0.3rem;}
.tagline {font-size: 1.05rem; opacity: 0.9; margin-top: -0.6rem;}
.step {font-size: 1.3rem; font-weight: 700; margin: 1.4rem 0 0.5rem 0; display: flex; align-items: center;}
.step-n {display: inline-flex; width: 1.9rem; height: 1.9rem; border-radius: 50%; background: #2a78d6;
         color: #ffffff; align-items: center; justify-content: center; margin-right: 0.6rem; font-size: 1.05rem;}
.step-sub {font-weight: 400; opacity: 0.6; font-size: 0.95rem; margin-left: 0.7rem;}
.st-key-thr_box {border: 2px solid #2a78d6 !important; background: rgba(42,120,214,0.06);}
.st-key-thr_box h3 {margin-top: 0; padding-top: 0.2rem;}
.thr-why {font-size: 1rem; line-height: 1.55; margin-bottom: 0.6rem;}
.st-key-thr_box {border: 2.5px solid #2a78d6 !important; background: rgba(42,120,214,0.09); border-radius: 14px;
                 padding: 0.4rem 0.9rem 0.8rem 0.9rem; box-shadow: 0 0 0 4px rgba(42,120,214,0.12);}
.st-key-thr_box [data-testid="stSlider"] div[role="slider"] {width: 28px !important; height: 28px !important;}
.st-key-thr_box [data-testid="stSlider"] [data-baseweb="slider"] div {font-size: 1.02rem;}
.thr-now {font-size: 1.6rem; font-weight: 800; margin: 0.2rem 0 0.1rem 0;}
.thr-now span {font-size: 1rem; font-weight: 500; opacity: 0.75;}
.st-key-thr_box div[data-baseweb="slider"] {padding-top: 1.6rem; padding-bottom: 0.6rem;}
.st-key-thr_box div[data-baseweb="slider"] > div > div {height: 10px !important; border-radius: 5px;}
.st-key-thr_box div[role="slider"] {width: 30px !important; height: 30px !important; box-shadow: 0 0 0 5px rgba(42,120,214,0.25);}
.st-key-thr_box div[data-testid="stSliderThumbValue"] {font-size: 1.05rem; font-weight: 700;}
</style>""", unsafe_allow_html=True)


def step_title(n, text, sub=""):
    st.markdown(f"<div class='step'><span class='step-n'>{n}</span>{text}"
                + (f"<span class='step-sub'>{sub}</span>" if sub else "") + "</div>", unsafe_allow_html=True)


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


def dark_mode():
    try:
        return (st.context.theme.type or "light") == "dark"
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Cached map pieces
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def india_layers():
    with open(os.path.join(HERE, "data", "india-boundary.geojson"), encoding="utf-8") as f:
        india = json.load(f)
    area = shapely.simplify(shape(india["geometry"]).buffer(0.05), 0.05)
    grids = {}
    for key, grid in (("rain", T.RAIN_GRID), ("tmax", T.TEMP_GRID)):
        x0, y0, x1, y1 = grid.bounds
        xs, ys = np.arange(x0, x1 + 1e-9, grid.step), np.arange(y0, y1 + 1e-9, grid.step)
        lines = ([shapely.LineString([(x, y0), (x, y1)]) for x in xs] + [shapely.LineString([(x0, y), (x1, y)]) for y in ys])
        clipped = shapely.set_precision(shapely.intersection(shapely.MultiLineString(lines), area), 0.001)
        grids[key] = {"type": "Feature", "properties": {}, "geometry": mapping(clipped)}
    return india, grids


@st.cache_data(show_spinner=False, max_entries=200)
def preview_cells(wkb, var):
    from shapely import wkb as W
    return T.cells_for_site(T.Site("x", W.loads(wkb)), var)


def cells_geojson(geom, var):
    h = T.VARIABLES[var]["grid"].step / 2
    feats = []
    cells = preview_cells(geom.wkb, var)
    for la, lo, fr, w in zip(cells["Latitude"], cells["Longitude"], cells["Fraction of cell inside"], cells["Weight"]):
        frac = float(fr) if np.isfinite(fr) else 1.0
        feats.append({"type": "Feature",
                      "properties": {"tip": f"IMD cell {la:.2f} N, {lo:.2f} E · {frac * 100:.0f}% of the cell inside · "
                                            f"weight {w * 100:.1f}%", "op": round(0.08 + 0.35 * min(frac, 1.0), 3)},
                      "geometry": {"type": "Polygon", "coordinates": [[[lo - h, la - h], [lo + h, la - h], [lo + h, la + h],
                                                                       [lo - h, la + h], [lo - h, la - h]]]}})
    return {"type": "FeatureCollection", "features": feats}


def base_layer(m, base):
    if base == "Light map":
        folium.TileLayer("Esri.WorldGrayCanvas", name="Light map").add_to(m)
    elif base == "Dark map":
        folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
                         attr="Tiles &copy; Esri", name="Dark map", max_zoom=16).add_to(m)
    elif base == "Satellite":
        folium.TileLayer("Esri.WorldImagery", name="Satellite").add_to(m)
    elif base == "Topographic":
        folium.TileLayer("OpenTopoMap", name="Topographic").add_to(m)
    else:
        folium.TileLayer("OpenStreetMap", name="Street map").add_to(m)


def add_catchment(m, ct, on_dark, subbasins=True, streams=True):
    if subbasins and ct.subbasins is not None:
        fg = folium.FeatureGroup(name="Subbasins")
        F = "Flows into subbasin (0 = outlet)"
        for _, row in ct.subbasins.iterrows():
            col = SUB_COLOURS[int(row["Subbasin"]) % len(SUB_COLOURS)]
            folium.GeoJson(mapping(row.geometry.simplify(0.0002)),
                           style_function=lambda _, c=col: {"color": "#ffffff" if on_dark else "#5f6b7a", "weight": 0.8,
                                                            "fillColor": c, "fillOpacity": 0.28},
                           tooltip=(f"Subbasin {row['Subbasin']} · {row['Area (km²)']:,.2f} km² · flows into "
                                    + ("the outlet" if row[F] == 0 else f"subbasin {row[F]}"))).add_to(fg)
        fg.add_to(m)
    if streams and ct.stream_lines is not None:
        fs = folium.FeatureGroup(name="Streams")
        for _, r in ct.stream_lines.iterrows():
            folium.PolyLine([(y, x) for x, y in r.geometry.coords], color="#1565c0", weight=0.8 + 0.9 * r["Stream order"],
                            opacity=0.95, tooltip=f"Stream, order {r['Stream order']}, {r['Length (km)']:,.2f} km, "
                                                  f"in subbasin {r['Subbasin']}").add_to(fs)
        fs.add_to(m)
    folium.GeoJson(ct.boundary.__geo_interface__, name="Catchment boundary", tooltip=f"{ct.name}: {ct.area_km2:,.1f} km²",
                   style_function=lambda _: {"color": "#eb6834", "weight": 2.6, "fillOpacity": 0}).add_to(m)
    folium.CircleMarker([ct.outlet[1], ct.outlet[0]], radius=7, color="#ffffff", weight=2, fill=True, fill_color="#eb6834",
                        fill_opacity=1, tooltip=f"Outlet (moved {ct.snap_distance_m:,.0f} m onto the river)").add_to(m)


def build_map(mode, base, grid_var, ct):
    india, grids = india_layers()
    m = folium.Map(location=INDIA_CENTRE, zoom_start=INDIA_ZOOM, tiles=None, control_scale=True, min_zoom=4,
                   prefer_canvas=True)
    base_layer(m, base)
    on_dark = base in ("Satellite", "Dark map")
    line = "#ffffff" if base == "Satellite" else ("#aab2bd" if base == "Dark map" else "#8a8f98")
    if grid_var:
        folium.GeoJson(grids[grid_var], name="IMD grid", interactive=False,
                       style_function=lambda _: {"color": line, "weight": 0.5, "opacity": 0.45}).add_to(m)
    folium.GeoJson(india, name="India boundary", interactive=False,
                   style_function=lambda _: {"color": "#e6e9ee" if on_dark else "#3d4652", "weight": 1.3, "fill": False}).add_to(m)
    shapes = []
    if ct is not None:
        if grid_var:
            folium.GeoJson(cells_geojson(ct.boundary.geometry.iloc[0], grid_var), name="IMD cells used",
                           style_function=lambda f: {"color": "#2a78d6", "weight": 0.6, "fillColor": "#2a78d6",
                                                     "fillOpacity": f["properties"]["op"]},
                           tooltip=folium.GeoJsonTooltip(fields=["tip"], labels=False)).add_to(m)
        add_catchment(m, ct, on_dark)
        shapes.append(ct.boundary.geometry.iloc[0])
    else:
        if ss.boundary_gdf is not None and mode == "boundary":
            g = ss.boundary_gdf.geometry.iloc[0]
            folium.GeoJson(mapping(g), tooltip="Your boundary",
                           style_function=lambda _: {"color": "#eb6834", "weight": 2.6, "fillOpacity": 0.06}).add_to(m)
            shapes.append(g)
        if ss.outlet_pt is not None:
            p = Point(*ss.outlet_pt)
            folium.CircleMarker([p.y, p.x], radius=7, color="#ffffff", weight=2, fill=True, fill_color="#eb6834",
                                fill_opacity=1, tooltip="Your outlet").add_to(m)
            shapes.append(p.buffer(0.08))
    draw = {"marker": mode != "boundary", "rectangle": mode == "boundary",
            "polygon": {"allowIntersection": False} if mode == "boundary" else False,
            "polyline": False, "circle": False, "circlemarker": False}
    Draw(position="topleft", draw_options=draw, edit_options={"edit": False, "remove": False}).add_to(m)
    Geocoder(position="topright", collapsed=True, add_marker=False).add_to(m)
    MousePosition(position="bottomleft", separator=" N,  ", num_digits=4, prefix="",
                  lat_formatter="function(n){return L.Util.formatNum(n,4)}",
                  lng_formatter="function(n){return L.Util.formatNum(n,4) + ' E'}").add_to(m)
    Fullscreen(position="topleft").add_to(m)
    if ct is not None:
        folium.LayerControl(collapsed=True).add_to(m)
    if shapes:
        minx, miny, maxx, maxy = np.array([g.bounds for g in shapes]).T
        pad = 0.05 if (maxx.max() - minx.min()) < 1 else 0.15
        m.fit_bounds([[miny.min() - pad, minx.min() - pad], [maxy.max() + pad, maxx.max() + pad]])
    return m


def reset_results():
    ss.res, ss.pdf, ss.paragraph, ss.timing = {}, None, "", None
    for k in ("wl_tables_key", "overlays"):
        ss.pop(k, None)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
if ss.pop("load_example", False):
    ss.area_mode = "📍 Click the outlet"
    ss.outlet_pt = (75.0348, 12.8946)
    ss.ct = None
    ss.kyc_name = "Netravati at Bantwal"
    reset_results()
    ss.map_version += 1

head_l, head_r = st.columns([3, 1])
head_l.markdown("## 💧 Know Your Catchment")
head_l.markdown("<div class='tagline'><b>Everything about any catchment in India, from open data</b></div>"
                "<div class='hint'>Delineate a catchment with streams and subbasins, then get its terrain, IMD weather "
                "(both grids), water balance, land use, crops, soil, erosion, dams and more, as maps, a report and "
                "labs to play with, including your own streamflow.</div>", unsafe_allow_html=True)
if head_r.button("✨ Try an example", width="stretch", help="Places an outlet on the Netravati river at Bantwal."):
    ss.load_example = True
    st.rerun()
THEMES = {"☀️ Light": "Light", "🌙 Dark": "Dark", "💻 System": "System"}
if "theme_choice" not in ss:
    ss.theme_choice = "🌙 Dark" if dark_mode() else "☀️ Light"
    ss.theme_applied = ss.theme_choice
choice = head_r.segmented_control("Theme", list(THEMES), key="theme_choice", width="stretch",
                                  label_visibility="collapsed")
if choice and choice != ss.get("theme_applied"):
    ss.theme_applied = choice
    st.html(f"""<script>
    (async () => {{
      const wait = ms => new Promise(r => setTimeout(r, ms));
      const doc = document;
      const menuBtn = doc.querySelector('[data-testid="stMainMenu"] button') || doc.querySelector('[data-testid="stMainMenu"]');
      if (!menuBtn) return;
      const item = () => doc.querySelector('[data-testid="stMainMenuItem-theme-{THEMES[choice]}"]');
      const isOpen = () => !!doc.querySelector('[data-testid^="stMainMenuItem"]');
      if (!isOpen()) menuBtn.click();
      for (let i = 0; i < 40 && !item(); i++) await wait(25);
      if (item()) item().click();
      await wait(60);
      for (let i = 0; i < 5 && isOpen(); i++) {{
        const el = doc.querySelector('[data-testid^="stMainMenuItem"]') || doc.body;
        el.dispatchEvent(new KeyboardEvent('keydown', {{key: 'Escape', code: 'Escape', keyCode: 27, bubbles: true}}));
        await wait(60);
        if (isOpen()) {{ menuBtn.click(); await wait(80); }}
      }}
    }})();
    </script>""", unsafe_allow_javascript=True)

# ---------------------------------------------------------------------------
# Quick guide (open on the first visit, folded once a catchment exists)
# ---------------------------------------------------------------------------
with st.expander("🧭 **Quick guide: how to use this app (1 minute)**", expanded=ss.get("ct") is None and not ss.get("res")):
    g1, g2, g3 = st.columns(3)
    g1.markdown("""**① Choose your catchment**
- Click **📍** on the map, then click on the river at your outlet (a gauge, dam or bridge). Or type its
  coordinates, or upload / draw a boundary.
- Press **Delineate**. Move the **stream threshold** slider to get more or fewer subbasins.
- New here? Press **✨ Try an example** at the top right.""")
    g2.markdown("""**② Make the report**
- **Quick** (1–2 minutes): terrain, subbasins, IMD weather, land use, soil, dams.
- **Full** (a few minutes more): adds water balance, crops, erosion and context.
- A progress bar shows the time taken and the time left. Keep the tab open.""")
    g3.markdown("""**③ Explore and download**
- The **buttons in a row** under ③ are the sections: Overview, Maps, one per topic, then the Labs
  (Weather, Engineering, Streamflow), Explorer, Satellite, 3D view, Compare, Downloads and Limits.
- Inside a section, **every choice is shown as a chip**: click one to switch. Long lists say how many
  choices they hold.
- **Downloads** gives the PDF, Excel, GIS files (QGIS styles included) and Google Earth.""")
    st.markdown("<div class='hint'>Tips: big catchments (thousands of km²) are traced with coarser cells to fit the "
                "free server, and the cell size is always shown. If one part of the report fails (an online source is "
                "busy), the rest still works; run it again later. Read <b>Limits</b> before using numbers in a design "
                "or a paper.</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Step ①: your catchment
# ---------------------------------------------------------------------------
MODES = {"📍 Click the outlet": "click", "⌨️ Type coordinates": "type", "🗺️ Upload or draw a boundary": "boundary"}
MODE_HELP = {
    "click": "Click 📍 on the map (left edge), then click on or near the river: a gauge, a dam, a bridge. The point "
             "moves onto the biggest river nearby, so you do not need to be exact. Search a place name with 🔍.",
    "type": "Type the outlet's latitude and longitude (for example a CWC gauge), then press Use this outlet.",
    "boundary": "Upload your catchment boundary (shapefile, GeoJSON, GeoPackage or KML), or draw it with ⬠ or ▭ on the "
                "map. An outlet is optional: without one, the lowest main-river cell inside is used.",
}


@st.fragment
def area_section():
    step_title("①", "Your catchment", "choose one way to define it")
    if not ss.get("area_mode"):
        ss.area_mode = "📍 Click the outlet"
    picked = st.segmented_control("How?", list(MODES), key="area_mode", label_visibility="collapsed", width="stretch")
    mode = MODES[picked or "📍 Click the outlet"]
    st.markdown(f"<div class='hint'>{MODE_HELP[mode]}</div>", unsafe_allow_html=True)
    ct = ss.ct
    t1, t2 = st.columns([1, 1.5])
    gsel = t1.radio("IMD grid", ["Off", "Rainfall 0.25°", "Temperature 1°"], horizontal=True, key="grid_choice",
                    index=0 if ct is None else 1)
    grid_var = {"Off": None, "Rainfall 0.25°": "rain", "Temperature 1°": "tmax"}[gsel]
    bases = ["Light map", "Dark map", "Street map", "Satellite", "Topographic"]
    if "base_choice" not in ss:
        ss.base_choice = "Dark map" if dark_mode() else "Light map"
    base = t2.radio("Base map", bases, horizontal=True, key="base_choice", label_visibility="collapsed")
    out = st_folium(build_map(mode, base, grid_var, ct), key=f"map_{mode}_{ss.map_version}", height=540,
                    use_container_width=True, returned_objects=["last_active_drawing"])
    drawing = (out or {}).get("last_active_drawing")
    if drawing and drawing.get("geometry"):
        sig = json.dumps(drawing["geometry"], sort_keys=True)
        if sig != ss.seen_drawing:
            ss.seen_drawing = sig
            geom = shape(drawing["geometry"])
            if geom.geom_type == "Point":
                ss.outlet_pt = (round(geom.x, 5), round(geom.y, 5))
            else:
                import geopandas as gpd
                ss.boundary_gdf = gpd.GeoDataFrame({"Name": ["Drawn boundary"]}, geometry=[shapely.make_valid(geom)], crs="EPSG:4326")
            ss.ct = None
            reset_results()
            ss.map_version += 1
            st.rerun(scope="fragment")
    st.markdown("<div class='hint' style='font-size:0.85rem'><span style='color:#eb6834;font-weight:700'>━ Orange</span>: "
                "your outlet and catchment · <span style='color:#2a78d6;font-weight:700'>▪ Blue squares</span>: IMD cells "
                "used (darker = more of the cell inside) · <span style='color:#1565c0;font-weight:700'>━ Blue lines</span>: "
                "streams, thicker for higher orders · coloured patches: subbasins</div>", unsafe_allow_html=True)

    if ct is None:
        if mode == "type":
            c1, c2, c3 = st.columns([1, 1, 0.7])
            la = c1.number_input("Latitude (°N)", 6.0, 37.5, value=None, format="%.4f", placeholder="12.8946", key="ty_lat")
            lo = c2.number_input("Longitude (°E)", 68.0, 98.0, value=None, format="%.4f", placeholder="75.0348", key="ty_lon")
            c3.write("")
            if c3.button("Use this outlet", width="stretch") and la is not None and lo is not None:
                ss.outlet_pt = (lo, la)
                ss.map_version += 1
                st.rerun(scope="fragment")
        elif mode == "boundary":
            files = st.file_uploader("Your boundary: a zipped shapefile, the .shp .shx .dbf .prj parts together, GeoJSON, "
                                     "GeoPackage or KML (any coordinate system)", accept_multiple_files=True, key="bnd_upload",
                                     type=["zip", "shp", "shx", "dbf", "prj", "cpg", "geojson", "json", "gpkg", "kml"])
            if files:
                key = tuple((f.name, f.size) for f in files)
                if ss.get("bnd_key") != key:
                    try:
                        gdf, note = C.read_vector_upload(files)
                        ss.boundary_gdf = C.boundary_from_upload(gdf)
                        op = C.outlet_from_upload(gdf)
                        if op:
                            ss.outlet_pt = op
                        if note:
                            st.warning(note)
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Could not read the upload: {e}")
                    ss.bnd_key = key
                    ss.map_version += 1
                    st.rerun(scope="fragment")
            if ss.boundary_gdf is not None:
                st.caption("Optional: click 📍 on the map or type an outlet below; otherwise the lowest main-river cell "
                           "inside your boundary is used.")
                c1, c2, c3 = st.columns([1, 1, 0.7])
                la = c1.number_input("Outlet latitude (°N)", 6.0, 37.5, value=None, format="%.4f", key="bo_lat")
                lo = c2.number_input("Outlet longitude (°E)", 68.0, 98.0, value=None, format="%.4f", key="bo_lon")
                c3.write("")
                if c3.button("Use this outlet", width="stretch", key="bo_use") and la is not None and lo is not None:
                    ss.outlet_pt = (lo, la)
                    ss.map_version += 1
                    st.rerun(scope="fragment")
        ready = (ss.boundary_gdf is not None) if mode == "boundary" else (ss.outlet_pt is not None)
        if ss.outlet_pt is not None and mode != "boundary":
            st.markdown(f"<div class='hint'>Outlet: <b>{ss.outlet_pt[1]:.4f} N, {ss.outlet_pt[0]:.4f} E</b></div>",
                        unsafe_allow_html=True)
        c0, c1, c2, c3, c4 = st.columns([1.4, 1, 1, 0.9, 0.9])
        ss.kyc_name = c0.text_input("Catchment name", value=ss.get("kyc_name", "My catchment"))
        snap_m = c1.number_input("Look for the river within (m)", 90, 10000, 1000, step=100,
                                 help="The outlet moves to the cell with the largest drainage area within this distance.",
                                 disabled=mode == "boundary")
        max_km = c2.number_input("Largest search square (km)", 50, 400, 300, step=50, disabled=mode == "boundary",
                                 help="The search starts with a 50 km square and doubles until the whole catchment fits.")
        fine = c3.toggle("Sharp 30 m boundary", value=True, disabled=mode == "boundary",
                         help="Finds the catchment at 90 m, then again at 30 m for a sharper outline.")
        burn = c4.toggle("Burn in rivers", value=True,
                         help="Lowers the DEM by 10 m along India's 110 major rivers so flow follows the real river.")
        label = "🌊 Delineate the catchment" if mode != "boundary" else "🌊 Use this boundary"
        if st.button(label, type="primary", width="stretch", disabled=not ready):
            box = st.empty()
            qbox = st.empty()
            try:
              with heavy_job(lambda: qbox.info(QUEUED)):
                qbox.empty()
                trk = Tracker([("trace", "Delineating", 45 if mode != "boundary" else 30)], box)
                if mode == "boundary":
                    new = C.from_polygon(ss.boundary_gdf, ss.outlet_pt, progress=trk.text("trace"), burn_rivers=burn)
                else:
                    new = C.trace_outlet(ss.outlet_pt[0], ss.outlet_pt[1], progress=trk.text("trace"),
                                         max_km=max_km / 2, snap_m=float(snap_m), fine=fine, burn_rivers=burn)
                new.name = ss.kyc_name or "My catchment"
                total, _ = trk.done()
                ss.ct = None
                import gc
                gc.collect()
                ss.ct = new
                reset_results()
                ss.trace_msg = ("warning" if new.warnings else "success",
                                f"Delineated {new.area_km2:,.1f} km² at {new.grid.res:.0f} m in {took(total)}. The outlet "
                                f"moved {new.snap_distance_m:,.0f} m onto the main river. " + " ".join(new.warnings))
                ss.map_version += 1
                st.rerun()
            except Exception as err:  # noqa: BLE001
                box.empty()
                st.error(f"Could not delineate the catchment: {err}")
        return
    # --- the delineation suite ---
    msg = ss.pop("trace_msg", None)
    if msg:
        getattr(st, msg[0])(msg[1])
    st.markdown(f"<div class='hint'><b>{ct.name}</b> · outlet {ct.outlet[1]:.4f} N, {ct.outlet[0]:.4f} E · "
                f"{ct.grid.res:.0f} m cells · {ct.method}</div>", unsafe_allow_html=True)
    choices = C.threshold_choices(ct)
    if ct.stream_threshold_km2 not in choices:
        choices = sorted(set(choices) | {ct.stream_threshold_km2})
    counts = {v: C.estimate_subbasin_count(ct, v) for v in choices}
    tkey = f"thr_{id(ct)}"
    if ss.get(tkey) not in choices:
        ss[tkey] = ct.stream_threshold_km2
    allowed = [v for v in choices if counts[v] <= C.MAX_SUBBASINS]

    def nearest(n):
        return min(allowed, key=lambda v: abs(counts[v] - n)) if allowed else ct.stream_threshold_km2
    with st.container(border=True, key="thr_box"):
        st.markdown("### 🎚️ Step ①b · Choose how many subbasins")
        st.markdown("<div class='thr-why'><b>This sets how fast the report is.</b> Every stream reach gets its own subbasin, and the report works out weather "
                    "and results <b>for each subbasin</b>. So: <b>fewer subbasins = faster report</b>. Pick a button, "
                    "or slide: ⬅️ left for more, smaller subbasins (detail for SWAT or HEC-HMS), ➡️ right for fewer, "
                    "bigger ones (quicker, enough to know the catchment).</div>", unsafe_allow_html=True)
        b = st.columns(3)
        for col, (label, n, tip) in zip(b, [("⚡ Fast · about 10 subbasins", 10, "Quickest report"),
                                            ("⚖️ Balanced · about 25", 25, "Good for most uses"),
                                            ("🔍 Detailed · about 60", 60, "For SWAT / HEC-HMS models; slower")]):
            v = nearest(n)
            if col.button(f"{label}", key=f"thr_preset_{n}", width="stretch", help=f"{tip}: {v:g} km² threshold, "
                          f"about {counts.get(v, '?')} subbasins", type="primary" if v == ss[tkey] else "secondary"):
                ss[tkey] = v
        new = st.select_slider("Stream threshold", options=choices, key=tkey,
                               format_func=lambda v: f"{v:g} km² · about {counts[v]} subbasins",
                               label_visibility="collapsed")
        n_now = counts.get(new, len(ct.sub_table))
        speed = ("⚡ fast report" if n_now <= 15 else "a little slower, more detail" if n_now <= 40
                 else "🐢 slower report" if n_now <= 100 else "🐢 slow; weather per subbasin is skipped above 100")
        st.markdown(f"<div class='thr-now'>About {n_now} subbasins <span>· stream threshold {new:g} km² · "
                    f"{speed}</span></div>", unsafe_allow_html=True)
    if new != ct.stream_threshold_km2:
        if counts[new] > C.MAX_SUBBASINS:
            st.error(f"About {counts[new]} subbasins: the most this app makes is {C.MAX_SUBBASINS}. Choose a bigger threshold.")
        else:
            with st.spinner("Drawing streams and subbasins…"):
                C.set_threshold(ct, new)
            reset_results()
            ss.map_version += 1
            st.rerun()
    nums, vals = C.catchment_numbers(ct)
    k = st.columns(5)
    k[0].metric("Catchment area", f"{ct.area_km2:,.1f} km²")
    k[1].metric("Subbasins", f"{len(ct.sub_table)}")
    k[2].metric("Stream segments", f"{len(ct.stream_lines)}")
    k[3].metric("Longest flow path", f"{vals['Longest flow path']:,.1f} km")
    k[4].metric("Time of concentration", f"{vals['Time of concentration']:,.1f} h", help="Kirpich (1940).")
    t1, t2 = st.tabs(["Subbasins", "Catchment numbers"])
    with t1:
        st.dataframe(ct.sub_table, hide_index=True, width="stretch", height=260)
        st.caption("Numbered from the outlet (1) upstream. 'Flows into' is the subbasin downstream (0 = the outlet).")
    with t2:
        st.dataframe(nums, hide_index=True, width="stretch", height=260)
    c1, c2 = st.columns([3, 1])
    from kyc import report
    c1.download_button(f"⬇️ Download the delineation ({len(ct.sub_table)} subbasins): QSWAT-ready shapefiles, GeoTIFF "
                       "grids, tables and GeoJSON", heavy(lambda: report.gis_zip(ct, {})), file_name=f"{ct.name} delineation.zip",
                       mime="application/zip", width="stretch", type="primary", key=f"dl_delin_{ct.stream_threshold_km2}")
    if c2.button("Start again with a new outlet", width="stretch"):
        ss.ct, ss.outlet_pt, ss.boundary_gdf = None, None, None
        reset_results()
        ss.map_version += 1
        st.rerun()


area_section()
ct = ss.ct

# ---------------------------------------------------------------------------
# Step ②: the report
# ---------------------------------------------------------------------------
if ct is not None:
    step_title("②", "The report", "choose how much to analyse")
    kind = st.segmented_control("Report", ["⚡ Quick (1–2 minutes)", "🔬 Full (a few minutes more)", "🧩 Choose parts"],
                                default="⚡ Quick (1–2 minutes)", key="rep_kind", label_visibility="collapsed")
    kind = kind or "⚡ Quick (1–2 minutes)"
    full = "Full" in kind
    if "Quick" in kind:
        chosen = list(QUICK)
        st.markdown("<div class='hint'>Terrain, subbasins, 10 years of IMD weather (both grids, every subbasin), land "
                    "cover, soil, dams and water bodies.</div>", unsafe_allow_html=True)
    elif full:
        chosen = list(FULL)
        st.markdown("<div class='hint'>Everything: adds 20-year weather, crops from NDVI, the water balance, erosion, "
                    "land cover change and population.</div>", unsafe_allow_html=True)
    else:
        cols = st.columns(3)
        chosen = [m for i, m in enumerate(FULL) if cols[i % 3].checkbox(m, value=m in QUICK, help=HELP[m], key=f"m_{m}")]
    with st.expander("Settings and your own data"):
        c1, c2 = st.columns(2)
        y0, y1 = c1.slider("Weather period", 1981, LAST_YEAR, (LAST_YEAR - (19 if full else 9), LAST_YEAR),
                           help="IMD rainfall and temperature with NASA POWER humidity, wind and sunshine (NASA POWER starts "
                                "in 1981). Each IMD year is downloaded once and kept on the server, so repeat runs are fast.")
        nd0, nd1 = c2.slider("Greenness (NDVI) years", 2001, LAST_YEAR, (LAST_YEAR - 2, LAST_YEAR))
        st.markdown("**Your own layers** (optional): gauges, dams, canals, wells, project points. Each file is one layer: "
                    "a zipped shapefile, GeoJSON, KML, GeoPackage or a CSV with Latitude and Longitude.")
        lay_files = st.file_uploader("Your layers", accept_multiple_files=True, label_visibility="collapsed",
                                     type=["zip", "geojson", "json", "kml", "gpkg", "csv"])
        flow_file = st.file_uploader("Daily streamflow (optional): CSV with Date and Discharge in m³/s. You can also add it "
                                     "later in the Streamflow Lab.", type=["csv"])
    nsub = len(ct.sub_table) if ct.sub_table is not None else 0
    if nsub > 25:
        st.warning(f"Your catchment has **{nsub} subbasins**, so the weather is worked out {nsub + 1} times. For a faster "
                   "report, choose **⚡ Fast** or **⚖️ Balanced** in the subbasin box above (Step ①b).")
    else:
        st.caption(f"{nsub} subbasins · weather period {y0}–{y1} ({y1 - y0 + 1} years). Fewer subbasins and fewer "
                   "years make the report faster.")
    if st.button("📊 Make the report", type="primary", width="stretch", disabled=not chosen):
        from kyc import terrain, subbasins, meteo, hydro, landcover, soil, erosion, water, context, layers
        from kyc import streamflow as Fl
        reset_results()
        uploads = []
        for f in lay_files or []:
            try:
                g, _ = C.read_vector_upload([f])
                uploads.append((os.path.splitext(f.name)[0].replace("_", " "), g))
            except Exception as e:  # noqa: BLE001
                st.error(f"{f.name}: {e}")
        if flow_file is not None:
            try:
                ss.flow, _ = Fl.read_flow(flow_file)
                ss.pop("fl_raw", None)
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not read the streamflow file: {e}")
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
        wmul = (y1 - y0 + 1) / 10
        box = st.empty()
        qbox = st.empty()
        job = heavy_job(lambda: qbox.info(QUEUED))
        job.__enter__()
        qbox.empty()
        # start the slow downloads now, side by side, so they run while IMD downloads (see kyc/prefetch.py)
        from kyc import prefetch as P
        P.clear()
        try:
            poly0 = ct.boundary.geometry.iloc[0]
            if need & {"Soil", "Erosion and hazards", "Hydrology and water balance"}:
                g250 = ct.grid.coarser(250)
                P.start(("soil", P.grid_key(g250)), soil.fetch_soilgrids, g250)
            if need & {"Land use and land cover"}:
                glc = landcover.lulc_grid(ct)
                P.start(("worldcover", P.grid_key(glc)), landcover.fetch_worldcover, glc)
            if "Crops and irrigation" in need:
                g250 = ct.grid.coarser(250)
                P.start(("ndvi", P.grid_key(g250), nd0, nd1), landcover.ndvi_stack, g250, nd0, nd1)
            if "Hydrology and water balance" in need:
                get_, gm_ = hydro.et_grid(ct)
                yrs_ = hydro.et_years(range(y0, y1 + 1))
                P.start(("et", P.grid_key(get_), tuple(yrs_)), hydro.modis_et, get_, gm_, yrs_)
            if "Meteorology" in need:
                pc = 4 if full else 1
                P.start(("power", poly0.wkb_hex[:200], len(poly0.wkb), y0, y1, pc), meteo.power_catchment,
                        poly0, y0, y1, None, max_cells=pc)
            if need & {"Dams, reservoirs and irrigation"}:
                P.start(("osm", poly0.wkt[:300], len(poly0.wkt)), water.osm_layers, ct.boundary)
            if "Context" in need:
                P.start(("pop", poly0.wkt[:300]), context.worldpop_total, ct.boundary)
                P.start(("adm2",), context.admin_layer, "ADM2")
                P.start(("adm1",), context.admin_layer, "ADM1")
        except Exception:  # noqa: BLE001  an early start is only a speed-up; the parts still fetch on their own
            pass
        trk = Tracker([(m, m, WEIGHTS[m] * (wmul if m == "Meteorology" else 1)) for m in steps], box)
        try:
            res = {}
            for mod in steps:
                say = trk.text(mod)
                say("starting")
                h = ModuleResult(mod)
                if mod == "Terrain and shape":
                    r = safe_run(h, mod, terrain.run, ct)
                elif mod == "Subbasins and streams":
                    r = safe_run(h, mod, subbasins.run, ct)
                elif mod == "Meteorology":
                    tr = res.get("Terrain and shape")

                    def _met():
                        daily, info = meteo.get_daily(ct, y0, y1, progress=say, elev=tr.extra.get("mean_elev") if tr else None,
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
                                 res.get("Soil"), None, progress=say)
                elif mod == "Erosion and hazards":
                    r = safe_run(h, mod, erosion.run, ct, res.get("Meteorology"), res.get("Soil"), res.get("Crops and irrigation"),
                                 res.get("Land use and land cover"), res.get("Terrain and shape"))
                elif mod == "Context":
                    r = safe_run(h, mod, context.run, ct, res.get("Dams, reservoirs and irrigation"), progress=say)
                else:
                    r = safe_run(h, mod, layers.run, ct, uploads)
                res[mod] = r if r is not None else h
            total, times = trk.done()
        finally:
            P.clear()
            job.__exit__(None, None, None)
        import gc
        gc.collect()
        ss.timing = (total, times)
        ss.res = {m: res[m] for m in MODULES if m in res}
        from kyc.report import study_area_paragraph
        try:
            ss.paragraph = study_area_paragraph(ct, ss.res)
        except Exception as e:  # noqa: BLE001
            ss.paragraph = f"(Could not write the paragraph: {e})"
        st.rerun()


# ---------------------------------------------------------------------------
# Step ③: results
# ---------------------------------------------------------------------------
def maps_section(ct, res):
    from kyc import maps as MP
    specs = {}
    for mod, r in res.items():
        for title, spec in getattr(r, "rasters", {}).items():
            specs[f"{mod} · {title}"] = spec
    if not specs:
        st.info("No maps yet.")
        return
    from kyc.ui_common import pick as choose
    topics = list(dict.fromkeys(n.split(" · ", 1)[0] for n in specs))
    st.markdown(f"**{len(specs)} maps in {len(topics)} topics.** Pick a topic, then a map. Every choice is shown below.")
    t0 = next((n.split(" · ", 1)[0] for n in specs if "Elevation" in n), topics[0])
    topic = choose("Topic", topics, key="mp_topic", default=t0,
                   format_func=lambda t: f"{t} ({sum(1 for n in specs if n.startswith(t + ' · '))})")
    in_topic = [n for n in specs if n.startswith(topic + " · ")]
    pick = choose("Map", in_topic, key=f"mp_map_{topic}", default=next((n for n in in_topic if "Elevation" in n), in_topic[0]),
                  format_func=lambda n: n.split(" · ", 1)[1], chips_max=30)
    c2, c3, c4 = st.columns([1, 1.8, 1.4])
    opacity = c2.slider("Opacity", 0.1, 1.0, 0.8, 0.05, key="mp_op")
    base = c3.segmented_control("Base map", ["Light map", "Satellite", "Street map", "Topographic", "Dark map"],
                                default="Light map", key="mp_base") or "Light map"
    imd = c4.segmented_control("IMD cells", ["Off", "Rainfall 0.25°", "Temperature 1°"], default="Off",
                               key="mp_imd") or "Off"
    o1, o2, o3 = st.columns(3)
    show_sub = o1.toggle("Subbasins", value=False, key="mp_sub")
    show_str = o2.toggle("Streams", value=True, key="mp_str")
    shade = o3.toggle("Hill shading", value="Elevation" in pick, key=f"mp_shade_{pick}",
                      help="Shades the map by the terrain so hills and valleys stand out.")
    spec = specs[pick]
    key = (pick, shade)
    cache = ss.setdefault("overlays", {})
    if key not in cache:
        with st.spinner("Drawing the map…"):
            cache[key] = MP.overlay(spec, shade=shade)
    url, bounds = cache[key]
    b = ct.boundary.total_bounds
    m = folium.Map(location=[(b[1] + b[3]) / 2, (b[0] + b[2]) / 2], zoom_start=9, tiles=None, control_scale=True)
    base_layer(m, base)
    folium.raster_layers.ImageOverlay(url, bounds=bounds, opacity=opacity, name=spec["title"]).add_to(m)
    if imd != "Off":
        met = res.get("Meteorology")
        rimd = met.extra.get("imd_result") if met else None
        var = "rain" if imd.startswith("Rain") else "tmax"
        cm = rimd.cell_means.get(("Catchment", var)) if rimd is not None else None
        if cm is not None:
            import branca.colormap as bcm
            from kyc import ui_weather as UW, imdp_charts as CH
            vc = cm.columns[-1]
            ok = cm[cm["Has data"]].dropna(subset=[vc])
            cmap = bcm.LinearColormap(CH.BLUE_RAMP if var == "rain" else CH.ORANGE_RAMP, vmin=ok[vc].min(),
                                      vmax=max(ok[vc].max(), ok[vc].min() + 1), caption=vc)
            folium.GeoJson(UW._cells_layer(cm, var, vc, cmap), name="IMD cells",
                           style_function=lambda f: {"color": "#ffffff", "weight": 1, "fillColor": f["properties"]["fill"],
                                                     "fillOpacity": 0.55}, tooltip=folium.GeoJsonTooltip(fields=["tip"], labels=False)).add_to(m)
            cmap.add_to(m)
        else:
            st.caption("IMD cells appear after the Meteorology part has run.")
    add_catchment(m, ct, base in ("Satellite", "Dark map"), subbasins=show_sub, streams=show_str)
    Fullscreen(position="topleft").add_to(m)
    MousePosition(position="bottomleft", separator=" N,  ", num_digits=4, prefix="").add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
    st_folium(m, key=f"mp_{pick}_{shade}_{base}_{show_sub}_{show_str}_{imd}_{opacity}", height=560,
              use_container_width=True, returned_objects=[])
    st.markdown(MP.legend_html(spec), unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ This map as a GeoTIFF", lambda: MP.geotiff_bytes(spec), file_name=f"{spec['title']}.tif",
                       mime="image/tiff", width="stretch")
    d2.download_button("⬇️ Its QGIS style (.qml, keep it next to the .tif)", MP.qml(spec).encode(),
                       file_name=f"{spec['title']}.qml", mime="text/xml", width="stretch")
    st.caption(f"{len(specs)} maps. Each one is drawn from the report's data, at up to 1,200 cells on a side.")


def module_section(mod, r):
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
        with st.expander(t, expanded=t in ("Morphometric parameters", "Subbasin table", "ESA WorldCover 2021 land cover",
                                           "Soil properties (area summary)")):
            st.dataframe(df, width="stretch", hide_index=True)
            st.download_button("Download this table (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"{t}.csv", mime="text/csv", key=f"dl_{mod}_{t}")


def overview_section(ct, res):
    st.subheader(ct.name)
    if ss.timing:
        total, times = ss.timing
        st.markdown(f"<div class='hint'>Report made in <b>{took(total)}</b> · "
                    + " · ".join(f"{k}: {took(v)}" for k, v in times.items()) + "</div>", unsafe_allow_html=True)
    pick = {"Terrain and shape": ["Area", "Mean elevation", "Mean slope", "Highest stream order", "Drainage density"],
            "Subbasins and streams": ["Number of subbasins"],
            "Meteorology": ["Mean yearly rainfall", "Monsoon (Jun–Sep) share", "Mean temperature", "Aridity index (P / PET)"],
            "Hydrology and water balance": ["Mean actual ET (MODIS)", "Area-weighted curve number (AMC II)"],
            "Land use and land cover": ["Main land cover", "Cropland share", "Built-up share"],
            "Crops and irrigation": ["Cropping intensity (estimated)", "Likely irrigated cropland"],
            "Soil": ["Main soil texture", "Main hydrologic soil group"],
            "Erosion and hazards": ["Mean soil loss (RUSLE)"],
            "Dams, reservoirs and irrigation": ["Large dams (NRLD)", "Reservoirs", "Canal length"],
            "Context": ["Districts", "Population (WorldPop 2020)"]}
    show_metrics({n: res[m].metrics[n] for m, names in pick.items() if m in res for n in names if n in res[m].metrics})
    st.subheader("Study area paragraph (auto-written)")
    st.caption("Ready to paste into a thesis or paper. Please read and check it first.")
    st.text_area("Paragraph", ss.paragraph, height=200, label_visibility="collapsed")
    errs = [(m, e) for m, r in res.items() for e in r.errors]
    if errs:
        with st.expander(f"{len(errs)} part(s) had problems (click to see)"):
            for m, e in errs:
                st.markdown(f"- **{m}**: {e}")


def downloads_section(ct, res):
    from kyc import report, maps as MP
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**📄 PDF report**")
        para = ss.paragraph
        st.download_button("⬇️ PDF report", data=heavy(lambda: report.pdf_bytes(ct, res, para, list(res))),
                           file_name=f"{ct.name} - Know Your Catchment report.pdf", mime="application/pdf",
                           type="primary", width="stretch")
        st.caption("The PDF is made when you click (about 10–30 seconds).")
    with c2:
        st.markdown("**📊 Excel workbook (all tables)**")
        st.download_button("⬇️ Download Excel", lambda: report.excel_bytes(ct, res), file_name=f"{ct.name} - tables.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    with c3:
        st.markdown("**🗺️ GIS files**")
        st.download_button("⬇️ Shapefiles and grids (QSWAT-ready)", heavy(lambda: report.gis_zip(ct, res)), file_name=f"{ct.name} - GIS.zip",
                           mime="application/zip", width="stretch")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**🎨 Every map for QGIS** (GeoTIFF + style)")
        st.download_button("⬇️ Maps for QGIS", heavy(lambda: MP.maps_zip(res)), file_name=f"{ct.name} - maps for QGIS.zip",
                           mime="application/zip", width="stretch")
    with c2:
        st.markdown("**🌍 Google Earth**")
        layers = {}
        for mod in ("Dams, reservoirs and irrigation", "Your own layers"):
            if mod in res:
                layers.update(res[mod].layers)
        st.download_button("⬇️ KMZ for Google Earth", lambda: MP.kmz_bytes(ct, layers), file_name=f"{ct.name}.kmz",
                           mime="application/vnd.google-earth.kmz", width="stretch")
    with c3:
        if "Meteorology" in res and "Daily data" in res["Meteorology"].tables:
            st.markdown("**🌧️ Daily weather**")
            st.download_button("⬇️ Daily weather (CSV)", res["Meteorology"].tables["Daily data"].to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"{ct.name} - daily weather.csv", mime="text/csv", width="stretch")
    st.subheader("Methods paragraph")
    st.text_area("Methods", report.methods_paragraph(ct), height=110, label_visibility="collapsed")
    st.subheader("Data sources to cite")
    for mod in res:
        for c in report.DATA_CITATIONS.get(mod, []):
            st.markdown(f"- {c}")


@st.fragment
def results_section(ct, res):
    step_title("③", "Results", "explore, play and download")
    sections = ["Overview", "Maps"] + list(res) + ["Weather Lab", "Engineering Lab", "Streamflow Lab", "Explorer", "Satellite", "3D view",
                                            "Compare", "Downloads", "Limits"]
    sec = st.segmented_control("Show", sections, default="Overview", key="section", label_visibility="collapsed") or "Overview"
    if sec == "Overview":
        overview_section(ct, res)
    elif sec == "Maps":
        maps_section(ct, res)
    elif sec in res:
        module_section(sec, res[sec])
    elif sec == "Weather Lab":
        met = res.get("Meteorology")
        rimd = met.extra.get("imd_result") if met else None
        if rimd is None:
            st.info("The Weather Lab uses the IMD data of the Meteorology part. Make the report with Meteorology "
                    "(it is in Quick and Full).")
        else:
            from kyc import ui_weather
            ui_weather.show(rimd, ct)
    elif sec == "Engineering Lab":
        from kyc import ui_engineering
        ui_engineering.show(ct, res)
    elif sec == "Streamflow Lab":
        from kyc import ui_flow
        ui_flow.show(ct, res)
    elif sec == "Explorer":
        from kyc import ui_explorer
        ui_explorer.show(res)
    elif sec == "Satellite":
        from kyc import ui_views
        ui_views.satellite(ct)
    elif sec == "3D view":
        from kyc import ui_views
        ui_views.view3d(ct)
    elif sec == "Compare":
        from kyc import ui_views
        ui_views.compare(ct, res)
    elif sec == "Downloads":
        downloads_section(ct, res)
    else:
        for k, v in LIMITS:
            st.markdown(f"**{k}.** {v}")


if ct is not None and ss.res:
    results_section(ct, ss.res)

st.divider()
st.caption("Know Your Catchment · open data (Copernicus DEM, IMD, NASA POWER, ESA WorldCover, Esri land cover, MODIS, "
           "SoilGrids, JRC surface water, OpenStreetMap, CWC NRLD, geoBoundaries, WorldPop) and open-source Python "
           "(Streamlit, pyflwdir, rasterio, geopandas). Related apps: "
           + " · ".join(f"[{k}]({v})" for k, v in LINKS.items()) + f". Version {VERSION}.")
