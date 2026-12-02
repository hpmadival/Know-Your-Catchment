"""Downloads: PDF catchment passport, Excel workbook, study-area paragraph, GIS files."""
import io
import os
import re
import tempfile
import zipfile
from datetime import date

import numpy as np
import pandas as pd

DATA_CITATIONS = {
    "Terrain and shape": ["Copernicus GLO-30 and GLO-90 DEM, European Space Agency (2021), read from the free copy on AWS (Registry of Open Data).",
                          "Eilander, D. et al. (2021). A hydrography upscaling method for scale-invariant parametrization of "
                          "distributed hydrological models. HESS 25, 5287–5313 (pyflwdir).",
                          ],
    "Meteorology": ["Pai, D.S. et al. (2014). Development of a new high spatial resolution (0.25° × 0.25°) long period daily "
                    "gridded rainfall data set over India. Mausam 65(1), 1–18.",
                    "Srivastava, A.K. et al. (2009). Development of a high resolution daily gridded temperature data set "
                    "(1969–2005) for the Indian region. Atmospheric Science Letters 10, 249–254.",
                    "NASA POWER Project, NASA Langley Research Center (power.larc.nasa.gov).",
                    "IMD gridded data read with the IMD Data Puller engine (Madival, H.P.), based on the file format used by imdlib (Nandi and Reddy).",
                    "Allen, R.G. et al. (1998). Crop evapotranspiration, FAO Irrigation and Drainage Paper 56."],
    "Hydrology and water balance": ["Running, S., Mu, Q., Zhao, M. (2021). MODIS/Terra Net Evapotranspiration Gap-Filled "
                                    "Yearly L4 Global 500 m (MOD16A3GF v061). NASA LP DAAC.",
                                    "USDA-NRCS (2004). National Engineering Handbook Part 630, Chapters 7 and 10."],
    "Land use and land cover": ["Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200.",
                                "Karra, K. et al. (2021). Global land use/land cover with Sentinel-2 and deep learning (Esri / Impact Observatory)."],
    "Crops and irrigation": ["Didan, K. (2021). MODIS/Terra Vegetation Indices 16-Day L3 Global 250 m (MOD13Q1 v061). NASA LP DAAC."],
    "Soil": ["Poggio, L. et al. (2021). SoilGrids 2.0: producing soil information for the globe with quantified spatial "
             "uncertainty. SOIL 7, 217–240.", "Saxton, K.E. and Rawls, W.J. (2006). Soil water characteristic estimates by "
             "texture and organic matter for hydrologic solutions. SSSAJ 70, 1569–1578."],
    "Erosion and hazards": ["Renard, K.G. et al. (1997). Predicting soil erosion by water: RUSLE. USDA Agriculture Handbook 703.",
                            "Singh, G., Babu, R., Narain, P., Bhushan, L.S., Abrol, I.P. (1992). Soil erosion rates in India. "
                            "Journal of Soil and Water Conservation 47(1), 97–99.",
                            "Nobre, A.D. et al. (2011). Height Above the Nearest Drainage. Journal of Hydrology 404, 13–29."],
    "Subbasins and streams": ["Arnold, J.G. et al. (2012). SWAT: model use, calibration, and validation. Trans. ASABE 55(4), 1491–1508 (subbasin and reach definition)."],
    "Dams, reservoirs and irrigation": ["Central Water Commission. National Register of Large Dams (NRLD).",
                                        "OpenStreetMap contributors. Data available under the Open Database License (ODbL).",
                                        "Pekel, J.-F. et al. (2016). High-resolution mapping of global surface water and its "
                                        "long-term changes. Nature 540, 418–422."],
    "Context": ["Runfola, D. et al. (2020). geoBoundaries: a global database of political administrative boundaries. PLoS ONE.",
                "WorldPop (2018). Global High Resolution Population Denominators Project."],
}


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "-"
        return f"{v:,.2f}" if abs(v) < 1e6 else f"{v:,.0f}"
    if isinstance(v, (np.integer,)):
        return f"{int(v):,}"
    return str(v)


def metric_text(value, unit):
    v = _fmt(value)
    return f"{v} {unit}".strip()


# ----------------------------------------------------------------------------
# Study area paragraph
# ----------------------------------------------------------------------------
def study_area_paragraph(ct, res):
    t = res.get("Terrain and shape")
    met = res.get("Meteorology")
    lc = res.get("Land use and land cover")
    so = res.get("Soil")
    ctx = res.get("Context")
    hy = res.get("Hydrology and water balance")
    er = res.get("Erosion and hazards")
    s = []
    lat, lon = ct.outlet[1], ct.outlet[0]
    name = ct.name or "The study catchment"
    loc = ""
    if ctx and ctx.extra.get("districts"):
        d = ctx.extra["districts"]
        st = ctx.extra.get("states", [])
        loc = f" It spreads over {len(d)} district{'s' if len(d) > 1 else ''} ({', '.join(d[:4])}{' and others' if len(d) > 4 else ''})"
        loc += f" in {', '.join(st[:3])}." if st else "."
    s.append(f"{name} drains an area of {ct.area_km2:,.1f} km², with its outlet at {lat:.4f}° N, {lon:.4f}° E.{loc}")
    if t:
        e = t.extra
        s.append(f"Elevation ranges from {e['min_elev']:.0f} m to {e['max_elev']:.0f} m above mean sea level "
                 f"(mean {e['mean_elev']:.0f} m), and the mean slope is {e['mean_slope_deg']:.1f}°. "
                 f"The longest flow path is {e['flow_length']:.1f} km. The drainage network is of "
                 f"{_ordinal(e['max_order'])} order with a drainage density of {e['Dd']:.2f} km/km² and a mean "
                 f"bifurcation ratio of {e['Rbm']:.2f}. The elongation ratio of {e['Re']:.2f} and the hypsometric "
                 f"integral of {e['HI']:.2f} indicate {_shape_word(e['Re'])} catchment in "
                 f"{_hi_word(e['HI'])} stage of landscape development.")
    if met:
        e = met.extra
        s.append(f"The climate is {e['ai_class'].lower()} (aridity index {e['AI']:.2f}). Mean yearly rainfall over "
                 f"{e['period'][0]}–{e['period'][1]} was {e['mean_P']:,.0f} mm ({e['source']}), of which "
                 f"{e['monsoon_share']:.0f} % fell during the south-west monsoon (June–September), and the mean air "
                 f"temperature was {e['mean_T']:.1f} °C. Mean yearly reference evapotranspiration "
                 f"(FAO-56 Penman-Monteith) was {e['mean_PET']:,.0f} mm.")
        tr = e.get("rain_trend")
        if tr and tr.get("trend") and "significant" in tr["trend"].lower() and "no" not in tr["trend"].lower():
            s.append(f"Yearly rainfall shows a statistically significant {('rising' if tr['slope'] > 0 else 'falling')} "
                     f"trend of {tr['slope']:.1f} mm per year (Mann-Kendall test, 5 % level).")
    if lc and "ESA WorldCover 2021 land cover" in lc.tables:
        tb = lc.tables["ESA WorldCover 2021 land cover"].sort_values("Share of catchment (%)", ascending=False).head(3)
        parts = [f"{r['Land cover class'].lower()} ({r['Share of catchment (%)']:.1f} %)" for _, r in tb.iterrows()]
        s.append(f"Land cover (ESA WorldCover 2021) is dominated by {', '.join(parts[:-1])} and {parts[-1]}." if len(parts) > 1
                 else f"Land cover (ESA WorldCover 2021) is dominated by {parts[0]}.")
    if so and "Soil texture classes (USDA)" in so.tables:
        tb = so.tables["Soil texture classes (USDA)"].sort_values("Share of catchment (%)", ascending=False).head(2)
        hs = so.tables.get("Hydrologic soil groups")
        txt = " and ".join(f"{r['Texture class'].lower()} ({r['Share of catchment (%)']:.0f} %)" for _, r in tb.iterrows())
        line = f"Topsoils (SoilGrids 2.0, 0–30 cm) are mainly {txt}"
        if hs is not None and not hs.empty:
            top = hs.sort_values("Share of catchment (%)", ascending=False).iloc[0]
            line += f", and hydrologic soil group {top['Hydrologic soil group'].split(' ')[0]} covers {top['Share of catchment (%)']:.0f} % of the area"
        s.append(line + ".")
    sbm = res.get("Subbasins and streams")
    if sbm and sbm.extra.get("n_sub"):
        s.append(f"With a stream threshold of {ct.stream_threshold_km2:g} km², the catchment divides into "
                 f"{sbm.extra['n_sub']} subbasins.")
    wm = res.get("Dams, reservoirs and irrigation")
    if wm:
        bits = []
        if wm.metrics.get("Large dams (NRLD)", (0,))[0]:
            n = wm.metrics['Large dams (NRLD)'][0]
            bits.append(f"{n} large dam{'s' if n != 1 else ''} listed in the National Register of Large Dams")
        if "Reservoirs" in wm.metrics:
            n = wm.metrics['Reservoirs'][0]
            bits.append(f"{n} reservoir{'s' if n != 1 else ''} mapped in OpenStreetMap")
        if wm.metrics.get("Canal length", (0,))[0]:
            bits.append(f"{wm.metrics['Canal length'][0]:,.0f} km of mapped canals")
        if bits:
            s.append("The catchment contains " + ", ".join(bits[:-1]) + (" and " if len(bits) > 1 else "") + bits[-1] + ".")
    if hy and "cn_mean" in hy.extra:
        s.append(f"The area-weighted SCS curve number for normal wetness is {hy.extra['cn_mean']:.0f}.")
    if er and "Mean soil loss (RUSLE)" in er.metrics:
        s.append(f"The mean potential soil loss estimated with RUSLE is {er.metrics['Mean soil loss (RUSLE)'][0]:.1f} t/ha/year.")
    if ctx and ctx.extra.get("population"):
        s.append(f"About {ctx.extra['population']:,.0f} people (WorldPop 2025) live in the catchment.")
    return " ".join(s)


def methods_paragraph(ct):
    return (f"{ct.method} Streams were defined where the upstream area exceeded {ct.stream_threshold_km2:g} km² and were "
            f"ordered with the Strahler scheme. All analyses were run with the Know Your Catchment tool "
            f"on {date.today():%d %B %Y}.")


def _ordinal(n):
    n = int(n)
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _shape_word(re_):
    return ("a nearly circular" if re_ > 0.9 else "an oval" if re_ > 0.8 else "a less elongated" if re_ > 0.7 else "an elongated")


def _hi_word(hi):
    return "a youthful" if hi > 0.6 else "a mature" if hi >= 0.35 else "an old (monadnock)"


# ----------------------------------------------------------------------------
# Excel
# ----------------------------------------------------------------------------
def excel_bytes(ct, res):
    buf = io.BytesIO()
    used = set()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        summ = []
        for mod, r in res.items():
            for k, (v, u) in r.metrics.items():
                summ.append({"Module": mod, "Item": k, "Value": _fmt(v), "Unit or note": u})
        pd.DataFrame(summ).to_excel(xw, sheet_name="Summary", index=False)
        used.add("Summary")
        for mod, r in res.items():
            for title, df in r.tables.items():
                if title == "Daily data" and len(df) > 200000:
                    continue
                nm = re.sub(r"[\[\]\*\?/\\:]", "", title)[:31]
                base, i = nm, 2
                while nm in used:
                    nm = f"{base[:28]} {i}"; i += 1
                used.add(nm)
                df.to_excel(xw, sheet_name=nm, index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                w = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 60)
    return buf.getvalue()


# ----------------------------------------------------------------------------
# GIS files
# ----------------------------------------------------------------------------
def gis_zip(ct, res):
    import rasterio
    tmp = tempfile.mkdtemp()
    files = []
    ct.boundary.to_file(os.path.join(tmp, "catchment boundary.geojson"), driver="GeoJSON"); files.append("catchment boundary.geojson")
    shp_dir = os.path.join(tmp, "shapefile"); os.makedirs(shp_dir)
    ct.boundary.to_file(os.path.join(shp_dir, "catchment_boundary.shp"))
    import geopandas as gpd
    from shapely.geometry import Point
    gpd.GeoDataFrame({"Name": ["Outlet"]}, geometry=[Point(*ct.outlet)], crs="EPSG:4326").to_file(
        os.path.join(tmp, "outlet.geojson"), driver="GeoJSON"); files.append("outlet.geojson")
    # QSWAT / QSWAT+ / ArcSWAT inlets-outlets layout: ID, INLET (0 = outlet), RES (0), PTSOURCE (0), in UTM
    import numpy as _np
    gpd.GeoDataFrame({"ID": _np.array([1], "int32"), "INLET": _np.array([0], "int32"), "RES": _np.array([0], "int32"),
                      "PTSOURCE": _np.array([0], "int32"), "Name": ["Outlet"]},
                     geometry=[Point(*ct.outlet)], crs="EPSG:4326").to_crs(ct.grid.crs).to_file(
        os.path.join(shp_dir, "outlet.shp"))
    if getattr(ct, "sub_table", None) is not None and len(ct.sub_table):
        from .catchment import subbasin_outlet_points
        subbasin_outlet_points(ct).to_crs(ct.grid.crs).to_file(os.path.join(shp_dir, "subbasin_outlets.shp"))
    if ct.stream_lines is not None and len(ct.stream_lines):
        ct.stream_lines.to_file(os.path.join(tmp, "streams.geojson"), driver="GeoJSON"); files.append("streams.geojson")
        ct.stream_lines.rename(columns={"Stream order": "Order", "Length (km)": "LengthKm"}).to_file(
            os.path.join(shp_dir, "streams.shp"))
    sb = getattr(ct, "subbasins", None)
    if sb is not None and len(sb):
        sb2 = sb.copy()
        sb2.to_file(os.path.join(tmp, "subbasins.geojson"), driver="GeoJSON"); files.append("subbasins.geojson")
        short = sb2[["Subbasin", "Flows into subbasin (0 = outlet)", "Area (km²)", "Mean elevation (m)", "Mean slope (degrees)",
                     "Reach length (km)", "geometry"]].copy()
        short.columns = ["Subbasin", "FlowsInto", "AreaKm2", "MeanElev", "MeanSlope", "ReachKm", "geometry"]
        short.to_file(os.path.join(shp_dir, "subbasins.shp"))
        ct.sub_table.to_csv(os.path.join(tmp, "subbasin table.csv"), index=False); files.append("subbasin table.csv")
    for modname in ("Dams, reservoirs and irrigation", "Your own layers"):
        w = res.get(modname)
        if w is None:
            continue
        for k, g in w.layers.items():
            if g is not None and len(g):
                fn = k.lower().replace(" ", "-").replace("(", "").replace(")", "") + ".geojson"
                g2 = g.copy()
                g2 = g2.loc[:, ~g2.columns.duplicated()]
                for c in g2.columns:
                    if c != "geometry" and not pd.api.types.is_numeric_dtype(g2[c]):
                        g2[c] = g2[c].astype(str)
                g2.to_file(os.path.join(tmp, fn), driver="GeoJSON"); files.append(fn)

    def wr(name, arr, dtype="float32"):
        p = os.path.join(tmp, name)
        with rasterio.open(p, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype=dtype,
                           crs=ct.grid.crs, transform=ct.grid.transform, nodata=-9999, compress="deflate") as d:
            a = np.where(ct.mask & ~np.isnan(arr.astype("float64")), arr, -9999).astype(dtype)
            d.write(a, 1)
        files.append(name)
    wr("dem clipped.tif", ct.dem)
    wr("flow accumulation cells.tif", ct.acc.astype("float32"))
    wr("stream order.tif", ct.order.astype("float32"))
    if ct.hand is not None:
        wr("height above nearest drainage.tif", ct.hand)
    if getattr(ct, "sub", None) is not None:
        wr("subbasins.tif", ct.sub.astype("float32"))
    wr("flow direction d8.tif", ct.fdir.astype("float32"))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(os.path.join(tmp, f), f)
        for f in os.listdir(shp_dir):
            z.write(os.path.join(shp_dir, f), "shapefile/" + f)
        z.writestr("README.txt", "Rasters and the shapefile folder are in " + str(ct.grid.crs) + " (UTM), rasters at "
                   + f"{ct.grid.res:.0f}" + " m cells. GeoJSON files are in latitude/longitude (EPSG:4326).\r\n"
                   "shapefile/outlet.shp and shapefile/subbasin_outlets.shp use the QSWAT / QSWAT+ / ArcSWAT "
                   "inlets-outlets fields: ID, INLET (0 = outlet), RES (0) and PTSOURCE (0).\r\n"
                   "flow direction d8.tif uses 1 E, 2 SE, 4 S, 8 SW, 16 W, 32 NW, 64 N, 128 NE.\r\n"
                   "Shapefile field names are short because the format allows only 10 characters.")
    return out.getvalue()


# ----------------------------------------------------------------------------
# PDF
# ----------------------------------------------------------------------------
def _fonts():
    import matplotlib
    d = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    return os.path.join(d, "DejaVuSans.ttf"), os.path.join(d, "DejaVuSans-Bold.ttf")


def pdf_bytes(ct, res, paragraph, order):
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos
    reg, bold = _fonts()

    class PDF(FPDF):
        def footer(self):
            self.set_y(-12)
            self.set_font("dv", size=7)
            self.set_text_color(120)
            self.cell(0, 8, f"Know Your Catchment report  |  {ct.name}  |  page {self.page_no()}", align="C")
            self.set_text_color(0)

    pdf = PDF(format="A4")
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_font("dv", "", reg)
    pdf.add_font("dv", "B", bold)
    W = pdf.w - 2 * pdf.l_margin

    def h1(t):
        pdf.set_font("dv", "B", 15); pdf.set_text_color(20, 60, 110)
        pdf.multi_cell(W, 8, t, new_x=XPos.LMARGIN, new_y=YPos.NEXT); pdf.set_text_color(0); pdf.ln(1)

    def h2(t):
        pdf.set_font("dv", "B", 11); pdf.multi_cell(W, 6, t, new_x=XPos.LMARGIN, new_y=YPos.NEXT); pdf.ln(0.5)

    def para(t, size=9):
        pdf.set_font("dv", "", size); pdf.multi_cell(W, 4.6, t, new_x=XPos.LMARGIN, new_y=YPos.NEXT); pdf.ln(1.5)

    def table(df, max_rows=40):
        df = df.copy()
        if len(df) > max_rows:
            df = df.head(max_rows)
        df = df.map(_fmt) if hasattr(df, "map") else df.applymap(_fmt)
        cols = [str(c) for c in df.columns]
        ncol = len(cols)
        if ncol == 0:
            return
        size = 7 if ncol > 5 else 8
        pdf.set_font("dv", "", size)
        from fpdf.fonts import FontFace
        head = FontFace(emphasis="BOLD", fill_color=(225, 234, 245))
        with pdf.table(width=W, text_align="LEFT", line_height=4, padding=0.8,
                       headings_style=head, first_row_as_headings=True) as tb:
            row = tb.row()
            for c in cols:
                row.cell(c)
            for _, rr in df.iterrows():
                row = tb.row()
                for v in rr.values:
                    row.cell(str(v)[:80])
        if len(df) == max_rows:
            para(f"(First {max_rows} rows shown; see the Excel file for all rows.)", 7)
        pdf.ln(2)

    def image(png, w=None, title=None):
        w = w or W * 0.72
        p = tempfile.mktemp(suffix=".png")
        with open(p, "wb") as fh:
            fh.write(png)
        from PIL import Image
        with Image.open(p) as im:
            h = w * im.height / im.width
        if pdf.get_y() + h + (8 if title else 0) > pdf.h - 18:
            pdf.add_page()
        if title:
            h2(title)
        pdf.image(p, x=pdf.l_margin + (W - w) / 2, w=w)
        pdf.ln(2)

    # cover
    pdf.add_page()
    pdf.set_font("dv", "B", 22); pdf.set_text_color(20, 60, 110)
    pdf.cell(W, 12, "Know Your Catchment", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("dv", "", 13); pdf.set_text_color(0)
    pdf.cell(W, 8, f"Catchment report: {ct.name}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("dv", "", 9)
    pdf.cell(W, 6, f"Prepared on {date.today():%d %B %Y}", new_x=XPos.LMARGIN, new_y=YPos.NEXT); pdf.ln(3)
    t = res.get("Terrain and shape")
    if t and "Elevation map" in t.figures:
        image(t.figures["Elevation map"], W * 0.7)
    h2("Study area description (auto-written, please check before use)")
    para(paragraph)
    h2("How the catchment was defined")
    para(methods_paragraph(ct))
    if ct.warnings:
        para("Warnings: " + " ".join(ct.warnings), 8)

    for mod in order:
        r = res.get(mod)
        if r is None:
            continue
        pdf.add_page()
        h1(mod)
        if r.metrics:
            df = pd.DataFrame([{"Item": k, "Value": metric_text(v, u)} for k, (v, u) in r.metrics.items()])
            table(df)
        for n in r.notes:
            para(n, 8)
        for e in r.errors:
            para("Note: " + e, 8)
        for title, png in r.figures.items():
            image(png, title=title)
        for title, df in r.tables.items():
            if title in ("Daily data", "Monthly rainfall and SPI", "NDVI time series (MODIS 250 m)", "Hypsometric curve",
                         "Longest flow path profile"):
                continue
            h2(title)
            table(df)

    pdf.add_page()
    h1("Data sources and references")
    for mod in order:
        if mod in res and mod in DATA_CITATIONS:
            h2(mod)
            for c in DATA_CITATIONS[mod]:
                para("• " + c, 8)
    h1("Limits of this report")
    from .limits import LIMITS
    for k, v in LIMITS:
        para(f"• {k}: {v}", 8)
    return bytes(pdf.output())
