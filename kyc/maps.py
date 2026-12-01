"""Every map of the report as (1) a layer for the interactive web map, (2) a GeoTIFF with a QGIS style
file next to it, and (3) a Google Earth KMZ of the vector layers."""
import base64
import io
import zipfile
from xml.sax.saxutils import escape

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba


def _hex(c):
    r, g, b, _ = to_rgba(c)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def colourise(spec, hillshade=None):
    """RGBA (uint8) image of a raster spec, transparent where there is no value."""
    a = spec["arr"]
    rgba = np.zeros(a.shape + (4,), dtype="float32")
    if spec["classes"]:
        for v, _, col in spec["classes"]:
            rgba[a == v] = to_rgba(col)
    else:
        cm = plt.get_cmap(spec["cmap"])
        lo, hi = spec["vmin"], spec["vmax"]
        n = np.clip((a - lo) / ((hi - lo) or 1), 0, 1)
        rgba = cm(np.nan_to_num(n)).astype("float32")
        rgba[~np.isfinite(a)] = 0
    if hillshade is not None:
        hs = hillshade[..., None]
        rgba[..., :3] = rgba[..., :3] * (0.45 + 0.55 * hs)
    rgba[~np.isfinite(a), 3] = 0
    rgba[np.isfinite(a) & (rgba[..., 3] > 0), 3] = 1.0
    return (rgba * 255).astype("uint8")


def hillshade(dem, res, azimuth=315, altitude=45):
    from matplotlib.colors import LightSource
    d = np.where(np.isfinite(dem), dem, np.nanmean(dem))
    return LightSource(azdeg=azimuth, altdeg=altitude).hillshade(d, vert_exag=2, dx=res, dy=res)


def overlay(spec, shade=False):
    """(PNG data URL, [[south, west], [north, east]]) of a raster spec reprojected to latitude/longitude."""
    from rasterio.warp import reproject, calculate_default_transform
    from rasterio.enums import Resampling
    from PIL import Image
    a = spec["arr"]
    hs = hillshade(a, spec["res"]) if shade else None
    img = colourise(spec, hs)
    h, w = a.shape
    left, top = spec["transform"].c, spec["transform"].f
    right, bottom = left + w * spec["transform"].a, top + h * spec["transform"].e
    dt, dw, dh = calculate_default_transform(spec["crs"], "EPSG:4326", w, h, left, bottom, right, top)
    out = np.zeros((4, dh, dw), dtype="uint8")
    for k in range(4):
        reproject(img[..., k], out[k], src_transform=spec["transform"], src_crs=spec["crs"], dst_transform=dt,
                  dst_crs="EPSG:4326", resampling=Resampling.nearest)
    buf = io.BytesIO()
    Image.fromarray(np.moveaxis(out, 0, -1), "RGBA").save(buf, format="PNG", optimize=True)
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    west, north = dt.c, dt.f
    east, south = west + dw * dt.a, north + dh * dt.e
    return url, [[south, west], [north, east]]


def legend_html(spec):
    """A small legend to show under the map."""
    if spec["classes"]:
        present = [c for c in spec["classes"] if np.any(spec["arr"] == c[0])]
        items = "".join(f"<span style='display:inline-block;margin:2px 10px 2px 0'><span style='display:inline-block;"
                        f"width:12px;height:12px;background:{_hex(c)};border:1px solid #888;vertical-align:middle'>"
                        f"</span> {escape(str(n))}</span>" for _, n, c in present)
        return f"<div style='font-size:0.85rem'><b>{escape(spec['title'])}</b><br>{items}</div>"
    cm = plt.get_cmap(spec["cmap"])
    stops = ", ".join(_hex(cm(x)) for x in np.linspace(0, 1, 9))
    return (f"<div style='font-size:0.85rem'><b>{escape(spec['title'])}</b> {escape(spec['label'] or '')}<br>"
            f"<span>{spec['vmin']:,.3g}</span> <span style='display:inline-block;width:220px;height:12px;"
            f"background:linear-gradient(to right, {stops});vertical-align:middle;border:1px solid #888'></span> "
            f"<span>{spec['vmax']:,.3g}</span></div>")


# ----------------------------------------------------------------------------
# GeoTIFF + QGIS style
# ----------------------------------------------------------------------------
def geotiff_bytes(spec):
    import rasterio
    from rasterio.io import MemoryFile
    a = np.where(np.isfinite(spec["arr"]), spec["arr"], -9999).astype("float32")
    prof = {"driver": "GTiff", "height": a.shape[0], "width": a.shape[1], "count": 1, "dtype": "float32",
            "crs": spec["crs"], "transform": spec["transform"], "nodata": -9999, "compress": "deflate"}
    with rasterio.Env(), MemoryFile() as mf:
        with mf.open(**prof) as d:
            d.write(a, 1)
        return mf.read()


def qml(spec):
    """QGIS style file: QGIS opens a GeoTIFF with this look when the .qml sits next to it with the same name."""
    if spec["classes"]:
        items = "".join(f'<paletteEntry value="{int(v)}" color="{_hex(c)}" alpha="255" label="{escape(str(n))}"/>'
                        for v, n, c in spec["classes"])
        body = f'<rasterrenderer type="paletted" band="1" opacity="1"><colorPalette>{items}</colorPalette></rasterrenderer>'
    else:
        cm = plt.get_cmap(spec["cmap"])
        lo, hi = spec["vmin"], spec["vmax"]
        items = "".join(f'<item value="{lo + (hi - lo) * x:.6g}" color="{_hex(cm(x))}" alpha="255" label="{lo + (hi - lo) * x:.4g}"/>'
                        for x in np.linspace(0, 1, 9))
        body = (f'<rasterrenderer type="singlebandpseudocolor" band="1" opacity="1" classificationMin="{lo}" '
                f'classificationMax="{hi}"><rastershader><colorrampshader colorRampType="INTERPOLATED" '
                f'classificationMode="2" clip="0">{items}</colorrampshader></rastershader></rasterrenderer>')
    return ("<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n<qgis version=\"3.28\" "
            f"styleCategories=\"Symbology\"><pipe>{body}</pipe></qgis>\n")


VECTOR_QML = {
    "line": ('<qgis version="3.28" styleCategories="Symbology"><renderer-v2 type="singleSymbol"><symbols>'
             '<symbol type="line" name="0" alpha="1"><layer class="SimpleLine"><prop k="line_color" v="{c}"/>'
             '<prop k="line_width" v="{w}"/></layer></symbol></symbols></renderer-v2></qgis>'),
    "fill": ('<qgis version="3.28" styleCategories="Symbology"><renderer-v2 type="singleSymbol"><symbols>'
             '<symbol type="fill" name="0" alpha="1"><layer class="SimpleFill"><prop k="color" v="{c}"/>'
             '<prop k="style" v="{s}"/><prop k="outline_color" v="{o}"/><prop k="outline_width" v="{w}"/>'
             '</layer></symbol></symbols></renderer-v2></qgis>'),
    "point": ('<qgis version="3.28" styleCategories="Symbology"><renderer-v2 type="singleSymbol"><symbols>'
              '<symbol type="marker" name="0" alpha="1"><layer class="SimpleMarker"><prop k="color" v="{c}"/>'
              '<prop k="size" v="{w}"/><prop k="outline_color" v="255,255,255,255"/></layer></symbol></symbols>'
              '</renderer-v2></qgis>'),
}


def vector_qml(kind, colour="31,95,153,255", width="0.6", style="no", outline="215,48,31,255"):
    return VECTOR_QML[kind].format(c=colour, w=width, s=style, o=outline)


def maps_zip(res_modules):
    """{every module's maps} as GeoTIFF + .qml pairs in one zip."""
    out = io.BytesIO()
    used = set()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for mod, r in res_modules.items():
            for title, spec in getattr(r, "rasters", {}).items():
                base = "".join(ch if ch.isalnum() or ch in " -()" else " " for ch in title).strip()
                name, i = base, 2
                while name in used:
                    name = f"{base} {i}"; i += 1
                used.add(name)
                z.writestr(f"maps/{name}.tif", geotiff_bytes(spec))
                z.writestr(f"maps/{name}.qml", qml(spec))
        z.writestr("maps/README.txt", "Each map is a GeoTIFF in the catchment's UTM zone. Drag the .tif files into "
                   "QGIS: each opens with its colours, because the .qml style file with the same name sits next to "
                   "it. Maps are stored at up to 1200 cells on a side, so big catchments are slightly coarser than "
                   "the analysis grid.")
    return out.getvalue()


# ----------------------------------------------------------------------------
# Google Earth KMZ
# ----------------------------------------------------------------------------
def _coords(geom):
    return " ".join(f"{x:.6f},{y:.6f},0" for x, y in geom.coords)


def _poly_kml(geom):
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    parts = []
    for p in polys:
        if p.geom_type != "Polygon":
            continue
        parts.append(f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{_coords(p.exterior)}</coordinates>"
                     f"</LinearRing></outerBoundaryIs></Polygon>")
    return f"<MultiGeometry>{''.join(parts)}</MultiGeometry>"


def kmz_bytes(ct, layers=None):
    """Boundary, outlet, subbasins, streams and point layers for Google Earth."""
    def pm(name, desc, style, geom_kml):
        return (f"<Placemark><name>{escape(str(name))}</name><description>{escape(str(desc))}</description>"
                f"<styleUrl>#{style}</styleUrl>{geom_kml}</Placemark>")
    k = ['<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document>',
         f"<name>{escape(ct.name)}</name>",
         '<Style id="bnd"><LineStyle><color>ff1f30d7</color><width>3</width></LineStyle><PolyStyle><fill>0</fill></PolyStyle></Style>',
         '<Style id="sub"><LineStyle><color>ffffffff</color><width>1</width></LineStyle><PolyStyle><color>4099c2ff</color></PolyStyle></Style>',
         '<Style id="str"><LineStyle><color>ffb56b1f</color><width>2</width></LineStyle></Style>',
         '<Style id="pt"><IconStyle><scale>0.9</scale></IconStyle></Style>']
    k.append("<Folder><name>Catchment</name>")
    k.append(pm(ct.name, f"Area {ct.area_km2:,.1f} km²", "bnd", _poly_kml(ct.boundary.geometry.iloc[0])))
    k.append(pm("Outlet", f"{ct.outlet[1]:.5f} N, {ct.outlet[0]:.5f} E", "pt",
                f"<Point><coordinates>{ct.outlet[0]:.6f},{ct.outlet[1]:.6f},0</coordinates></Point>"))
    k.append("</Folder>")
    if ct.subbasins is not None and len(ct.subbasins):
        k.append("<Folder><name>Subbasins</name>")
        F = "Flows into subbasin (0 = outlet)"
        for _, r in ct.subbasins.iterrows():
            k.append(pm(f"Subbasin {r['Subbasin']}", f"{r['Area (km²)']:,.2f} km², flows into "
                        f"{'the outlet' if r[F] == 0 else 'subbasin ' + str(r[F])}", "sub", _poly_kml(r.geometry)))
        k.append("</Folder>")
    if ct.stream_lines is not None and len(ct.stream_lines):
        k.append("<Folder><name>Streams</name>")
        for _, r in ct.stream_lines.iterrows():
            k.append(pm(f"Stream order {r['Stream order']}", f"Subbasin {r['Subbasin']}", "str",
                        f"<LineString><coordinates>{_coords(r.geometry)}</coordinates></LineString>"))
        k.append("</Folder>")
    for name, g in (layers or {}).items():
        pts = g[g.geometry.geom_type == "Point"] if g is not None and len(g) else []
        if len(pts):
            k.append(f"<Folder><name>{escape(name)}</name>")
            for _, r in pts.head(2000).iterrows():
                k.append(pm(r.get("Name", "") or name, name, "pt",
                            f"<Point><coordinates>{r.geometry.x:.6f},{r.geometry.y:.6f},0</coordinates></Point>"))
            k.append("</Folder>")
    k.append("</Document></kml>")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("doc.kml", "".join(k))
    return out.getvalue()
