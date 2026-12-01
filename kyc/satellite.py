"""Sentinel-2 photo and water map of the catchment (Microsoft Planetary Computer, free, no login).

* True colour from the ready-made 'visual' asset (8-bit RGB)
* NDWI = (green − near infrared) / (green + near infrared)  (McFeeters 1996): open water is above 0
* Clouds and shadows removed with the scene classification layer (SCL); several scenes are stacked,
  least cloudy first, until the catchment is filled
"""
import math

import numpy as np

from .common import Grid, stac_search, warp_to_grid, rasterize_mask

SEASONS = {"Dry season (January–April)": ("01-01", "04-30"),
           "After the monsoon (October–December)": ("10-01", "12-31"),
           "Monsoon (June–September, often cloudy)": ("06-01", "09-30")}
BAD_SCL = (0, 1, 3, 8, 9, 10)          # no data, saturated, cloud shadow, cloud (medium, high), cirrus
MAX_CELLS = 1_500_000
MAX_SCENES = 14


def sat_grid(ct, max_cells=MAX_CELLS):
    b = ct.grid.bounds
    area = (b[2] - b[0]) * (b[3] - b[1])
    res = max(10.0, math.ceil(math.sqrt(area / max_cells) / 10) * 10)
    return Grid.from_bounds(ct.grid.crs, b, res)


def _offset(item):
    base = str(item.properties.get("s2:processing_baseline", "00.00"))
    try:
        return 1000.0 if float(base) >= 4.0 else 0.0
    except ValueError:
        return 0.0


def fetch(ct, year, season, progress=None, max_cloud=30):
    say = progress or (lambda *_: None)
    g = sat_grid(ct)
    a, b = SEASONS[season]
    say(f"Looking for Sentinel-2 scenes, {season.split(' (')[0].lower()} {year}…")
    items = stac_search("sentinel-2-l2a", g.bounds_wgs84(), datetime=f"{year}-{a}/{year}-{b}",
                        query={"eo:cloud_cover": {"lt": max_cloud}}, limit=200)
    if not items:
        raise RuntimeError("No Sentinel-2 scene with less than "
                           f"{max_cloud} % cloud was found for this season. Try another season or year.")
    items = sorted(items, key=lambda it: it.properties.get("eo:cloud_cover", 100))
    mask = rasterize_mask(ct.boundary, g)
    rgb = np.full((3,) + g.shape, np.nan, dtype="float32")
    green = np.full(g.shape, np.nan, dtype="float32")
    nir = np.full(g.shape, np.nan, dtype="float32")
    used = []
    for k, it in enumerate(items[:MAX_SCENES]):
        need = mask & np.isnan(green)
        if not need.any():
            break
        say(f"Reading scene {k + 1} ({it.datetime:%d %b %Y}, {it.properties.get('eo:cloud_cover', 0):.0f} % cloud)…")
        try:
            scl = warp_to_grid(it.assets["SCL"].href, g, resampling="nearest")
            ok = need & ~np.isnan(scl) & ~np.isin(scl, BAD_SCL)
            if not ok.any():
                continue
            off = _offset(it)
            gr = warp_to_grid(it.assets["B03"].href, g) - off
            nr = warp_to_grid(it.assets["B08"].href, g) - off
            fill = ok & ~np.isnan(gr) & ~np.isnan(nr)
            if not fill.any():
                continue
            green[fill], nir[fill] = gr[fill], nr[fill]
            for i in range(3):
                band = warp_to_grid(it.assets["visual"].href, g, band=i + 1, nodata=0)
                rgb[i][fill] = band[fill]
            used.append({"Date": f"{it.datetime:%Y-%m-%d}", "Scene": it.id,
                         "Cloud (%)": round(float(it.properties.get("eo:cloud_cover", 0)), 1),
                         "Share of catchment filled (%)": round(100 * fill.sum() / max(mask.sum(), 1), 1)})
        except Exception:  # noqa: BLE001  a broken scene should not stop the others
            continue
    if not used:
        raise RuntimeError("The Sentinel-2 scenes found were cloudy over the catchment. Try another season or year.")
    with np.errstate(invalid="ignore", divide="ignore"):
        ndwi = (green - nir) / (green + nir)
    ndwi = np.clip(ndwi, -1, 1).astype("float32")
    return dict(grid=g, mask=mask, rgb=rgb, ndwi=ndwi, scenes=used, year=year, season=season)


def rgb_uint8(rgb, stretch=True):
    """(3, rows, cols) float -> (rows, cols, 4) uint8 with transparency where empty."""
    a = np.moveaxis(rgb, 0, -1)
    empty = np.isnan(a).any(axis=-1)
    a = np.nan_to_num(a, nan=0.0)
    if stretch and (~empty).any():
        lo, hi = np.percentile(a[~empty], [1, 99])
        a = (a - lo) / max(hi - lo, 1) * 255
    out = np.zeros(a.shape[:2] + (4,), dtype="uint8")
    out[..., :3] = np.clip(a, 0, 255).astype("uint8")
    out[..., 3] = np.where(empty, 0, 255)
    return out


def water_stats(sat, threshold=0.0):
    m, nd = sat["mask"], sat["ndwi"]
    seen = m & ~np.isnan(nd)
    water = seen & (nd > threshold)
    cell = sat["grid"].cell_area_km2
    return {"Water area (km²)": float(water.sum() * cell),
            "Share of catchment under water (%)": float(100 * water.sum() / max(seen.sum(), 1)),
            "Cloud-free share of catchment (%)": float(100 * seen.sum() / max(m.sum(), 1))}, water


def figure(sat, ct, what="photo", threshold=0.0):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    g = sat["grid"]
    b = g.bounds
    ext = (b[0], b[2], b[1], b[3])
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    if what == "photo":
        ax.imshow(rgb_uint8(sat["rgb"]), extent=ext, interpolation="bilinear")
        title = "Sentinel-2 true colour"
    elif what == "ndwi":
        im = ax.imshow(np.where(sat["mask"], sat["ndwi"], np.nan), extent=ext, cmap="RdBu", vmin=-0.6, vmax=0.6)
        fig.colorbar(im, ax=ax, shrink=0.7, label="NDWI (water above 0)")
        title = "Water index (NDWI)"
    else:
        _, water = water_stats(sat, threshold)
        ax.imshow(rgb_uint8(sat["rgb"]), extent=ext, interpolation="bilinear", alpha=0.55)
        ax.imshow(np.where(water, 1, np.nan), extent=ext, cmap=ListedColormap(["#0a5bd6"]), interpolation="nearest")
        title = f"Open water (NDWI above {threshold:g})"
    ct.boundary.to_crs(g.crs).boundary.plot(ax=ax, color="#e8a33d", lw=1.6)
    if ct.stream_lines is not None and what != "photo":
        try:
            ct.stream_lines.to_crs(g.crs).plot(ax=ax, color="#7fb2e5", lw=0.6)
        except Exception:  # noqa: BLE001
            pass
    ax.set_axis_off()
    ax.set_title(f"{title}, {sat['season'].split(' (')[0].lower()} {sat['year']}", fontsize=10)
    fig.tight_layout()
    return fig


def geotiff(sat, which="rgb"):
    import rasterio
    from rasterio.io import MemoryFile
    g = sat["grid"]
    if which == "rgb":
        a = np.moveaxis(rgb_uint8(sat["rgb"])[..., :3], -1, 0)
        prof = dict(count=3, dtype="uint8", nodata=0)
    else:
        a = np.where(np.isfinite(sat["ndwi"]), sat["ndwi"], -9999).astype("float32")[None]
        prof = dict(count=1, dtype="float32", nodata=-9999)
    prof.update(driver="GTiff", height=g.shape[0], width=g.shape[1], crs=g.crs, transform=g.transform, compress="deflate")
    with rasterio.Env(), MemoryFile() as mf:
        with mf.open(**prof) as d:
            d.write(a)
        return mf.read()
