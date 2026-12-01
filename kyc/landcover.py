"""Module 4: Land use / land cover, and Module 5: Crops and irrigation."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .common import (ModuleResult, plot_raster, class_area_table, stac_search, warp_to_grid,
                     mosaic_collection, rasterize_mask)

WORLDCOVER = [(10, "Tree cover", "#006400"), (20, "Shrubland", "#ffbb22"), (30, "Grassland", "#ffff4c"),
              (40, "Cropland", "#f096ff"), (50, "Built-up", "#fa0000"), (60, "Bare or sparse vegetation", "#b4b4b4"),
              (70, "Snow and ice", "#f0f0f0"), (80, "Permanent water", "#0064c8"),
              (90, "Herbaceous wetland", "#0096a0"), (95, "Mangroves", "#00cf75"), (100, "Moss and lichen", "#fae6a0")]
IOLULC = [(1, "Water", "#419bdf"), (2, "Trees", "#397d49"), (4, "Flooded vegetation", "#7a87c6"),
          (5, "Crops", "#e49635"), (7, "Built area", "#c4281b"), (8, "Bare ground", "#a59b8f"),
          (9, "Snow and ice", "#a8ebff"), (10, "Clouds", "#616161"), (11, "Rangeland", "#e3e2c3")]


def lulc_grid(ct):
    """Land cover is read at the DEM grid, but never finer than 30 m."""
    return ct.grid if ct.grid.res >= 30 else ct.grid.coarser(30)


def fetch_worldcover(grid, year=2021):
    """ESA WorldCover from its free AWS copy (most common class in each cell)."""
    from .dem import build_worldcover
    a = build_worldcover(grid, year)
    a[a == 0] = np.nan
    return a


def fetch_iolulc(grid, year):
    items = stac_search("io-lulc-annual-v02", grid.bounds_wgs84(), datetime=f"{year}-01-01/{year}-12-31")
    if not items:
        return None
    return mosaic_collection("io-lulc-annual-v02", "data", grid, resampling="mode", items=items)


def ndvi_stack(grid, start_year, end_year, progress=None, mask=None):
    """MODIS 16-day NDVI (250 m) for each date, as a (time, rows, cols) array."""
    items = stac_search("modis-13Q1-061", grid.bounds_wgs84(),
                        datetime=f"{start_year}-01-01/{end_year}-12-31", limit=2000)
    if not items:
        raise RuntimeError("No MODIS NDVI scenes found.")
    by_date = {}
    for it in items:
        d = it.datetime or pd.to_datetime(it.properties.get("start_datetime"))
        by_date.setdefault(pd.Timestamp(d).tz_localize(None).normalize(), []).append(it)
    dates = sorted(by_date)
    stack = np.full((len(dates),) + grid.shape, np.nan, dtype="float32")
    if progress:
        progress(f"MODIS NDVI: reading {len(dates)} dates, 8 at a time…")

    def one(i):
        for it in by_date[dates[i]]:
            a = warp_to_grid(it.assets["250m_16_days_NDVI"].href, grid, "bilinear", nodata=-3000)
            fill = np.isnan(stack[i]) & ~np.isnan(a)
            stack[i][fill] = a[fill] * 0.0001
    from .prefetch import pmap
    pmap(one, range(len(dates)), workers=8)
    stack[(stack < -0.2) | (stack > 1)] = np.nan
    return pd.DatetimeIndex(dates), stack


# ----------------------------------------------------------------------------
# Land use / land cover
# ----------------------------------------------------------------------------
def run_landcover(ct, progress=None, io_years=None):
    r = ModuleResult("Land use and land cover")
    g = lulc_grid(ct)
    m = rasterize_mask(ct.boundary, g)
    if progress: progress("Reading ESA WorldCover 10 m land cover…")
    from . import prefetch as P
    wc = P.get(("worldcover", P.grid_key(g)), fetch_worldcover, g)
    wc_m = np.where(m, wc, np.nan)
    t = class_area_table(wc, m, WORLDCOVER, g.cell_area_km2, "Land cover class")
    r.tables["ESA WorldCover 2021 land cover"] = t
    r.fig("Land cover map (ESA WorldCover 2021)", plot_raster(wc_m, g, ct.boundary, "Land cover, ESA WorldCover 2021",
                                                              classes=WORLDCOVER, streams=None))
    if not t.empty:
        top = t.sort_values("Area (km²)", ascending=False).iloc[0]
        r.metric("Main land cover", top["Land cover class"], f"{top['Share of catchment (%)']} %")
        for nm in ["Tree cover", "Cropland", "Built-up", "Permanent water"]:
            v = t.loc[t["Land cover class"] == nm, "Share of catchment (%)"]
            r.metric(f"{nm} share", float(v.iloc[0]) if len(v) else 0.0, "%")
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        cols = {c[1]: c[2] for c in WORLDCOVER}
        tt = t.sort_values("Area (km²)")
        ax.barh(tt["Land cover class"], tt["Share of catchment (%)"], color=[cols[c] for c in tt["Land cover class"]],
                edgecolor="grey", lw=0.4)
        ax.set_xlabel("Share of catchment (%)"); ax.set_title("Land cover shares (ESA WorldCover 2021)")
        r.fig("Land cover shares", fig)
    r.extra["worldcover"] = wc
    r.extra["lulc_grid"] = g
    r.extra["lulc_mask"] = m

    # change over time with the Esri / Impact Observatory annual maps
    if io_years is None:
        io_years = list(range(2017, 2025))
    series = {}
    maps = {}
    from .prefetch import pmap
    if progress and io_years: progress(f"Reading Esri 10 m land cover for {len(io_years)} years, 4 at a time…")

    def one(y):
        try:
            return fetch_iolulc(g, y)
        except Exception:  # noqa: BLE001
            return None
    got = dict(zip(io_years, pmap(one, io_years, workers=4)))
    for y in io_years:
        a = got[y]
        if a is None or np.isnan(a[m]).all():
            continue
        maps[y] = a
        series[y] = class_area_table(a, m, IOLULC, g.cell_area_km2, "Class").set_index("Class")["Area (km²)"]
    if len(series) >= 2:
        ts = pd.DataFrame(series).fillna(0).T
        ts.index.name = "Year"
        r.tables["Land cover area by year, Esri 10 m (km²)"] = ts.round(2).reset_index()
        y0, y1 = min(maps), max(maps)
        a0, a1 = maps[y0], maps[y1]
        names = {c[0]: c[1] for c in IOLULC}
        codes = [c[0] for c in IOLULC if c[0] != 10]
        mat = pd.DataFrame(0.0, index=[names[c] for c in codes], columns=[names[c] for c in codes])
        for c0 in codes:
            s0 = (a0 == c0) & m
            if not s0.any():
                continue
            for c1 in codes:
                mat.loc[names[c0], names[c1]] = np.sum(s0 & (a1 == c1)) * g.cell_area_km2
        mat = mat.loc[(mat.sum(axis=1) > 0), (mat.sum(axis=0) > 0)].round(2)
        mat.index.name = f"From {y0} (rows) to {y1} (columns), km²"
        r.tables[f"Land cover change matrix {y0} to {y1}"] = mat.reset_index()
        changed = np.sum((a0 != a1) & m & ~np.isnan(a0) & ~np.isnan(a1)) * g.cell_area_km2
        r.metric(f"Area that changed class {y0}–{y1}", round(changed, 2), "km²")
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        cols = {c[1]: c[2] for c in IOLULC}
        for c in ts.columns:
            if ts[c].max() > 0:
                ax.plot(ts.index, ts[c], "-o", ms=3, color=cols.get(c, "k"), label=c)
        ax.set_ylabel("Area (km²)"); ax.set_title("Land cover change (Esri 10 m annual maps)")
        ax.legend(fontsize=7, ncol=2, frameon=False); ax.grid(alpha=0.3)
        r.fig("Land cover change over years", fig)
        r.fig(f"Land cover map {y1} (Esri)", plot_raster(np.where(m, a1, np.nan), g, ct.boundary,
                                                       f"Land cover, Esri 10 m {y1}", classes=IOLULC))
        crops_series = ts["Crops"] if "Crops" in ts else None
        r.extra["crop_series"] = crops_series
        r.extra["io_latest"] = a1
    elif io_years:
        r.errors.append("The Esri annual land cover maps could not be read, so change over time is not shown.")
    else:
        r.notes.append("Land cover change since 2017 (Esri 10 m maps) is part of the Full report.")
    r.notes.append("ESA WorldCover and the Esri (Impact Observatory) maps use different methods and class lists, "
                   "so compare years within one product, not across products.")
    return r


# ----------------------------------------------------------------------------
# Greenness, crops and irrigation
# ----------------------------------------------------------------------------
def run_crops(ct, lc_result=None, start_year=2021, end_year=2023, progress=None, water_layers=None):
    r = ModuleResult("Crops and irrigation")
    g = ct.grid.coarser(250)
    m = rasterize_mask(ct.boundary, g)
    if m.sum() == 0:
        m = rasterize_mask(ct.boundary.buffer(0.002), g)
    # cropland fraction on the 250 m grid
    if progress: progress("Working out cropland on a 250 m grid…")
    if lc_result is not None and "worldcover" in lc_result.extra:
        from rasterio.warp import reproject
        from rasterio.enums import Resampling
        lg = lc_result.extra["lulc_grid"]
        crop = (lc_result.extra["worldcover"] == 40).astype("float32")
        frac = np.full(g.shape, np.nan, dtype="float32")
        reproject(crop, frac, src_transform=lg.transform, src_crs=lg.crs, dst_transform=g.transform,
                  dst_crs=g.crs, resampling=Resampling.average)
    else:
        wc = fetch_worldcover(g)
        frac = (wc == 40).astype("float32")
    cropland = (frac >= 0.5) & m

    from . import prefetch as P
    if progress: progress(f"MODIS NDVI {start_year}–{end_year} (may already be downloading in the background)…")
    dates, stack = P.get(("ndvi", P.grid_key(g), start_year, end_year), ndvi_stack, g, start_year, end_year)
    mean_all = np.array([np.nanmean(s[m]) if np.any(~np.isnan(s[m])) else np.nan for s in stack])
    mean_crop = np.array([np.nanmean(s[cropland]) if cropland.any() and np.any(~np.isnan(s[cropland])) else np.nan
                          for s in stack])
    ts = pd.DataFrame({"Date": dates, "Mean NDVI, whole catchment": mean_all.round(4),
                       "Mean NDVI, cropland": mean_crop.round(4)})
    r.tables["NDVI time series (MODIS 250 m)"] = ts

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(dates, mean_all, color="#1a9850", label="Whole catchment")
    if cropland.any():
        ax.plot(dates, mean_crop, color="#e08214", label="Cropland only")
    for y in range(start_year, end_year + 1):
        ax.axvspan(pd.Timestamp(f"{y}-07-01"), pd.Timestamp(f"{y}-10-31"), color="#c7e9c0", alpha=0.35, lw=0)
        ax.axvspan(pd.Timestamp(f"{y}-11-01"), pd.Timestamp(f"{y + 1}-03-31"), color="#fdd0a2", alpha=0.25, lw=0)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.set_ylabel("NDVI"); ax.set_title("Greenness through the seasons (green band kharif, orange band rabi)")
    ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.3)
    r.fig("NDVI through the seasons", fig)

    # annual mean NDVI map (used for erosion C factor too)
    mean_ndvi = np.nanmean(stack, axis=0)
    r.extra["ndvi_mean"] = mean_ndvi
    r.extra["ndvi_grid"] = g
    r.fig("Mean NDVI map", plot_raster(np.where(m, mean_ndvi, np.nan), g, ct.boundary,
                                       f"Mean NDVI {start_year}–{end_year}", cmap="RdYlGn", vmin=0, vmax=0.9, label="NDVI"))
    r.metric("Mean NDVI", round(float(np.nanmean(mean_ndvi[m])), 3), f"{start_year}–{end_year}")

    # cropping seasons per pixel, per agricultural year (June to May)
    seasons = {"Kharif (Jul–Oct)": [7, 8, 9, 10], "Rabi (Nov–Mar)": [11, 12, 1, 2, 3], "Zaid / summer (Apr–Jun)": [4, 5, 6]}
    counts = []
    season_hits = {k: [] for k in seasons}
    for y in range(start_year, end_year):
        sel_year = (dates >= pd.Timestamp(f"{y}-06-01")) & (dates < pd.Timestamp(f"{y + 1}-06-01"))
        if sel_year.sum() < 15:
            continue
        ymin = np.nanmin(stack[sel_year], axis=0)
        n = np.zeros(g.shape, dtype="float32")
        for sname, ms in seasons.items():
            sel = sel_year & dates.month.isin(ms)
            if not sel.any():
                continue
            peak = np.nanmax(stack[sel], axis=0)
            hit = (peak >= 0.40) & ((peak - ymin) >= 0.15)
            season_hits[sname].append(hit)
            n += hit
        counts.append(n)
    if counts and cropland.any():
        inten = np.round(np.nanmean(np.stack(counts), axis=0))
        inten[~cropland] = np.nan
        ca = g.cell_area_km2
        rows = []
        for v, nm in [(0, "Fallow or very low greenness"), (1, "Single cropped"), (2, "Double cropped"), (3, "Triple cropped")]:
            a = np.sum(inten == v) * ca
            rows.append({"Cropping intensity class": nm, "Cropland area (km²)": round(a, 2),
                         "Share of cropland (%)": round(100 * a / (cropland.sum() * ca), 1)})
        r.tables["Cropping intensity (estimated)"] = pd.DataFrame(rows)
        ci = np.nansum([(v) * np.sum(inten == v) for v in (1, 2, 3)]) / max(np.sum(inten >= 1), 1)
        r.metric("Cropping intensity (estimated)", round(100 * ci, 0), "% (100 = one crop a year)")
        r.fig("Cropping intensity map", plot_raster(inten, g, ct.boundary, "Cropping intensity (estimated from NDVI)",
                                                    classes=[(0, "Fallow / low", "#d9d9d9"), (1, "Single crop", "#fee391"),
                                                             (2, "Double crop", "#fe9929"), (3, "Triple crop", "#993404")]))
        # dry-season cropping = likely irrigated
        dry = []
        for k in ["Rabi (Nov–Mar)", "Zaid / summer (Apr–Jun)"]:
            if season_hits[k]:
                dry.append(np.mean(np.stack(season_hits[k]), axis=0) >= 0.5)
        if dry:
            irr = np.logical_or.reduce(dry) & cropland
            irr_km2 = irr.sum() * ca
            crop_km2 = cropland.sum() * ca
            r.metric("Cropland area (WorldCover)", round(crop_km2, 1), "km²")
            r.metric("Likely irrigated cropland", round(irr_km2, 1), f"km² ({100 * irr_km2 / crop_km2:.0f} % of cropland)")
            imap = np.where(cropland, np.where(irr, 2, 1), np.nan)
            imap[~m] = np.nan
            r.fig("Likely irrigated cropland map", plot_raster(imap, g, ct.boundary,
                                                               "Cropland: rain-fed vs likely irrigated (estimate)",
                                                               classes=[(1, "Mainly rain-fed (kharif only)", "#fdd49e"),
                                                                        (2, "Likely irrigated (green in dry season)", "#0868ac")],
                                                               streams=(water_layers or {}).get("Canals (OSM)")))
            r.tables["Season-wise cropped area (estimated)"] = pd.DataFrame([
                {"Season": k, "Mean cropped area (km²)": round(float(np.mean([np.sum(h & cropland) for h in v])) * ca, 2)}
                for k, v in season_hits.items() if v])
    elif not cropland.any():
        r.notes.append("There is almost no cropland in this catchment, so cropping intensity is not estimated.")
    if lc_result is not None and lc_result.extra.get("crop_series") is not None:
        cs = lc_result.extra["crop_series"]
        r.tables["Cropland area by year, Esri 10 m"] = cs.round(2).rename("Crops (km²)").reset_index()
    r.notes.append("Crop seasons are found from MODIS NDVI: a season counts as cropped when greenness peaks above 0.40 and "
                   "rises at least 0.15 above the year's lowest value. Cropland that stays green in rabi or summer is "
                   "marked 'likely irrigated'. This is an estimate; it cannot tell crop types apart, and areas with "
                   "north-east monsoon rain (for example Tamil Nadu) can grow rabi crops without irrigation.")
    return r
