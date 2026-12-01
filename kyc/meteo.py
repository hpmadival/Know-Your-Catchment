"""Module 2: Meteorology (rainfall, temperature, evapotranspiration, extremes, trends, drought)."""
import math
import tempfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
from shapely.geometry import box

from .common import ModuleResult, HTTP_HEADERS
from .stats import trend_table, spi, spi_class_table

POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
POWER_PARAMS = ["PRECTOTCORR", "T2M", "T2M_MAX", "T2M_MIN", "RH2M", "WS2M", "ALLSKY_SFC_SW_DWN"]
POWER_NAMES = {"PRECTOTCORR": "Rainfall (mm)", "T2M": "Mean temperature (°C)",
               "T2M_MAX": "Maximum temperature (°C)", "T2M_MIN": "Minimum temperature (°C)",
               "RH2M": "Relative humidity (%)", "WS2M": "Wind speed at 2 m (m/s)",
               "ALLSKY_SFC_SW_DWN": "Solar radiation (MJ/m²/day)"}
SEASONS = {"Winter (Jan–Feb)": [1, 2], "Pre-monsoon (Mar–May)": [3, 4, 5],
           "South-west monsoon (Jun–Sep)": [6, 7, 8, 9], "Post-monsoon (Oct–Dec)": [10, 11, 12]}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ----------------------------------------------------------------------------
# Which grid cells cover the catchment, and how much of each
# ----------------------------------------------------------------------------
def cell_weights(poly, lons, lats, step):
    rows = []
    for lo in lons:
        for la in lats:
            cell = box(lo - step / 2, la - step / 2, lo + step / 2, la + step / 2)
            a = cell.intersection(poly).area
            if a > 0:
                rows.append((lo, la, a))
    if not rows:
        c = poly.centroid
        lo = lons[np.argmin(np.abs(np.asarray(lons) - c.x))]
        la = lats[np.argmin(np.abs(np.asarray(lats) - c.y))]
        rows = [(lo, la, 1.0)]
    df = pd.DataFrame(rows, columns=["lon", "lat", "w"])
    df["w"] = df["w"] / df["w"].sum()
    return df


# ----------------------------------------------------------------------------
# NASA POWER
# ----------------------------------------------------------------------------
def power_point(lon, lat, start, end):
    r = requests.get(POWER_URL, params={
        "parameters": ",".join(POWER_PARAMS), "community": "AG", "longitude": round(lon, 4),
        "latitude": round(lat, 4), "start": f"{start}0101", "end": f"{end}1231", "format": "JSON"},
        headers=HTTP_HEADERS, timeout=120)
    r.raise_for_status()
    p = r.json()["properties"]["parameter"]
    df = pd.DataFrame({k: pd.Series(v) for k, v in p.items()})
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    return df.replace(-999.0, np.nan).replace(-99.0, np.nan)


def power_catchment(poly, start, end, progress=None, max_cells=16):
    step = 0.5
    b = poly.bounds
    lons = np.arange(math.floor(b[0] / step) * step + step / 2, b[2] + step, step)
    lats = np.arange(math.floor(b[1] / step) * step + step / 2, b[3] + step, step)
    w = cell_weights(poly, lons, lats, step)
    if len(w) > max_cells:
        w = w.sort_values("w", ascending=False).head(max_cells)
        w["w"] = w["w"] / w["w"].sum()
    from .prefetch import pmap
    if progress: progress(f"NASA POWER: {len(w)} cell(s) at once…")
    rows = list(w.itertuples())
    parts = pmap(lambda r: power_point(r.lon, r.lat, start, end) * r.w, rows, workers=4)
    total = None
    for d in parts:
        total = d if total is None else total.add(d, fill_value=0)
    total = total.rename(columns=POWER_NAMES)
    return total, len(w)


# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Evapotranspiration
# ----------------------------------------------------------------------------
def extraterrestrial_radiation(lat_deg, doy):
    phi = math.radians(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    dec = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    return (24 * 60 / np.pi) * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))


def pet_hargreaves(tmax, tmin, ra):
    tmean = (tmax + tmin) / 2
    return np.maximum(0.0023 * (tmean + 17.8) * np.sqrt(np.maximum(tmax - tmin, 0)) * ra * 0.408, 0)


def pet_penman_monteith(tmax, tmin, rh, u2, rs, ra, elev):
    """FAO-56 Penman-Monteith reference evapotranspiration (mm/day)."""
    tmean = (tmax + tmin) / 2
    p = 101.3 * ((293 - 0.0065 * elev) / 293) ** 5.26
    gamma = 0.000665 * p
    es_f = lambda t: 0.6108 * np.exp(17.27 * t / (t + 237.3))
    es = (es_f(tmax) + es_f(tmin)) / 2
    ea = es * np.clip(rh, 0, 100) / 100
    delta = 4098 * es_f(tmean) / (tmean + 237.3) ** 2
    rso = (0.75 + 2e-5 * elev) * ra
    rns = 0.77 * rs
    ratio = np.clip(rs / np.where(rso > 0, rso, np.nan), 0.25, 1.0)
    rnl = 4.903e-9 * (((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2) * \
        (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0))) * (1.35 * ratio - 0.35)
    rn = rns - rnl
    et0 = (0.408 * delta * rn + gamma * 900 / (tmean + 273) * u2 * (es - ea)) / (delta + gamma * (1 + 0.34 * u2))
    return np.maximum(et0, 0)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
MAX_SUBBASIN_SITES = 100


def get_daily(ct, start, end, progress=None, elev=None, power_cells=1, subbasins=True):
    """One daily table for the catchment, using the IMD Data Puller engine (imd_tools.pull_data) for IMD
    rainfall (0.25°) and temperature (1°), area-weighted, for the catchment and every subbasin; NASA POWER
    for humidity, wind and sunshine; and two PET estimates."""
    from . import imd_tools as T
    from .weather import IMD_DIR
    say = progress or (lambda m: None)
    poly = ct.boundary.geometry.iloc[0]
    info = {}
    say("NASA POWER: humidity, wind and sunshine…")
    from . import prefetch as P
    power, n = P.get(("power", poly.wkb_hex[:200], len(poly.wkb), start, end, power_cells), power_catchment,
                     poly, start, end, progress, max_cells=power_cells)
    info["power_cells"] = n
    df = power.copy()
    df["Rainfall source"] = "NASA POWER (IMD not available)"
    sites = [T.Site("Catchment", poly)]
    sb = getattr(ct, "subbasins", None)
    if subbasins and sb is not None and 1 < len(sb) <= MAX_SUBBASIN_SITES:
        sites += [T.Site(f"Subbasin {int(r['Subbasin'])}", r.geometry) for _, r in sb.iterrows()]
    elif subbasins and sb is not None and len(sb) > MAX_SUBBASIN_SITES:
        info["sub_note"] = (f"Weather for each subbasin is made only up to {MAX_SUBBASIN_SITES} subbasins; "
                            "choose a bigger stream threshold to get it.")
    try:
        from . import imd_pack
        pack = imd_pack.open_pack(sites, ["rain", "tmax", "tmin"], IMD_DIR, say=say)
        info["imd_pack"] = pack is not None
        res = T.pull_data(sites, ["rain", "tmax", "tmin"], int(start), int(end), IMD_DIR, add_pet=True, parallel=5,
                          pack=pack,
                          progress=lambda f, m: say(f"IMD: {m} ({100 * f:.0f} %)"))
        info["imd_result"] = res
        info["imd_problems"] = res.problems
        info["imd_notes"] = res.notes
        c = res.daily["Catchment"]
        rain_col = T.VARIABLES["rain"]["column"]
        if rain_col in c and c[rain_col].notna().any():
            df["Rainfall (mm)"] = c[rain_col].reindex(df.index).fillna(df["Rainfall (mm)"])
            df["Rainfall source"] = "IMD 0.25° gridded"
            gaps = int(c[rain_col].reindex(df.index).isna().sum())
            if gaps:
                info["imd_gap_days"] = gaps
        for v, col in (("tmax", "Maximum temperature (°C)"), ("tmin", "Minimum temperature (°C)")):
            k = T.VARIABLES[v]["column"]
            if k in c and c[k].notna().any():
                df[col] = c[k].reindex(df.index).fillna(df[col])
                info["imd_temp"] = True
        df["Mean temperature (°C)"] = (df["Maximum temperature (°C)"] + df["Minimum temperature (°C)"]) / 2
        if len(sites) > 1:
            info["sub_rain"] = pd.DataFrame({s.name: res.daily[s.name][rain_col] for s in sites[1:]
                                             if rain_col in res.daily[s.name]})
    except Exception as e:  # noqa: BLE001
        info["imd_error"] = str(e)[:220]
    lat = poly.centroid.y
    doy = df.index.dayofyear.values
    ra = extraterrestrial_radiation(lat, doy)
    df["PET Hargreaves (mm)"] = pet_hargreaves(df["Maximum temperature (°C)"].values,
                                               df["Minimum temperature (°C)"].values, ra)
    df["PET Penman-Monteith (mm)"] = pet_penman_monteith(
        df["Maximum temperature (°C)"].values, df["Minimum temperature (°C)"].values,
        df["Relative humidity (%)"].values, df["Wind speed at 2 m (m/s)"].values,
        df["Solar radiation (MJ/m²/day)"].values, ra, elev or 0)
    df.index.name = "Date"
    return df, info


def imd_cell_figure(ct, cm, var):
    """One IMD grid (rain 0.25° or temperature 1°): each cell coloured by its long-term value, with the
    share of the catchment it covers written in it."""
    from shapely.geometry import box as _box
    import geopandas as gpd
    from . import imd_tools as T
    step = T.VARIABLES[var]["grid"].step
    h = step / 2
    value_col = cm.columns[-1]
    ok = cm["Has data"].astype(bool) & cm[value_col].notna()
    g = gpd.GeoDataFrame(cm.assign(geometry=[_box(lo - h, la - h, lo + h, la + h)
                                             for lo, la in zip(cm["Longitude"], cm["Latitude"])]), crs="EPSG:4326")
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    if (~ok).any():
        g[~ok].plot(ax=ax, color="#e0e0e0", edgecolor="#777777", linewidth=0.5)
    vals = cm.loc[ok, value_col]
    lo, hi = (float(vals.min()), float(vals.max())) if len(vals) else (0.0, 1.0)
    if hi - lo < 1e-6:
        lo, hi = lo - (50 if var == "rain" else 1), hi + (50 if var == "rain" else 1)
    g[ok].plot(ax=ax, column=value_col, cmap="Blues" if var == "rain" else "OrRd", edgecolor="#555555",
               linewidth=0.6, legend=True, vmin=lo, vmax=hi, legend_kwds={"label": value_col, "shrink": 0.7})
    ct.boundary.boundary.plot(ax=ax, color="#d7301f", linewidth=1.5)
    for lo, la, v, w in zip(cm["Longitude"], cm["Latitude"], cm[value_col], cm["Weight"]):
        if np.isfinite(v):
            ax.text(lo, la, f"{v:,.0f}\n{100 * w:.0f} %" if var == "rain" else f"{v:.1f}\n{100 * w:.0f} %",
                    ha="center", va="center", fontsize=7)
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    what = "rainfall, 0.25°" if var == "rain" else "maximum temperature, 1°"
    ax.set_title(f"IMD {what} cells: long-term value and share of the catchment", fontsize=10)
    return fig


def max_run(bool_series):
    best = cur = 0
    for v in bool_series:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def run(ct, daily, info=None):
    r = ModuleResult("Meteorology")
    info = info or {}
    P = daily["Rainfall (mm)"]
    years = sorted(set(daily.index.year))
    # drop incomplete years
    counts = daily.groupby(daily.index.year)["Rainfall (mm)"].count()
    full = [y for y in years if counts.get(y, 0) >= 330]
    d = daily[daily.index.year.isin(full)]
    if d.empty:
        raise RuntimeError("No complete years of data were returned.")
    P = d["Rainfall (mm)"]
    wet = P[P >= 1.0]
    p95 = np.nanpercentile(wet, 95) if len(wet) else np.nan

    ann = []
    for y, g in d.groupby(d.index.year):
        p = g["Rainfall (mm)"]
        rx5 = p.rolling(5).sum().max()
        row = {"Year": y, "Annual rainfall (mm)": p.sum(),
               "Rainy days (≥ 2.5 mm)": int((p >= 2.5).sum()),
               "Wettest day, Rx1day (mm)": p.max(), "Wettest 5 days, Rx5day (mm)": rx5,
               "Heavy rain days, R10mm": int((p >= 10).sum()), "Very heavy rain days, R20mm": int((p >= 20).sum()),
               "Rain on very wet days, R95p (mm)": p[p > p95].sum(),
               "Longest dry spell, CDD (days)": max_run(p < 1), "Longest wet spell, CWD (days)": max_run(p >= 1),
               "Rain per wet day, SDII (mm/day)": p[p >= 1].mean(),
               "Mean maximum temperature (°C)": g["Maximum temperature (°C)"].mean(),
               "Mean minimum temperature (°C)": g["Minimum temperature (°C)"].mean(),
               "Mean temperature (°C)": g["Mean temperature (°C)"].mean(),
               "Hottest day (°C)": g["Maximum temperature (°C)"].max(),
               "Coldest night (°C)": g["Minimum temperature (°C)"].min(),
               "PET Penman-Monteith (mm)": g["PET Penman-Monteith (mm)"].sum(),
               "PET Hargreaves (mm)": g["PET Hargreaves (mm)"].sum()}
        for sname, ms in SEASONS.items():
            row[f"{sname} rainfall (mm)"] = p[p.index.month.isin(ms)].sum()
        ann.append(row)
    ann = pd.DataFrame(ann).round(2)
    r.tables["Yearly summary"] = ann

    # monthly climatology
    mon = d.resample("MS").agg({"Rainfall (mm)": "sum", "Maximum temperature (°C)": "mean",
                                "Minimum temperature (°C)": "mean", "PET Penman-Monteith (mm)": "sum",
                                "Relative humidity (%)": "mean", "Wind speed at 2 m (m/s)": "mean",
                                "Solar radiation (MJ/m²/day)": "mean"})
    clim = mon.groupby(mon.index.month).mean()
    clim.index = MONTHS[:len(clim)]
    clim.index.name = "Month"
    clim["Rainy days (≥ 2.5 mm)"] = d.groupby(d.index.month)["Rainfall (mm)"].apply(lambda s: (s >= 2.5).sum()).values / len(full)
    r.tables["Monthly averages"] = clim.round(2).reset_index()

    # seasons
    meanP = ann["Annual rainfall (mm)"].mean()
    srows = []
    for sname in SEASONS:
        c = f"{sname} rainfall (mm)"
        v = ann[c]
        srows.append({"Season": sname, "Mean rainfall (mm)": round(v.mean(), 1),
                      "Share of yearly rain (%)": round(100 * v.mean() / meanP, 1),
                      "Year-to-year variation, CV (%)": round(100 * v.std() / v.mean(), 1) if v.mean() > 0 else np.nan})
    r.tables["Seasonal rainfall"] = pd.DataFrame(srows)

    # trends
    tcols = ["Annual rainfall (mm)", "South-west monsoon (Jun–Sep) rainfall (mm)", "Rainy days (≥ 2.5 mm)",
             "Wettest day, Rx1day (mm)", "Wettest 5 days, Rx5day (mm)", "Longest dry spell, CDD (days)",
             "Mean maximum temperature (°C)", "Mean minimum temperature (°C)", "PET Penman-Monteith (mm)"]
    r.tables["Trends (Mann-Kendall and Sen's slope)"] = trend_table(ann, tcols)

    # SPI
    mP = d["Rainfall (mm)"].resample("MS").sum()
    spi3 = spi(mP, 3)
    spi12 = spi(mP, 12)
    sp = pd.DataFrame({"Month": mP.index.strftime("%Y-%m"), "Rainfall (mm)": mP.values.round(1),
                       "SPI-3": spi3.values.round(2), "SPI-12": spi12.values.round(2)})
    r.tables["Monthly rainfall and SPI"] = sp
    ct3 = spi_class_table(spi3, "SPI-3")
    ct12 = spi_class_table(spi12, "SPI-12")
    r.tables["Drought and wet spell classes (SPI)"] = ct3.merge(ct12[["Class", "Months (SPI-12)"]], on="Class")

    pet = ann["PET Penman-Monteith (mm)"].mean()
    AI = meanP / pet if pet > 0 else np.nan
    ai_class = ("Hyper-arid" if AI < 0.05 else "Arid" if AI < 0.2 else "Semi-arid" if AI < 0.5 else
                "Dry sub-humid" if AI < 0.65 else "Humid")
    cv = 100 * ann["Annual rainfall (mm)"].std() / meanP
    monsoon_share = 100 * ann["South-west monsoon (Jun–Sep) rainfall (mm)"].mean() / meanP
    r.metric("Period analysed", f"{full[0]}–{full[-1]}", f"{len(full)} years")
    r.metric("Mean yearly rainfall", round(meanP, 0), "mm")
    r.metric("Rainfall variability (CV)", round(cv, 1), "%")
    r.metric("Monsoon (Jun–Sep) share", round(monsoon_share, 1), "%")
    r.metric("Mean rainy days per year", round(ann["Rainy days (≥ 2.5 mm)"].mean(), 0), "days")
    r.metric("Mean temperature", round(ann["Mean temperature (°C)"].mean(), 1), "°C")
    r.metric("Mean yearly PET (Penman-Monteith)", round(pet, 0), "mm")
    r.metric("Aridity index (P / PET)", round(AI, 2), ai_class)
    r.metric("Highest one-day rain in record", round(ann["Wettest day, Rx1day (mm)"].max(), 1), "mm")
    r.metric("Rainfall data source", daily["Rainfall source"].iloc[0], "")

    # figures
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(ann["Year"], ann["Annual rainfall (mm)"], color="#4393c3")
    from .stats import mann_kendall
    mk = mann_kendall(ann["Annual rainfall (mm)"])
    if not np.isnan(mk["slope"]):
        yy = np.array(ann["Year"])
        ax.plot(yy, np.median(ann["Annual rainfall (mm)"]) + mk["slope"] * (yy - np.median(yy)),
                color="#b2182b", lw=1.6, label=f"Sen's slope {mk['slope']:.1f} mm/year ({mk['trend'].lower()})")
        ax.legend(fontsize=8, frameon=False)
    ax.axhline(meanP, color="grey", ls="--", lw=0.8)
    ax.set_ylabel("Rainfall (mm)"); ax.set_title("Yearly rainfall"); ax.grid(alpha=0.3, axis="y")
    r.fig("Yearly rainfall", fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(clim))
    ax.bar(x - 0.2, clim["Rainfall (mm)"], 0.4, color="#4393c3", label="Rainfall")
    ax.bar(x + 0.2, clim["PET Penman-Monteith (mm)"], 0.4, color="#f4a582", label="PET")
    ax.set_xticks(x); ax.set_xticklabels(clim.index); ax.set_ylabel("mm per month")
    ax2 = ax.twinx()
    ax2.plot(x, clim["Maximum temperature (°C)"], "r-o", ms=3, label="Max temperature")
    ax2.plot(x, clim["Minimum temperature (°C)"], "b-o", ms=3, label="Min temperature")
    ax2.set_ylabel("Temperature (°C)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left", frameon=False)
    ax.set_title("Average month: rainfall, PET and temperature")
    r.fig("Monthly climate", fig)

    fig, axs = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True)
    for ax, s, nm in zip(axs, [spi3, spi12], ["SPI-3", "SPI-12"]):
        ax.fill_between(s.index, s.values, 0, where=s.values >= 0, color="#2166ac", step="mid")
        ax.fill_between(s.index, s.values, 0, where=s.values < 0, color="#b2182b", step="mid")
        ax.axhline(-1, color="grey", ls=":", lw=0.8)
        ax.set_ylabel(nm); ax.grid(alpha=0.3)
    import matplotlib.dates as mdates
    axs[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(axs[-1].xaxis.get_major_locator()))
    axs[0].set_title("Standardised Precipitation Index (blue wet, red dry)")
    r.fig("Drought index (SPI)", fig)

    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(ann["Year"], ann["Mean maximum temperature (°C)"], "r-o", ms=3, label="Mean maximum")
    ax.plot(ann["Year"], ann["Mean minimum temperature (°C)"], "b-o", ms=3, label="Mean minimum")
    ax.set_ylabel("°C"); ax.set_title("Yearly temperature"); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.3)
    r.fig("Yearly temperature", fig)

    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(ann["Year"], ann["Wettest day, Rx1day (mm)"], "-o", ms=3, label="Wettest day (Rx1day)")
    ax.plot(ann["Year"], ann["Wettest 5 days, Rx5day (mm)"], "-o", ms=3, label="Wettest 5 days (Rx5day)")
    ax.set_ylabel("mm"); ax.set_title("Rainfall extremes"); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.3)
    r.fig("Rainfall extremes", fig)

    r.tables["Daily data"] = d.reset_index().round(3)
    if "imd_error" in info:
        r.errors.append("IMD rainfall could not be downloaded, so NASA POWER rainfall was used instead: " + info["imd_error"])
    if info.get("imd_problems"):
        r.errors.append("Some IMD years were missing: " + "; ".join(info["imd_problems"][:3]))
    if info.get("imd_temp"):
        r.notes.append("Rainfall is IMD 0.25° and temperature IMD 1° gridded data, area-weighted over the catchment. "
                       f"Humidity, wind and sunshine come from NASA POWER ({info.get('power_cells', 1)} cell(s) of 0.5°). "
                       "PET uses the FAO-56 Penman-Monteith and Hargreaves methods.")
    else:
        r.notes.append("Temperature, humidity, wind and sunshine come from NASA POWER (IMD temperature was not available). "
                       "PET uses the FAO-56 Penman-Monteith and Hargreaves methods.")
    # both IMD grids over the catchment
    res_imd = info.get("imd_result")
    if res_imd is not None:
        for var, title in (("rain", "IMD rainfall grid (0.25°) over the catchment"),
                           ("tmax", "IMD temperature grid (1°) over the catchment")):
            cm = res_imd.cell_means.get(("Catchment", var))
            if cm is None or not len(cm):
                continue
            t = cm.copy()
            t["Share of catchment (%)"] = (100 * t.pop("Weight")).round(2)
            t["Fraction of cell inside"] = t["Fraction of cell inside"].round(3)
            r.tables[f"IMD {'rainfall' if var == 'rain' else 'temperature'} cells used"] = t
            try:
                r.fig(title, imd_cell_figure(ct, cm, var))
            except Exception as e:  # noqa: BLE001
                r.errors.append(f"IMD grid map skipped: {e}")
        cmr = res_imd.cell_means.get(("Catchment", "rain"))
        cmt = res_imd.cell_means.get(("Catchment", "tmax"))
        r.metric("IMD cells used", f"{len(cmr) if cmr is not None else 0} rain, {len(cmt) if cmt is not None else 0} temperature",
                 "area-weighted")
        for n in info.get("imd_notes", [])[:3]:
            r.notes.append(n)
    if info.get("sub_note"):
        r.notes.append(info["sub_note"])
    # rainfall by subbasin
    sr = info.get("sub_rain")
    if sr is not None and len(sr.columns):
        sr = sr[sr.index.year.isin(full)]
        yearly = sr.groupby(sr.index.year).sum(min_count=330).mean()
        mons = sr[sr.index.month.isin([6, 7, 8, 9])]
        msum = mons.groupby(mons.index.year).sum().mean()
        tab = pd.DataFrame({"Subbasin": [int(c.split()[-1]) for c in yearly.index],
                            "Mean yearly rainfall (mm)": yearly.values.round(1),
                            "Monsoon share (%)": (100 * msum.reindex(yearly.index).values / yearly.values).round(1)})
        tab = tab.sort_values("Subbasin")
        r.tables["Rainfall by subbasin (IMD)"] = tab.reset_index(drop=True)
        r.extra["sub_rain"] = sr
        try:
            sb = ct.subbasins.merge(tab, on="Subbasin")
            fig, ax = plt.subplots(figsize=(6.4, 5.6))
            sb.to_crs(ct.grid.crs).plot(ax=ax, column="Mean yearly rainfall (mm)", cmap="YlGnBu", legend=True,
                                        edgecolor="white", linewidth=0.4,
                                        legend_kwds={"label": "Mean yearly rainfall (mm)", "shrink": 0.7})
            ax.set_axis_off(); ax.set_title("Mean yearly rainfall of each subbasin (IMD)")
            r.fig("Rainfall by subbasin", fig)
        except Exception as e:  # noqa: BLE001
            r.errors.append(f"Subbasin rainfall map skipped: {e}")
    r.notes.append("Rainy day follows the IMD definition (2.5 mm or more). Extreme indices follow the ETCCDI list. "
                   "Trends use the Mann-Kendall test at the 5 % level with Sen's slope.")
    r.extra["imd_result"] = info.get("imd_result")
    r.extra.update(dict(mean_P=meanP, mean_PET=pet, AI=AI, ai_class=ai_class, monsoon_share=monsoon_share,
                        period=(full[0], full[-1]), mean_T=ann["Mean temperature (°C)"].mean(),
                        annual=ann, source=daily["Rainfall source"].iloc[0], cv=cv,
                        rain_trend=mk))
    return r
