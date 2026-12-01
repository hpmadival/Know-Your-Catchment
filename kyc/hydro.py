"""Module 3 (hydrology): water balance, Budyko, curve number runoff, and streamflow analysis."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .common import ModuleResult, plot_raster, rasterize_mask, stac_search, warp_to_grid
from .stats import flood_frequency, lyne_hollick, trend_table

# SCS curve numbers (AMC II) for ESA WorldCover classes and soil groups A, B, C, D
CN_TABLE = {10: (30, 55, 70, 77), 20: (48, 67, 77, 83), 30: (49, 69, 79, 84), 40: (67, 78, 85, 89),
            50: (89, 92, 94, 95), 60: (77, 86, 91, 94), 70: (98, 98, 98, 98), 80: (98, 98, 98, 98),
            90: (85, 85, 85, 85), 95: (70, 77, 85, 88), 100: (30, 58, 71, 78)}


def modis_et(grid, mask, years, progress=None):
    """Yearly actual evapotranspiration from MODIS MOD16A3GF (500 m)."""
    from .prefetch import pmap
    if progress: progress(f"MODIS evapotranspiration, {len(years)} years, 6 at a time…")
    years = list(years)
    if not years:
        return pd.Series(dtype=float, name="Actual ET, MODIS (mm)")
    found = stac_search("modis-16A3GF-061", grid.bounds_wgs84(),
                        datetime=f"{min(years)}-01-01/{max(years)}-12-31", limit=500)
    by_year = {}
    for it in found:
        d = it.datetime or pd.to_datetime(it.properties.get("start_datetime"))
        by_year.setdefault(pd.Timestamp(d).year, []).append(it)

    def one(y):
        acc = np.full(grid.shape, np.nan, dtype="float32")
        for it in by_year.get(y, []):
            a = warp_to_grid(it.assets["ET_500m"].href, grid, "bilinear", nodata=32767)
            a[a > 32700] = np.nan
            f = np.isnan(acc) & ~np.isnan(a)
            acc[f] = a[f] * 0.1
        v = acc[mask]
        return float(np.nanmean(v)) if np.any(~np.isnan(v)) else None
    vals = pmap(one, years, workers=6)
    out = {y: v for y, v in zip(years, vals) if v is not None}
    return pd.Series(out, name="Actual ET, MODIS (mm)")


def et_grid(ct):
    g = ct.grid.coarser(500)
    m = rasterize_mask(ct.boundary, g)
    if m.sum() == 0:
        m = rasterize_mask(ct.boundary.buffer(0.004), g)
    return g, m


def et_years(available=None):
    years = list(range(2001, 2025))
    if available is not None:
        years = [y for y in years if y in set(available)] or years[-10:]
    return years


def fu_curve(phi, w=2.6):
    return 1 + phi - (1 + phi ** w) ** (1 / w)


def scs_runoff(p, cn):
    s = 25400.0 / cn - 254.0
    ia = 0.2 * s
    return np.where(p > ia, (p - ia) ** 2 / (p - ia + s), 0.0)


def read_flow_csv(file):
    df = pd.read_csv(file)
    dcol = next((c for c in df.columns if "date" in c.lower() or "time" in c.lower()), df.columns[0])
    qcol = next((c for c in df.columns if c != dcol and pd.api.types.is_numeric_dtype(df[c])), df.columns[1])
    s = pd.Series(pd.to_numeric(df[qcol], errors="coerce").values, index=pd.to_datetime(df[dcol], dayfirst=True, errors="coerce"))
    s = s[~s.index.isna()].sort_index()
    s = s[s >= 0]
    return s.asfreq("D")


def run(ct, met=None, lc=None, soil=None, flow=None, progress=None):
    r = ModuleResult("Hydrology and water balance")
    A = ct.area_km2

    # ---------------- water balance with MODIS ET
    P_ann = None
    if met is not None:
        ann = met.extra["annual"]
        P_ann = ann.set_index("Year")["Annual rainfall (mm)"]
        PET_ann = ann.set_index("Year")["PET Penman-Monteith (mm)"]
    g, m = et_grid(ct)
    years = et_years(P_ann.index if P_ann is not None else None)
    et = None
    try:
        from . import prefetch as P
        if progress: progress("MODIS evapotranspiration (may already be downloading in the background)…")
        et = P.get(("et", P.grid_key(g), tuple(years)), modis_et, g, m, years)
    except Exception as e:  # noqa: BLE001
        r.errors.append(f"MODIS evapotranspiration could not be read: {str(e)[:160]}")
    if et is not None and len(et) and P_ann is not None:
        wb = pd.DataFrame({"Rainfall (mm)": P_ann, "Potential ET (mm)": PET_ann, "Actual ET, MODIS (mm)": et}).dropna()
        wb["Rainfall minus actual ET (mm)"] = wb["Rainfall (mm)"] - wb["Actual ET, MODIS (mm)"]
        wb.index.name = "Year"
        r.tables["Yearly water balance"] = wb.round(1).reset_index()
        Pm, Em, PETm = wb["Rainfall (mm)"].mean(), wb["Actual ET, MODIS (mm)"].mean(), wb["Potential ET (mm)"].mean()
        r.metric("Mean actual ET (MODIS)", round(Em, 0), "mm/year")
        r.metric("Water left for runoff and recharge (P − ET)", round(Pm - Em, 0), "mm/year")
        r.metric("Evaporative index (ET / P)", round(Em / Pm, 2), "")
        r.metric("Dryness index (PET / P)", round(PETm / Pm, 2), "")
        r.metric("Water yield volume (P − ET)", round((Pm - Em) * A / 1000, 1), "million m³/year")
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        phi = np.linspace(0, 5, 200)
        ax.plot(phi, np.minimum(phi, 1), "k--", lw=0.8, label="Energy and water limits")
        for w, ls in [(1.8, ":"), (2.6, "-"), (3.5, "-.")]:
            ax.plot(phi, fu_curve(phi, w), color="#4d4d4d", ls=ls, lw=1, label=f"Fu curve, w = {w}")
        ax.scatter(wb["Potential ET (mm)"] / wb["Rainfall (mm)"], wb["Actual ET, MODIS (mm)"] / wb["Rainfall (mm)"],
                   s=14, color="#9ecae1", label="Each year")
        ax.scatter([PETm / Pm], [Em / Pm], s=70, color="#d6604d", edgecolor="k", zorder=5, label="Long-term mean")
        ax.set_xlim(0, max(2.5, PETm / Pm * 1.3)); ax.set_ylim(0, 1.2)
        ax.set_xlabel("Dryness index (PET / P)"); ax.set_ylabel("Evaporative index (ET / P)")
        ax.set_title("Budyko framework"); ax.legend(fontsize=7, frameon=False); ax.grid(alpha=0.3)
        r.fig("Budyko plot", fig)
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.bar(wb.index, wb["Rainfall (mm)"], color="#92c5de", label="Rainfall")
        ax.bar(wb.index, wb["Actual ET, MODIS (mm)"], color="#f4a582", width=0.5, label="Actual ET")
        ax.plot(wb.index, wb["Rainfall minus actual ET (mm)"], "k-o", ms=3, label="Rainfall minus ET")
        ax.set_ylabel("mm per year"); ax.set_title("Yearly water balance"); ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=0.3, axis="y")
        r.fig("Yearly water balance", fig)
        r.extra["et_mean"] = Em
    elif et is not None and len(et):
        r.tables["Yearly actual ET (MODIS)"] = et.round(1).rename_axis("Year").reset_index()

    # ---------------- curve number
    if lc is not None and soil is not None and "worldcover" in lc.extra:
        from rasterio.warp import reproject
        from rasterio.enums import Resampling
        lg, wc = lc.extra["lulc_grid"], lc.extra["worldcover"]
        lm = lc.extra["lulc_mask"]
        sg = soil.extra["grid"]
        hsg = np.full(lg.shape, np.nan, dtype="float32")
        reproject(soil.extra["hsg"], hsg, src_transform=sg.transform, src_crs=sg.crs, dst_transform=lg.transform,
                  dst_crs=lg.crs, resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
        hsg = np.where(np.isnan(hsg), 3, hsg)  # assume C where soil is missing
        cn = np.full(lg.shape, np.nan, dtype="float32")
        for code, vals in CN_TABLE.items():
            for gi in range(4):
                cn[(wc == code) & (hsg == gi + 1)] = vals[gi]
        cn[~lm] = np.nan
        cn_mean = float(np.nanmean(cn))
        r.metric("Area-weighted curve number (AMC II)", round(cn_mean, 1), "")
        r.fig("Curve number map", plot_raster(cn, lg, ct.boundary, "SCS curve number (normal wetness, AMC II)",
                                              cmap="RdYlBu_r", vmin=30, vmax=100, label="Curve number"))
        # combos table
        rows = []
        u, cnt = np.unique(cn[~np.isnan(cn)], return_counts=True)
        frac = cnt / cnt.sum()
        for v, f in zip(u, frac):
            rows.append({"Curve number": int(v), "Share of catchment (%)": round(100 * f, 2)})
        r.tables["Curve number distribution"] = pd.DataFrame(rows)
        r.extra["cn_mean"] = cn_mean
        sel = lm & np.isin(wc, list(CN_TABLE))
        key = wc[sel].astype("int32") * 10 + hsg[sel].astype("int32")
        ku, kc = np.unique(key, return_counts=True)
        r.extra["cn_combos"] = pd.DataFrame({"Land cover code": ku // 10, "Soil group": ku % 10,
                                             "Share": kc / kc.sum()})
        if met is not None:
            daily = met.tables["Daily data"].set_index("Date")["Rainfall (mm)"]
            q = sum(f * scs_runoff(daily.values, v) for v, f in zip(u, frac))
            qs = pd.Series(q, index=pd.to_datetime(daily.index))
            qa = qs.groupby(qs.index.year).sum()
            pa = daily.groupby(pd.to_datetime(daily.index).year).sum()
            sc = pd.DataFrame({"Rainfall (mm)": pa, "Direct runoff, SCS-CN estimate (mm)": qa})
            sc["Runoff coefficient (estimated)"] = sc["Direct runoff, SCS-CN estimate (mm)"] / sc["Rainfall (mm)"]
            sc.index.name = "Year"
            r.tables["Direct runoff estimate (SCS-CN)"] = sc.round(3).reset_index()
            r.metric("Estimated direct runoff (SCS-CN)", round(qa.mean(), 0), "mm/year")
            r.metric("Estimated runoff coefficient", round(float(sc["Runoff coefficient (estimated)"].mean()), 2), "")
            r.extra["scs_daily"] = qs

    # ---------------- observed streamflow
    if flow is not None and len(flow.dropna()) > 365:
        q = flow
        qmm = q * 86400 / (A * 1e6) * 1000  # mm/day
        valid = q.dropna()
        r.metric("Streamflow record", f"{valid.index.min():%Y-%m-%d} to {valid.index.max():%Y-%m-%d}",
                 f"{100 * q.notna().mean():.0f} % complete")
        r.metric("Mean flow", round(valid.mean(), 2), "m³/s")
        r.metric("Mean runoff depth", round(qmm.mean() * 365.25, 0), "mm/year")
        pct = [1, 5, 10, 25, 50, 75, 90, 95, 99]
        fdc = pd.DataFrame({"Exceeded this % of the time": pct,
                            "Flow (m³/s)": [round(float(np.nanpercentile(valid, 100 - p)), 3) for p in pct]})
        r.tables["Flow duration curve"] = fdc
        bf = pd.Series(lyne_hollick(valid.values), index=valid.index)
        bfi = bf.sum() / valid.sum()
        r.metric("Baseflow index (Lyne-Hollick)", round(bfi, 2), "")
        # yearly runoff and coefficient
        yq = qmm.groupby(qmm.index.year).sum(min_count=330)
        ya = pd.DataFrame({"Runoff depth (mm)": yq,
                           "Peak flow (m³/s)": q.groupby(q.index.year).max(),
                           "Baseflow index": (bf.groupby(bf.index.year).sum() / valid.groupby(valid.index.year).sum())})
        if met is not None:
            ya["Rainfall (mm)"] = P_ann
            ya["Runoff coefficient"] = ya["Runoff depth (mm)"] / ya["Rainfall (mm)"]
            rc = ya["Runoff coefficient"].mean()
            r.metric("Observed runoff coefficient", round(rc, 2), "")
        ya.index.name = "Year"
        ya = ya.dropna(subset=["Runoff depth (mm)"])
        r.tables["Yearly streamflow summary"] = ya.round(3).reset_index()
        r.tables["Streamflow trends"] = trend_table(ya.reset_index(), ["Runoff depth (mm)", "Peak flow (m³/s)", "Baseflow index"])
        # monthly regime
        mr = q.groupby(q.index.month).mean()
        r.tables["Mean flow by month"] = pd.DataFrame({"Month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
                                                                 "Oct", "Nov", "Dec"][:len(mr)], "Mean flow (m³/s)": mr.round(3).values})
        # flood frequency
        amax = q.groupby(q.index.year).max()
        ff = flood_frequency(amax)
        if not ff.empty:
            r.tables["Flood frequency (annual maximum flow, m³/s)"] = ff
            fig, ax = plt.subplots(figsize=(5.5, 4))
            ax.semilogx(ff["Return period (years)"], ff["Gumbel"], "o-", label="Gumbel")
            ax.semilogx(ff["Return period (years)"], ff["Log-Pearson III"], "s-", label="Log-Pearson III")
            am = amax.dropna().sort_values(ascending=False).values
            T = (len(am) + 1) / np.arange(1, len(am) + 1)
            ax.semilogx(T, am, "k.", label="Observed (Weibull)")
            ax.set_xlabel("Return period (years)"); ax.set_ylabel("Peak flow (m³/s)"); ax.set_title("Flood frequency")
            ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.3, which="both")
            r.fig("Flood frequency curve", fig)
        # recession analysis
        dq = valid.diff().shift(-1)
        rec = (dq < 0) & (valid > 0)
        runs = rec.astype(int).groupby((~rec).cumsum()).transform("sum")
        sel = rec & (runs >= 5)
        if sel.sum() > 20:
            Q = valid[sel]; dQ = -dq[sel]
            ok = (Q > 0) & (dQ > 0)
            b, loga = np.polyfit(np.log(Q[ok]), np.log(dQ[ok]), 1)
            k = float(np.median(valid.shift(-1)[sel] / valid[sel]))
            r.metric("Recession exponent b (−dQ/dt = aQ^b)", round(b, 2), "")
            r.metric("Recession constant k (Qt+1 / Qt)", round(k, 3), "per day")
            r.tables["Recession analysis"] = pd.DataFrame([
                {"Quantity": "Recession days used", "Value": int(sel.sum())},
                {"Quantity": "Exponent b", "Value": round(b, 3)},
                {"Quantity": "Coefficient a", "Value": float(np.exp(loga))},
                {"Quantity": "Median recession constant k (per day)", "Value": round(k, 4)}])
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.loglog(Q[ok], dQ[ok], ".", ms=2, alpha=0.4, color="#4393c3")
            xx = np.logspace(np.log10(Q[ok].min()), np.log10(Q[ok].max()), 50)
            ax.loglog(xx, np.exp(loga) * xx ** b, "r-", label=f"b = {b:.2f}")
            ax.set_xlabel("Q (m³/s)"); ax.set_ylabel("−dQ/dt (m³/s per day)"); ax.set_title("Recession analysis")
            ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.3, which="both")
            r.fig("Recession plot", fig)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        srt = np.sort(valid.values)[::-1]
        ex = 100 * np.arange(1, len(srt) + 1) / (len(srt) + 1)
        ax.semilogy(ex, np.maximum(srt, 1e-3), color="#2166ac")
        ax.set_xlabel("Percent of time flow is equalled or exceeded"); ax.set_ylabel("Flow (m³/s, log scale)")
        ax.set_title("Flow duration curve"); ax.grid(alpha=0.3, which="both")
        r.fig("Flow duration curve", fig)
        fig, ax = plt.subplots(figsize=(8, 3.4))
        last = valid[valid.index >= valid.index.max() - pd.DateOffset(years=3)]
        bl = bf.reindex(last.index)
        ax.plot(last.index, last.values, color="#2166ac", lw=0.8, label="Streamflow")
        ax.fill_between(bl.index, bl.values, color="#fdb863", alpha=0.7, label="Baseflow")
        import matplotlib.dates as mdates
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
        ax.set_ylabel("m³/s"); ax.set_title("Streamflow and baseflow (last three years of record)")
        ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.3)
        r.fig("Streamflow and baseflow", fig)
    else:
        r.notes.append("Upload a daily streamflow file (Date, Discharge in m³/s) in Step 3 to add flow duration, "
                       "baseflow, recession and flood frequency analysis (CWC flow data can be requested on India-WRIS).")
    r.notes.append("Actual ET is MODIS MOD16A3GF (500 m, 2001 onward). Rainfall minus ET is the water left for "
                   "streamflow, groundwater recharge and storage change. GRACE groundwater storage is not included "
                   "(see the Limits tab).")
    r.notes.append("Curve numbers combine ESA WorldCover land cover with estimated soil groups using standard SCS tables "
                   "for normal wetness (AMC II). Treat the runoff estimate as a first guess, not a calibrated model.")
    return r
