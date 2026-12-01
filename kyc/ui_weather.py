"""Weather Lab screen: the IMD Data Puller's charts, indices, trends, design rainfall and drought index for the
catchment and every subbasin, plus a subbasin rainfall map with a year slider."""
from .ui_common import pick
import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from . import imd_tools as T
from . import imdp_charts as C
from . import imdp_analysis as A

NAME_OF = {v: T.VARIABLES[v]["name"] for v in T.VARIABLES}


def show_table(df, **kw):
    st.dataframe(df, hide_index=True, width="stretch", **kw)


def summary_cards(res, tables, site):
    df = res.daily[site]
    yt = T.yearly_table(df)
    tr = tables["Trends"]
    tr = tr[tr.Site == site] if len(tr) else tr
    rain = T.VARIABLES["rain"]["column"]
    cards = []
    if rain in df and yt[rain].notna().any():
        cards.append(("Mean annual rainfall", f"{yt[rain].mean():,.0f} mm", "Average of the complete years."))
        mons = "Monsoon rainfall, June to September (mm)"
        if mons in yt:
            share = 100 * yt[mons].sum() / yt[rain].sum() if yt[rain].sum() else np.nan
            cards.append(("Monsoon share", f"{share:.0f}%", "Share of the year's rain from June to September."))
        ri = tables["Rain indices"]
        ri = ri[ri.Site == site] if len(ri) else ri
        if len(ri) and ri["Wettest day (mm)"].notna().any():
            i = ri["Wettest day (mm)"].idxmax()
            day = df.loc[df.index.year == int(ri.loc[i, "Year"]), rain].idxmax()
            cards.append(("Wettest day", f"{ri.loc[i, 'Wettest day (mm)']:.0f} mm", f"On {day:%d %b %Y}."))
    main = rain if rain in df else None
    row = tr[tr.Measure == main] if (len(tr) and main) else pd.DataFrame()
    if len(row):
        r0 = row.iloc[0]
        verdict = "clear trend" if str(r0["Clear trend? (p below 0.05)"]).startswith("Yes") else "no clear trend"
        cards.append(("Trend per decade", f"{r0['Change per decade']:+.1f} mm",
                      f"{verdict.capitalize()} (Mann-Kendall p = {r0['p-value']:.2f})."))
    if cards:
        cols = st.columns(len(cards))
        for col, (label, value, note) in zip(cols, cards):
            col.metric(label, value, help=note)
            col.caption(note)


def overview(res, tables, sites):
    a, b = st.columns([2, 1])
    site = pick("Catchment or subbasin", sites, key="wl_ov_site", where=a)
    b.write("")
    b.download_button(f"⬇️ Daily data for {site} (CSV)", res.daily[site].to_csv(date_format="%Y-%m-%d").encode("utf-8-sig"),
                      file_name=f"{site} daily IMD.csv", mime="text/csv", width="stretch")
    summary_cards(res, tables, site)
    st.write("**Daily data**")
    show_table(res.daily[site].reset_index(), height=260)
    st.write("**Summary of the catchment and every subbasin**")
    show_table(tables["Summary by site"])


def charts(res, sites):
    a, b = st.columns(2)
    site = pick("Catchment or subbasin", sites, key="wl_ch_site", where=a)
    df = res.daily[site]
    col = pick("Variable", [c for c in df.columns if c != T.DAYS_SINCE_RAIN], key="wl_ch_col", where=b)
    view = st.radio("Chart", ["Daily", "Year by year", "Wetter or drier than average", "Month by month", "Average year"],
                    horizontal=True, key="wl_ch_view", label_visibility="collapsed")
    yt, mt = T.yearly_table(df), T.monthly_table(df)
    if view == "Daily":
        y0, y1 = res.start_year, res.end_year
        if y1 > y0:
            y0, y1 = st.slider("Years to show", res.start_year, res.end_year, (max(y0, y1 - 4), y1), key="wl_ch_years")
        st.altair_chart(C.daily(df.loc[f"{y0}-01-01":f"{y1}-12-31"], col), width="stretch")
        st.caption("Drag to move along the time axis and scroll to zoom. Hover to read values.")
    elif view == "Year by year":
        out = C.yearly(yt, col)
        if out:
            chart, mean, slope, p = out
            st.altair_chart(chart, width="stretch")
            if not np.isnan(slope):
                st.caption(f"Dashed grey line: long-term average ({mean:.1f}). Dotted orange line: trend, "
                           f"{slope * 10:+.2f} per decade (Mann-Kendall p = {p:.3f}; below 0.05 is a clear trend).")
        else:
            st.info("No complete years to show.")
    elif view == "Wetter or drier than average":
        ch = C.anomaly(yt, col)
        if ch is not None:
            st.altair_chart(ch, width="stretch")
    elif view == "Month by month":
        st.altair_chart(C.heatmap(mt, col), width="stretch")
        st.caption("Each square is one month. Darker means more. Blank squares have missing days.")
    else:
        st.altair_chart(C.average_year(mt, col), width="stretch")


def compare(tables, sites):
    ya = tables["Yearly summary"]
    cols = [c for c in ya.columns if c not in ("Site", "Year")]
    col = pick("Variable", cols, key="wl_cmp_col")
    chosen = st.multiselect("Catchment and subbasins (up to 8)", sites, default=sites[:min(4, len(sites))],
                            max_selections=8, key="wl_cmp_sites")
    if chosen:
        st.altair_chart(C.compare_sites(ya, col, chosen), width="stretch")
    st.write("**Long-term averages**")
    show_table(ya.groupby("Site")[cols].mean().round(1).reset_index())


def indices(tables, sites):
    ri_all = tables["Rain indices"]
    if ri_all.empty:
        st.info("No rain indices (no complete years).")
        return
    a, b = st.columns(2)
    site = pick("Catchment or subbasin", sites, key="wl_ri_site", where=a)
    col = pick("Index", list(T.INDEX_INFO), key="wl_ri_col", where=b)
    ri = ri_all[ri_all.Site == site]
    st.altair_chart(C.index_bars(ri, col), width="stretch")
    st.caption(T.INDEX_INFO[col] + " Years with any missing day are left out.")
    show_table(ri.drop(columns="Site"))


def trends(res, tables, sites):
    tr = tables["Trends"]
    if tr.empty:
        st.info("Trends need at least 8 complete years.")
        return
    st.write("Every yearly value, tested for a steady rise or fall. **Change per decade** is Sen's slope; the "
             "**p-value** comes from the Mann-Kendall test (below 0.05 is usually read as a clear trend).")
    site = pick("Show", ["All"] + sites, key="wl_tr_site")
    show_table(tr if site == "All" else tr[tr.Site == site])


def design(res, sites):
    st.write("The rainfall you can expect **once in 2, 5, 10, 25, 50 or 100 years**, for 1, 2, 3 and 5 days in a row "
             "(culverts, check dams, drains). 'Once in 25 years' means a 4 % chance in any one year.")
    a, b = st.columns(2)
    site = pick("Catchment or subbasin", sites, key="wl_dr_site", where=a)
    dur = pick("Rain over", [1, 2, 3, 5], format_func=lambda d: f"{d} day" + ("s" if d > 1 else ""), key="wl_dr_dur", where=b)
    df = res.daily[site]
    table, notes = A.design_rainfall(df)
    if table.empty:
        st.info(" ".join(notes))
        return
    am = A.annual_maxima(df)
    st.altair_chart(C.return_levels(am, dur), width="stretch")
    st.caption("Dots: each year's largest rainfall at how often it is matched or beaten. Lines: Gumbel and GEV "
               "curves fitted by L-moments. Where they differ, the 50 and 100-year values are less certain.")
    show_table(table)
    for n in notes:
        st.caption("• " + n)


def drought(res, sites):
    st.write("The **Standardised Precipitation Index (SPI)**: 0 is normal, −1 or less is dry, +1 or more is wet. "
             "The 3-month index follows seasonal droughts, the 12-month index longer dry spells.")
    a, b = st.columns(2)
    site = pick("Catchment or subbasin", sites, key="wl_spi_site", where=a)
    scale = pick("Time scale", A.SPI_SCALES, default=A.SPI_SCALES[1], format_func=lambda k: f"{k}-month", key="wl_spi_scale", where=b)
    sp, notes = A.spi(res.daily[site])
    if sp.empty:
        st.info(" ".join(notes))
        return
    st.altair_chart(C.spi_bars(sp, scale), width="stretch")
    ev = A.drought_periods(sp, scale)
    st.write(f"**Drought periods** ({scale}-month SPI of −1 or less), most severe first")
    show_table(ev) if len(ev) else st.caption("No drought periods in this time span.")


def _cells_layer(cm, var, value_col, cmap):
    h = T.VARIABLES[var]["grid"].step / 2
    feats = []
    for la, lo, has, val, w in zip(cm["Latitude"], cm["Longitude"], cm["Has data"], cm[value_col], cm["Weight"]):
        ok = bool(has) and not pd.isna(val)
        feats.append({"type": "Feature",
                      "properties": {"fill": cmap(val) if ok else "#d9d9d6", "op": 0.8 if ok else 0.4,
                                     "tip": f"{la:.2f} N, {lo:.2f} E · {val:,.1f} · {100 * w:.0f} % of the catchment"
                                     if ok else "No data (sea or off the grid)"},
                      "geometry": {"type": "Polygon", "coordinates": [[[lo - h, la - h], [lo + h, la - h],
                                                                       [lo + h, la + h], [lo - h, la + h], [lo - h, la - h]]]}})
    return {"type": "FeatureCollection", "features": feats}


def cell_map(res, ct):
    import branca.colormap as bcm
    var = pick("Grid", ["rain", "tmax", "tmin"], format_func=lambda v: f"{NAME_OF[v]} "
                       f"({'0.25°' if v == 'rain' else '1°'} cells)", key="wl_map_var")
    cm = res.cell_means.get(("Catchment", var))
    if cm is None or not len(cm):
        st.info("No grid cells to show.")
        return
    value_col = cm.columns[-1]
    valid = cm[cm["Has data"]].dropna(subset=[value_col])
    ramp = C.ORANGE_RAMP if var in ("tmax", "tmin") else C.BLUE_RAMP
    vmin, vmax = (valid[value_col].min(), valid[value_col].max()) if len(valid) else (0, 1)
    cmap = bcm.LinearColormap(ramp, vmin=vmin, vmax=vmax if vmax > vmin else vmin + 1, caption=value_col)
    b = ct.boundary.total_bounds
    m = folium.Map(control_scale=True, tiles="Esri.WorldGrayCanvas")
    folium.GeoJson(_cells_layer(cm, var, value_col, cmap),
                   style_function=lambda f: {"color": "#ffffff", "weight": 1, "fillColor": f["properties"]["fill"],
                                             "fillOpacity": f["properties"]["op"]},
                   tooltip=folium.GeoJsonTooltip(fields=["tip"], labels=False)).add_to(m)
    folium.GeoJson(ct.boundary.__geo_interface__, style_function=lambda _: {"color": "#0b0b0b", "weight": 2,
                                                                             "fillOpacity": 0}).add_to(m)
    cmap.add_to(m)
    h = T.VARIABLES[var]["grid"].step
    m.fit_bounds([[b[1] - h, b[0] - h], [b[3] + h, b[2] + h]])
    st_folium(m, key=f"wl_cellmap_{var}", height=460, use_container_width=True, returned_objects=[])
    st.caption(f"Each square is an IMD grid cell coloured by its long-term value ({value_col.lower()}); the tooltip "
               "gives the share of the catchment it covers (its weight).")
    show_table(cm)


def subbasin_map(res, tables, ct):
    import branca.colormap as bcm
    ya = tables["Yearly summary"]
    rain = T.VARIABLES["rain"]["column"]
    sb = ya[ya.Site.str.startswith("Subbasin")]
    if sb.empty or rain not in sb:
        st.info("Rainfall for each subbasin was not made (it needs 2 to 100 subbasins).")
        return
    years = sorted(sb.dropna(subset=[rain]).Year.unique())
    choice = st.select_slider("Year (drag to play through the years)", options=["Average of all years"] + [int(y) for y in years],
                              key="wl_sbmap_year")
    if choice == "Average of all years":
        vals = sb.groupby("Site")[rain].mean()
    else:
        vals = sb[sb.Year == choice].set_index("Site")[rain]
    vals.index = [int(s.split()[-1]) for s in vals.index]
    allv = sb[rain].dropna()
    fixed = st.toggle("Same colour scale for every year", value=True, key="wl_sbmap_fixed",
                      help="On: colours compare years. Off: colours stretch to show differences inside the chosen year.")
    lo, hi = (allv.min(), allv.max()) if fixed else (vals.min(), vals.max())
    cmap = bcm.LinearColormap(C.BLUE_RAMP, vmin=lo, vmax=hi if hi > lo else lo + 1, caption="Rainfall (mm per year)")
    g = ct.subbasins[["Subbasin", "geometry"]].copy()
    g["Rain"] = g["Subbasin"].map(vals)
    g["geometry"] = g.geometry.simplify(0.0003)
    b = ct.boundary.total_bounds
    m = folium.Map(control_scale=True, tiles="Esri.WorldGrayCanvas")
    folium.GeoJson(g.__geo_interface__,
                   style_function=lambda f: {"color": "#ffffff", "weight": 0.8, "fillOpacity": 0.85,
                                             "fillColor": cmap(f["properties"]["Rain"]) if f["properties"]["Rain"] is not None else "#cccccc"},
                   tooltip=folium.GeoJsonTooltip(["Subbasin", "Rain"], aliases=["Subbasin", "Rainfall (mm)"])).add_to(m)
    cmap.add_to(m)
    m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
    st_folium(m, key=f"wl_sbmap_{choice}_{fixed}", height=460, use_container_width=True, returned_objects=[])
    wettest, driest = vals.idxmax(), vals.idxmin()
    st.caption(f"Wettest subbasin: {wettest} ({vals.max():,.0f} mm); driest: {driest} ({vals.min():,.0f} mm).")


SECTIONS = ["Overview", "Charts", "Compare subbasins", "Subbasin rainfall map", "Rain indices", "Trends",
            "Design rainfall", "Drought index", "IMD grid cells"]


@st.fragment
def show(res, ct):
    ss = st.session_state
    key = (id(res), res.start_year, res.end_year)
    if ss.get("wl_tables_key") != key:
        with st.spinner("Working out the summary tables…"):
            ss.wl_tables = T.all_tables(res)
            ss.wl_tables_key = key
    tables = ss.wl_tables
    sites = list(res.daily)
    st.markdown(f"<div class='hint'>IMD rainfall (0.25°) and temperature (1°), {res.start_year}–{res.end_year}, "
                f"area-weighted for the catchment and {len(sites) - 1} subbasins. Same engine as the IMD Data "
                f"Puller app.</div>", unsafe_allow_html=True)
    for p in res.problems[:5]:
        st.warning(p)
    sec = st.segmented_control("Weather Lab", SECTIONS, default="Overview", key="wl_section",
                               label_visibility="collapsed") or "Overview"
    if sec == "Overview":
        overview(res, tables, sites)
    elif sec == "Charts":
        charts(res, sites)
    elif sec == "Compare subbasins":
        compare(tables, sites)
    elif sec == "Subbasin rainfall map":
        subbasin_map(res, tables, ct)
    elif sec == "Rain indices":
        indices(tables, sites)
    elif sec == "Trends":
        trends(res, tables, sites)
    elif sec == "Design rainfall":
        design(res, sites)
    elif sec == "Drought index":
        drought(res, sites)
    else:
        cell_map(res, ct)
