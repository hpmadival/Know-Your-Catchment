"""Engineering Lab screen: monthly water balance, design flood and what-if sliders."""
from .ui_common import pick
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from . import engineering as G

SECTIONS = ["Monthly water balance", "Design flood", "What if?", "Future climate"]
SOIL_LETTER = {1: "A", 2: "B", 3: "C", 4: "D"}


def _hint(text):
    st.markdown(f"<div class='hint'>{text}</div>", unsafe_allow_html=True)


def _inputs(ct, res):
    met, soil, lc = res.get("Meteorology"), res.get("Soil"), res.get("Land use and land cover")
    hy, ter, ero = res.get("Hydrology and water balance"), res.get("Terrain and shape"), res.get("Erosion and hazards")
    daily = met.tables.get("Daily data") if met is not None else None
    combos = hy.extra.get("cn_combos") if hy is not None else None
    if combos is None:
        key = ("eng_combos", id(lc), id(soil))
        if st.session_state.get("eng_combos_key") != key:
            st.session_state.eng_combos = G.cn_combos_from(lc, soil)
            st.session_state.eng_combos_key = key
        combos = st.session_state.eng_combos
    tex = ter.extra if ter is not None else {}
    return dict(daily=daily, combos=combos, awc=G.mean_awc(soil), tc=tex, ero=ero.extra if ero is not None else {})


@st.fragment
def show(ct, res):
    inp = _inputs(ct, res)
    if inp["daily"] is None:
        st.info("The Engineering Lab needs the rainfall of the Meteorology part. Make the report with Meteorology "
                "(it is in Quick and Full).")
        return
    sec = st.segmented_control("Engineering Lab", SECTIONS, default=SECTIONS[0], key="eng_section",
                               label_visibility="collapsed") or SECTIONS[0]
    if sec == SECTIONS[0]:
        water_balance(ct, inp)
    elif sec == SECTIONS[1]:
        design_flood(ct, inp)
    elif sec == SECTIONS[2]:
        what_if(ct, inp)
    else:
        future_climate(ct, inp)


# ---------------------------------------------------------------------------------------------------------------------
def water_balance(ct, inp):
    _hint("Think of the root zone as a bucket. Each month rain fills it and evaporation empties it. When the bucket is "
          "full, the extra water (the <b>surplus</b>) becomes runoff and groundwater recharge, partly the same month and "
          "partly later. When it runs low, plants get less water than they want: that gap is the <b>water shortage</b>. "
          "Method: Thornthwaite and Mather (1955), monthly, with IMD rainfall and Penman-Monteith PET.")
    m = G.monthly_inputs(inp["daily"])
    if len(m) < 24:
        st.warning("The water balance needs at least two years of monthly rainfall and PET.")
        return
    awc = inp["awc"] or 150.0
    c = st.columns(4)
    awc = c[0].number_input("Available water capacity (mm per m of soil)", 20.0, 400.0, float(round(awc)), 5.0,
                            key="eng_awc", help="From SoilGrids (Soil part) when it was run, otherwise 150.")
    depth = c[1].slider("Root depth (m)", 0.3, 3.0, 1.0, 0.1, key="eng_root",
                        help="About 0.5 m for grass and crops, 1–2 m for forest.")
    quick = c[2].slider("Rain that runs off at once (%)", 0, 30, 5, key="eng_quick",
                        help="Paved areas, rock and wet strips beside streams. 5 % is the usual starting value.")
    rel = c[3].slider("Surplus leaving each month (%)", 10, 100, 50, 5, key="eng_rel",
                      help="The rest is held back (groundwater, slow flow) and leaves in later months.")
    cap = awc * depth
    wb = G.thornthwaite_mather(m, cap, quick / 100, rel / 100)
    clim, yearly = G.water_balance_summary(wb)
    k = st.columns(5)
    k[0].metric("Bucket size", f"{cap:,.0f} mm")
    if len(yearly):
        ym = yearly.mean()
        k[1].metric("Rainfall", f"{ym['Rainfall (mm)']:,.0f} mm/yr")
        k[2].metric("Actual ET", f"{ym['Actual ET (mm)']:,.0f} mm/yr")
        k[3].metric("Runoff and recharge", f"{ym['Runoff (mm)']:,.0f} mm/yr",
                    f"{100 * ym['Runoff (mm)'] / ym['Rainfall (mm)']:.0f} % of rain", delta_color="off")
        k[4].metric("Water shortage", f"{ym['Water shortage, PET minus AET (mm)']:,.0f} mm/yr")
    long = clim.reset_index().melt("Month", ["Rainfall (mm)", "Potential ET (mm)", "Actual ET (mm)", "Runoff (mm)"],
                                   var_name="Part", value_name="mm")
    order = list(clim.index)
    bars = alt.Chart(long).mark_line(point=True).encode(
        alt.X("Month:N", sort=order, title=None), alt.Y("mm:Q", title="mm per month"),
        alt.Color("Part:N", scale=alt.Scale(range=["#2a78d6", "#e8a33d", "#1baf7a", "#7b4fc9"])),
        tooltip=["Month", "Part", alt.Tooltip("mm:Q", format=",.0f")]).properties(height=300,
                                                                               title="The average year")
    st.altair_chart(bars, width="stretch")
    sw = pd.DataFrame({"Month number": range(1, len(clim) + 1), "Month": list(clim.index),
                       "Soil water (mm)": clim["Soil water at month end (mm)"].values.round(1)})
    st.altair_chart(alt.Chart(sw).mark_bar(color="#8c6d46", opacity=0.85).encode(
        alt.X("Month:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        alt.Y("Soil water (mm):Q", scale=alt.Scale(domain=[0, float(cap)]), title="Water in the bucket (mm)"),
        tooltip=["Month", "Soil water (mm)"]).properties(
        height=220, title=f"Water in the bucket at the end of each month (full bucket = {cap:,.0f} mm)"),
        width="stretch")
    flow = st.session_state.get("fl_raw")
    if flow is not None:
        qm = (flow * 86.4 / ct.area_km2).resample("MS").sum(min_count=25)
        both = pd.DataFrame({"Model runoff (mm)": wb["Runoff (mm)"], "Observed runoff (mm)": qm}).dropna()
        both.index.name = "Month"
        if len(both) >= 12:
            nse = G.nse(both["Observed runoff (mm)"].values, both["Model runoff (mm)"].values)
            st.markdown(f"**Check against your streamflow:** {len(both)} months overlap, monthly NSE = **{nse:.2f}** "
                        "(1 is perfect, above 0.5 is fair for a monthly bucket). Move the sliders to improve the fit.")
            lb = both.reset_index().melt("Month", var_name="Series", value_name="mm")
            st.altair_chart(alt.Chart(lb).mark_line().encode(alt.X("Month:T", title=None), alt.Y("mm:Q"),
                                                             alt.Color("Series:N")).properties(height=240),
                            width="stretch")
    with st.expander("Tables: average month, each water year, each month"):
        st.dataframe(clim.round(1).reset_index(), hide_index=True, width="stretch")
        st.dataframe(yearly.round(0).reset_index(), hide_index=True, width="stretch")
        st.dataframe(wb.round(1).reset_index(), hide_index=True, width="stretch", height=240)
    out = wb.round(2).reset_index()
    out["Month"] = out["Month"].dt.strftime("%Y-%m")
    st.download_button("⬇️ Monthly water balance (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{ct.name} monthly water balance.csv", mime="text/csv")


# ---------------------------------------------------------------------------------------------------------------------
def _tc_options(tc):
    opts = {}
    for k, nm in [("tc", "Kirpich (small, steep catchments)"), ("tc_ccp", "California Culvert Practice"),
                  ("tc_giandotti", "Giandotti (larger catchments)")]:
        if tc.get(k):
            opts[nm] = float(tc[k])
    return opts


def design_flood(ct, inp):
    _hint("A <b>design flood</b> is the flood a bridge, culvert, spillway or embankment is designed to pass. Steps: "
          "(1) the 24-hour rain expected once in T years, from the catchment's IMD record; (2) how much of it runs off, "
          "from the SCS curve number of the land cover and soils; (3) how fast it arrives, from the SCS unit "
          "hydrograph built on the time of concentration. The result is a full flood hydrograph for each return period.")
    c = st.columns(4)
    method = c[0].radio("Rain curve", ["GEV", "Gumbel"], key="eng_method", horizontal=True)
    rain, notes, tab = G.design_rain_24h(inp["daily"], method)
    if not rain:
        st.warning(" ".join(notes))
        return
    amc = c[1].radio("Ground wetness", ["II", "III", "I"], key="eng_amc", horizontal=True,
                     format_func={"I": "Dry (I)", "II": "Normal (II)", "III": "Wet (III)"}.get,
                     help="Indian design practice often assumes wet ground (III) during monsoon storms.")
    kind = pick("Rain pattern in the 24 hours", G.STORMS, key="eng_storm", where=c[2])
    base = c[3].number_input("Baseflow (m³/s)", 0.0, 100000.0, 0.0, key="eng_base")
    opts = _tc_options(inp["tc"])
    c2 = st.columns([2, 1, 1])
    if opts:
        names = list(opts) + ["My own value"]
        default = 2 if ct.area_km2 > 250 and len(opts) >= 3 else 0
        pick_tc = pick("Time of concentration", names, default=names[default], key="eng_tc_pick", where=c2[0],
                       format_func=lambda n: f"{n}: {opts[n]:.1f} h" if n in opts else n)
        tc = opts.get(pick_tc)
    else:
        pick_tc = "My own value"
        tc = None
        c2[0].info("Run 'Terrain and shape' to get the time of concentration; enter it by hand meanwhile.")
    if tc is None:
        tc = c2[1].number_input("Time of concentration (hours)", 0.1, 500.0, 6.0, key="eng_tc_own")
    combos, cn_single = inp["combos"], None
    if combos is None:
        cn_single = c2[2].number_input("Curve number (normal ground)", 30.0, 98.0, 75.0, key="eng_cn")
    cn, share = G.combos_or_single(combos, cn_single)
    cn_mean = float((cn * share).sum())
    c2[2].metric("Area-weighted curve number", f"{float((G.cn_amc(cn, amc) * share).sum()):.0f}",
                 f"normal ground: {cn_mean:.0f}", delta_color="off")
    rows, hyd = [], {}
    for T, p in rain.items():
        h, s = G.design_hydrograph(p, ct.area_km2, tc, cn, share, amc, kind, base)
        hyd[T] = h
        rows.append({"Return period (years)": T, "24-hour rain (mm)": round(p, 0),
                     "Runoff (mm)": round(s["Runoff depth (mm)"], 0),
                     "Peak discharge (m³/s)": round(s["Peak discharge (m³/s)"], 0),
                     "Peak per km² (m³/s/km²)": round(s["Peak per km² (m³/s/km²)"], 2),
                     "Time of peak (hours)": round(s["Time of peak (hours)"], 1),
                     "Flood volume (million m³)": round(s["Flood volume (million m³)"], 2)})
    summ = pd.DataFrame(rows)
    k = st.columns(3)
    for col, T in zip(k, [25, 50, 100]):
        r = summ[summ["Return period (years)"] == T]
        if len(r):
            col.metric(f"{T}-year flood peak", f"{r['Peak discharge (m³/s)'].iloc[0]:,.0f} m³/s",
                       f"{r['24-hour rain (mm)'].iloc[0]:.0f} mm rain", delta_color="off")
    st.dataframe(summ, hide_index=True, width="stretch")
    show_T = st.pills("Hydrographs to draw (click to add or remove)", list(hyd), selection_mode="multi",
                      default=[T for T in (25, 100) if T in hyd], key="eng_show_T", format_func=lambda t: f"{t}-year")
    if show_T:
        long = pd.concat([hyd[T].assign(Flood=f"{T}-year") for T in show_T])
        st.altair_chart(alt.Chart(long).mark_line().encode(
            alt.X("Hours from storm start:Q"), alt.Y("Discharge (m³/s):Q"), alt.Color("Flood:N"),
            tooltip=["Flood", "Hours from storm start", "Discharge (m³/s)"]).properties(height=300), width="stretch")
    st.caption(f"Time of concentration {tc:.1f} h · computation step {G.time_step(tc):g} h · "
               f"24-hour rain = IMD 1-day {method} value × 1.13. " + " ".join(notes[:1]))
    if ct.area_km2 > 2500:
        st.warning("For catchments above a few thousand km², one unit hydrograph for the whole area is crude: rain does "
                   "not fall evenly and the river network stores water. Treat these peaks as a first check and compare "
                   "with the CWC flood estimation report for your subzone.")
    allh = pd.concat([hyd[T].rename(columns={"Discharge (m³/s)": f"{T}-year discharge (m³/s)"}).set_index("Hours from storm start")
                      for T in hyd], axis=1).reset_index()
    b = st.columns(2)
    b[0].download_button("⬇️ Design flood summary (CSV)", summ.to_csv(index=False).encode("utf-8-sig"),
                         file_name=f"{ct.name} design floods.csv", mime="text/csv")
    b[1].download_button("⬇️ All hydrographs (CSV)", allh.to_csv(index=False).encode("utf-8-sig"),
                         file_name=f"{ct.name} design hydrographs.csv", mime="text/csv")
    _hint("Remember: this is a planning estimate from open data. For a real structure, follow the CWC flood estimation "
          "report of your hydro-meteorological subzone (or IRC SP-13 for small bridges) and use observed floods if a "
          "gauge exists (Streamflow Lab → Flood frequency).")


# ---------------------------------------------------------------------------------------------------------------------
def what_if(ct, inp):
    _hint("Change the land or the rain and see what happens to runoff, the design flood and soil erosion. The app moves "
          "land from one class to another on the same soils and re-runs the curve-number runoff, the 100-year design "
          "flood and the RUSLE cover factor. It is a quick sense check, not a full model.")
    combos = inp["combos"]
    if combos is None:
        st.info("What-if needs the land cover and soil maps. Make the report with 'Land use and land cover' and 'Soil' "
                "(both are in Quick).")
        return
    d = inp["daily"].copy()
    d["Date"] = pd.to_datetime(d["Date"])
    rain = d.set_index("Date")["Rainfall (mm)"]
    have = G.land_shares(combos)
    classes = [k for k in G.LC_NAMES if k in have.index and k not in (70, 80)]
    c = st.columns([1.2, 1.2, 1, 1])
    frm = c[0].pills("Take land from (one or more)", classes, selection_mode="multi", default=[k for k in (40,) if k in classes] or classes[:1],
                           format_func=G.LC_NAMES.get, key="wi_from")
    to = pick("Turn it into", [50, 10, 40, 30, 20, 60], format_func=G.LC_NAMES.get, key="wi_to", where=c[1])
    pts = c[2].slider("How much (% of catchment)", 0, 50, 10, key="wi_pts")
    dp = c[3].slider("Rainfall change (%)", -30, 30, 0, key="wi_rain",
                     help="For example +10 % for a wetter future climate.")
    new, moved = G.change_land(combos, [f for f in frm if f != to], to, pts)
    if moved < pts - 0.01:
        st.caption(f"Only {moved:.1f} % of the catchment is in the chosen classes, so only that much was moved.")
    P0, Q0 = G.yearly_runoff(rain, combos)
    P1, Q1 = G.yearly_runoff(rain, new, rain_change=dp)
    rd, _, _ = G.design_rain_24h(inp["daily"])
    tc = inp["tc"].get("tc_giandotti" if ct.area_km2 > 250 else "tc") or 6.0
    f0 = f1 = None
    if 100 in rd:
        cn0, s0 = G.combos_or_single(combos, None)
        cn1, s1 = G.combos_or_single(new, None)
        _, a = G.design_hydrograph(rd[100], ct.area_km2, tc, cn0, s0, "II")
        _, b = G.design_hydrograph(rd[100] * (1 + dp / 100), ct.area_km2, tc, cn1, s1, "II")
        f0, f1 = a["Peak discharge (m³/s)"], b["Peak discharge (m³/s)"]
    c0, c1 = G.mean_c(combos), G.mean_c(new)
    R0 = 79 + 0.363 * P0
    R1 = 79 + 0.363 * P1
    eros_ratio = (R1 * c1) / (R0 * c0) if c0 > 0 else 1.0
    base_A = inp["ero"].get("mean_A")

    def pct(a, b):
        return f"{100 * (b - a) / a:+.0f} %" if a else "n/a"
    k = st.columns(4)
    k[0].metric("Direct runoff", f"{Q1:,.0f} mm/yr", pct(Q0, Q1), delta_color="inverse")
    k[1].metric("Runoff share of rain", f"{100 * Q1 / P1:.0f} %", f"{100 * (Q1 / P1 - Q0 / P0):+.1f} points",
                delta_color="inverse")
    if f0:
        k[2].metric("100-year flood peak", f"{f1:,.0f} m³/s", pct(f0, f1), delta_color="inverse")
    if base_A:
        k[3].metric("Soil loss (RUSLE)", f"{base_A * eros_ratio:,.1f} t/ha/yr", pct(1, eros_ratio), delta_color="inverse")
    else:
        k[3].metric("Soil loss change (RUSLE)", pct(1, eros_ratio), help="Run 'Erosion and hazards' for absolute values.")
    s0, s1 = G.land_shares(combos), G.land_shares(new)
    t = pd.DataFrame({"Now (%)": 100 * s0, "What-if (%)": 100 * s1}).fillna(0)
    t.index = [G.LC_NAMES.get(int(i), str(i)) for i in t.index]
    t = t[(t > 0.05).any(axis=1)].round(1)
    long = t.reset_index(names="Land cover").melt("Land cover", var_name="Case", value_name="Share (%)")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        alt.Y("Land cover:N", title=None), alt.X("Share (%):Q"), alt.Color("Case:N", scale=alt.Scale(range=["#9aa4b1", "#2a78d6"])),
        alt.YOffset("Case:N"), tooltip=["Land cover", "Case", "Share (%)"]).properties(height=34 * len(t) + 30),
        width="stretch")
    st.caption("Runoff: SCS curve number on every day of the IMD record (normal wetness). Flood: 100-year 24-hour "
               "storm, SCS Type II pattern, SCS unit hydrograph. Erosion: RUSLE with the rainfall factor R and the "
               "land-cover factor C changed; slope and soil stay the same.")


# ---------------------------------------------------------------------------------------------------------------------
def future_climate(ct, inp):
    from . import climate as K
    ss = st.session_state
    _hint(f"How the catchment's climate may change by <b>{K.FUTURE[0]}–{K.FUTURE[1]}</b> compared with "
          f"<b>{K.BASE[0]}–{K.BASE[1]}</b>, from seven high-resolution CMIP6 climate models (HighResMIP, via the free "
          "Open-Meteo climate service). The app uses only the <b>change</b> each model shows and applies it to the "
          "catchment's own IMD record (the <b>delta method</b>), then asks: what happens to runoff, water shortage "
          "and the design flood? Seven models rarely agree exactly, so look at the range, not only the middle value.")
    key = (ct.name, round(ct.area_km2, 1), tuple(ct.outlet))
    if st.button("🌡️ Get the future climate", type="primary") and ss.get("clim_key") != key:
        box = st.empty()
        try:
            with st.spinner("Asking the climate service…"):
                ss.clim = K.fetch(ct.boundary, ct.area_km2, progress=lambda m: box.caption(m))
                ss.clim_key = key
            box.empty()
        except Exception as e:  # noqa: BLE001
            box.empty()
            st.error(f"Could not get the future climate: {e}")
    data = ss.get("clim") if ss.get("clim_key") == key else None
    if data is None:
        st.info("Press **Get the future climate** (about 10–40 seconds).")
        return
    tab = K.change_table(data)
    fac = K.monthly_factors(data)
    k = st.columns(4)
    for col, (ind, label) in zip(k, [("Yearly rainfall (mm)", "Yearly rainfall"),
                                     ("Wettest day of the year, Rx1day (mm)", "Wettest day (Rx1day)"),
                                     ("Mean maximum temperature (°C)", "Day temperature"),
                                     ("Days at 40 °C or hotter (per year)", "Days at 40 °C or more")]):
        r = tab[tab["Indicator"] == ind]
        if len(r):
            r = r.iloc[0]
            u = "%" if r["Change unit"] == "%" else (" °C" if r["Change unit"] == "°C" else " days")
            col.metric(label, f"{r['Median change']:+.1f}{u}", f"models: {r['Lowest model']:+.1f} to {r['Highest model']:+.1f}",
                       delta_color="off")
    show = tab[["Indicator", "Change unit", "Median change", "Lowest model", "Highest model",
                "Models agreeing on the direction"]]
    st.dataframe(show, hide_index=True, width="stretch")
    mt = K.monthly_chart_table(data)
    agg = mt.groupby(["Period", "Month"])["Rainfall (mm)"].agg(["median", "min", "max"]).reset_index()
    agg["Month name"] = agg["Month"].map(lambda m: pd.Timestamp(2000, m, 1).strftime("%b"))
    xm = alt.X("Month:Q", title=None, scale=alt.Scale(domain=[1, 12], nice=False),
               axis=alt.Axis(values=list(range(1, 13)), labelExpr="['Jan','Feb','Mar','Apr','May','Jun','Jul',"
                                                                   "'Aug','Sep','Oct','Nov','Dec'][datum.value - 1]"))
    colour = alt.Color("Period:N", scale=alt.Scale(range=["#2a78d6", "#e34948"]))
    band = alt.Chart(agg).mark_area(opacity=0.18).encode(xm, alt.Y("min:Q", title="Rainfall (mm per month)"),
                                                         alt.Y2("max:Q"), colour)
    line = alt.Chart(agg).mark_line(point=True).encode(xm, alt.Y("median:Q"), colour,
                                                       tooltip=["Period", "Month name", alt.Tooltip("median:Q", format=",.0f")])
    st.altair_chart((band + line).properties(height=280, title="Monthly rainfall in the models (line: middle model, "
                                                              "band: all models)"), width="stretch")

    # ---- what it means for the catchment
    st.markdown("#### What it means for this catchment")
    daily = inp["daily"]
    rd_now, _, _ = G.design_rain_24h(daily)
    rx = tab.set_index("Indicator").loc["Wettest day of the year, Rx1day (mm)"]
    rows = []
    m_now = G.monthly_inputs(daily)
    cap = (inp["awc"] or 150.0) * ss.get("eng_root", 1.0)
    cases = [("Today (IMD record)", None, 0.0), ("Future, middle model", "Rain ratio", rx["Median change"]),
             ("Future, driest model", "Rain ratio, lowest model", rx["Lowest model"]),
             ("Future, wettest model", "Rain ratio, highest model", rx["Highest model"])]
    tc = inp["tc"].get("tc_giandotti" if ct.area_km2 > 250 else "tc") or 6.0
    cn, sh = G.combos_or_single(inp["combos"], 75.0)
    for name, col, rxc in cases:
        d = daily if col is None else K.future_daily(daily, fac, col)
        m = G.monthly_inputs(d)
        wb = G.thornthwaite_mather(m, cap, ss.get("eng_quick", 5) / 100, ss.get("eng_rel", 50) / 100)
        _, yearly = G.water_balance_summary(wb)
        ym = yearly.mean()
        row = {"Case": name, "Rainfall (mm/yr)": round(ym["Rainfall (mm)"]), "Potential ET (mm/yr)": round(ym["Potential ET (mm)"]),
               "Runoff and recharge (mm/yr)": round(ym["Runoff (mm)"]),
               "Water shortage (mm/yr)": round(ym["Water shortage, PET minus AET (mm)"])}
        if 100 in rd_now:
            p100 = rd_now[100] * (1 + rxc / 100)
            _, s = G.design_hydrograph(p100, ct.area_km2, tc, cn, sh, "II")
            row["100-year 24-hour rain (mm)"] = round(p100)
            row["100-year flood peak (m³/s)"] = round(s["Peak discharge (m³/s)"])
        rows.append(row)
    imp = pd.DataFrame(rows)
    st.dataframe(imp, hide_index=True, width="stretch")
    st.caption("Water balance: Thornthwaite–Mather with the settings of the Monthly water balance section. PET is "
               "raised with the warming (Hargreaves temperature term). Flood: 100-year design rain scaled by the "
               "models' change in the wettest day, normal ground, SCS unit hydrograph.")
    with st.expander("Monthly change factors and every model"):
        f2 = fac.copy()
        f2.index = [pd.Timestamp(2000, m, 1).strftime("%b") for m in f2.index]
        st.dataframe(f2.round(3).reset_index(names="Month"), hide_index=True, width="stretch")
        st.dataframe(tab, hide_index=True, width="stretch")
        st.caption(f"Points used: {len(data['points'])} · models: {', '.join(data['base'])}.")
    fut = K.future_daily(daily, fac)
    b = st.columns(3)
    b[0].download_button("⬇️ Climate change table (CSV)", tab.to_csv(index=False).encode("utf-8-sig"),
                         file_name=f"{ct.name} climate change.csv", mime="text/csv")
    b[1].download_button("⬇️ What it means (CSV)", imp.to_csv(index=False).encode("utf-8-sig"),
                         file_name=f"{ct.name} climate impact.csv", mime="text/csv")
    b[2].download_button("⬇️ Future daily weather, middle model (CSV)",
                         data=lambda: fut.drop(columns=[c for c in ["Rainfall source"] if c in fut]).round(3)
                         .to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8-sig"),
                         file_name=f"{ct.name} future daily weather {K.FUTURE[0]}-{K.FUTURE[1]}.csv", mime="text/csv")
    _hint("The future daily file is your IMD record with each month's rain scaled and temperatures raised by the "
          "middle model's change, so it keeps today's day-to-day pattern. Use it in SWAT, HEC-HMS or GR4J to test "
          "your catchment under the future climate. Only one emission path is available here (HighResMIP, close to "
          "a high-emission future) and only up to 2050.")
