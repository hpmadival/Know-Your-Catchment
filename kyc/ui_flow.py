"""Streamflow Lab screen: upload daily flow, check it, fill short gaps (or send it to Hydro Gap Fill), then play."""
from .ui_common import pick
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from . import streamflow as F

SECTIONS = ["Hydrograph", "Flow duration curve", "Seasonal pattern", "Water balance by year", "Signatures",
            "Baseflow", "Flood frequency", "Recession", "Event explorer", "Rainfall-runoff model (GR4J)"]


def _rain(res):
    met = res.get("Meteorology")
    if met is None or "Daily data" not in met.tables:
        return None
    d = met.tables["Daily data"]
    return pd.Series(d["Rainfall (mm)"].values, index=pd.to_datetime(d["Date"]))


@st.fragment
def show(ct, res):
    ss = st.session_state
    st.markdown("<div class='hint'>Upload a daily streamflow record for this catchment's outlet (CSV: a date column "
                "and a discharge column in m³/s). The app checks it, helps fill gaps and lets you explore it with "
                "the catchment's IMD rainfall.</div>", unsafe_allow_html=True)
    up = st.file_uploader("Daily streamflow CSV", type=["csv"], key="fl_upload")
    if up is not None and ss.get("fl_key") != (up.name, up.size):
        try:
            q, col = F.read_flow(up)
            ss.fl_raw, ss.fl_col, ss.fl_key, ss.fl_source = q, col, (up.name, up.size), f"{up.name} (column '{col}')"
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file: {e}")
    if ss.get("fl_raw") is None and ss.get("flow") is not None:
        ss.fl_raw, ss.fl_source = ss.flow, "the file uploaded in Step 2"
    q0 = ss.get("fl_raw")
    if q0 is None:
        st.info("No streamflow yet. Upload a file above (or in Step 2). Tip: CWC daily flow can be requested from "
                "India-WRIS.")
        return
    rain = _rain(res)

    # ---------------- 1. data check
    st.markdown("#### 1. Data check")
    gaps = F.gap_table(q0)
    av = F.availability(q0)
    c = st.columns(5)
    c[0].metric("Record", f"{q0.index.min():%Y} to {q0.index.max():%Y}")
    c[1].metric("Days with data", f"{100 * q0.notna().mean():.1f} %")
    c[2].metric("Gaps", f"{len(gaps)}")
    c[3].metric("Longest gap", f"{int(gaps['Length (days)'].max()) if len(gaps) else 0} days")
    c[4].metric("Mean flow", f"{q0.mean():,.2f} m³/s")
    st.caption(f"Source: {ss.get('fl_source', '')}. Negative values were treated as missing.")
    st.altair_chart(alt.Chart(av).mark_rect().encode(
        alt.X("Year:O", title=None), alt.Color("Complete (%):Q", scale=alt.Scale(domain=[0, 100], range=["#e34948", "#f7d774", "#1baf7a"]),
                                               legend=alt.Legend(title="Days with data (%)")),
        tooltip=["Year", "Days with data", "Complete (%)"]).properties(height=60), width="stretch")
    if len(gaps):
        with st.expander(f"All {len(gaps)} gaps, longest first"):
            st.dataframe(gaps, hide_index=True, width="stretch", height=220)

    # ---------------- 2. gaps
    st.markdown("#### 2. Fill the gaps")
    c1, c2 = st.columns([1, 1.3])
    with c1:
        do_fill = st.toggle("Fill short gaps by joining the values on either side", value=bool(len(gaps)), key="fl_fill")
        n = st.slider("Longest gap to fill this way (days)", 1, 7, 3, key="fl_fill_days", disabled=not do_fill)
        if do_fill:
            q, flag = F.fill_short_gaps(q0, n)
            k = int((flag.str.startswith("Filled")).sum())
            st.caption(f"{k} days filled; {int(q.isna().sum())} days still missing. Every value carries a flag in the download.")
            st.download_button("⬇️ Flow with flags (CSV)", pd.DataFrame({"Discharge (m³/s)": q.round(4), "Flag": flag})
                               .to_csv(date_format="%Y-%m-%d").encode("utf-8-sig"), file_name="streamflow with flags.csv",
                               mime="text/csv")
        else:
            q = q0
    with c2:
        with st.container(border=True):
            st.markdown("**Longer gaps? Use Hydro Gap Fill**")
            st.markdown("<div class='hint'>Hydro Gap Fill flags doubtful values, tests consistency and fills gaps "
                        "statistically (best-neighbour regression, normal ratio, distance weighting and more). "
                        "1) Download the ready file, 2) open Hydro Gap Fill and load it, 3) bring the filled file "
                        "back here.</div>", unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            b1.download_button("⬇️ 1. Gap-Fill-ready CSV", F.gap_fill_csv(q0, ct.name, rain), file_name=f"{ct.name} flow for Gap Fill.csv",
                               mime="text/csv", width="stretch")
            b2.link_button("2. Open Hydro Gap Fill ↗", F.GAP_FILL_URL, width="stretch")
            back = st.file_uploader("3. The filled file (CSV)", type=["csv"], key="fl_back")
            if back is not None:
                try:
                    qb, colb = F.read_flow(back)
                    st.success(f"Using the filled column '{colb}': {100 * qb.notna().mean():.1f} % of days now have values.")
                    q = qb
                except Exception as e:  # noqa: BLE001
                    st.error(f"Could not read the filled file: {e}")
    q_mm = q * 86.4 / ct.area_km2

    # ---------------- 3. play
    st.markdown("#### 3. Explore")
    sec = st.segmented_control("Streamflow Lab", SECTIONS, default="Hydrograph", key="fl_section",
                               label_visibility="collapsed") or "Hydrograph"
    yrs = sorted(set(q.dropna().index.year))
    if sec == "Hydrograph":
        y0, y1 = (st.select_slider("Years", options=yrs, value=(yrs[max(0, len(yrs) - 3)], yrs[-1]), key="fl_hy")
                  if len(yrs) > 1 else (yrs[0], yrs[0]))
        part = q.loc[f"{y0}-01-01":f"{y1}-12-31"].rename("Discharge (m³/s)").reset_index()
        flow = alt.Chart(part).mark_line(color="#2a78d6", strokeWidth=1).encode(
            alt.X("Date:T", title=None), alt.Y("Discharge (m³/s):Q"), tooltip=["Date:T", alt.Tooltip("Discharge (m³/s):Q", format=",.2f")]
        ).properties(height=280)
        if rain is not None:
            rp = rain.loc[f"{y0}-01-01":f"{y1}-12-31"].rename("Rainfall (mm)").reset_index().rename(columns={"index": "Date"})
            rp.columns = ["Date", "Rainfall (mm)"]
            rch = alt.Chart(rp).mark_bar(color="#7fb2e5").encode(
                alt.X("Date:T", title=None, axis=alt.Axis(labels=False)), alt.Y("Rainfall (mm):Q", scale=alt.Scale(reverse=True)),
                tooltip=["Date:T", "Rainfall (mm):Q"]).properties(height=110)
            st.altair_chart(alt.vconcat(rch, flow).resolve_scale(x="shared").interactive(), width="stretch")
            st.caption("Top: catchment rainfall (IMD), hanging down. Bottom: streamflow. Drag and scroll to zoom.")
        else:
            st.altair_chart(flow.interactive(), width="stretch")
    elif sec == "Flow duration curve":
        t = F.fdc_table(q)
        log = st.toggle("Log scale", value=True, key="fl_fdc_log")
        st.altair_chart(alt.Chart(t).mark_line(color="#2a78d6").encode(
            alt.X("Percent of time exceeded:Q"), alt.Y("Discharge (m³/s):Q", scale=alt.Scale(type="symlog" if log else "linear"))),
            width="stretch")
        st.dataframe(pd.DataFrame({"Exceeded (% of time)": [1, 5, 10, 25, 50, 75, 90, 95, 99],
                                   "Discharge (m³/s)": [round(float(q.quantile(1 - p / 100)), 3) for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]]}),
                     hide_index=True)
    elif sec == "Seasonal pattern":
        m = pd.DataFrame({"Month": range(1, 13)})
        mq = q.groupby(q.index.month).mean()
        m["Mean flow (m³/s)"] = m["Month"].map(mq)
        if rain is not None:
            mr = rain.resample("MS").sum(min_count=20)
            m["Mean rainfall (mm per month)"] = m["Month"].map(mr.groupby(mr.index.month).mean())
        m["Month"] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        base = alt.Chart(m).encode(alt.X("Month:N", sort=list(m["Month"])))
        ch = base.mark_line(point=True, color="#2a78d6").encode(alt.Y("Mean flow (m³/s):Q"))
        if "Mean rainfall (mm per month)" in m:
            ch = alt.layer(base.mark_bar(color="#c6dbef").encode(alt.Y("Mean rainfall (mm per month):Q")), ch).resolve_scale(y="independent")
        st.altair_chart(ch, width="stretch")
        st.dataframe(m.round(2), hide_index=True)
    elif sec == "Water balance by year":
        wb = F.water_balance(q_mm, rain)
        if wb.empty:
            st.info("No water year (June–May) has 90 % or more days of flow.")
        else:
            lf = wb.melt("Water year (June–May)", ["Rainfall (mm)", "Runoff (mm)"], "What", "mm")
            st.altair_chart(alt.Chart(lf).mark_bar().encode(alt.X("Water year (June–May):N"), alt.Y("mm:Q"),
                                                            alt.Color("What:N", scale=alt.Scale(range=["#9ecae1", "#2a78d6"])),
                                                            alt.XOffset("What:N")), width="stretch")
            st.dataframe(wb, hide_index=True, width="stretch")
            st.caption("Runoff depth is flow spread over the catchment area. Runoff ratio = runoff ÷ rainfall.")
    elif sec == "Signatures":
        sig = F.signatures(q_mm, rain)
        st.dataframe(sig, hide_index=True, width="stretch", height=560)
        st.caption("CAMELS definitions (Addor et al., 2018), flow in mm/day, June–May water year. Q95 is a LOW flow "
                   "(exceeded 95 % of the time) and Q5 a HIGH flow.")
    elif sec == "Baseflow":
        bf = F.baseflow(q)
        y0, y1 = (st.select_slider("Years", options=yrs, value=(yrs[max(0, len(yrs) - 2)], yrs[-1]), key="fl_bf")
                  if len(yrs) > 1 else (yrs[0], yrs[0]))
        d = pd.DataFrame({"Streamflow": q, "Baseflow": bf}).loc[f"{y0}-01-01":f"{y1}-12-31"].reset_index()
        d = d.rename(columns={d.columns[0]: "Date"})
        lf = d.melt("Date", var_name="What", value_name="m³/s")
        st.altair_chart(alt.Chart(lf).mark_area(opacity=0.6).encode(alt.X("Date:T"), alt.Y("m³/s:Q", stack=None),
                                                                     alt.Color("What:N", scale=alt.Scale(range=["#f6b08f", "#2a78d6"]))).interactive(),
                        width="stretch")
        ok = bf.notna()
        st.metric("Baseflow index", f"{bf[ok].sum() / q[ok].sum():.2f}" if ok.any() else "–",
                  help="Lyne–Hollick filter, alpha 0.925, three passes (as in CAMELS).")
    elif sec == "Flood frequency":
        tab, am = F.flood_frequency(q)
        if tab.empty:
            st.info("Flood frequency needs at least 8 water years with 80 % or more days of flow.")
        else:
            lf = tab.melt("Return period (years)", var_name="Method", value_name="Peak flow (m³/s)")
            obs = pd.DataFrame({"Return period (years)": (len(am) + 1) / np.arange(1, len(am) + 1),
                                "Peak flow (m³/s)": np.sort(am.values)[::-1], "Method": "Observed (Weibull)"})
            st.altair_chart(alt.layer(
                alt.Chart(lf).mark_line(point=True).encode(alt.X("Return period (years):Q", scale=alt.Scale(type="log")),
                                                           alt.Y("Peak flow (m³/s):Q"), alt.Color("Method:N")),
                alt.Chart(obs).mark_circle(color="black").encode(alt.X("Return period (years):Q"), alt.Y("Peak flow (m³/s):Q"))),
                width="stretch")
            st.dataframe(tab, hide_index=True, width="stretch")
            st.caption("Largest flow of each June–May water year. Gumbel and GEV fitted by L-moments; Log-Pearson III by moments of the logs.")
    elif sec == "Recession":
        X, Y = F.recession_pairs(q_mm)
        a, b, r2 = F.recession_fit(X, Y)
        if np.isnan(b):
            st.info("Not enough falling stretches (October–May, at least 5 days) to fit a recession.")
        else:
            d = pd.DataFrame({"Q (mm/day)": X, "−dQ/dt (mm/day²)": Y})
            xx = np.geomspace(X.min(), X.max(), 50)
            fit = pd.DataFrame({"Q (mm/day)": xx, "−dQ/dt (mm/day²)": a * xx ** b})
            st.altair_chart(alt.layer(
                alt.Chart(d).mark_circle(size=12, opacity=0.4).encode(alt.X("Q (mm/day):Q", scale=alt.Scale(type="log")),
                                                                     alt.Y("−dQ/dt (mm/day²):Q", scale=alt.Scale(type="log"))),
                alt.Chart(fit).mark_line(color="#e34948").encode(alt.X("Q (mm/day):Q"), alt.Y("−dQ/dt (mm/day²):Q"))),
                width="stretch")
            st.caption(f"Brutsaert–Nieber recession: −dQ/dt = a Q^b with a = {a:.4g}, b = {b:.2f}, R² = {r2:.2f} "
                       f"({len(X)} pairs from October–May falling stretches).")
    elif sec == "Rainfall-runoff model (GR4J)":
        gr4j_section(ct, res, q)
    else:
        pk = F.peaks_table(q, rain)
        st.write("The biggest independent flow peaks (at least 7 days apart). Pick one to see the storm behind it.")
        st.dataframe(pk, hide_index=True, width="stretch", height=220)
        if len(pk):
            d = pick("Peak", list(pk["Peak date"]), key="fl_ev")
            d = pd.Timestamp(d)
            w = st.slider("Days before and after", 3, 30, 10, key="fl_ev_w")
            win = pd.date_range(d - pd.Timedelta(days=w), d + pd.Timedelta(days=w))
            fq = q.reindex(win).rename("Discharge (m³/s)").reset_index().rename(columns={"index": "Date"})
            fq.columns = ["Date", "Discharge (m³/s)"]
            ch = alt.Chart(fq).mark_line(point=True, color="#2a78d6").encode(alt.X("Date:T"), alt.Y("Discharge (m³/s):Q")).properties(height=240)
            if rain is not None:
                fr = rain.reindex(win).rename("Rainfall (mm)").reset_index()
                fr.columns = ["Date", "Rainfall (mm)"]
                rc = alt.Chart(fr).mark_bar(color="#7fb2e5").encode(alt.X("Date:T", axis=alt.Axis(labels=False), title=None),
                                                                     alt.Y("Rainfall (mm):Q", scale=alt.Scale(reverse=True))).properties(height=110)
                ch = alt.vconcat(rc, ch).resolve_scale(x="shared")
                ev_r = rain.reindex(win).sum()
                ev_q = q.reindex(win).sum() * 86400 / (ct.area_km2 * 1e6) * 1000
                st.caption(f"In this window: rainfall {ev_r:,.0f} mm, runoff {ev_q:,.0f} mm, so about "
                           f"{100 * ev_q / ev_r:.0f} % of the rain left as streamflow." if ev_r > 0 else "")
            st.altair_chart(ch, width="stretch")


def gr4j_section(ct, res, q):
    from . import engineering as G
    ss = st.session_state
    st.markdown("<div class='hint'><b>GR4J</b> is a small daily rainfall-runoff model from France (Perrin et al. 2003) "
                "with just four numbers to tune. It turns the catchment's IMD rainfall and PET into streamflow. The app "
                "tunes the four numbers on the first part of your record (<b>calibration</b>) and then checks them on "
                "the rest (<b>validation</b>), which the model has never seen. Once it works, you can fill gaps or "
                "test 'what if it rains 10 % more'.</div>", unsafe_allow_html=True)
    met = res.get("Meteorology")
    if met is None or "Daily data" not in met.tables:
        st.info("GR4J needs the IMD rainfall and PET of the Meteorology part.")
        return
    df = G.gr4j_inputs(met.tables["Daily data"], q, ct.area_km2)
    obs_days = df["Observed flow (mm/day)"].notna()
    if obs_days.sum() < 3 * 365:
        st.warning(f"Your flow and the weather data overlap on only {int(obs_days.sum())} days. GR4J needs at least "
                   "about three years together. Make the report with a weather period that covers your flow record.")
        return
    first, last = df.index[obs_days].min(), df.index[obs_days].max()
    yrs = list(range(first.year + 1, last.year))
    c = st.columns([2, 1])
    cal_end_y = c[0].select_slider("Calibrate up to the end of", yrs, value=yrs[int(len(yrs) * 0.65)] if yrs else last.year,
                                   key="gr_cal_end", help="Years after this are used for validation.") if len(yrs) > 1 else last.year
    cal_end = pd.Timestamp(cal_end_y, 12, 31)
    key = (ss.get("fl_key"), len(q), float(q.sum(skipna=True)), cal_end_y, len(df))
    if c[1].button("⚙️ Calibrate GR4J", type="primary", width="stretch") or (ss.get("gr_key") == key and "gr_best" in ss):
        if ss.get("gr_key") != key:
            bar = st.progress(0.0, "Tuning the four numbers…")
            best, k = G.calibrate(df, cal_end, progress=lambda f: bar.progress(f, "Tuning the four numbers…"))
            bar.empty()
            ss.gr_best, ss.gr_key = best, key
            for i, v in enumerate(best):
                ss[f"gr_x{i}"] = round(float(v), 2 if i in (1, 3) else 0)
    else:
        st.info("Press **Calibrate GR4J**. It takes about 5–20 seconds.")
        return
    st.markdown("**The four numbers** (move them to see how each one changes the flow; the button above resets them)")
    cols = st.columns(4)
    x = []
    for i, (nm, (lo, hi), mean) in enumerate(zip(G.GR4J_NAMES, G.GR4J_BOUNDS, G.GR4J_MEANING)):
        if f"gr_x{i}" not in ss:
            ss[f"gr_x{i}"] = round(float(ss.gr_best[i]), 2 if i in (1, 3) else 0)
        x.append(cols[i].slider(nm, float(lo), float(hi), key=f"gr_x{i}", step=0.01 if i in (1, 3) else 1.0, help=mean))
    sim = G.gr4j(x, df["Rainfall (mm)"].values, df["PET (mm)"].values)
    df = df.assign(**{"Simulated flow (mm/day)": sim})
    warm = df.index >= df.index[0] + pd.Timedelta(days=365)
    calm = warm & (df.index <= cal_end)
    valm = warm & (df.index > cal_end)
    o, s_ = df["Observed flow (mm/day)"].values, df["Simulated flow (mm/day)"].values
    rows = []
    for nm, m in [("Calibration", calm), ("Validation", valm)]:
        if (m & obs_days.values).sum() > 30:
            rows.append({"Period": nm, "Days": int((m & obs_days.values).sum()), "NSE": round(G.nse(o[m], s_[m]), 2),
                         "KGE": round(G.kge(o[m], s_[m]), 2), "Volume error (%)": round(G.pbias(o[m], s_[m]), 1)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("NSE and KGE: 1 is perfect; above 0.5 is usually called satisfactory for daily flow, above 0.75 good. "
               "Volume error within ±10 % is good.")
    y0, y1 = st.select_slider("Years to show", list(range(df.index.year.min(), df.index.year.max() + 1)),
                              value=(max(df.index.year.max() - 2, df.index.year.min()), df.index.year.max()), key="gr_years")
    part = df.loc[f"{y0}-01-01":f"{y1}-12-31"]
    cms = 1 / 86.4 * ct.area_km2
    plot = pd.DataFrame({"Date": part.index, "Observed": part["Observed flow (mm/day)"] * cms,
                         "GR4J": part["Simulated flow (mm/day)"] * cms}).melt("Date", var_name="Series",
                                                                               value_name="Discharge (m³/s)")
    st.altair_chart(alt.Chart(plot).mark_line(strokeWidth=1.2).encode(
        alt.X("Date:T", title=None), alt.Y("Discharge (m³/s):Q"),
        alt.Color("Series:N", scale=alt.Scale(range=["#1f1f1f", "#2a78d6"]))).properties(height=300), width="stretch")
    filled = df["Observed flow (mm/day)"].isna() & warm
    out = pd.DataFrame({"Rainfall (mm)": df["Rainfall (mm)"], "PET (mm)": df["PET (mm)"].round(2),
                        "Observed discharge (m³/s)": (df["Observed flow (mm/day)"] * cms).round(3),
                        "GR4J discharge (m³/s)": (df["Simulated flow (mm/day)"] * cms).round(3)})
    out["Observed or GR4J where missing (m³/s)"] = out["Observed discharge (m³/s)"].fillna(out["GR4J discharge (m³/s)"])
    st.caption(f"The download also gives a gap-free series: your observations, with GR4J used on the "
               f"{int(filled.sum())} days that have weather data but no flow. Parameters: "
               + ", ".join(f"{n.split(' –')[0]} = {v:.2f}" for n, v in zip(G.GR4J_NAMES, x)) + ".")
    st.download_button("⬇️ GR4J results (CSV)", out.rename_axis("Date").to_csv(date_format="%Y-%m-%d").encode("utf-8-sig"),
                       file_name=f"{ct.name} GR4J.csv", mime="text/csv")
