"""Explorer screen: any series the app produced (or your own) in different ways."""
from .ui_common import pick
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt


@st.fragment
def show(res):
    ss = st.session_state
    from kyc import analysis as A
    st.subheader("Explore the data your own way")
    st.write("Pick a data set and the variables, then look at them in different ways. Everything here can be "
             "downloaded as a table.")
    sources = {}
    met = res.get("Meteorology")
    if met is not None and "Daily data" in met.tables:
        d = met.tables["Daily data"].copy()
        d.index = pd.to_datetime(d.pop("Date"))
        sources["Daily weather of the catchment"] = d.select_dtypes("number")
        if met.extra.get("sub_rain") is not None:
            sr = met.extra["sub_rain"].copy()
            sr.columns = [f"{c} rainfall (mm)" for c in sr.columns]
            sources["Daily IMD rainfall of each subbasin"] = sr
    cr = res.get("Crops and irrigation")
    if cr is not None and "NDVI time series (MODIS 250 m)" in cr.tables:
        n = cr.tables["NDVI time series (MODIS 250 m)"].copy()
        n.index = pd.to_datetime(n.pop("Date"))
        sources["Greenness (NDVI, every 16 days)"] = n
    hy = res.get("Hydrology and water balance")
    if hy is not None and "Yearly water balance" in hy.tables:
        w = hy.tables["Yearly water balance"].copy()
        w.index = pd.to_datetime(w.pop("Year").astype(int).astype(str) + "-01-01")
        sources["Yearly water balance"] = w
    fl = ss.get("fl_raw") if ss.get("fl_raw") is not None else ss.get("flow")
    if fl is not None:
        sources["Your streamflow (m³/s)"] = fl.to_frame("Discharge (m³/s)")
    up = st.file_uploader("Or analyse your own time series: a CSV with a date column and number columns",
                          type=["csv"], key="an_upload")
    if up is not None:
        try:
            sources["Your own time series"] = A.read_series_csv(up)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file: {e}")
    if not sources:
        st.info("Run a report with Meteorology (or upload a time series above) to analyse data here.")
        return
    c1, c2 = st.columns([1, 2])
    src = pick("Data set", list(sources), key="ex_src", where=c1)
    df = sources[src]
    cols = list(df.columns)
    default = [c for c in cols if "Rainfall" in c][:1] or cols[:1]
    var = c2.multiselect("Variables (up to 6)", cols, default=default, max_selections=6)
    if not var:
        st.info("Choose at least one variable.")
        return
    yrs = sorted(set(df.index.year))
    c1, c2, c3 = st.columns(3)
    if len(yrs) > 1:
        ya, yb = c1.select_slider("Period", options=yrs, value=(yrs[0], yrs[-1]))
    else:
        ya = yb = yrs[0]
    step = pick("Time step", ["As it is", "Monthly", "Seasonal (each year)", "Yearly"],
                default="Monthly" if src.startswith("Daily") else "As it is", key=f"ex_step_{src}", where=c2)
    view = pick("View", ["Time series", "Average year (month by month)", "Box plot by month",
                                 "Exceedance (duration) curve", "Difference from the average (anomaly)",
                                 "Trend test (yearly)", "Moving average", "Relationship between two variables",
                                 "Double mass curve"], key="ex_view")
    d = df.loc[(df.index.year >= ya) & (df.index.year <= yb), var]
    agg = A.aggregate(d, step)
    st.caption("Amounts in mm (rainfall, PET, runoff) are added up over each time step; everything else is averaged.")

    def long(frame, xname):
        f = frame.copy()
        f.index.name = xname
        return f.reset_index().melt(xname, var_name="Variable", value_name="Value")

    xname = "Season" if step.startswith("Seasonal") else "Date"
    out = agg
    if view == "Time series":
        lf = long(agg, xname)
        x = alt.X(f"{xname}:{'N' if xname == 'Season' else 'T'}", title=xname)
        mark = alt.Chart(lf).mark_bar() if (step in ("Yearly", "Monthly") and len(var) == 1 and any(A.is_total(v) for v in var)) \
            else alt.Chart(lf).mark_line(point=len(lf) < 200)
        st.altair_chart(mark.encode(x, alt.Y("Value:Q"), alt.Color("Variable:N"),
                                    tooltip=[xname, "Variable", alt.Tooltip("Value:Q", format=",.2f")]).interactive(),
                        width="stretch")
    elif view == "Average year (month by month)":
        out = A.average_year(d)
        lf = out.reset_index().melt("Month", var_name="Variable", value_name="Value")
        st.altair_chart(alt.Chart(lf).mark_line(point=True).encode(
            alt.X("Month:N", sort=A.MONTHS), alt.Y("Value:Q"), alt.Color("Variable:N"),
            tooltip=["Month", "Variable", alt.Tooltip("Value:Q", format=",.2f")]), width="stretch")
    elif view == "Box plot by month":
        m = A.aggregate(d, "Monthly") if step == "As it is" and src.startswith("Daily") else agg
        lf = m.copy()
        lf["Month"] = [A.MONTHS[i - 1] for i in lf.index.month]
        lf = lf.melt("Month", var_name="Variable", value_name="Value")
        st.altair_chart(alt.Chart(lf).mark_boxplot().encode(alt.X("Month:N", sort=A.MONTHS), alt.Y("Value:Q"),
                                                            alt.Color("Variable:N"), alt.XOffset("Variable:N")),
                        width="stretch")
        out = m
    elif view == "Exceedance (duration) curve":
        out = A.exceedance(agg)
        log_y = st.checkbox("Log scale", value=False)
        st.altair_chart(alt.Chart(out).mark_line().encode(
            alt.X("Percent of time exceeded:Q"),
            alt.Y("Value:Q", scale=alt.Scale(type="symlog") if log_y else alt.Scale()),
            alt.Color("Variable:N")).interactive(), width="stretch")
    elif view == "Difference from the average (anomaly)":
        out = A.anomalies(agg)
        lf = long(out, xname)
        lf["Sign"] = np.where(lf["Value"] >= 0, "Above average", "Below average")
        st.altair_chart(alt.Chart(lf).mark_bar().encode(
            alt.X(f"{xname}:{'N' if xname == 'Season' else 'T'}"), alt.Y("Value:Q"),
            alt.Color("Sign:N", scale=alt.Scale(range=["#2166ac", "#b2182b"])), alt.Row("Variable:N")),
            width="stretch")
    elif view == "Trend test (yearly)":
        tab, lines = A.trend(d)
        st.dataframe(tab, width="stretch", hide_index=True)
        if len(lines):
            base = alt.Chart(lines).encode(alt.X("Year:O"))
            st.altair_chart(alt.layer(base.mark_bar(opacity=0.6).encode(alt.Y("Value:Q")),
                                      base.mark_line(color="#b2182b").encode(alt.Y("Trend line:Q"))).facet(
                row="Variable:N").resolve_scale(y="independent"), width="stretch")
        st.caption("Mann-Kendall test at the 5 % level; the red line is Sen's slope through the median.")
        out = tab
    elif view == "Moving average":
        w = st.slider("Window (number of time steps)", 2, 60, 12 if step == "Monthly" else 5)
        ma = A.moving_average(agg, w)
        lf = long(agg, xname).assign(Kind="Values")
        lm = long(ma, xname).assign(Kind=f"Moving average ({w})")
        st.altair_chart(alt.Chart(pd.concat([lf, lm])).mark_line().encode(
            alt.X(f"{xname}:{'N' if xname == 'Season' else 'T'}"), alt.Y("Value:Q"), alt.Color("Variable:N"),
            alt.StrokeDash("Kind:N")).interactive(), width="stretch")
        out = ma
    elif view in ("Relationship between two variables", "Double mass curve"):
        if len(var) < 2:
            st.info("Choose two variables above.")
            return
        a, b = var[0], var[1]
        if view.startswith("Relationship"):
            pairs, stt = A.relationship(agg, a, b)
            st.altair_chart(alt.Chart(pairs.reset_index(drop=True)).mark_circle(opacity=0.6).encode(
                alt.X(f"{a}:Q"), alt.Y(f"{b}:Q")) + alt.Chart(pairs.reset_index(drop=True)).transform_regression(
                a, b).mark_line(color="#b2182b").encode(alt.X(f"{a}:Q"), alt.Y(f"{b}:Q")), width="stretch")
            st.dataframe(pd.DataFrame([stt]), width="stretch", hide_index=True)
            out = pairs
        else:
            out = A.double_mass(agg, a, b)
            st.altair_chart(alt.Chart(out).mark_line(point=len(out) < 100).encode(
                alt.X(f"Cumulative {a}:Q"), alt.Y(f"Cumulative {b}:Q"), tooltip=["Date"]), width="stretch")
            st.caption("A straight line means the two records agree over time; a bend shows when one of them changed.")
    st.markdown("**Statistics for the chosen period and time step**")
    st.dataframe(A.stats_table(agg), width="stretch", hide_index=True)
    st.download_button("Download the data behind this view (CSV)",
                       (out if isinstance(out, pd.DataFrame) else agg).to_csv().encode("utf-8-sig"),
                       file_name=f"{src} - {view}.csv", mime="text/csv")


