"""Screens for the satellite photo, the 3D view and comparing catchments."""
from .ui_common import pick
import io

import altair as alt
import pandas as pd
import streamlit as st

from . import compare as K


def _hint(text):
    st.markdown(f"<div class='hint'>{text}</div>", unsafe_allow_html=True)


def _png(fig):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------------------------------------------------------------
@st.fragment
def satellite(ct):
    from . import satellite as S
    from .jobs import heavy_job
    ss = st.session_state
    _hint("A recent <b>Sentinel-2</b> picture of the catchment (10 m pixels, made coarser for big catchments) and a map "
          "of open water from the <b>NDWI</b> water index. Clouds and their shadows are removed and the clearest scenes "
          "are stitched together. Compare the dry season with after the monsoon to see tanks and reservoirs fill.")
    import datetime as dt
    this = dt.date.today().year
    c = st.columns([1, 1.6, 1])
    year = c[0].selectbox("Year", list(range(this, 2016, -1)), index=1, key="sat_year")
    season = pick("Season", list(S.SEASONS), key="sat_season", where=c[1])
    go = c[2].button("🛰️ Get the picture", type="primary", width="stretch")
    key = (ct.name, ct.area_km2, year, season)
    if go:
        box = st.empty()
        try:
            with heavy_job(lambda: box.info("Another visitor's job is running; yours starts as soon as it finishes…")):
                with st.spinner("Reading Sentinel-2…"):
                    ss.sat = S.fetch(ct, year, season, progress=lambda m: box.caption(m))
                    ss.sat_key = key
            box.empty()
        except Exception as e:  # noqa: BLE001
            box.empty()
            st.error(f"Could not get the picture: {e}")
    sat = ss.get("sat")
    if sat is None or ss.get("sat_key") != key:
        st.info("Choose a year and season, then press **Get the picture** (about 20 seconds to 2 minutes).")
        return
    thr = st.slider("Water threshold (NDWI)", -0.3, 0.4, 0.0, 0.05, key="sat_thr",
                    help="0 is the usual value. Lower it to catch muddy or weedy water, raise it if wet fields show as water.")
    stats, _ = S.water_stats(sat, thr)
    k = st.columns(3)
    for col, (n, v) in zip(k, stats.items()):
        col.metric(n, f"{v:,.2f}" if "km²" in n else f"{v:.1f} %")
    view = st.segmented_control("Show", ["Photo", "Water index", "Water map"], default="Photo", key="sat_view")
    what = {"Photo": "photo", "Water index": "ndwi", "Water map": "water"}.get(view or "Photo")
    st.image(_png(S.figure(sat, ct, what, thr)), width="stretch")
    st.caption(f"{len(sat['scenes'])} scene(s) used, {sat['grid'].res:.0f} m pixels. Source: Copernicus Sentinel-2 "
               "Level-2A via Microsoft Planetary Computer.")
    with st.expander("Scenes used"):
        st.dataframe(pd.DataFrame(sat["scenes"]), hide_index=True, width="stretch")
    b = st.columns(2)
    b[0].download_button("⬇️ Photo (GeoTIFF)", data=lambda: S.geotiff(sat, "rgb"), file_name=f"{ct.name} Sentinel-2 photo.tif",
                         mime="image/tiff")
    b[1].download_button("⬇️ NDWI (GeoTIFF)", data=lambda: S.geotiff(sat, "ndwi"), file_name=f"{ct.name} NDWI.tif",
                         mime="image/tiff")


# ---------------------------------------------------------------------------------------------------------------------
@st.fragment
def view3d(ct):
    from . import view3d as V
    _hint("Turn and tilt the catchment in 3D: <b>drag</b> to move, <b>right-drag</b> (or Ctrl + drag) to rotate and tilt, "
          "<b>scroll</b> to zoom. Heights are stretched so hills stand out. Orange is the boundary, blue the streams, "
          "and the land outside the catchment is faded.")
    c = st.columns([1.2, 1.4, 1, 1])
    mode = c[0].radio("View", ["Interactive", "Picture"], horizontal=True, key="v3_mode",
                      help="Interactive needs internet map tiles; Picture is drawn from the app's own DEM.")
    tex = pick("Ground cover", list(V.TEXTURES), key="v3_tex", where=c[1])
    ex = c[2].slider("Stretch heights", 1.0, 6.0, 2.0, 0.5, key="v3_ex")
    streams = c[3].toggle("Streams", value=True, key="v3_streams", disabled=tex != V.APP_TERRAIN,
                          help="Shown on the app's own terrain. The satellite view shows the boundary only.")
    if mode == "Interactive":
        try:
            with st.spinner("Building the 3D terrain…"):
                st.pydeck_chart(V.deck(ct, ex, tex, streams), height=620)
        except Exception as e:  # noqa: BLE001
            st.warning(f"The interactive view could not be drawn ({e}). Showing the picture instead.")
            mode = "Picture"
    if mode == "Picture":
        az = st.slider("Turn", -180, 180, -60, 15, key="v3_az")
        st.image(_png(V.picture(ct, ex, azim=az)), width="stretch")


# ---------------------------------------------------------------------------------------------------------------------
@st.fragment
def compare(ct, res):
    ss = st.session_state
    _hint("Put catchments side by side. <b>Add this catchment</b> keeps its numbers in this session; "
          "<b>Download this card</b> saves them as a small file you can load later or share, so you can compare "
          "catchments made on different days or by different people. Use the same report type (Quick or Full) "
          "for a fair comparison.")
    cards = ss.setdefault("cmp_cards", [])
    mine = K.card(ct, res)
    c = st.columns(3)
    if c[0].button("➕ Add this catchment", width="stretch"):
        cards[:] = [x for x in cards if not (x["name"] == mine["name"] and x["outlet"] == mine["outlet"])] + [mine]
    c[1].download_button("⬇️ Download this card", data=K.card_bytes(mine), file_name=f"{ct.name} card.json",
                         mime="application/json", width="stretch")
    if c[2].button("🗑️ Clear the list", width="stretch"):
        cards.clear()
    up = st.file_uploader("Load saved cards (JSON)", type=["json"], accept_multiple_files=True, key="cmp_up")
    for f in up or []:
        try:
            cd = K.read_card(f)
            if not any(x["name"] == cd["name"] and x["outlet"] == cd["outlet"] for x in cards):
                cards.append(cd)
        except Exception as e:  # noqa: BLE001
            st.error(f"{f.name}: {e}")
    if len(cards) < 2:
        st.info(f"{len(cards)} catchment(s) in the list. Add at least two: add this one, then delineate another "
                "outlet, make its report and add it too (or load saved cards).")
        if cards:
            st.write("In the list: " + ", ".join(x["name"] for x in cards))
        return
    st.write("In the list: " + ", ".join(f"**{x['name']}** ({x['area_km2']:,.0f} km²)" for x in cards))
    tab, names = K.table(cards)
    parts = ["All"] + list(dict.fromkeys(tab["Part"]))
    part = pick("Part", parts, key="cmp_part")
    show = (tab if part == "All" else tab[tab["Part"] == part]).copy()
    for n in names:
        show[n] = show[n].map(lambda v: "" if v is None or v != v else (f"{v:,.4g}" if isinstance(v, float) else str(v)))
    st.dataframe(show, hide_index=True, width="stretch", height=min(600, 38 + 35 * len(show)))
    num, _ = K.table(cards, numeric_only=True)
    if len(num):
        one = pick("Draw one number", list(num["Part"] + " | " + num["Number"]), key="cmp_pick")
        row = num[(num["Part"] + " | " + num["Number"]) == one].iloc[0]
        d = pd.DataFrame({"Catchment": names, "Value": [row[n] for n in names]}).dropna()
        st.altair_chart(alt.Chart(d).mark_bar(color="#2a78d6").encode(
            alt.X("Value:Q", title=f"{row['Number']} ({row['Unit']})" if row["Unit"] else row["Number"]),
            alt.Y("Catchment:N", title=None, sort="-x"), tooltip=["Catchment", "Value"]).properties(
            height=40 * len(d) + 30), width="stretch")
    st.download_button("⬇️ Comparison table (CSV)", tab.to_csv(index=False).encode("utf-8-sig"),
                       file_name="catchment comparison.csv", mime="text/csv")
