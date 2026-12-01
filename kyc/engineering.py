"""Engineering calculations for the Engineering Lab and the Streamflow Lab.

* Thornthwaite–Mather monthly water balance (McCabe and Markstrom 2007 style)
* Design flood: IMD design rainfall + SCS curve number + SCS dimensionless unit hydrograph
* What-if: land-cover and rainfall changes -> runoff, flood peak and erosion
* GR4J daily rainfall-runoff model (Perrin, Michel and Andréassian 2003) with automatic calibration

Everything here is plain numpy/pandas so it can be tested without Streamlit.
"""
import math

import numpy as np
import pandas as pd

from .hydro import CN_TABLE

LC_NAMES = {10: "Trees", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up", 60: "Bare land",
            70: "Snow and ice", 80: "Water", 90: "Wetland", 95: "Mangroves", 100: "Moss and lichen"}
# RUSLE cover factor used by the erosion module for each land-cover class
C_FACTOR = {10: 0.003, 20: 0.05, 30: 0.04, 40: 0.28, 50: 0.0, 60: 0.35, 70: 0, 80: 0, 90: 0, 95: 0.003, 100: 0.05}


# =====================================================================================================================
# 1. Thornthwaite–Mather monthly water balance
# =====================================================================================================================
def monthly_inputs(daily):
    """Monthly rainfall and PET (mm) from the Meteorology 'Daily data' table."""
    d = daily.copy()
    d["Date"] = pd.to_datetime(d["Date"])
    d = d.set_index("Date")
    m = pd.DataFrame({"Rainfall (mm)": d["Rainfall (mm)"].resample("MS").sum(min_count=20),
                      "PET (mm)": d["PET Penman-Monteith (mm)"].resample("MS").sum(min_count=20)})
    return m.dropna()


def thornthwaite_mather(monthly, capacity_mm, quick_share=0.05, release=0.5):
    """Run the monthly bucket.

    capacity_mm  water the root zone can hold (available water capacity x root depth)
    quick_share  part of each month's rain that runs off at once (roads, rock, saturated strips)
    release      share of the stored surplus that leaves the catchment each month (the rest is delayed)
    """
    P = monthly["Rainfall (mm)"].values
    E = monthly["PET (mm)"].values
    cap = max(float(capacity_mm), 1.0)
    rows = []

    def one_pass(store, detained, keep):
        for i in range(len(P)):
            quick = quick_share * P[i]
            pr = P[i] - quick
            if pr >= E[i]:
                aet = E[i]
                new = store + pr - E[i]
                surplus = max(0.0, new - cap)
                store_new = min(new, cap)
            else:
                store_new = store * math.exp(-(E[i] - pr) / cap)
                aet = pr + (store - store_new)
                surplus = 0.0
            pool = detained + surplus
            slow = release * pool
            detained = pool - slow
            if keep:
                rows.append({"Month": monthly.index[i], "Rainfall (mm)": P[i], "Potential ET (mm)": E[i],
                             "Actual ET (mm)": aet, "Water shortage, PET minus AET (mm)": E[i] - aet,
                             "Soil water at month end (mm)": store_new, "Surplus (mm)": surplus,
                             "Runoff (mm)": quick + slow})
            store = store_new
        return store, detained

    s, dtn = one_pass(cap, 0.0, False)          # one spin-up pass so the start does not matter
    one_pass(s, dtn, True)
    out = pd.DataFrame(rows).set_index("Month")
    return out


def water_balance_summary(wb):
    clim = wb.groupby(wb.index.month).mean()
    clim.index = [pd.Timestamp(2000, m, 1).strftime("%b") for m in clim.index]
    clim.index.name = "Month"
    yearly = wb.groupby(np.where(wb.index.month >= 6, wb.index.year, wb.index.year - 1)).sum()
    counts = wb.groupby(np.where(wb.index.month >= 6, wb.index.year, wb.index.year - 1)).size()
    yearly = yearly[counts == 12].drop(columns=["Soil water at month end (mm)"])
    yearly.index.name = "Water year (June–May)"
    return clim, yearly


# =====================================================================================================================
# 2. Design flood
# =====================================================================================================================
# SCS Type II 24-hour rainfall: cumulative share against hour
TYPE2 = np.array([[0, 0], [2, .022], [4, .048], [6, .080], [7, .098], [8, .120], [8.5, .133], [9, .147], [9.5, .163],
                  [10, .181], [10.5, .204], [11, .235], [11.5, .283], [11.75, .357], [12, .663], [12.5, .735],
                  [13, .772], [13.5, .799], [14, .820], [16, .880], [20, .952], [24, 1.0]])
# SCS dimensionless unit hydrograph: t/tp against q/qp
SCS_UH = np.array([[0, 0], [.1, .03], [.2, .1], [.3, .19], [.4, .31], [.5, .47], [.6, .66], [.7, .82], [.8, .93],
                   [.9, .99], [1, 1], [1.1, .99], [1.2, .93], [1.3, .86], [1.4, .78], [1.5, .68], [1.6, .56],
                   [1.7, .46], [1.8, .39], [1.9, .33], [2, .28], [2.2, .207], [2.4, .147], [2.6, .107], [2.8, .077],
                   [3, .055], [3.2, .04], [3.4, .029], [3.6, .021], [3.8, .015], [4, .011], [4.5, .005], [5, 0]])
STORMS = ["SCS Type II (peaky, common in design)", "Even rain over 24 hours"]


def cn_amc(cn, amc):
    """Curve number for dry (I), normal (II) or wet (III) ground (Chow, Maidment and Mays 1988)."""
    cn = np.asarray(cn, dtype=float)
    if amc == "I":
        return 4.2 * cn / (10 - 0.058 * cn)
    if amc == "III":
        return 23 * cn / (10 + 0.13 * cn)
    return cn


def scs_q(p, cn, ia_ratio=0.2):
    s = 25400.0 / np.maximum(cn, 1) - 254.0
    ia = ia_ratio * s
    p = np.asarray(p, dtype=float)
    return np.where(p > ia, (p - ia) ** 2 / (p - ia + s), 0.0)


def combos_or_single(combos, cn_single):
    if combos is not None and len(combos):
        cn = np.array([CN_TABLE[int(c)][int(g) - 1] for c, g in zip(combos["Land cover code"], combos["Soil group"])],
                      dtype=float)
        return cn, combos["Share"].values.astype(float)
    return np.array([float(cn_single)]), np.array([1.0])


def time_step(tc_h):
    """Computation step: about a fifth of the time of concentration, from 15 minutes to 2 hours."""
    for dt in (2.0, 1.0, 0.5, 0.25):
        if dt <= tc_h / 5:
            return dt
    return 0.25


def unit_hydrograph(area_km2, tc_h, dt_h):
    """SCS unit hydrograph for 1 mm of effective rain falling in dt hours. Returns m³/s per mm, peak time tp."""
    tp = dt_h / 2 + 0.6 * tc_h
    t = np.arange(0, 5 * tp + dt_h, dt_h)
    q = np.interp(t / tp, SCS_UH[:, 0], SCS_UH[:, 1])
    vol = area_km2 * 1e6 * 1e-3                             # m³ in 1 mm over the catchment
    q = q * vol / (q.sum() * dt_h * 3600)                   # scale so the volume is exactly 1 mm
    return q, tp


def storm(depth_mm, dt_h, kind):
    hours = np.arange(0, 24 + dt_h / 2, dt_h)
    if kind == STORMS[1]:
        cum = hours / 24
    else:
        cum = np.interp(hours, TYPE2[:, 0], TYPE2[:, 1])
    return hours, cum * depth_mm


def design_hydrograph(depth_mm, area_km2, tc_h, cn, share, amc="II", kind=STORMS[0], baseflow=0.0):
    """Flood hydrograph for one design storm. Returns a table and a summary dict."""
    dt = time_step(tc_h)
    hrs, cumP = storm(depth_mm, dt, kind)
    cnx = cn_amc(cn, amc)
    cumQ = sum(f * scs_q(cumP, c) for c, f in zip(cnx, share))
    eff = np.diff(cumQ)                                     # effective rain in each step (mm)
    uh, tp = unit_hydrograph(area_km2, tc_h, dt)
    q = np.convolve(eff, uh) + baseflow
    t = np.arange(len(q)) * dt + dt
    t = np.concatenate([[0], t]); q = np.concatenate([[baseflow], q])
    tab = pd.DataFrame({"Hours from storm start": np.round(t, 2), "Discharge (m³/s)": np.round(q, 2)})
    k = int(np.argmax(q))
    summ = {"Storm rain (mm)": float(depth_mm), "Runoff depth (mm)": float(cumQ[-1]),
            "Runoff share of rain": float(cumQ[-1] / depth_mm) if depth_mm else 0.0,
            "Peak discharge (m³/s)": float(q[k]), "Time of peak (hours)": float(t[k]),
            "Flood volume (million m³)": float(cumQ[-1] * area_km2 / 1000),
            "Peak per km² (m³/s/km²)": float(q[k] / area_km2), "Step (hours)": dt, "Unit hydrograph peak time (hours)": tp}
    return tab, summ


def design_rain_24h(daily, method="GEV"):
    """24-hour design rainfall for each return period from the catchment's daily IMD rainfall."""
    from . import imdp_analysis as A
    d = daily.copy()
    d["Date"] = pd.to_datetime(d["Date"])
    tab, notes = A.design_rainfall(d.set_index("Date")[["Rainfall (mm)"]])
    if tab.empty:
        return {}, notes, tab
    row = tab[(tab["Duration"] == "1 day") & (tab["Method"] == method)]
    if row.empty:
        row = tab[(tab["Duration"] == "1 day")].iloc[[0]]
    out = {T: float(row[f"{T}-year (mm)"].iloc[0]) * 1.13 for T in A.RETURN_PERIODS}
    return out, notes, tab


# =====================================================================================================================
# 3. What-if
# =====================================================================================================================
def change_land(combos, frm, to, points):
    """Move `points` % of the whole catchment from the classes in `frm` to class `to`, keeping each soil group.

    The land is taken from the `frm` classes in proportion to their area. Returns (new combos, points actually moved)."""
    c = combos.copy()
    take = c["Land cover code"].isin(frm)
    avail = c.loc[take, "Share"].sum()
    move = min(points / 100.0, avail)
    if move <= 0 or avail <= 0:
        return c, 0.0
    cut = c.loc[take, "Share"] * (move / avail)
    c.loc[take, "Share"] -= cut
    gained = cut.groupby(c.loc[take, "Soil group"]).sum()
    for g, v in gained.items():
        hit = (c["Land cover code"] == to) & (c["Soil group"] == g)
        if hit.any():
            c.loc[hit, "Share"] += v
        else:
            c = pd.concat([c, pd.DataFrame({"Land cover code": [to], "Soil group": [g], "Share": [v]})], ignore_index=True)
    return c[c["Share"] > 1e-9].reset_index(drop=True), move * 100


def land_shares(combos):
    s = combos.groupby("Land cover code")["Share"].sum()
    return s


def mean_c(combos):
    s = land_shares(combos)
    return float(sum(C_FACTOR.get(int(k), 0.1) * v for k, v in s.items()))


def yearly_runoff(rain_daily, combos, cn_single=None, rain_change=0.0):
    p = rain_daily * (1 + rain_change / 100)
    cn, f = combos_or_single(combos, cn_single)
    q = sum(w * scs_q(p.values, c) for c, w in zip(cn, f))
    q = pd.Series(q, index=p.index)
    yrs = p.groupby(p.index.year).count() >= 360
    pa = p.groupby(p.index.year).sum()[yrs]
    qa = q.groupby(q.index.year).sum()[yrs]
    return float(pa.mean()), float(qa.mean())


# =====================================================================================================================
# 4. GR4J
# =====================================================================================================================
GR4J_NAMES = ["X1 – soil store size (mm)", "X2 – groundwater exchange (mm/day)", "X3 – routing store size (mm)",
              "X4 – unit hydrograph time (days)"]
GR4J_BOUNDS = [(10.0, 3000.0), (-10.0, 5.0), (5.0, 1000.0), (0.5, 10.0)]
GR4J_MEANING = ["How much water the soil can hold for plants. Big = more water lost to evaporation, smoother flow.",
                "Water gained (+) from or lost (−) to neighbouring aquifers each day.",
                "Size of the 'groundwater tank' that feeds slow flow. Big = slower, longer recession.",
                "How many days rain takes to reach the outlet. Big = later and flatter peaks."]


def _uh(x4):
    n1 = int(math.ceil(x4)); n2 = int(math.ceil(2 * x4))

    def sh1(t):
        return 0.0 if t <= 0 else (1.0 if t >= x4 else (t / x4) ** 2.5)

    def sh2(t):
        if t <= 0:
            return 0.0
        if t < x4:
            return 0.5 * (t / x4) ** 2.5
        if t < 2 * x4:
            return 1 - 0.5 * (2 - t / x4) ** 2.5
        return 1.0
    u1 = np.array([sh1(j) - sh1(j - 1) for j in range(1, n1 + 1)])
    u2 = np.array([sh2(j) - sh2(j - 1) for j in range(1, n2 + 1)])
    return u1, u2


def gr4j(params, P, E, s0=0.5, r0=0.5, return_states=False):
    """Run GR4J. P and E are daily rain and PET in mm (numpy arrays). Returns simulated flow in mm/day."""
    x1, x2, x3, x4 = params
    P = np.asarray(P, dtype=float).tolist()
    E = np.asarray(E, dtype=float).tolist()
    n = len(P)
    S = s0 * x1
    pr = [0.0] * n
    aet = [0.0] * n
    tanh = math.tanh
    for i in range(n):
        p, e = P[i], E[i]
        if p >= e:
            pn = p - e
            tw = tanh(pn / x1)
            sr = S / x1
            ps = x1 * (1 - sr * sr) * tw / (1 + sr * tw)
            es = 0.0
            ae = e
        else:
            en = e - p
            tw = tanh(en / x1)
            sr = S / x1
            es = S * (2 - sr) * tw / (1 + (1 - sr) * tw)
            ps = 0.0
            pn = 0.0
            ae = es + p
        S = S - es + ps
        perc = S * (1 - (1 + (4.0 / 9.0 * S / x1) ** 4) ** -0.25)
        S -= perc
        pr[i] = perc + (pn - ps)
        aet[i] = ae
    u1, u2 = _uh(x4)
    pr = np.array(pr)
    q9 = np.convolve(0.9 * pr, u1)[:n].tolist()
    q1 = np.convolve(0.1 * pr, u2)[:n].tolist()
    R = r0 * x3
    q = [0.0] * n
    for i in range(n):
        F = x2 * (R / x3) ** 3.5
        R = max(0.0, R + q9[i] + F)
        qr = R * (1 - (1 + (R / x3) ** 4) ** -0.25)
        R -= qr
        qd = max(0.0, q1[i] + F)
        q[i] = qr + qd
    q = np.array(q)
    if return_states:
        return q, np.array(aet)
    return q


def nse(obs, sim):
    ok = ~np.isnan(obs) & ~np.isnan(sim)
    o, s = obs[ok], sim[ok]
    if len(o) < 10:
        return np.nan
    return float(1 - np.sum((o - s) ** 2) / np.sum((o - o.mean()) ** 2))


def kge(obs, sim):
    ok = ~np.isnan(obs) & ~np.isnan(sim)
    o, s = obs[ok], sim[ok]
    if len(o) < 10 or o.std() == 0 or o.mean() == 0:
        return np.nan
    r = np.corrcoef(o, s)[0, 1]
    return float(1 - math.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2))


def pbias(obs, sim):
    ok = ~np.isnan(obs) & ~np.isnan(sim)
    return float(100 * (sim[ok].sum() - obs[ok].sum()) / obs[ok].sum()) if ok.any() else np.nan


def gr4j_inputs(daily, flow_cms, area_km2):
    """Align rain, PET and observed flow (mm/day). Returns a DataFrame on the common dates."""
    d = daily.copy()
    d["Date"] = pd.to_datetime(d["Date"])
    d = d.set_index("Date")
    df = pd.DataFrame({"Rainfall (mm)": d["Rainfall (mm)"], "PET (mm)": d["PET Penman-Monteith (mm)"]})
    if flow_cms is not None:
        df["Observed flow (mm/day)"] = (flow_cms * 86.4 / area_km2).reindex(df.index)
    df = df.dropna(subset=["Rainfall (mm)", "PET (mm)"])
    return df


def _to_x(z):
    out = []
    for v, (lo, hi), lg in zip(z, GR4J_BOUNDS, (True, False, True, False)):
        v = min(max(v, 0.0), 1.0)
        out.append(math.exp(math.log(lo) + v * (math.log(hi) - math.log(lo))) if lg else lo + v * (hi - lo))
    return out


def _to_z(x):
    out = []
    for v, (lo, hi), lg in zip(x, GR4J_BOUNDS, (True, False, True, False)):
        out.append((math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if lg else (v - lo) / (hi - lo))
    return out


def calibrate(df, cal_end, warmup=365, max_evals=900, progress=None):
    """Fit GR4J to the observed flow up to `cal_end` by maximising KGE. Returns the best parameters."""
    from scipy.optimize import minimize
    P, E, Q = df["Rainfall (mm)"].values, df["PET (mm)"].values, df["Observed flow (mm/day)"].values
    idx = np.arange(len(df))
    cal = (df.index <= cal_end) & (idx >= warmup)
    count = [0]

    def cost(z):
        count[0] += 1
        if progress and count[0] % 40 == 0:
            progress(min(count[0] / max_evals, 0.99))
        sim = gr4j(_to_x(z), P, E)
        k = kge(Q[cal], sim[cal])
        return 2.0 if np.isnan(k) else 1 - k

    best = None
    starts = [(350, 0, 90, 1.7), (1000, -1, 250, 3), (150, 1, 40, 1.2)]
    per = max_evals // len(starts)
    for st in starts:
        res = minimize(cost, _to_z(st), method="Powell", bounds=[(0, 1)] * 4,
                       options={"maxfev": per, "xtol": 1e-3, "ftol": 1e-4})
        if best is None or res.fun < best.fun:
            best = res
    return _to_x(best.x), 1 - best.fun


def cn_combos_from(lc, soil):
    """Share of each (land cover, soil group) pair, from the Land use and Soil results."""
    if lc is None or soil is None or "worldcover" not in lc.extra or "hsg" not in soil.extra:
        return None
    from rasterio.warp import reproject
    from rasterio.enums import Resampling
    lg, wc, lm = lc.extra["lulc_grid"], lc.extra["worldcover"], lc.extra["lulc_mask"]
    sg = soil.extra["grid"]
    hsg = np.full(lg.shape, np.nan, dtype="float32")
    reproject(soil.extra["hsg"].astype("float32"), hsg, src_transform=sg.transform, src_crs=sg.crs,
              dst_transform=lg.transform, dst_crs=lg.crs, resampling=Resampling.nearest, src_nodata=np.nan,
              dst_nodata=np.nan)
    hsg = np.where(np.isnan(hsg), 3, hsg)
    sel = lm & np.isin(wc, list(CN_TABLE))
    key = wc[sel].astype("int32") * 10 + hsg[sel].astype("int32")
    if not len(key):
        return None
    ku, kc = np.unique(key, return_counts=True)
    return pd.DataFrame({"Land cover code": ku // 10, "Soil group": ku % 10, "Share": kc / kc.sum()})


def mean_awc(soil):
    if soil is None or "awc" not in soil.extra:
        return None
    a = soil.extra["awc"][soil.extra["mask"]]
    a = a[~np.isnan(a)]
    return float(a.mean()) if len(a) else None
