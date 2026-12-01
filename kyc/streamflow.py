"""Streamflow Lab: check, fill and analyse a daily streamflow record the user uploads.

Signatures follow Addor et al. (2018, CAMELS), Sawicz et al. (2011), Sankarasubramanian et al. (2001) and
Brutsaert and Nieber (1977). India uses the June–May water year."""
import numpy as np
import pandas as pd

GAP_FILL_URL = "https://hpmadival.github.io/Hydro-Gap-Fill/"


# ----------------------------------------------------------------------------
# Reading and checking
# ----------------------------------------------------------------------------
def read_flow(file):
    """A CSV with a date column and a discharge column (m³/s). Returns (daily Series, column name used)."""
    df = pd.read_csv(file)
    dcol = next((c for c in df.columns if "date" in c.lower() or "time" in c.lower()), df.columns[0])
    idx = pd.to_datetime(df[dcol], dayfirst=True, errors="coerce")
    nums = [c for c in df.columns if c != dcol]
    qcol = next((c for c in nums if any(k in c.lower() for k in ("flow", "discharge", "q "))), None) or \
        next((c for c in nums if pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.5), nums[0])
    q = pd.Series(pd.to_numeric(df[qcol], errors="coerce").values, index=idx)
    q = q[~q.index.isna()].sort_index()
    q = q[~q.index.duplicated()]
    q = q.where(q >= 0)
    q = q.asfreq("D")
    q.index.name = "Date"
    return q.rename("Discharge (m³/s)"), qcol


def water_year(idx):
    return np.where(idx.month >= 6, idx.year, idx.year - 1)


def availability(q):
    """Share of days with a value, per calendar year."""
    g = q.groupby(q.index.year)
    days = g.size()
    have = g.count()
    return pd.DataFrame({"Year": days.index, "Days with data": have.values, "Days in record": days.values,
                         "Complete (%)": (100 * have / days).round(1).values})


def gap_table(q):
    """Every run of missing days: start, end, length."""
    miss = q.isna().values
    if not miss.any():
        return pd.DataFrame(columns=["Gap starts", "Gap ends", "Length (days)"])
    d = np.diff(np.concatenate([[0], miss.astype(int), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    return pd.DataFrame({"Gap starts": q.index[starts].date, "Gap ends": q.index[ends].date,
                         "Length (days)": ends - starts + 1}).sort_values("Length (days)", ascending=False).reset_index(drop=True)


def fill_short_gaps(q, max_days=3):
    """Join the values on either side of gaps of at most max_days (linear). Returns (filled, flag)."""
    miss = q.isna()
    grp = (miss != miss.shift()).cumsum()
    size = miss.groupby(grp).transform("sum")
    interior = q.ffill().notna() & q.bfill().notna()
    can = miss & (size <= max_days) & interior
    filled = q.copy()
    filled[can] = q.interpolate("time")[can]
    flag = pd.Series("Observed", index=q.index)
    flag[can] = f"Filled by joining neighbours (gap of {max_days} days or less)"
    flag[filled.isna()] = "Missing"
    return filled, flag


def gap_fill_csv(q, name, rain=None):
    """A wide CSV ready for the Hydro Gap Fill app: a date column plus one column per series."""
    df = pd.DataFrame({"Date": q.index.strftime("%Y-%m-%d"), f"{name} flow (m3/s)": q.values})
    if rain is not None:
        df["Catchment rainfall IMD (mm)"] = rain.reindex(q.index).round(2).values
    return df.to_csv(index=False, na_rep="").encode("utf-8-sig")


# ----------------------------------------------------------------------------
# Signatures (CAMELS definitions)
# ----------------------------------------------------------------------------
def baseflow_lyne_hollick(q, alpha=0.925, passes=3):
    b = q.values.astype(float).copy()
    for p in range(passes):
        x = b if p % 2 == 0 else b[::-1]
        out = x.copy(); f = 0.0
        for t in range(1, len(x)):
            f = alpha * f + (1 + alpha) / 2 * (x[t] - x[t - 1])
            f = max(f, 0.0)
            out[t] = min(max(x[t] - f, 0.0), x[t])
        b = out if p % 2 == 0 else out[::-1]
    return pd.Series(np.minimum(b, q.values), index=q.index)


def baseflow(q):
    """Lyne–Hollick baseflow on every gap-free stretch longer than 30 days."""
    out = pd.Series(np.nan, index=q.index)
    qv = q.dropna()
    for _, seg in qv.groupby(q.isna().cumsum()[qv.index]):
        if len(seg) > 30:
            out[seg.index] = baseflow_lyne_hollick(seg).values
    return out


def _runs(mask):
    m = np.asarray(mask, dtype=int)
    d = np.diff(np.concatenate([[0], m, [0]]))
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def recession_pairs(q, months=(10, 11, 12, 1, 2, 3, 4, 5), min_len=5, skip_start=2):
    v = q.values; m = q.index.month.isin(months); X, Y = [], []
    i = 0
    while i < len(v) - 1:
        if m[i] and m[i + 1] and v[i] > 0 and v[i + 1] > 0 and v[i + 1] < v[i]:
            j = i + 1
            while j + 1 < len(v) and m[j + 1] and v[j + 1] > 0 and v[j + 1] < v[j]:
                j += 1
            s = i + skip_start
            if j - s + 1 >= min_len:
                for t in range(s, j):
                    X.append((v[t] + v[t + 1]) / 2); Y.append(v[t] - v[t + 1])
            i = j
        else:
            i += 1
    return np.array(X), np.array(Y)


def recession_fit(X, Y):
    if len(X) < 10:
        return np.nan, np.nan, np.nan
    lx, ly = np.log(X), np.log(Y)
    b, c = np.polyfit(lx, ly, 1)
    return float(np.exp(c)), float(b), float(np.corrcoef(lx, ly)[0, 1] ** 2)


SIGNATURE_MEANING = {
    "Years of data": "Length of the record with values.",
    "Missing (%)": "Share of days without a value.",
    "Mean flow (mm/day)": "Average runoff depth per day.",
    "Q5, high flow (mm/day)": "Flow exceeded only 5 % of the time (a high flow).",
    "Q50, median flow (mm/day)": "Flow exceeded half of the time.",
    "Q95, low flow (mm/day)": "Flow exceeded 95 % of the time (a low flow).",
    "Flow duration curve slope": "Steeper means a flashier river; flatter means steady flow from storage.",
    "High flow frequency (days per year)": "Days a year with flow above 9 times the median.",
    "High flow duration (days)": "Average length of those high-flow spells.",
    "Low flow frequency (days per year)": "Days a year with flow below 0.2 times the mean.",
    "Low flow duration (days)": "Average length of those low-flow spells.",
    "Zero flow frequency (%)": "Share of days with no flow.",
    "Baseflow index": "Share of flow coming from slow storage (groundwater); Lyne–Hollick filter, alpha 0.925.",
    "Half flow date (day of water year)": "Day of the June–May year by which half the year's flow has passed.",
    "Recession a": "Recession coefficient in −dQ/dt = a Q^b (compare only for similar b).",
    "Recession b": "Recession exponent: near 1 a simple linear store; larger means more non-linear drainage.",
    "Recession R squared": "How well the recession law fits.",
    "Runoff ratio": "Share of rainfall that leaves as streamflow.",
    "Streamflow elasticity": "Percent change in flow for one percent change in rainfall, from year to year.",
}


def signatures(q_mm, p=None):
    qv = q_mm.dropna()
    yrs = len(qv) / 365.25
    out = {"Years of data": yrs, "Missing (%)": 100 * q_mm.isna().mean(), "Mean flow (mm/day)": qv.mean(),
           "Q5, high flow (mm/day)": qv.quantile(0.95), "Q50, median flow (mm/day)": qv.median(),
           "Q95, low flow (mm/day)": qv.quantile(0.05)}
    q33, q66 = qv.quantile(0.67), qv.quantile(0.34)
    out["Flow duration curve slope"] = (np.log(q33) - np.log(q66)) / (0.66 - 0.33) if q66 > 0 else np.nan
    hi = q_mm > 9 * qv.median(); lo = q_mm < 0.2 * qv.mean()
    out["High flow frequency (days per year)"] = hi.sum() / yrs if yrs else np.nan
    out["High flow duration (days)"] = _runs(hi).mean() if hi.any() else 0.0
    out["Low flow frequency (days per year)"] = lo.sum() / yrs if yrs else np.nan
    out["Low flow duration (days)"] = _runs(lo).mean() if lo.any() else 0.0
    out["Zero flow frequency (%)"] = 100 * (qv == 0).mean()
    bf = baseflow(q_mm)
    ok = bf.notna()
    out["Baseflow index"] = bf[ok].sum() / q_mm[ok].sum() if ok.any() else np.nan
    df = pd.DataFrame({"q": q_mm}); df["wy"] = water_year(df.index)
    hfd = []
    for _, g in df.groupby("wy"):
        if g["q"].isna().mean() > 0.1 or len(g) < 360:
            continue
        c = g["q"].fillna(0).cumsum(); hfd.append(int((c >= c.iloc[-1] / 2).values.argmax()) + 1)
    out["Half flow date (day of water year)"] = np.mean(hfd) if hfd else np.nan
    a, b, r2 = recession_fit(*recession_pairs(q_mm))
    out.update({"Recession a": a, "Recession b": b, "Recession R squared": r2})
    if p is not None:
        both = df.assign(p=p.reindex(q_mm.index)).dropna()
        if len(both) > 365:
            out["Runoff ratio"] = both["q"].mean() / both["p"].mean()
            ann = both.groupby("wy").agg(q=("q", "mean"), p=("p", "mean"))
            dq, dp = ann["q"] - ann["q"].mean(), ann["p"] - ann["p"].mean()
            e = (dq / ann["q"].mean()) / (dp / ann["p"].mean())
            out["Streamflow elasticity"] = e.replace([np.inf, -np.inf], np.nan).median()
    return pd.DataFrame([{"Signature": k, "Value": round(float(v), 4) if v is not None and np.isfinite(v) else np.nan,
                          "What it means": SIGNATURE_MEANING.get(k, "")} for k, v in out.items()])


# ----------------------------------------------------------------------------
# Other views
# ----------------------------------------------------------------------------
def fdc_table(q):
    v = np.sort(q.dropna().values)[::-1]
    if len(v) == 0:
        return pd.DataFrame()
    p = 100 * np.arange(1, len(v) + 1) / (len(v) + 1)
    pick = np.unique(np.linspace(0, len(v) - 1, min(len(v), 500)).astype(int))
    return pd.DataFrame({"Percent of time exceeded": p[pick], "Discharge (m³/s)": v[pick]})


def water_balance(q_mm, p):
    """Rainfall, runoff and runoff ratio by June–May water year (years with at most 10 % missing flow)."""
    df = pd.DataFrame({"q": q_mm, "p": p.reindex(q_mm.index) if p is not None else np.nan})
    df["wy"] = water_year(df.index)
    rows = []
    for wy, g in df.groupby("wy"):
        if len(g) < 360 or g["q"].isna().mean() > 0.1:
            continue
        Q = g["q"].mean() * 365.25
        P = g["p"].sum() if g["p"].notna().mean() > 0.9 else np.nan
        rows.append({"Water year (June–May)": f"{wy}–{str(wy + 1)[-2:]}", "Rainfall (mm)": round(P, 1),
                     "Runoff (mm)": round(Q, 1), "Runoff ratio": round(Q / P, 3) if P and np.isfinite(P) else np.nan})
    return pd.DataFrame(rows)


def peaks_table(q, p=None, n=15, min_sep_days=7):
    """The biggest independent flow peaks, with the rainfall before them and the lag from the rain peak."""
    v = q.dropna()
    order = v.sort_values(ascending=False)
    chosen = []
    for d, val in order.items():
        if all(abs((d - c).days) >= min_sep_days for c in chosen):
            chosen.append(d)
        if len(chosen) >= n:
            break
    rows = []
    for d in sorted(chosen, key=lambda x: -v[x]):
        row = {"Peak date": d.date(), "Peak flow (m³/s)": round(float(v[d]), 2)}
        if p is not None:
            w = p.reindex(pd.date_range(d - pd.Timedelta(days=5), d))
            if w.notna().any():
                row["Rain in the 5 days before (mm)"] = round(float(w.sum()), 1)
                row["Wettest day before the peak"] = w.idxmax().date()
                row["Lag from wettest day (days)"] = int((d - w.idxmax()).days)
        rows.append(row)
    return pd.DataFrame(rows)


def flood_frequency(q):
    """Annual (water-year) maximum flows fitted with Gumbel, GEV (L-moments) and Log-Pearson III."""
    from .imdp_analysis import fit_gumbel, gumbel_quantile, fit_gev, gev_quantile
    from .stats import flood_frequency as ff_lp3
    df = pd.DataFrame({"q": q}); df["wy"] = water_year(df.index)
    am = df.groupby("wy")["q"].agg(lambda s: s.max() if s.notna().mean() > 0.8 else np.nan).dropna()
    if len(am) < 8:
        return pd.DataFrame(), am
    T = [2, 5, 10, 25, 50, 100]
    xi, al = fit_gumbel(am.values)
    g = fit_gev(am.values)
    lp = ff_lp3(am.values, T).set_index("Return period (years)")["Log-Pearson III"]
    tab = pd.DataFrame({"Return period (years)": T,
                        "Gumbel (m³/s)": [round(gumbel_quantile(xi, al, t), 2) for t in T],
                        "GEV (m³/s)": [round(gev_quantile(*g, t), 2) for t in T],
                        "Log-Pearson III (m³/s)": [lp.get(t, np.nan) for t in T]})
    return tab, am
