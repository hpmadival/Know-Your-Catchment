"""Future climate for the catchment from the Open-Meteo Climate API (free, no key).

Seven high-resolution CMIP6 models (HighResMIP, 20–50 km, daily, 1950–2050). The app compares a baseline
(1995–2014, the IPCC AR6 reference period) with a future window (2031–2050) and uses only the *change*
between the two (the delta method), applied to the catchment's own IMD record. Using the change, not the raw
model values, removes most of each model's bias.
"""
import numpy as np
import pandas as pd
import requests

URL = "https://climate-api.open-meteo.com/v1/climate"
MODELS = ["CMCC_CM2_VHR4", "FGOALS_f3_H", "HiRAM_SIT_HR", "MRI_AGCM3_2_S", "EC_Earth3P_HR", "MPI_ESM1_2_XR",
          "NICAM16_8S"]
VARS = ["precipitation_sum", "temperature_2m_max", "temperature_2m_min"]
BASE = (1995, 2014)
FUTURE = (2031, 2050)
HEAVY = 64.5           # IMD "heavy rain" day (mm)


def sample_points(boundary, n):
    """Up to n points spread inside the catchment (a regular grid, kept if inside)."""
    poly = boundary.geometry.iloc[0] if len(boundary) == 1 else boundary.union_all()
    if n <= 1:
        p = poly.representative_point()
        return [(p.y, p.x)]
    x0, y0, x1, y1 = poly.bounds
    k = int(np.ceil(np.sqrt(n))) + 1
    from shapely.geometry import Point
    pts = []
    for fy in np.linspace(0.1, 0.9, k):
        for fx in np.linspace(0.1, 0.9, k):
            p = Point(x0 + fx * (x1 - x0), y0 + fy * (y1 - y0))
            if poly.contains(p):
                pts.append((p.y, p.x))
    if not pts:
        p = poly.representative_point()
        pts = [(p.y, p.x)]
    step = max(1, len(pts) // n)
    return pts[::step][:n]


def n_points(area_km2):
    return 1 if area_km2 < 1500 else (4 if area_km2 < 15000 else 9)


def _get(lats, lons, start, end, session=None):
    s = session or requests
    r = s.get(URL, params={"latitude": ",".join(f"{v:.4f}" for v in lats),
                           "longitude": ",".join(f"{v:.4f}" for v in lons),
                           "start_date": start, "end_date": end, "models": ",".join(MODELS),
                           "daily": ",".join(VARS), "timezone": "Asia/Kolkata"}, timeout=180)
    if r.status_code != 200:
        try:
            msg = r.json().get("reason", r.text[:200])
        except Exception:  # noqa: BLE001
            msg = r.text[:200]
        raise RuntimeError(f"Open-Meteo climate service said: {msg}")
    js = r.json()
    return js if isinstance(js, list) else [js]


def _to_frames(blocks):
    """Average the locations; return {model: DataFrame(date x [rain, tmax, tmin])}."""
    out = {}
    for m in MODELS:
        parts = []
        for b in blocks:
            d = b.get("daily", {})
            t = pd.to_datetime(d.get("time", []))
            cols = {}
            for v, nm in zip(VARS, ["Rain", "Tmax", "Tmin"]):
                key = f"{v}_{m}"
                if key in d:
                    cols[nm] = pd.to_numeric(pd.Series(d[key], index=t), errors="coerce")
            if cols:
                parts.append(pd.DataFrame(cols))
        if parts:
            df = sum(parts) / len(parts)
            if "Rain" in df and df["Rain"].notna().mean() > 0.8:
                out[m] = df
    return out


def fetch(boundary, area_km2, progress=None):
    say = progress or (lambda *_: None)
    pts = sample_points(boundary, n_points(area_km2))
    lats, lons = [p[0] for p in pts], [p[1] for p in pts]
    with requests.Session() as s:
        say(f"Downloading 7 climate models for {len(pts)} point(s): baseline {BASE[0]}–{BASE[1]}…")
        b = _to_frames(_get(lats, lons, f"{BASE[0]}-01-01", f"{BASE[1]}-12-31", s))
        say(f"Downloading the future {FUTURE[0]}–{FUTURE[1]}…")
        f = _to_frames(_get(lats, lons, f"{FUTURE[0]}-01-01", f"{FUTURE[1]}-12-31", s))
    models = [m for m in MODELS if m in b and m in f]
    if not models:
        raise RuntimeError("The climate service returned no usable model data for this place.")
    return {"base": {m: b[m] for m in models}, "future": {m: f[m] for m in models}, "points": pts}


def _stats(df):
    yr = df.index.year
    ann = df["Rain"].groupby(yr).sum()
    mons = df["Rain"][df.index.month.isin([6, 7, 8, 9])].groupby(yr[df.index.month.isin([6, 7, 8, 9])]).sum()
    rx1 = df["Rain"].groupby(yr).max()
    heavy = (df["Rain"] >= HEAVY).groupby(yr).sum()
    hot = (df["Tmax"] >= 40).groupby(yr).sum() if "Tmax" in df else pd.Series(dtype=float)
    return {"Yearly rainfall (mm)": ann.mean(), "Monsoon rainfall, Jun–Sep (mm)": mons.mean(),
            "Wettest day of the year, Rx1day (mm)": rx1.mean(), "Heavy-rain days, 64.5 mm or more (per year)": heavy.mean(),
            "Mean maximum temperature (°C)": df["Tmax"].mean() if "Tmax" in df else np.nan,
            "Mean minimum temperature (°C)": df["Tmin"].mean() if "Tmin" in df else np.nan,
            "Days at 40 °C or hotter (per year)": hot.mean() if len(hot) else np.nan}


RELATIVE = {"Yearly rainfall (mm)", "Monsoon rainfall, Jun–Sep (mm)", "Wettest day of the year, Rx1day (mm)"}


def change_table(data):
    """One row per indicator: baseline, future and change for each model, plus the ensemble median and range."""
    rows = []
    per = {}
    for m in data["base"]:
        b, f = _stats(data["base"][m]), _stats(data["future"][m])
        for k in b:
            if k in RELATIVE:
                ch = 100 * (f[k] - b[k]) / b[k] if b[k] else np.nan
            else:
                ch = f[k] - b[k]
            per.setdefault(k, {})[m] = ch
    for k, d in per.items():
        v = np.array(list(d.values()), dtype=float)
        unit = "%" if k in RELATIVE else ("°C" if "°C)" in k and "Days" not in k else "per year")
        rows.append({"Indicator": k, "Change unit": unit, "Median change": round(float(np.nanmedian(v)), 1),
                     "Lowest model": round(float(np.nanmin(v)), 1), "Highest model": round(float(np.nanmax(v)), 1),
                     "Models agreeing on the direction": f"{int(max((v > 0).sum(), (v < 0).sum()))} of {len(v)}",
                     **{m: round(float(x), 1) for m, x in d.items()}})
    return pd.DataFrame(rows)


def monthly_factors(data):
    """Median (over models) monthly rain ratio and temperature shifts, future / baseline."""
    r, tx, tn = [], [], []
    for m in data["base"]:
        b, f = data["base"][m], data["future"][m]
        bm = b.groupby(b.index.month).mean()
        fm = f.groupby(f.index.month).mean()
        r.append(fm["Rain"] / bm["Rain"].replace(0, np.nan))
        tx.append(fm["Tmax"] - bm["Tmax"])
        tn.append(fm["Tmin"] - bm["Tmin"])
    fac = pd.DataFrame({"Rain ratio": pd.concat(r, axis=1).median(axis=1).clip(0.3, 3).fillna(1.0),
                        "Rain ratio, lowest model": pd.concat(r, axis=1).min(axis=1).clip(0.3, 3).fillna(1.0),
                        "Rain ratio, highest model": pd.concat(r, axis=1).max(axis=1).clip(0.3, 3).fillna(1.0),
                        "Tmax shift (°C)": pd.concat(tx, axis=1).median(axis=1),
                        "Tmin shift (°C)": pd.concat(tn, axis=1).median(axis=1)})
    fac.index.name = "Month"
    return fac


def monthly_chart_table(data):
    rows = []
    for m in data["base"]:
        for per, key in [(f"{BASE[0]}–{BASE[1]}", "base"), (f"{FUTURE[0]}–{FUTURE[1]}", "future")]:
            d = data[key][m]
            mm = d["Rain"].groupby([d.index.year, d.index.month]).sum().groupby(level=1).mean()
            for mo, v in mm.items():
                rows.append({"Model": m, "Period": per, "Month": mo, "Rainfall (mm)": float(v)})
    return pd.DataFrame(rows)


def future_daily(daily, fac, which="Rain ratio"):
    """Delta-method future: IMD daily rain x monthly ratio, temperatures + monthly shift, PET re-scaled
    with the Hargreaves temperature term."""
    d = daily.copy()
    d["Date"] = pd.to_datetime(d["Date"])
    mo = d["Date"].dt.month
    out = d.copy()
    out["Rainfall (mm)"] = d["Rainfall (mm)"] * mo.map(fac[which]).values
    if "Maximum temperature (°C)" in d and "Minimum temperature (°C)" in d:
        tx0, tn0 = d["Maximum temperature (°C)"], d["Minimum temperature (°C)"]
        tx1 = tx0 + mo.map(fac["Tmax shift (°C)"]).values
        tn1 = tn0 + mo.map(fac["Tmin shift (°C)"]).values
        out["Maximum temperature (°C)"], out["Minimum temperature (°C)"] = tx1, tn1

        def harg(tx, tn):
            return ((tx + tn) / 2 + 17.8) * np.sqrt(np.clip(tx - tn, 0.1, None))
        ratio = (harg(tx1, tn1) / harg(tx0, tn0)).clip(0.7, 1.5).fillna(1.0)
        out["PET Penman-Monteith (mm)"] = d["PET Penman-Monteith (mm)"] * ratio
    return out
