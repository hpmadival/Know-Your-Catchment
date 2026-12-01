"""The Analysis tab: explore any series the app produced (or your own) in different ways."""
import numpy as np
import pandas as pd

from .stats import mann_kendall

SEASONS = {1: "Winter (Jan–Feb)", 2: "Winter (Jan–Feb)", 3: "Pre-monsoon (Mar–May)", 4: "Pre-monsoon (Mar–May)",
           5: "Pre-monsoon (Mar–May)", 6: "Monsoon (Jun–Sep)", 7: "Monsoon (Jun–Sep)", 8: "Monsoon (Jun–Sep)",
           9: "Monsoon (Jun–Sep)", 10: "Post-monsoon (Oct–Dec)", 11: "Post-monsoon (Oct–Dec)", 12: "Post-monsoon (Oct–Dec)"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def is_total(col):
    """Amounts that add up over time (rainfall, PET, runoff depth) are summed; the rest are averaged."""
    c = col.lower()
    return "(mm)" in c and "mm/day" not in c


def aggregate(df, step):
    """step: 'As it is', 'Monthly', 'Seasonal (each year)', 'Yearly'."""
    if step == "As it is":
        return df
    rule = {"Monthly": "MS", "Yearly": "YS"}.get(step)
    out = {}
    for c in df.columns:
        s = df[c]
        if rule:
            g = s.resample(rule)
            out[c] = g.sum(min_count=1) if is_total(c) else g.mean()
        else:  # seasonal: label each season by year
            key = [f"{d.year} {SEASONS[d.month]}" for d in s.index]
            grp = s.groupby(key)
            out[c] = grp.sum(min_count=1) if is_total(c) else grp.mean()
    res = pd.DataFrame(out)
    if step.startswith("Seasonal"):
        res.index.name = "Season"
    return res


def stats_table(df):
    rows = []
    for c in df.columns:
        v = pd.to_numeric(df[c], errors="coerce").dropna()
        if v.empty:
            continue
        mean = v.mean()
        rows.append({"Variable": c, "Values": len(v), "Mean": mean, "Standard deviation": v.std(),
                     "Variation, CV (%)": 100 * v.std() / mean if mean else np.nan, "Minimum": v.min(),
                     "5th percentile": v.quantile(0.05), "Median": v.median(), "95th percentile": v.quantile(0.95),
                     "Maximum": v.max()})
    return pd.DataFrame(rows).round(3)


def average_year(df):
    """Month-by-month average (monthly totals for amounts, monthly means for the rest)."""
    m = aggregate(df, "Monthly")
    clim = m.groupby(m.index.month).mean()
    clim.index = [MONTHS[i - 1] for i in clim.index]
    clim.index.name = "Month"
    return clim


def exceedance(df):
    """Percent of time each value is equalled or exceeded (a duration curve)."""
    out = []
    for c in df.columns:
        v = np.sort(pd.to_numeric(df[c], errors="coerce").dropna().values)[::-1]
        if len(v) == 0:
            continue
        p = 100 * np.arange(1, len(v) + 1) / (len(v) + 1)
        pick = np.unique(np.linspace(0, len(v) - 1, min(len(v), 400)).astype(int))
        out.append(pd.DataFrame({"Percent of time exceeded": p[pick], "Value": v[pick], "Variable": c}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def anomalies(df):
    return df - df.mean()


def trend(df):
    """Mann-Kendall test and Sen's slope on the yearly series."""
    y = aggregate(df, "Yearly")
    rows, lines = [], []
    for c in y.columns:
        s = y[c].dropna()
        mk = mann_kendall(s.values)
        rows.append({"Variable": c, "Years": mk["n"], "Result (5 % level)": mk["trend"],
                     "Sen's slope per year": round(mk["slope"], 4) if np.isfinite(mk["slope"]) else np.nan,
                     "Change per decade": round(10 * mk["slope"], 3) if np.isfinite(mk["slope"]) else np.nan,
                     "p-value": round(mk["p"], 4) if np.isfinite(mk["p"]) else np.nan})
        if np.isfinite(mk["slope"]) and len(s):
            yrs = s.index.year.values
            mid = np.median(yrs)
            lines.append(pd.DataFrame({"Year": yrs, "Value": s.values, "Trend line": np.median(s.values) + mk["slope"] * (yrs - mid),
                                       "Variable": c}))
    return pd.DataFrame(rows), (pd.concat(lines, ignore_index=True) if lines else pd.DataFrame())


def relationship(df, x, y):
    d = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < 3:
        return d, {}
    slope, inter = np.polyfit(d[x], d[y], 1)
    r = np.corrcoef(d[x], d[y])[0, 1]
    from scipy.stats import spearmanr
    rho = spearmanr(d[x], d[y]).statistic
    return d, {"Pairs of values": len(d), "Pearson correlation (r)": round(r, 3), "R²": round(r * r, 3),
               "Spearman correlation": round(float(rho), 3), "Slope of best-fit line": round(slope, 4),
               "Intercept": round(inter, 4)}


def double_mass(df, x, y):
    d = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    return pd.DataFrame({f"Cumulative {x}": d[x].cumsum(), f"Cumulative {y}": d[y].cumsum(), "Date": d.index})


def moving_average(df, window):
    return df.rolling(window, min_periods=max(1, window // 2), center=True).mean()


def read_series_csv(file):
    """Any CSV with a date column and number columns (for example daily flow)."""
    df = pd.read_csv(file)
    dcol = next((c for c in df.columns if "date" in c.lower() or "time" in c.lower()), df.columns[0])
    idx = pd.to_datetime(df[dcol], dayfirst=True, errors="coerce")
    df = df.drop(columns=[dcol]).apply(pd.to_numeric, errors="coerce")
    df.index = idx
    df = df[~df.index.isna()].sort_index()
    return df.loc[:, df.notna().any()]
