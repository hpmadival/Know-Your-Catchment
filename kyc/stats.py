"""Small statistics helpers: trend tests, drought index, distributions."""
import math

import numpy as np
import pandas as pd
from scipy import stats


def mann_kendall(x):
    """Mann-Kendall trend test with Sen's slope. Returns dict."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    if n < 8:
        return {"n": n, "trend": "Too few years", "p": np.nan, "slope": np.nan, "z": np.nan}
    s = 0
    for k in range(n - 1):
        s += np.sum(np.sign(x[k + 1:] - x[k]))
    _, counts = np.unique(x, return_counts=True)
    var_s = (n * (n - 1) * (2 * n + 5) - np.sum(counts * (counts - 1) * (2 * counts + 5))) / 18.0
    if s > 0:
        z = (s - 1) / math.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / math.sqrt(var_s)
    else:
        z = 0.0
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    i, j = np.triu_indices(n, 1)
    slopes = (x[j] - x[i]) / (j - i)
    slope = float(np.median(slopes))
    if p < 0.05:
        trend = "Rising (significant)" if z > 0 else "Falling (significant)"
    else:
        trend = "No significant trend"
    return {"n": n, "trend": trend, "p": p, "slope": slope, "z": z}


def trend_table(df, columns, unit_map=None):
    rows = []
    for c in columns:
        if c not in df:
            continue
        mk = mann_kendall(df[c])
        unit = (unit_map or {}).get(c, "")
        rows.append({"Variable": c, "Years used": mk["n"], "Result (5 % level)": mk["trend"],
                     "Sen's slope per year": None if np.isnan(mk["slope"]) else round(mk["slope"], 4),
                     "Change per decade": None if np.isnan(mk["slope"]) else round(mk["slope"] * 10, 3),
                     "Unit": unit, "p-value": None if np.isnan(mk["p"]) else round(mk["p"], 4)})
    return pd.DataFrame(rows)


def spi(monthly, scale=3):
    """Standardised Precipitation Index from a monthly rainfall series (gamma fit per calendar month)."""
    s = monthly.rolling(scale).sum()
    out = pd.Series(np.nan, index=s.index)
    for mth in range(1, 13):
        v = s[s.index.month == mth].dropna()
        if len(v) < 10:
            continue
        pos = v[v > 0]
        q = 1 - len(pos) / len(v)  # chance of zero
        if len(pos) < 5:
            continue
        a, loc, sc = stats.gamma.fit(pos, floc=0)
        cdf = q + (1 - q) * stats.gamma.cdf(v, a, loc=0, scale=sc)
        cdf = np.clip(cdf, 1e-6, 1 - 1e-6)
        out.loc[v.index] = stats.norm.ppf(cdf)
    return out


SPI_CLASSES = [(2.0, 99, "Extremely wet"), (1.5, 2.0, "Very wet"), (1.0, 1.5, "Moderately wet"),
               (-1.0, 1.0, "Near normal"), (-1.5, -1.0, "Moderately dry"), (-2.0, -1.5, "Severely dry"),
               (-99, -2.0, "Extremely dry")]


def spi_class_table(series, label):
    s = series.dropna()
    rows = []
    for lo, hi, name in SPI_CLASSES:
        n = int(((s >= lo) & (s < hi)).sum())
        rows.append({"Class": name, f"Months ({label})": n,
                     "Share (%)": round(100 * n / len(s), 1) if len(s) else np.nan})
    return pd.DataFrame(rows)


def flood_frequency(annual_max, return_periods=(2, 5, 10, 25, 50, 100, 200)):
    """Gumbel (method of moments) and Log-Pearson Type III estimates."""
    x = np.asarray(pd.Series(annual_max).dropna(), dtype=float)
    x = x[x > 0]
    rows = []
    if len(x) < 8:
        return pd.DataFrame()
    mu, sd = x.mean(), x.std(ddof=1)
    y = np.log10(x)
    my, sy = y.mean(), y.std(ddof=1)
    g = stats.skew(y, bias=False)
    for T in return_periods:
        kt = -(math.sqrt(6) / math.pi) * (0.5772 + math.log(math.log(T / (T - 1))))
        gum = mu + kt * sd
        p = 1 - 1 / T
        k_lp = stats.pearson3.ppf(p, g)
        lp3 = 10 ** (my + k_lp * sy)
        rows.append({"Return period (years)": T, "Gumbel": round(gum, 2), "Log-Pearson III": round(lp3, 2)})
    return pd.DataFrame(rows)


def lyne_hollick(q, alpha=0.925, passes=3):
    """Baseflow separation with the Lyne-Hollick digital filter."""
    q = np.asarray(q, dtype=float)
    b = q.copy()
    for p in range(passes):
        src = b if p > 0 else q
        series = src if p % 2 == 0 else src[::-1]
        qf = np.zeros_like(series)
        for i in range(1, len(series)):
            qf[i] = alpha * qf[i - 1] + (1 + alpha) / 2 * (series[i] - series[i - 1])
            qf[i] = max(qf[i], 0)
        bf = np.clip(series - qf, 0, series)
        b = bf if p % 2 == 0 else bf[::-1]
    return b
