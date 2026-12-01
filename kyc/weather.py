"""IMD gridded weather for the catchment and for every subbasin, using the IMD Data Puller engine
(imd_tools.py, the same code as the IMD Data Puller and SWAT Saathi apps).

In plain words:
  - each year's IMD file is downloaded once and kept on the server, so the next run is fast
  - every 0.25° rainfall cell (1° for temperature) that overlaps the catchment gets a weight equal to
    the share of the catchment it covers; the daily value is the weighted average
  - a cell with no value on a day is skipped for that day only
"""
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import imd_tools as T

IMD_DIR = os.environ.get("KYC_IMD_DIR") or os.path.join(tempfile.gettempdir(), "kyc-imd")


def imd_series(places, var, start, end, progress=None, parallel=3):
    """Daily area-weighted IMD values for several places.

    places: {name: shapely geometry in lon/lat}
    Returns (DataFrame with one column per place, cell table for the first place, problems list).
    """
    say = progress or (lambda m: None)
    info = T.VARIABLES[var]
    years = [y for y in range(int(start), int(end) + 1) if y >= info["first_year"]]
    problems, ready = [], []

    def get(y):
        try:
            T.download_year(var, y, IMD_DIR)
            return y, None
        except Exception as e:  # noqa: BLE001
            return y, str(e)

    say(f"IMD {info['name'].lower()}: getting {len(years)} yearly files (each is downloaded only once)…")
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        for y, err in pool.map(get, years):
            if err:
                problems.append(err)
            else:
                ready.append(y)
    ready.sort()
    if not ready:
        raise RuntimeError(f"No IMD {info['name'].lower()} could be downloaded. " + (problems[0] if problems else ""))
    first = T.read_year(var, ready[0], IMD_DIR)
    has_data = ~np.all(np.isnan(first), axis=0)
    cells = {n: T.cells_for_site(T.Site(n, g), var, has_data) for n, g in places.items()}
    cells = {n: c[c["Has data"]] if c["Has data"].any() else c for n, c in cells.items()}
    out = {n: [] for n in places}
    dates = []
    for y in ready:
        arr = first if y == ready[0] else T.read_year(var, y, IMD_DIR)
        dates.append(pd.date_range(f"{y}-01-01", periods=arr.shape[0], freq="D"))
        for n, c in cells.items():
            if len(c) == 0:
                out[n].append(np.full(arr.shape[0], np.nan))
                continue
            vals = arr[:, c["ilat"].values, c["ilon"].values]
            out[n].append(T.weighted_average(vals, c["Weight"].values.astype(float)))
    idx = dates[0].append(dates[1:]) if len(dates) > 1 else dates[0]
    df = pd.DataFrame({n: np.concatenate(v) for n, v in out.items()}, index=idx)
    full = pd.date_range(f"{int(start)}-01-01", f"{int(end)}-12-31", freq="D")
    df = df.reindex(full)
    first_name = next(iter(places))
    return df, cells[first_name], problems


def cell_table(c):
    keep = ["Latitude", "Longitude", "Fraction of cell inside", "Area inside (km²)", "Weight"]
    t = c[[k for k in keep if k in c]].copy()
    t["Weight"] = t["Weight"].round(4)
    return t.reset_index(drop=True)
