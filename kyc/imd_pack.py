"""IMD pack: a compact, tiled copy of the IMD grids, kept as files of a GitHub Release.

Why: IMD only serves whole-India files, one per year (rainfall: 25 MB a year), from a slow server. A 20-year
report had to download about 500 MB. The pack cuts India into tiles (rainfall: 16 × 16 cells = 4° × 4°,
temperature: 8 × 8 cells = 8° × 8°) and keeps every year of a tile in one small compressed file. A catchment
needs only the one to four tiles around it: a few MB, from GitHub's fast servers.

How the app uses it: before downloading from IMD, it reads the pack's list (manifest.json). Years in the pack come
from the tiles; years not in the pack (for example the newest year) still come from IMD as before. If the pack is
missing or GitHub cannot be reached, the app simply downloads from IMD.

Storage: values are whole numbers (rain in 0.1 mm, temperature in 0.01 °C), with -32768 meaning 'no data'.
"""
import io
import json
import os

import numpy as np
import requests

from . import imd_tools as T

DEFAULT_URL = "https://github.com/hpmadival/know-your-catchment/releases/download/imd-pack-v1"
PACK_URL = os.environ.get("KYC_IMD_PACK", DEFAULT_URL).rstrip("/")
TILE = {"rain": 16, "tmax": 8, "tmin": 8}
SCALE = {"rain": 10.0, "tmax": 100.0, "tmin": 100.0}
NODATA = -32768


def tile_name(var, ti, tj):
    return f"{var}-{ti:02d}-{tj:02d}.npz"


# ---------------------------------------------------------------------------------------------------------------------
# Building the pack (run once a year, in Colab: tools/build_imd_pack.py)
# ---------------------------------------------------------------------------------------------------------------------
def build(data_dir, out_dir, start_year, end_year, variables=("rain", "tmax", "tmin"), say=print):
    """Read the yearly IMD files in data_dir and write the tiles and manifest.json to out_dir."""
    import datetime as dt
    os.makedirs(out_dir, exist_ok=True)
    man = {"version": 1, "made": dt.date.today().isoformat(), "years": {}, "tile": {}, "tiles": {}, "scale": SCALE,
           "nodata": NODATA, "source": "India Meteorological Department gridded data (Pai et al. 2014; "
                                       "Srivastava et al. 2009), repacked for Know Your Catchment"}
    for var in variables:
        g = T.VARIABLES[var]["grid"]
        years = [y for y in range(start_year, end_year + 1) if T.is_saved(data_dir, var, y)]
        if not years:
            say(f"{var}: no years found in {data_dir}")
            continue
        # keep only an unbroken run of years (the pack stores days one after another)
        run = [years[0]]
        for y in years[1:]:
            if y == run[-1] + 1:
                run.append(y)
            else:
                say(f"{var}: {y - 1} is missing, so the pack stops at {run[-1]}")
                break
        years = run
        days = sum(T.days_in_year(y) for y in years)
        say(f"{var}: {years[0]}–{years[-1]}, {days} days, grid {g.nlat} × {g.nlon}")
        full = np.empty((days, g.nlat, g.nlon), dtype="int16")
        k = 0
        for y in years:
            a = T.read_year(var, y, data_dir)
            n = a.shape[0]
            ok = np.isfinite(a)
            q = np.clip(np.round(np.where(ok, a, 0) * SCALE[var]), -32767, 32767).astype("int16")
            q[~ok] = NODATA
            full[k:k + n] = q
            k += n
        t = TILE[var]
        tiles = []
        for ti in range(0, (g.nlat + t - 1) // t):
            for tj in range(0, (g.nlon + t - 1) // t):
                part = full[:, ti * t:(ti + 1) * t, tj * t:(tj + 1) * t]
                if np.all(part == NODATA):
                    continue                          # all sea or outside India
                np.savez_compressed(os.path.join(out_dir, tile_name(var, ti, tj)), data=part,
                                    i0=ti * t, j0=tj * t, first_year=years[0], last_year=years[-1])
                tiles.append([ti, tj])
        man["years"][var] = [years[0], years[-1]]
        man["tile"][var] = t
        man["tiles"][var] = tiles
        say(f"{var}: {len(tiles)} tiles written")
        del full
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    return man


# ---------------------------------------------------------------------------------------------------------------------
# Reading the pack (in the app)
# ---------------------------------------------------------------------------------------------------------------------
class Pack:
    """Tiles for one set of places. read_year() gives the same whole-India array as imd_tools.read_year, with
    'no data' outside the tiles that were fetched (the places only use cells inside them)."""

    def __init__(self, manifest, base, cache_dir):
        self.man, self.base, self.cache = manifest, base, cache_dir
        self.data = {}            # var -> list of (i0, j0, array int16 (days, ny, nx), first_year)

    def years(self, var):
        if var not in self.data or var not in self.man["years"]:
            return set()
        y0, y1 = self.man["years"][var]
        return set(range(y0, y1 + 1))

    def _file(self, name):
        path = os.path.join(self.cache, name)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return path
        if self.base.startswith(("http://", "https://")):
            r = requests.get(f"{self.base}/{name}", timeout=(10, 120))
            r.raise_for_status()
            os.makedirs(self.cache, exist_ok=True)
            with open(path + ".part", "wb") as f:
                f.write(r.content)
            os.replace(path + ".part", path)
            return path
        return os.path.join(self.base, name)            # a local folder (for testing or running offline)

    def load(self, var, ilat0, ilat1, ilon0, ilon1):
        """Fetch the tiles that cover rows ilat0..ilat1 and columns ilon0..ilon1 (inclusive)."""
        t = self.man["tile"][var]
        have = {tuple(x) for x in self.man["tiles"][var]}
        need = sorted({(i // t, j // t) for i in range(ilat0, ilat1 + 1) for j in range(ilon0, ilon1 + 1)} & have)
        parts = []
        from .prefetch import pmap

        def one(tt):
            with np.load(self._file(tile_name(var, *tt))) as z:
                return int(z["i0"]), int(z["j0"]), z["data"].copy(), int(z["first_year"])
        parts = pmap(one, need, workers=4)
        if parts:
            self.data[var] = parts
        return len(parts)

    def read_year(self, var, year):
        g = T.VARIABLES[var]["grid"]
        days = T.days_in_year(year)
        out = np.full((days, g.nlat, g.nlon), np.nan, dtype="float32")
        for i0, j0, arr, fy in self.data.get(var, []):
            start = sum(T.days_in_year(y) for y in range(fy, year))
            block = arr[start:start + days].astype("float32")
            block[block == NODATA] = np.nan
            block /= SCALE[var]
            out[:, i0:i0 + block.shape[1], j0:j0 + block.shape[2]] = block
        return out


def cell_range(var, sites, margin=1):
    """Rows and columns of the IMD grid around all the places (with a margin of cells)."""
    g = T.VARIABLES[var]["grid"]
    xs0, ys0, xs1, ys1 = [], [], [], []
    for s in sites:
        b = s.geometry.bounds
        xs0.append(b[0]); ys0.append(b[1]); xs1.append(b[2]); ys1.append(b[3])
    lon0, lat0, lon1, lat1 = min(xs0), min(ys0), max(xs1), max(ys1)
    i0 = int(np.floor((lat0 - g.lat0) / g.step)) - margin
    i1 = int(np.ceil((lat1 - g.lat0) / g.step)) + margin
    j0 = int(np.floor((lon0 - g.lon0) / g.step)) - margin
    j1 = int(np.ceil((lon1 - g.lon0) / g.step)) + margin
    return max(i0, 0), min(i1, g.nlat - 1), max(j0, 0), min(j1, g.nlon - 1)


_MANIFEST = {}


def open_pack(sites, variables, cache_dir, base=None, say=None):
    """Return a Pack with the tiles these places need, or None if there is no pack (then IMD is used)."""
    base = (base or PACK_URL).rstrip("/")
    try:
        if base not in _MANIFEST:
            if base.startswith(("http://", "https://")):
                r = requests.get(f"{base}/manifest.json", timeout=(8, 30))
                r.raise_for_status()
                _MANIFEST[base] = r.json()
            else:
                with open(os.path.join(base, "manifest.json")) as f:
                    _MANIFEST[base] = json.load(f)
        man = _MANIFEST[base]
    except Exception:  # noqa: BLE001  no pack yet, or GitHub not reachable: IMD will be used
        return None
    p = Pack(man, base, os.path.join(cache_dir, "pack"))
    for var in variables:
        if var not in man.get("tiles", {}):
            continue
        try:
            if say:
                say(f"IMD pack: {T.VARIABLES[var]['name'].lower()} tiles from GitHub…")
            p.load(var, *cell_range(var, sites))
        except Exception:  # noqa: BLE001
            p.data.pop(var, None)
    return p if p.data else None
