"""Start the slow downloads early, side by side.

Most of the report's time is spent waiting for servers (IMD, Planetary Computer, SoilGrids, OpenStreetMap,
geoBoundaries, WorldPop), not computing. While IMD files download, the other downloads can already run. Each
download is started once with `start(key, fn, ...)`; the part of the report that needs it calls
`get(key, fn, ...)`, which waits for the early job if there is one, or simply runs `fn` itself if not.
"""
import threading
from concurrent.futures import ThreadPoolExecutor

_POOL = ThreadPoolExecutor(max_workers=6, thread_name_prefix="kyc-prefetch")
_JOBS = {}
_LOCK = threading.Lock()


def grid_key(g):
    return (str(g.crs), tuple(round(float(v), 1) for v in g.bounds), round(float(g.res), 2))


def start(key, fn, *args, **kwargs):
    with _LOCK:
        if key not in _JOBS:
            _JOBS[key] = _POOL.submit(fn, *args, **kwargs)
        return _JOBS[key]


def get(key, fn, *args, **kwargs):
    with _LOCK:
        job = _JOBS.pop(key, None)
    if job is not None:
        return job.result()
    return fn(*args, **kwargs)


def clear():
    """Forget unused early jobs (their results are simply dropped)."""
    with _LOCK:
        for j in _JOBS.values():
            j.cancel()
        _JOBS.clear()


def pmap(fn, items, workers=6):
    """fn over items in parallel threads, results in the same order (for downloads)."""
    items = list(items)
    if len(items) <= 1 or workers <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        return list(pool.map(fn, items))
