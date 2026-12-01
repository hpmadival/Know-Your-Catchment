"""Compare catchments: a small 'card' of every number the report made, saved in the session or as a JSON file."""
import json
import math

import numpy as np
import pandas as pd


def _plain(v):
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else float(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    return str(v)


def card(ct, res):
    metrics = {}
    for mod, r in res.items():
        for k, (v, unit) in r.metrics.items():
            metrics[f"{mod} | {k}"] = [_plain(v), str(unit)]
    return {"kind": "Know Your Catchment card", "version": 1, "name": ct.name,
            "outlet": [round(ct.outlet[0], 5), round(ct.outlet[1], 5)], "area_km2": round(float(ct.area_km2), 2),
            "cell_m": float(ct.grid.res), "parts": list(res), "metrics": metrics}


def card_bytes(c):
    return json.dumps(c, ensure_ascii=False, indent=1).encode("utf-8")


def read_card(file):
    c = json.loads(file.read().decode("utf-8"))
    if c.get("kind") != "Know Your Catchment card":
        raise ValueError("This is not a Know Your Catchment card (made with 'Download this card').")
    return c


def table(cards, numeric_only=False):
    """Rows: Part | Number | Unit | one column per catchment."""
    names = []
    for c in cards:
        n = c["name"]
        while n in names:
            n += " (2)"
        names.append(n)
    keys = []
    for c in cards:
        for k in c["metrics"]:
            if k not in keys:
                keys.append(k)
    rows = []
    for k in keys:
        part, num = k.split(" | ", 1)
        row = {"Part": part, "Number": num, "Unit": ""}
        vals = []
        for n, c in zip(names, cards):
            v = c["metrics"].get(k)
            if v is not None:
                row["Unit"] = row["Unit"] or v[1]
                row[n] = v[0]
                vals.append(v[0])
            else:
                row[n] = None
        if numeric_only and not all(isinstance(v, (int, float)) for v in vals if v is not None):
            continue
        rows.append(row)
    return pd.DataFrame(rows), names
