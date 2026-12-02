"""Make Altair charts safe for column names with dots or square brackets.

Vega-Lite reads a dot in a field name as 'go inside this object' (so "Rainy days (2.5 mm or more)" looks for a
field "Rainy days (2" holding "5 mm or more)") and the chart comes out empty. Escaping the dot with a backslash
tells Vega-Lite it is part of the name. This patch does that for every chart, once, at start-up."""
import re

import altair as alt

_BAD = re.compile(r"(?<!\\)([.\[\]])")


def _fix(obj):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "field" and isinstance(v, str):
                out[k] = _BAD.sub(r"\\\1", v)
                if out[k] != v and "title" not in obj and ("type" in obj or "aggregate" in obj):
                    out["title"] = v.replace("\\", "")
            elif k in ("groupby", "fields") and isinstance(v, list):
                out[k] = [_BAD.sub(r"\\\1", x) if isinstance(x, str) else _fix(x) for x in v]
            else:
                out[k] = _fix(v)
        return out
    if isinstance(obj, list):
        return [_fix(x) for x in obj]
    return obj


def install():
    base = alt.TopLevelMixin
    if getattr(base.to_dict, "_kyc", False):
        return
    orig = base.to_dict

    def to_dict(self, *a, **k):
        return _fix(orig(self, *a, **k))
    to_dict._kyc = True
    base.to_dict = to_dict
