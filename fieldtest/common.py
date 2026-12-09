"""Shared helpers: read point CSVs (lat/lon or arena x/y), match, error stats."""

import csv
import json
import math
import os

from flight.geo import ArenaFrame


def _num(v):
    if v is None:
        return None
    v = str(v).strip()
    if v == "" or v.lower() in ("none", "nan", "null"):
        return None
    return float(v)


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{(k or "").strip().lower(): v for k, v in r.items()} for r in csv.DictReader(f)]


def to_xy(row, frame, lat="lat", lon="lon", x="x_m", y="y_m"):
    """(east, south) metres for one row: from lat/lon if present, else x/y."""
    la, lo = _num(row.get(lat)), _num(row.get(lon))
    if la is not None and lo is not None:
        if frame is None:
            raise ValueError("lat/lon rows need a frame")
        return frame.to_local(la, lo)
    xv, yv = _num(row.get(x)), _num(row.get(y))
    if xv is None and x != "x":
        xv, yv = _num(row.get("x")), _num(row.get("y"))
    if xv is None or yv is None:
        raise ValueError(f"row has neither {lat}/{lon} nor {x}/{y}: {row}")
    return xv, yv


def frame_for(*row_lists, lat="lat", lon="lon"):
    """A local frame anchored on the first lat/lon found (errors are relative,
    so any nearby anchor gives the same distances to the millimetre)."""
    for rows in row_lists:
        for r in rows:
            la, lo = _num(r.get(lat)), _num(r.get(lon))
            if la is not None and lo is not None:
                return ArenaFrame(la, lo)
    return None


def match(truth, est, gate):
    """Optimal one-to-one matching of estimates to truth within `gate` metres.
    truth/est: lists of (x, y). Returns [(i_truth, j_est, dist)]."""
    if not truth or not est:
        return []
    d = [[math.hypot(t[0] - e[0], t[1] - e[1]) for e in est] for t in truth]
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        big = 1e6
        m = np.array([[v if v <= gate else big for v in row] for row in d])
        ri, ci = linear_sum_assignment(m)
        return [(int(i), int(j), d[i][j]) for i, j in zip(ri, ci) if d[i][j] <= gate]
    except ImportError:
        pairs = sorted((d[i][j], i, j) for i in range(len(truth)) for j in range(len(est))
                       if d[i][j] <= gate)
        used_t, used_e, out = set(), set(), []
        for dist, i, j in pairs:
            if i in used_t or j in used_e:
                continue
            used_t.add(i), used_e.add(j)
            out.append((i, j, dist))
        return out


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q / 100.0
    f = math.floor(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def error_stats(errs, bands=(1.0, 2.0, 3.0, 5.0)):
    if not errs:
        return dict(n=0)
    out = dict(n=len(errs), mean_m=round(sum(errs) / len(errs), 3),
               median_m=round(pct(errs, 50), 3), p95_m=round(pct(errs, 95), 3),
               max_m=round(max(errs), 3))
    for b in bands:
        out[f"within_{b:g}m_pct"] = round(100.0 * sum(e <= b for e in errs) / len(errs), 1)
    return out


def write_outputs(out_dir, stem, result, md_lines):
    os.makedirs(out_dir, exist_ok=True)
    jp = os.path.join(out_dir, stem + ".json")
    mp = os.path.join(out_dir, stem + ".md")
    with open(jp, "w") as f:
        json.dump(result, f, indent=2, default=str)
    with open(mp, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    return jp, mp
