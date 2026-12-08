"""Polygon geometry for the mission boundary -- pure Python, no shapely.

All coordinates are arena metres (x east, y south; see flight/geo.py).
"""

import math


def area(poly):
    """Unsigned polygon area (shoelace), m^2."""
    s = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return abs(s) / 2.0


def contains(poly, x, y):
    """Point-in-polygon (even-odd ray casting). Points on an edge count as inside."""
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if _on_segment(x, y, x0, y0, x1, y1):
            return True
        if (y0 > y) != (y1 > y):
            xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if x < xc:
                inside = not inside
    return inside


def _on_segment(px, py, x0, y0, x1, y1, eps=1e-9):
    cross = (px - x0) * (y1 - y0) - (py - y0) * (x1 - x0)
    if abs(cross) > eps * max(1.0, math.hypot(x1 - x0, y1 - y0)):
        return False
    return min(x0, x1) - eps <= px <= max(x0, x1) + eps and \
        min(y0, y1) - eps <= py <= max(y0, y1) + eps


def dist_to_segment(px, py, x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / L))
    return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


def dist_to_boundary(poly, x, y):
    n = len(poly)
    return min(dist_to_segment(x, y, *poly[i], *poly[(i + 1) % n]) for i in range(n))


def inside_with_margin(poly, x, y, margin):
    """Inside the polygon AND at least `margin` metres from every edge."""
    return contains(poly, x, y) and dist_to_boundary(poly, x, y) >= margin


def _segments_cross(a, b, c, d):
    def orient(p, q, r):
        v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return 0 if abs(v) < 1e-12 else (1 if v > 0 else -1)
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return o1 * o2 < 0 and o3 * o4 < 0


def is_simple(poly):
    """No two non-adjacent edges cross (a self-intersecting boundary is rejected)."""
    n = len(poly)
    edges = [(poly[i], poly[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            if _segments_cross(*edges[i], *edges[j]):
                return False
    return True


def segment_inside(poly, a, b, margin=0.0, step=2.0):
    """Does the straight leg a->b stay inside the polygon (with margin)?"""
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    n = max(1, int(L / step))
    for k in range(n + 1):
        f = k / n
        x, y = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
        if not inside_with_margin(poly, x, y, margin):
            return False
    return True


def bbox(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def lane_segments(poly, x, margin=0.0):
    """Vertical line at x clipped to the polygon (shrunk by `margin` along the
    line). Returns [(y_lo, y_hi), ...] sorted by y. Lanes through a concave
    boundary can have several segments."""
    ys = []
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (x0 <= x < x1) or (x1 <= x < x0):
            ys.append(y0 + (x - x0) * (y1 - y0) / (x1 - x0))
    ys.sort()
    segs = []
    for k in range(0, len(ys) - 1, 2):
        lo, hi = ys[k] + margin, ys[k + 1] - margin
        if hi > lo:
            segs.append((lo, hi))
    return segs


def lane_segments_safe(poly, x, margin, step=2.0):
    """Like lane_segments, but every point of every returned segment is at
    least `margin` metres (perpendicular) from every polygon edge. Slanted
    edges make the along-lane margin of lane_segments() too optimistic."""
    out = []
    for lo, hi in lane_segments(poly, x, margin=0.0):
        run = None
        y = lo
        while y <= hi + 1e-9:
            ok = inside_with_margin(poly, x, y, margin)
            if ok and run is None:
                run = [y, y]
            elif ok:
                run[1] = y
            elif run is not None:
                if run[1] - run[0] >= 1.0:
                    out.append(tuple(run))
                run = None
            y += step
        if run is not None and run[1] - run[0] >= 1.0:
            out.append(tuple(run))
    return out
