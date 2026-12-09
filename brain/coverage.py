"""Coverage ledger + lawnmower route planner (Phase 3, v2: any polygon).

Phase 0 sent each drone to its nearest unswept cell -- correct, but jittery.
Phase 3 plans a proper serpentine (boustrophedon) route per drone: parallel
lanes across its band, spaced by the sensor swath so the whole band is
covered with slight overlap and no wasted flying. Lanes alternate direction,
so the drone snakes up and down its band the way a real survey flight does.

v2: the arena is the organiser's mission polygon (config.BOUNDARY, loaded by
mission/mission_file.py), not just a rectangle. Lanes are clipped to the
polygon and kept GEOFENCE_PLAN_MARGIN inside it, so a planned route never
asks for a geofence breach (-20 points each). Cells outside the polygon are
not counted as "unsearched". A concave boundary can cut a lane into several
segments; transit legs that would leave the polygon are reported by
`route_exits()` for the pre-arm check.

The arena is split into vertical bands, one per surviving drone; on a drone
loss the bands are recomputed and routes rebuilt, so the survivors absorb the
lost drone's ground -- gap repair. The nearest-unswept fallback still runs
when a route is exhausted, so nothing is ever left unsearched.
"""

import config
from sim.world import dist
from mission import geometry as geo

GN = config.GRID_N
CELL = config.WORLD_W / GN          # legacy module constant (default arena)


def boundary():
    """The mission polygon in arena metres (rectangle if none was loaded)."""
    if config.BOUNDARY:
        return list(config.BOUNDARY)
    return [(0.0, 0.0), (config.WORLD_W, 0.0), (config.WORLD_W, config.WORLD_H),
            (0.0, config.WORLD_H)]


class CoverageLedger:
    def __init__(self):
        self.poly = boundary()
        self.cell_w = config.WORLD_W / GN
        self.cell_h = config.WORLD_H / GN
        self.swept = [False] * (GN * GN)
        # cells whose centre lies outside the polygon are not ours to search
        self.valid = [geo.contains(self.poly, (gx + 0.5) * self.cell_w, (gy + 0.5) * self.cell_h)
                      for gy in range(GN) for gx in range(GN)]
        self._n_valid = max(1, sum(self.valid))
        self._new = {}            # drone id -> cells newly swept since last COV sync

    @property
    def cell(self):
        return min(self.cell_w, self.cell_h)

    def _centre(self, gx, gy):
        return (gx + 0.5) * self.cell_w, (gy + 0.5) * self.cell_h

    def mark(self, x, y, r, who=None):
        """Mark cells inside the sensing disc; return how many were new."""
        n = 0
        c0 = max(0, int((x - r) / self.cell_w))
        c1 = min(GN - 1, int((x + r) / self.cell_w))
        r0 = max(0, int((y - r) / self.cell_h))
        r1 = min(GN - 1, int((y + r) / self.cell_h))
        for gy in range(r0, r1 + 1):
            for gx in range(c0, c1 + 1):
                k = gy * GN + gx
                cx, cy = self._centre(gx, gy)
                if dist(x, y, cx, cy) <= r and not self.swept[k]:
                    self.swept[k] = True
                    if self.valid[k]:
                        n += 1
        if who is not None and n:
            self._new[who] = self._new.get(who, 0) + n
        return n

    def take_new(self, who):
        """Cells this drone swept since it last synced (and reset the count)."""
        return self._new.pop(who, 0)

    def fraction(self):
        return sum(1 for s, v in zip(self.swept, self.valid) if s and v) / self._n_valid

    def unswept_cells(self):
        return [(gx, gy) for gy in range(GN) for gx in range(GN)
                if self.valid[gy * GN + gx] and not self.swept[gy * GN + gx]]

    def partition(self, drones):
        """Split the arena into vertical bands, one per drone given, with equal
        polygon AREA per band (not equal width -- a triangle's narrow end
        should not get a full share).

        The swarm passes the drones it *believes* are up (from the mesh), so a
        drone that has just died keeps its band until its peers notice.
        """
        searchers = [d for d in drones if getattr(d, "role", "both") != "deliver"] or list(drones)
        n = max(1, len(searchers))
        cuts = self._area_cuts(n)
        for i, d in enumerate(searchers):
            d.band = (cuts[i], cuts[i + 1])
        for d in drones:
            if d not in searchers:
                d.band = (0.0, 0.0)

    def _area_cuts(self, n, samples=200):
        x_lo, _, x_hi, _ = geo.bbox(self.poly)
        W = config.WORLD_W
        xs = [x_lo + (x_hi - x_lo) * (k + 0.5) / samples for k in range(samples)]
        w = [sum(hi - lo for lo, hi in geo.lane_segments(self.poly, x)) for x in xs]
        total = sum(w) or 1.0
        cuts, acc, k = [0.0], 0.0, 1
        for x, wi in zip(xs, w):
            acc += wi
            while k < n and acc >= total * k / n:
                cuts.append(min(1.0, (x + (x_hi - x_lo) / (2 * samples)) / W))
                k += 1
        while len(cuts) < n:
            cuts.append(cuts[-1])
        cuts.append(1.0)
        if n == 1 or not config.BOUNDARY:
            # rectangle: keep the exact equal split the tests and replays expect
            return [i / n for i in range(n + 1)]
        return cuts

    def plan_route(self, drone, radius):
        """Serpentine lane waypoints covering the drone's band, clipped to the
        mission polygon and kept GEOFENCE_PLAN_MARGIN inside it.

        Lanes are spaced by the sensor swath (radius * LANE_FACTOR) and
        alternate up/down. The route starts at the lane nearest the drone so it
        doesn't fly across its whole band to begin.
        """
        W, H = config.WORLD_W, config.WORLD_H
        x0 = drone.band[0] * W
        x1 = drone.band[1] * W
        spacing = max(radius * config.LANE_FACTOR, self.cell)
        xs, x = [], x0 + spacing / 2
        while x < x1:
            xs.append(x)
            x += spacing
        if not xs:
            xs = [(x0 + x1) / 2]
        # never plan a lane inside the geofence margin (each breach costs 20 points)
        edge = config.GEOFENCE_MARGIN + config.GEOFENCE_PLAN_MARGIN
        xs = sorted({round(min(max(xv, edge), W - edge), 3) for xv in xs})
        xs.sort(key=lambda xv: abs(xv - drone.x))
        if config.BOUNDARY:
            m = config.GEOFENCE_MARGIN + config.GEOFENCE_PLAN_MARGIN
        else:
            m = None
        route, up = [], True
        for xv in xs:
            if m is None:
                segs = [(0.06 * H, 0.94 * H)]            # legacy rectangle behaviour
            else:
                segs = geo.lane_segments_safe(self.poly, xv, margin=m)
            if not up:
                segs = list(reversed(segs))
            for lo, hi in segs:
                route.append((xv, lo) if up else (xv, hi))
                route.append((xv, hi) if up else (xv, lo))
            if segs:
                up = not up
        drone.route = route
        drone.route_i = 0

    def route_exits(self, drone, margin=None):
        """Legs of the planned route that would leave the polygon (pre-arm check)."""
        m = config.GEOFENCE_MARGIN if margin is None else margin
        bad = []
        pts = [(drone.x, drone.y)] + list(drone.route)
        for a, b in zip(pts, pts[1:]):
            if not geo.segment_inside(self.poly, a, b, margin=0.0):
                bad.append((a, b))
        return bad

    def next_waypoint(self, drone):
        """Current route target, advancing past ones already reached/swept."""
        r = drone.route
        while drone.route_i < len(r):
            wx, wy = r[drone.route_i]
            if dist(drone.x, drone.y, wx, wy) < self.cell * 0.8:
                drone.route_i += 1
                continue
            return (wx, wy)
        return None

    def _pull_inside(self, x, y, m):
        """Move a point toward the polygon centroid until it is `m` inside."""
        x = min(max(x, m), config.WORLD_W - m)
        y = min(max(y, m), config.WORLD_H - m)
        if not config.BOUNDARY:
            return x, y
        cx = sum(p[0] for p in self.poly) / len(self.poly)
        cy = sum(p[1] for p in self.poly) / len(self.poly)
        for k in range(21):
            f = k / 20.0
            px, py = x + f * (cx - x), y + f * (cy - y)
            if geo.inside_with_margin(self.poly, px, py, m):
                return px, py
        return cx, cy

    def nearest_unswept(self, d):
        """Fallback: nearest unswept cell in-band, else anywhere (gap repair).
        Cells are approached at a point pulled inside the geofence margin."""
        best, bd = None, 1e18
        best_any, bd_any = None, 1e18
        m = config.GEOFENCE_MARGIN + config.GEOFENCE_PLAN_MARGIN   # same keep-out as lanes
        for gy in range(GN):
            for gx in range(GN):
                k = gy * GN + gx
                if self.swept[k] or not self.valid[k]:
                    continue
                cx, cy = self._pull_inside(*self._centre(gx, gy), m)
                dd = dist(d.x, d.y, cx, cy)
                if dd < bd_any:
                    bd_any, best_any = dd, (cx, cy)
                frac = (gx + 0.5) / GN
                if d.band[0] <= frac < d.band[1] and dd < bd:
                    bd, best = dd, (cx, cy)
        return best or best_any
