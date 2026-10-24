"""Coverage ledger + lawnmower route planner (Phase 3).

Phase 0 sent each drone to its nearest unswept cell -- correct, but jittery.
Phase 3 plans a proper serpentine (boustrophedon) route per drone: parallel
lanes across its band, spaced by the sensor swath so the whole band is
covered with slight overlap and no wasted flying. Lanes alternate direction,
so the drone snakes up and down its band the way a real survey flight does.

The arena is split into vertical bands, one per surviving drone; on a drone
loss the bands are recomputed and routes rebuilt, so the survivors absorb the
lost drone's ground -- gap repair. The nearest-unswept fallback still runs
when a route is exhausted, so nothing is ever left unsearched.
"""

import config
from sim.world import dist

GN = config.GRID_N
CELL = config.WORLD_W / GN


class CoverageLedger:
    def __init__(self):
        self.swept = [False] * (GN * GN)
        self._new = {}            # drone id -> cells newly swept since last COV sync

    def mark(self, x, y, r, who=None):
        """Mark cells inside the sensing disc; return how many were new."""
        n = 0
        c0 = max(0, int((x - r) / CELL))
        c1 = min(GN - 1, int((x + r) / CELL))
        r0 = max(0, int((y - r) / CELL))
        r1 = min(GN - 1, int((y + r) / CELL))
        for gy in range(r0, r1 + 1):
            for gx in range(c0, c1 + 1):
                cx, cy = (gx + 0.5) * CELL, (gy + 0.5) * CELL
                if dist(x, y, cx, cy) <= r and not self.swept[gy * GN + gx]:
                    self.swept[gy * GN + gx] = True
                    n += 1
        if who is not None and n:
            self._new[who] = self._new.get(who, 0) + n
        return n

    def take_new(self, who):
        """Cells this drone swept since it last synced (and reset the count)."""
        return self._new.pop(who, 0)

    def fraction(self):
        return sum(self.swept) / (GN * GN)

    def partition(self, drones):
        """Split the arena into equal vertical bands, one per drone given.

        The swarm passes the drones it *believes* are up (from the mesh), so a
        drone that has just died keeps its band until its peers notice.
        """
        n = max(1, len(drones))
        for i, d in enumerate(drones):
            d.band = (i / n, (i + 1) / n)

    def plan_route(self, drone, radius):
        """Serpentine lane waypoints covering the drone's band.

        Lanes are spaced by the sensor swath (radius * LANE_FACTOR) and run
        full height, alternating up/down. The route starts at the lane nearest
        the drone so it doesn't fly across its whole band to begin.
        """
        x0 = drone.band[0] * config.WORLD_W
        x1 = drone.band[1] * config.WORLD_W
        spacing = max(radius * config.LANE_FACTOR, CELL)
        y_lo, y_hi = 0.06 * config.WORLD_H, 0.94 * config.WORLD_H
        # lane centre x positions across the band
        xs, x = [], x0 + spacing / 2
        while x < x1:
            xs.append(x)
            x += spacing
        if not xs:
            xs = [(x0 + x1) / 2]
        # start from the lane nearest the drone, sweep outward across the band
        xs.sort(key=lambda xv: abs(xv - drone.x))
        route, up = [], True
        for xv in xs:
            route.append((xv, y_lo) if up else (xv, y_hi))
            route.append((xv, y_hi) if up else (xv, y_lo))
            up = not up
        drone.route = route
        drone.route_i = 0

    def next_waypoint(self, drone):
        """Current route target, advancing past ones already reached/swept."""
        r = drone.route
        while drone.route_i < len(r):
            wx, wy = r[drone.route_i]
            if dist(drone.x, drone.y, wx, wy) < CELL * 0.8:
                drone.route_i += 1
                continue
            return (wx, wy)
        return None

    def nearest_unswept(self, d):
        """Fallback: nearest unswept cell in-band, else anywhere (gap repair)."""
        best, bd = None, 1e18
        best_any, bd_any = None, 1e18
        for gy in range(GN):
            for gx in range(GN):
                if self.swept[gy * GN + gx]:
                    continue
                cx, cy = (gx + 0.5) * CELL, (gy + 0.5) * CELL
                dd = dist(d.x, d.y, cx, cy)
                if dd < bd_any:
                    bd_any, best_any = dd, (cx, cy)
                frac = (gx + 0.5) / GN
                if d.band[0] <= frac < d.band[1] and dd < bd:
                    bd, best = dd, (cx, cy)
        return best or best_any
