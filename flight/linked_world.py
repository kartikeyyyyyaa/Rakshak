"""LinkedWorld -- a World whose drones are real (or fake) vehicles.

The brain only touches the world through a handful of calls. The key one is
`move_toward(drone, x, y, dt)`: in the simulator it integrates kinematics; here
it sends a guided `goto` to the flight controller (only when the target
changes) and reports arrival from telemetry. `sync()` pulls position, altitude
and battery from telemetry every tick, so the brain always reasons about where
the vehicles really are. Nothing in brain/ or swarm.py changes.
"""

import math
import time
from collections import deque

import config
from sim.world import World, Drone, dist


PRECISE_TOL = 0.5   # m


class LinkedWorld(World):
    def __init__(self, fc, alt=config.ALT_NOMINAL, wind=0.15, batt_mult=1.0,
                 comms=True, seed=0, arrive_tol=3.0):
        drones = [Drone(id=did, name=f"Drone {did[1:]}", x=0.0, y=0.0)
                  for did in fc.drone_ids()]
        super().__init__([], drones, wind=wind, batt_mult=batt_mult,
                         comms=comms, seed=seed)
        self.truth_known = False          # no ground truth on a real mission
        self.real_altitude = True         # executor waits for reported heights, not leg times
        self.fc, self.alt, self.arrive_tol = fc, alt, arrive_tol
        self._sent = {}
        self._landing = set()
        self._alt_hist = {}               # did -> deque of (monotonic s, alt) for stall checks
        # optional hooks wired by fly.py when the hardware provides them:
        #   confirm(drone, track) -> (present, (x, y) | None)   low-altitude re-detection
        #   observe(drone, impact_guess) -> (x, y) | None       kit seen on the ground
        self.confirm = None
        self.observe = None
        self.sync()

    # --- delivery hooks (no ground truth on real vehicles) -------------
    def wind_estimate(self):
        w = getattr(self.fc, "wind_estimate", None)
        return w() if callable(w) else (0.0, 0.0)

    def wind_sigma(self):
        w = getattr(self.fc, "wind_sigma", None)
        return w() if callable(w) else config.WIND_UNKNOWN_SIGMA

    # --- release height (brain/release_height.py) -----------------------
    def surface_alt(self, d):
        """Height of the surface under the drone relative to home, from a fresh
        downward rangefinder reading; None without one (assume home level)."""
        r = getattr(d, "range_m", None)
        return None if r is None else d.alt - r

    def descent_blocked(self, d):
        """Height above the surface at which this drone has to stop coming down
        to its release point, or None while the descent is fine:
          * the rangefinder sees something closer than RELEASE_CLEARANCE that
            is not the surface (a tree, a roof) -- hold here;
          * the descent has stalled for ALT_STALL_S over the release point
            (the autopilot will not go lower) -- release from here."""
        if d.state != "DROP" or getattr(d, "phase", None) != "RELEASE":
            return None
        rel = getattr(d, "release", None)
        if rel is None:
            return None
        surf = getattr(d, "surface_rel", 0.0) or 0.0
        here = d.alt - surf
        if d.alt <= self.target_alt(d) + 1.0:
            return None                             # at the planned height
        r = getattr(d, "range_m", None)
        if r is not None and r < config.RELEASE_CLEARANCE and here - r > 2.0:
            return here
        if dist(d.x, d.y, rel[0], rel[1]) > 2.0:
            return None                             # still lining up
        hist = self._alt_hist.get(d.id)
        if not hist or hist[-1][0] - hist[0][0] < config.ALT_STALL_S:
            return None
        alts = [a for t, a in hist if t >= hist[-1][0] - config.ALT_STALL_S]
        return here if max(alts) - min(alts) < 0.4 else None

    def confirm_look(self, d, track, served=()):
        if self.confirm is None:
            return True, None          # no confirm sensor wired: trust the fused fix
        return self.confirm(d, track)

    def kit_impact(self, d, release_xy):
        return (d.x, d.y)              # best guess; the camera verifies if it can

    def kit_landed(self, impact, track=None):
        self.kit_drops.append((round(impact[0], 2), round(impact[1], 2), None, None))
        return None

    def observe_kit(self, d, impact):
        return self.observe(d, impact) if self.observe else None

    def sync(self):
        now = time.monotonic()
        for d in self.drones:
            tel = self.fc.telemetry(d.id)
            d.x, d.y, d.alt = tel.x, tel.y, tel.alt
            d.range_m = getattr(tel, "range_m", None)
            # a LiDAR such as the TF02-Pro reads only ~13 m outdoors, so at the 15 m
            # confirm look it usually has nothing; the first reading on the way down
            # to the release height fixes where the surface is (once per drop)
            if (d.range_m is not None and d.state == "DROP" and getattr(d, "phase", None) == "RELEASE"
                    and not getattr(d, "surface_known", False)):
                d.surface_rel, d.surface_known = d.alt - d.range_m, True
            h = self._alt_hist.setdefault(d.id, deque())
            h.append((now, d.alt))
            while h and now - h[0][0] > config.ALT_STALL_S + 2.0:
                h.popleft()
            d.battery = tel.battery
            d.on_ground = bool(getattr(tel, "landed", False))

    def begin_landing(self, d):
        """Command LAND once; True when the autopilot reports the drone down.
        Until then the drone keeps the pad, so the next one cannot descend
        into the slot next to it while it is still coming down."""
        if d.id not in self._landing:
            self.fc.land(d.id)
            self._landing.add(d.id)
        return getattr(d, "on_ground", False)

    def target_alt(self, d):
        """Altitude for this drone right now: its cruise layer while searching
        and transiting, the confirm height over a survivor, the release height
        for the drop."""
        if d.state == "DROP":
            ph = getattr(d, "phase", None)
            if ph in (None, "CONFIRM"):
                return config.CONFIRM_ALT
            h = getattr(d, "release_h", None) or config.RELEASE_ALT
            return (getattr(d, "surface_rel", 0.0) or 0.0) + h
        if d.state == "DELIVER" and getattr(d, "low_hop", False):
            return config.CONFIRM_ALT          # hop to the next survivor low
        if d.state == "RTH" and getattr(d, "preland_s", 0.0) > 0:
            return config.PRELAND_ALT          # waited for the pad at this height
        return self.alt + getattr(d, "alt_layer", 0.0)

    def move_toward(self, d, tx, ty, dt):
        alt = self.target_alt(d)
        last = self._sent.get(d.id)
        if last is None or dist(last[0], last[1], tx, ty) > 0.5 or abs(last[2] - alt) > 0.5:
            self.fc.goto(d.id, tx, ty, alt)
            self._sent[d.id] = (tx, ty, alt)
        dx, dy = tx - d.x, ty - d.y
        dist_m = math.hypot(dx, dy)
        dm = dist_m or 1.0                     # heading only; never the arrival test
        d.hx, d.hy = dx / dm, dy / dm
        d.trail.append((d.x, d.y))
        if len(d.trail) > 60:
            d.trail.pop(0)
        if d.state == "DROP" and abs(getattr(d, "alt", alt) - alt) > 1.0:
            return False               # not at the confirm / release height yet
        return dist_m <= self.tolerance(d)

    def tolerance(self, d):
        """How close counts as 'there'. Transit and search waypoints: arrive_tol.
        Release point and pad slot: tight, because they are scored (1 m kit
        ring; landing outside the 12 ft pad costs 10 points)."""
        if d.state == "DROP" and getattr(d, "phase", None) == "RELEASE":
            return PRECISE_TOL
        if d.state == "RTH" and getattr(d, "landing_cleared", True):
            return PRECISE_TOL
        return self.arrive_tol
