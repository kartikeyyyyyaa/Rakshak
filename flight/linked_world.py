"""LinkedWorld -- a World whose drones are real (or fake) vehicles.

The brain only touches the world through a handful of calls. The key one is
`move_toward(drone, x, y, dt)`: in the simulator it integrates kinematics; here
it sends a guided `goto` to the flight controller (only when the target
changes) and reports arrival from telemetry. `sync()` pulls position, altitude
and battery from telemetry every tick, so the brain always reasons about where
the vehicles really are. Nothing in brain/ or swarm.py changes.
"""

import math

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
        for d in self.drones:
            tel = self.fc.telemetry(d.id)
            d.x, d.y, d.alt = tel.x, tel.y, tel.alt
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
            return config.CONFIRM_ALT if ph in (None, "CONFIRM") else config.RELEASE_ALT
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
