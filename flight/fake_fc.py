"""FakeFlightController -- software-in-the-loop vehicles for the flight layer.

Behaves like a small ArduCopter fleet from the brain's point of view: arm and
take off, fly guided waypoints at cruise speed, RTL, land, drain battery,
crash on an empty battery, and count payload releases. It also hides a set of
survivors and offers a `SyntheticSensor`, so `fly.py --fake` exercises the
whole hardware path (LinkedWorld -> commands -> telemetry -> brain) with no
drone, no SITL and no camera.
"""

import math
import random

import config
from flight.interface import FlightController, Telemetry
from brain.geolocation import Fix


class _Vehicle:
    def __init__(self, vid, x, y):
        self.id, self.x, self.y = vid, x, y
        self.alt, self.target_alt = 0.0, 0.0
        self.battery, self.armed, self.landed = 100.0, False, True
        self.mode, self.target, self.releases = "STABILIZE", None, 0


class FakeFlightController(FlightController):
    def __init__(self, ids=("D1", "D2", "D3"), wind=0.15, batt_mult=1.0,
                 climb=4.0, descend=2.5, dt=config.DT):
        hx, hy = config.HOME
        self.v = {vid: _Vehicle(vid, hx + (k - 1) * 10, hy) for k, vid in enumerate(ids)}
        self.wind, self.batt_mult = wind, batt_mult
        self.climb, self.descend, self.dt = climb, descend, dt
        self.log = []           # (vehicle, command) history, useful in tests

    # --- commands ----------------------------------------------------
    def drone_ids(self):
        return list(self.v)

    def arm_and_takeoff(self, vid, alt):
        v = self.v[vid]
        v.armed, v.landed, v.mode = True, False, "GUIDED"
        v.target_alt, v.target = alt, (v.x, v.y)
        self.log.append((vid, "takeoff"))

    def goto(self, vid, x, y, alt):
        v = self.v[vid]
        if v.mode == "GUIDED":
            v.target, v.target_alt = (x, y), alt

    def rtl(self, vid):
        v = self.v[vid]
        if v.armed:
            v.mode, v.target = "RTL", config.HOME
            self.log.append((vid, "rtl"))

    def land(self, vid):
        v = self.v[vid]
        if v.armed:
            v.mode = "LAND"
            self.log.append((vid, "land"))

    def release_payload(self, vid):
        self.v[vid].releases += 1
        self.log.append((vid, "release"))

    def telemetry(self, vid):
        v = self.v[vid]
        return Telemetry(v.x, v.y, v.alt, v.battery, v.armed, v.mode, v.landed)

    # --- physics -----------------------------------------------------
    def poll(self):
        for v in self.v.values():
            self._step(v, self.dt)

    def _step(self, v, dt):
        if not v.armed:
            return
        drain = config.DRAIN_BASE * self.batt_mult * (1 + 0.75 * self.wind)
        # by flight phase, like brain/energy.py (power relative to cruise)
        pp = config.PHASE_POWER
        if v.mode == "LAND" or v.alt > v.target_alt + 0.2:
            drain *= pp.get("descend", 1.0)
        elif v.alt < v.target_alt - 0.2:
            drain *= pp.get("climb", 1.0)
        elif not v.target or math.hypot(v.target[0] - v.x, v.target[1] - v.y) < 0.5:
            drain *= pp.get("hover", 1.0)
        v.battery -= drain * dt
        if v.battery <= 0:                           # out of power: it falls
            v.battery, v.alt, v.armed, v.landed, v.mode = 0.0, 0.0, False, True, "CRASH"
            return
        if v.mode == "LAND":
            v.alt = max(0.0, v.alt - self.descend * dt)
            if v.alt == 0.0:
                v.armed, v.landed = False, True
            return
        # climb / descend / hold altitude
        if v.alt < v.target_alt:
            v.alt = min(v.target_alt, v.alt + self.climb * dt)
        elif v.alt > v.target_alt:
            v.alt = max(v.target_alt, v.alt - self.descend * dt)
        # only translate once safely off the ground
        if v.target and v.alt > 2.0:
            tx, ty = v.target
            dx, dy = tx - v.x, ty - v.y
            dm = math.hypot(dx, dy)
            step = min(config.SPEED * dt, dm)
            if dm > 1e-6:
                v.x += dx / dm * step
                v.y += dy / dm * step
            if v.mode == "RTL" and dm < 1.0:
                v.mode = "LAND"


class SyntheticSensor:
    """Hidden survivors + a noisy downward sensor, standing in for camera +
    RealPerception. Call signature matches Swarm(perceive=...)."""

    def __init__(self, n=6, seed=0, radius=config.DETECT, min_alt=10.0):
        rng = random.Random(seed)
        self.rng = rng
        self.radius, self.min_alt = radius, min_alt
        self.people = [(rng.uniform(config.WORLD_W * 0.08, config.WORLD_W * 0.92),
                        rng.uniform(config.WORLD_H * 0.06, config.WORLD_H * 0.80))
                       for _ in range(n)]
        self.served = [False] * n

    def __call__(self, world, drone):
        if getattr(drone, "alt", config.ALT_NOMINAL) < self.min_alt:
            return []
        r = self.radius * (1 - 0.42 * world.wind)
        sig = 2.0 + world.wind * 7.0
        out = []
        for i, (px, py) in enumerate(self.people):
            if self.served[i] or math.hypot(drone.x - px, drone.y - py) > r:
                continue
            if self.rng.random() > 0.9:
                continue
            out.append(Fix(px + self.rng.gauss(0, sig), py + self.rng.gauss(0, sig),
                           sig * sig, sig * sig, 0.0, 0.85, drone_id=drone.id,
                           t=round(world.t, 2), evidence=f"{drone.id}/synthetic@t{world.t:.1f}"))
        return out

    def serve_near(self, x, y, within=20.0):
        """A kit landed at (x, y): mark the nearest hidden person served."""
        best, bd = None, within
        for i, (px, py) in enumerate(self.people):
            d = math.hypot(px - x, py - y)
            if not self.served[i] and d < bd:
                best, bd = i, d
        if best is not None:
            self.served[best] = True
        return best is not None
