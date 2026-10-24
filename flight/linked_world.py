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


class LinkedWorld(World):
    def __init__(self, fc, alt=config.ALT_NOMINAL, wind=0.15, batt_mult=1.0,
                 comms=True, seed=0, arrive_tol=3.0):
        drones = [Drone(id=did, name=f"Drone {did[1:]}", x=0.0, y=0.0)
                  for did in fc.drone_ids()]
        super().__init__([], drones, wind=wind, batt_mult=batt_mult,
                         comms=comms, seed=seed)
        self.truth_known = False          # no ground truth on a real mission
        self.fc, self.alt, self.arrive_tol = fc, alt, arrive_tol
        self._sent = {}
        self.sync()

    def sync(self):
        for d in self.drones:
            tel = self.fc.telemetry(d.id)
            d.x, d.y, d.alt = tel.x, tel.y, tel.alt
            d.battery = tel.battery

    def move_toward(self, d, tx, ty, dt):
        last = self._sent.get(d.id)
        if last is None or dist(last[0], last[1], tx, ty) > 0.5:
            self.fc.goto(d.id, tx, ty, self.alt)
            self._sent[d.id] = (tx, ty)
        dx, dy = tx - d.x, ty - d.y
        dm = math.hypot(dx, dy) or 1.0
        d.hx, d.hy = dx / dm, dy / dm
        d.trail.append((d.x, d.y))
        if len(d.trail) > 60:
            d.trail.pop(0)
        return dm <= self.arrive_tol
