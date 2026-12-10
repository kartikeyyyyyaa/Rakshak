"""The six required failsafes, as demonstrable behaviours (Phase 4).

NIDAR requires six failsafes, each of which a judge can ask you to trigger.
This module names all six and implements the mission-level ones; the two
per-drone ones live in safety.py (which this catalog points to). Each is a
deterministic rule with a visible response, and `trigger()` lets the
--failsafe-test harness fire each on cue.

    1. RTH / return-to-home ....... safety.py (battery, geofence, recall)
    2. Low battery ................ safety.py
    3. Loss of C2 link ............ here: continue on mesh, latch after timeout
    4. Geofence breach ............ safety.py
    5. Mission abort .............. here: operator command, all land now
    6. Emergency recall ........... here: operator command, all return home
  (+ separation: drones kept apart -- a practical seventh)
"""

import config
from brain.traffic import is_low
from sim.world import dist

CATALOG = [
    ("RTH", "Return-to-home on demand or end of task"),
    ("LOW_BATTERY", "Auto-return when battery can't spare the trip home"),
    ("LINK_LOSS", "Ground link lost -> keep coordinating on the drone mesh"),
    ("GEOFENCE", "Stray outside the arena -> steer back / return"),
    ("ABORT", "Operator abort -> every drone lands immediately"),
    ("RECALL", "Operator recall -> every drone returns to the pad"),
    ("SEPARATION", "Drones held apart by a minimum distance"),
]


class FailsafeMonitor:
    """Mission-level failsafes. Per-drone ones are enforced in safety.py."""

    def __init__(self):
        self._link_lost_since = None
        self.link_latched = False
        self.aborted = False
        self.recalled = False

    # --- operator commands (the two red buttons) --------------------
    def abort(self, world):
        self.aborted = True
        for d in world.drones:
            if d.state not in ("DEAD",):
                d.queue = []
                d.assigned = None
                d.state = "RTH"
                d.failsafe = "ABORT: landing now"
        world._log("failsafe", "OPERATOR ABORT -- all drones returning to land")

    def recall(self, world):
        self.recalled = True
        for d in world.drones:
            if d.flying:
                d.queue = []
                d.assigned = None
                d.state = "RTH"
                d.failsafe = "RECALL: returning"
        world._log("failsafe", "OPERATOR RECALL -- all drones returning")

    # --- per-step monitor -------------------------------------------
    def step(self, world):
        self._link(world)
        self._separation(world)
        self._mission_clock(world)

    def _link(self, world):
        if world.comms:
            if self.link_latched:
                world._log("failsafe", "C2 link restored")
            self._link_lost_since = None
            self.link_latched = False
            return
        if self._link_lost_since is None:
            self._link_lost_since = world.t
        elif (not self.link_latched
              and world.t - self._link_lost_since >= config.LINK_TIMEOUT):
            self.link_latched = True
            # by design the swarm keeps going on its own mesh -- that is the
            # failsafe response we want to demonstrate, not a mission abort
            world._log("failsafe",
                       "C2 LINK LOST -- swarm continuing autonomously on mesh")

    def _separation(self, world):
        alive = [d for d in world.drones if d.flying]
        for i in range(len(alive)):
            for j in range(i + 1, len(alive)):
                a, b = alive[i], alive[j]
                if is_low(a) != is_low(b):
                    continue        # one is low over a survivor: vertically separated
                if dist(a.x, a.y, b.x, b.y) < config.SEPARATION_MIN:
                    # nudge the higher-id drone away from the other
                    lo, hi = (a, b) if a.id < b.id else (b, a)
                    ux = hi.x - lo.x or 0.1
                    uy = hi.y - lo.y or 0.1
                    n = (ux * ux + uy * uy) ** 0.5
                    # never nudge a drone through the geofence
                    m = config.GEOFENCE_MARGIN + 1.0
                    hi.x = min(max(hi.x + (ux / n) * 1.5, m), config.WORLD_W - m)
                    hi.y = min(max(hi.y + (uy / n) * 1.5, m), config.WORLD_H - m)

    def _mission_clock(self, world):
        if not self.recalled and world.t >= config.MISSION_SOFT_LIMIT:
            world._log("failsafe",
                       "MISSION CLOCK -- soft limit reached, recalling")
            self.recall(world)


def trigger(monitor, world, name):
    """Fire one failsafe on cue for the --failsafe-test demo."""
    name = name.upper()
    if name == "ABORT":
        monitor.abort(world)
    elif name == "RECALL":
        monitor.recall(world)
    elif name == "LINK_LOSS":
        world.comms = False
    elif name == "LOW_BATTERY":
        # drain a still-searching drone just below its reserve so the
        # safety supervisor trips it into return-to-home next step
        target = next((d for d in world.drones if d.state == "SWEEP"), None)
        target = target or next((d for d in world.drones if d.flying), None)
        if target:
            from brain import energy
            target.battery = energy.need_home(world, target) - 1
    elif name == "GEOFENCE":
        for d in world.drones:            # shove a drone toward the edge
            if d.flying:
                d.x = config.GEOFENCE_MARGIN - 1
                break
    else:
        world._log("failsafe", f"(no direct trigger for {name})")
