"""The world of truth: arena, survivors (ground truth), drones (physical
state), wind and battery physics. The brain never reads survivor ground
truth directly -- only perception does. Everything else works off the
brain's own belief (the registry).
"""

import math
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import config

# Constant wind heading (toward the south-east); magnitude comes from settings.
WIND_DIR = (0.82, 0.57)


@dataclass
class Survivor:
    """Ground truth. `served` flips true once a kit lands nearby."""
    id: str
    x: float
    y: float
    is_dummy: bool = False
    served: bool = False


@dataclass
class Drone:
    """Physical state of one airframe. `state` is owned by the executor."""
    id: str
    name: str
    x: float
    y: float
    hx: float = 0.0
    hy: float = -1.0
    battery: float = 100.0
    kits: int = config.KITS_EACH
    state: str = "SWEEP"          # SWEEP DELIVER DROP RTH LANDED DEAD
    target: Optional[Tuple[float, float]] = None
    assigned: Optional[str] = None  # registry track id
    dwell: float = 0.0
    act: str = "Arming"
    band: Tuple[float, float] = (0.0, 1.0)
    trail: List[Tuple[float, float]] = field(default_factory=list)
    queue: List[str] = field(default_factory=list)   # track ids to deliver (Phase 3)
    route: List[Tuple[float, float]] = field(default_factory=list)  # sweep waypoints
    route_i: int = 0
    failsafe: str = None      # active failsafe label, if any (Phase 4)

    @property
    def flying(self) -> bool:
        return self.state not in ("DEAD", "LANDED")


def dist(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)


class World:
    def __init__(self, survivors, drones, wind=0.15, batt_mult=1.0,
                 comms=True, seed=0):
        self.survivors: List[Survivor] = survivors
        self.drones: List[Drone] = drones
        self.wind = wind              # 0..1
        self.batt_mult = batt_mult
        self.comms = comms
        self.rng = random.Random(seed)
        self.t = 0.0
        self.events = []          # (time, kind, message)

    def _log(self, kind, msg):
        self.events.append((self.t, kind, msg))

    # --- conditions --------------------------------------------------
    def drain_rate(self):
        """Battery %/s while flying: worse in wind, scaled by settings."""
        return config.DRAIN_BASE * self.batt_mult * (1.0 + 0.75 * self.wind)

    def detect_radius(self):
        """Sensing shrinks as weather worsens."""
        return config.DETECT * (1.0 - 0.42 * self.wind)

    def wind_vec(self):
        return (WIND_DIR[0] * self.wind, WIND_DIR[1] * self.wind)

    def dist_home(self, d: Drone):
        return dist(d.x, d.y, config.HOME[0], config.HOME[1])

    def battery_to_home(self, d: Drone):
        """% battery needed to fly straight home right now."""
        return (self.dist_home(d) / config.SPEED) * self.drain_rate()

    # --- kinematics --------------------------------------------------
    def move_toward(self, d: Drone, tx, ty, dt) -> bool:
        """Advance the drone toward (tx,ty); apply residual wind drift.
        Returns True once it has effectively arrived."""
        dx, dy = tx - d.x, ty - d.y
        dm = math.hypot(dx, dy) or 1.0
        d.hx, d.hy = dx / dm, dy / dm
        step = min(config.SPEED * dt, dm)
        d.x += d.hx * step
        d.y += d.hy * step
        wx, wy = self.wind_vec()
        d.x = _clamp(d.x + wx * dt * 6.0, 2.0, config.WORLD_W - 2.0)
        d.y = _clamp(d.y + wy * dt * 6.0, 2.0, config.WORLD_H - 2.0)
        d.trail.append((d.x, d.y))
        if len(d.trail) > 60:
            d.trail.pop(0)
        return dm <= config.SPEED * dt + 0.4


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v
