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
    kit_error: float = None   # m, where the kit landed relative to this person
    obstacle_h: float = 0.0   # m; a tree / roof over the drop spot (sim: SIM_OBSTACLE_FRAC)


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
    # --- v2 -------------------------------------------------------------
    phase: Optional[str] = None           # DROP sub-phase: CONFIRM / RELEASE / VERIFY
    release: Optional[Tuple[float, float]] = None
    confirm_misses: int = 0
    confirm_hits: int = 0
    pending_event: object = None
    perception_ok: bool = True            # camera + detector healthy (coverage counts)
    landing_target: Optional[Tuple[float, float]] = None   # pad slot, or hold point while pad busy
    landing_cleared: bool = True          # traffic manager gave this drone the pad
    landed_at: Optional[Tuple[float, float]] = None
    alt_layer: float = 0.0                # cruise altitude offset (traffic layering)
    role: str = "both"                    # both | scout | deliver
    drain_mult: float = 1.0               # heavier drone (more kits) drains faster
    vx: float = 0.0                       # last commanded ground velocity (traffic CPA)
    vy: float = 0.0

    @property
    def flying(self) -> bool:
        return self.state not in ("DEAD", "LANDED")


def dist(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)


@dataclass
class Decoy:
    """Ground truth: something the detector may mistake for a person
    (tarpaulin, log, mannequin-shaped debris)."""
    id: str
    x: float
    y: float


class World:
    def __init__(self, survivors, drones, wind=0.15, batt_mult=1.0,
                 comms=True, seed=0, decoys=None):
        self.survivors: List[Survivor] = survivors
        self.decoys: List[Decoy] = list(decoys or [])
        self.drones: List[Drone] = drones
        self.kit_drops = []           # (x, y, err_to_nearest_person, person_id)
        self.geofence_breaches = []   # (t, drone_id)
        self.wind = wind              # 0..1
        self.batt_mult = batt_mult
        self.comms = comms
        self.rng = random.Random(seed)
        if config.SIM_OBSTACLE_FRAC > 0:      # own generator: other draws stay as they were
            orng = random.Random(seed * 7919 + 13)
            for s in self.survivors:
                if orng.random() < config.SIM_OBSTACLE_FRAC:
                    s.obstacle_h = round(orng.uniform(5.0, 11.0), 1)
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
        """% battery needed to get home and land right now (climb out if low,
        cruise, landing descent), without the reserve -- see brain/energy.py."""
        from brain import energy
        return energy.home_cost(self, d)

    # --- wind / delivery physics (v2) --------------------------------
    def wind_ms(self):
        """True wind over the ground, m/s (sim truth)."""
        wx, wy = self.wind_vec()
        return wx * config.WIND_REF_MS, wy * config.WIND_REF_MS

    def wind_estimate(self):
        """What the drone believes the wind is (ArduPilot EKF WIND message on
        real hardware). Sim: truth with a little estimation error."""
        wx, wy = self.wind_ms()
        return (wx + self.rng.gauss(0, 0.4), wy + self.rng.gauss(0, 0.4))

    def wind_sigma(self):
        """1-sigma error of wind_estimate(), m/s (sim: a working EKF estimate)."""
        return config.WIND_EST_SIGMA

    def surface_alt(self, d: Drone):
        """Height of the surface under the drone relative to home, from a
        downward rangefinder; None = no reading (assume home level)."""
        return None

    def descent_blocked(self, d: Drone):
        """Height above the surface below which the drone cannot descend at its
        release point (sim: a tree / roof over the survivor's drop spot), or None."""
        rel = getattr(d, "release", None)
        if rel is None:
            return None
        h = getattr(d, "release_h", config.RELEASE_ALT)
        for s in self.survivors:
            if s.obstacle_h > 0 and dist(rel[0], rel[1], s.x, s.y) <= 6.0:
                floor = s.obstacle_h + config.RELEASE_CLEARANCE
                if h < floor - 0.01:
                    return floor
        return None

    def confirm_look(self, d: Drone, track, served=()):
        """Low-altitude confirm look over a track. Returns (present, (x, y)|None).

        Sim: a real person within the confirm footprint is seen with
        CONFIRM_PROB and located to CONFIRM_SIGMA; a decoy-only track is
        rejected with DECOY_REJECT_PROB. `served` are kit points already on
        the ground: at 15 m the camera sees every person in the frame and the
        kit lying next to someone, so it locks onto the person WITHOUT a kit
        (two people a few metres apart are two survivors, not one)."""
        best, bd = None, 9.0
        for s in self.survivors:
            if any(dist(s.x, s.y, kx, ky) <= 2.5 for kx, ky in served):
                continue
            dd = dist(d.x, d.y, s.x, s.y)
            if dd < bd:
                bd, best = dd, s
        if best is not None and self.rng.random() < config.CONFIRM_PROB:
            g = config.CONFIRM_SIGMA
            return True, (best.x + self.rng.gauss(0, g), best.y + self.rng.gauss(0, g))
        if best is None and getattr(track, "is_decoy", False):
            if self.rng.random() > config.DECOY_REJECT_PROB:
                return True, None              # fooled: trusts the fused fix
        return False, None

    def kit_impact(self, d: Drone, release_xy):
        """Where the kit actually lands: release-point hold error + true drift."""
        from brain.drop_model import fall
        j = config.RELEASE_JITTER
        rx = d.x + self.rng.gauss(0, j)
        ry = d.y + self.rng.gauss(0, j)
        gust = 1.0 + self.rng.gauss(0, 0.15)
        wx, wy = self.wind_ms()
        h = getattr(d, "release_h", None) or config.RELEASE_ALT
        dx, dy, _ = fall(h, wind=(wx * gust, wy * gust))
        return rx + dx, ry + dy

    def kit_landed(self, impact, track=None):
        """Book a landed kit against ground truth (scoring). Returns the error
        to the nearest person in metres (None if nobody within 10 m)."""
        best, bd = None, 10.0
        for s in self.survivors:
            dd = dist(impact[0], impact[1], s.x, s.y)
            if dd < bd:
                bd, best = dd, s
        err = round(bd, 2) if best else None
        self.kit_drops.append((round(impact[0], 2), round(impact[1], 2), err,
                               best.id if best else None))
        if best is not None and bd <= 3.0 and not best.served:
            best.served = True
            best.kit_error = err
        return err

    def observe_kit(self, d: Drone, impact):
        """Camera looks for the kit on the ground (None = not seen)."""
        if impact is None or self.rng.random() > config.VERIFY_SEEN_PROB:
            return None
        return (impact[0] + self.rng.gauss(0, 0.3), impact[1] + self.rng.gauss(0, 0.3))

    # --- kinematics --------------------------------------------------
    def move_toward(self, d: Drone, tx, ty, dt) -> bool:
        """Advance the drone toward (tx,ty); apply residual wind drift.
        Returns True once it has effectively arrived."""
        dx, dy = tx - d.x, ty - d.y
        dm = math.hypot(dx, dy) or 1.0
        d.hx, d.hy = dx / dm, dy / dm
        step = min(config.SPEED * dt, dm)
        d.vx, d.vy = d.hx * step / dt, d.hy * step / dt
        d.x += d.hx * step
        d.y += d.hy * step
        # residual wind drift: what the position controller has not cancelled
        # yet. It builds with the wind and decays with time constant DRIFT_TAU
        # (ArduPilot's position loop), so it never grows without bound when the
        # drone flies a long leg with a crosswind.
        wx, wy = self.wind_vec()
        ex, ey = getattr(d, "drift_e", (0.0, 0.0))
        k = math.exp(-dt / DRIFT_TAU)
        nx, ny = (ex + wx * dt * 6.0) * k, (ey + wy * dt * 6.0) * k
        d.drift_e = (nx, ny)
        d.x = _clamp(d.x + nx - ex, 2.0, config.WORLD_W - 2.0)
        d.y = _clamp(d.y + ny - ey, 2.0, config.WORLD_H - 2.0)
        d.trail.append((d.x, d.y))
        if len(d.trail) > 60:
            d.trail.pop(0)
        return dm <= config.SPEED * dt + 0.4


DRIFT_TAU = 3.0   # s; residual-drift decay of the position controller


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v
