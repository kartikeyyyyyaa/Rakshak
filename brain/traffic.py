"""Multi-drone traffic manager: conflict prediction, right-of-way, pad slots.

Area partitioning is not collision avoidance. Two drones in separate search
bands can still meet while transiting to the same survivor, crossing to a
delivery, or coming home to one 12 ft x 12 ft pad. This layer runs on every
drone (deterministic, so every copy reaches the same answer from the same
mesh state) and does three things each tick:

1. Predict conflicts -- closest point of approach (CPA) for every pair from
   position + velocity (shared in heartbeats) over CPA_HORIZON seconds.
   A pair whose predicted miss distance is below SEP_PLAN is a conflict.
2. Resolve deterministically -- a fixed right-of-way order decides who
   yields: emergency/low-battery return > dropping > delivering > searching
   > normal return; ties go to the lower drone id. The yielding drone HOLDs
   (hovers) if that clears the conflict, or SIDESTEPs perpendicular to the
   other drone's track if the other is heading straight at it.
3. Sequence the pad -- each drone owns a landing slot inside the pad (so the
   fleet fits the 12 ft square), and only one drone at a time may be inside
   PAD_APPROACH_R of the pad. Others wait on a holding ring.

Plus vertical layering: each drone cruises on its own altitude layer
(ALT_LAYER_STEP apart, kept within the detector's trained +-6 m band).

This is the planning layer. The flight controller's own avoidance
(ArduPilot ADSB/peer avoidance, fences) stays enabled underneath, and the
mission-level SEPARATION failsafe remains the last resort.
"""

import math

import config

ACTIVE = ("SWEEP", "DELIVER", "DROP", "RTH")


def is_low(d):
    """Down at confirm/release height: in DROP, or not yet climbed back out of it
    (a drone only climbs to cruise when nobody is passing overhead)."""
    return d.state == "DROP" or getattr(d, "low", False)


def _waits_for(o, d, t=None, fresh=1.0):
    w = getattr(o, "waiting_on", None)
    return w is not None and w[0] == d.id and (t is None or t - w[1] <= fresh)


def update_low(drones, t=None):
    """After each tick: DROP makes a drone low; it climbs back (low cleared) only
    when no drone at cruise height is within SEP_PLAN horizontally."""
    for d in drones:
        if (d.state == "DROP" or getattr(d, "low_hop", False)
                or getattr(d, "climb_left", 0) > 0):
            d.low = True
        elif getattr(d, "low", False):
            if not d.flying:
                d.low = False
                continue
            # a drone waiting for THIS one to climb away does not hold it down
            # (same rule as executor._traffic_above; otherwise both wait forever)
            busy = any(o is not d and o.flying and not is_low(o)
                       and not _waits_for(o, d, t)
                       and math.hypot(o.x - d.x, o.y - d.y) < config.SEP_PLAN for o in drones)
            if not busy:
                d.low = False


def cpa(ax, ay, avx, avy, bx, by, bvx, bvy, horizon=config.CPA_HORIZON):
    """Closest point of approach. Returns (t_cpa, d_cpa) with t clamped to
    [0, horizon]."""
    rx, ry = bx - ax, by - ay
    vx, vy = bvx - avx, bvy - avy
    vv = vx * vx + vy * vy
    t = 0.0 if vv < 1e-9 else max(0.0, min(horizon, -(rx * vx + ry * vy) / vv))
    dx, dy = rx + vx * t, ry + vy * t
    return t, math.hypot(dx, dy)


def priority(d):
    """Lower number = more right of way."""
    if d.state == "RTH" and getattr(d, "landing_cleared", True) and d.landing_target:
        return 0                     # cleared to land: owns the pad corridor
    if d.state == "RTH" and d.failsafe:
        return 1
    if d.state == "RTH" and not getattr(d, "landing_cleared", True):
        return 6                     # waiting for the pad: everyone else goes first
    return {"DROP": 2, "DELIVER": 3, "SWEEP": 4, "RTH": 5}.get(d.state, 7)


def pad_slots(n, pad=None, home=None):
    """Landing slot per drone, inside the pad square with a 0.6 m border."""
    pad = config.PAD_SIZE_M if pad is None else pad
    home = config.HOME if home is None else home
    half = pad / 2 - 0.6
    if n <= 1:
        return [home]
    if n == 2:
        offs = [(-half, 0.0), (half, 0.0)]
    elif n == 3:
        offs = [(-half, half), (half, half), (0.0, -half)]
    else:
        offs = [(-half, -half), (half, -half), (-half, half), (half, half)]
        offs += [(0.0, 0.0)] * max(0, n - 4)
    return [(home[0] + ox, home[1] + oy) for ox, oy in offs[:n]]


class TrafficManager:
    def __init__(self, drones):
        ids = [d.id for d in drones]
        n = len(ids)
        self.slots = dict(zip(ids, pad_slots(n)))
        mid = (n - 1) / 2.0
        for k, d in enumerate(drones):
            d.alt_layer = round((k - mid) * config.ALT_LAYER_STEP, 2)
        self.pad_owner = None
        self.conflicts = 0          # conflicts predicted (for the report)
        self.resolutions = []       # (t, yielder, other, action, d_cpa)
        self.min_sep = float("inf") # closest actual pair distance seen
        self.min_sep_away = float("inf")  # same, with both drones away from the pad
                                          # (the pad itself is sequenced by slots)

    # --- per tick ------------------------------------------------------
    def step(self, world, lost=()):
        """Return {drone_id: ("HOLD", None) | ("SIDESTEP", (x, y))}."""
        flying = [d for d in world.drones if d.state in ACTIVE]
        orders = {}
        for i in range(len(flying)):
            for j in range(i + 1, len(flying)):
                a, b = flying[i], flying[j]
                if is_low(a) != is_low(b):
                    # one is down at the confirm/release height (<= CONFIRM_ALT), the
                    # other at cruise (~SCOUT_ALT): >= 20 m vertical separation
                    continue
                sep = math.hypot(a.x - b.x, a.y - b.y)
                self.min_sep = min(self.min_sep, sep)
                hx, hy = config.HOME
                if min(math.hypot(a.x - hx, a.y - hy), math.hypot(b.x - hx, b.y - hy)) > config.PAD_APPROACH_R:
                    self.min_sep_away = min(self.min_sep_away, sep)
                # both low over survivors at the same time is handled by priority too
                t, dmin = cpa(a.x, a.y, a.vx, a.vy, b.x, b.y, b.vx, b.vy)
                if dmin >= config.SEP_PLAN:
                    continue
                # a silent peer is never assumed to be stationary: keep yielding to it
                first, second = sorted((a, b), key=lambda d: (priority(d), d.id))
                if b.id in lost:
                    first, second = b, a
                elif a.id in lost:
                    first, second = a, b
                self.conflicts += 1
                action = self._resolve(second, first)
                if second.id not in orders or orders[second.id][0] == "HOLD":
                    orders[second.id] = action
                    self.resolutions.append((round(world.t, 1), second.id, first.id,
                                             action[0], round(dmin, 1)))
        self._pad(world)
        return orders

    def _resolve(self, me, other):
        """HOLD if hovering keeps us clear of the other's track, else SIDESTEP."""
        _, d_if_hold = cpa(me.x, me.y, 0.0, 0.0, other.x, other.y, other.vx, other.vy)
        if d_if_hold >= config.SEP_PLAN * 0.6 or me.state == "DROP":
            return ("HOLD", None)
        sp = math.hypot(other.vx, other.vy) or 1.0
        nx, ny = -other.vy / sp, other.vx / sp            # left of the other's track
        side = 1.0 if (me.x - other.x) * nx + (me.y - other.y) * ny >= 0 else -1.0
        step = config.SEP_PLAN
        tx = min(max(me.x + side * nx * step, 5.0), config.WORLD_W - 5.0)
        ty = min(max(me.y + side * ny * step, 5.0), config.WORLD_H - 5.0)
        return ("SIDESTEP", (tx, ty))

    def _pad(self, world):
        """One drone inside the approach radius at a time; others hold on a ring."""
        hx, hy = config.HOME
        if self.pad_owner:
            owner = next((d for d in world.drones if d.id == self.pad_owner), None)
            if owner is None or owner.state in ("LANDED", "DEAD") or owner.state != "RTH":
                self.pad_owner = None
        returning = [d for d in world.drones if d.state == "RTH"]
        if self.pad_owner is None and returning:
            # lowest battery margin first (emergencies), then whoever is closest
            def key(d):
                # lowest battery margin lands first: every drone's battery plan
                # (brain/energy.pad_wait_s) assumes this order
                from brain import energy
                return (round(energy._margin(world, d), 1), math.hypot(d.x - hx, d.y - hy))
            self.pad_owner = min(returning, key=key).id
        n = len(world.drones)
        for k, d in enumerate(world.drones):
            if d.state != "RTH":
                d.landing_target = None
                d.landing_cleared = True
                continue
            if d.id == self.pad_owner:
                d.landing_target = self.slots.get(d.id, config.HOME)
                d.landing_cleared = True
                continue
            # wait at a fixed point of a ring on the arena side of the pad (one
            # angle per drone, clear of the approach), never outside the fence
            theta = math.radians((k - (n - 1) / 2.0) * 50.0)
            m = config.GEOFENCE_MARGIN + config.GEOFENCE_PLAN_MARGIN
            tx = hx + config.HOLD_RING_R * math.sin(theta)
            ty = hy - config.HOLD_RING_R * math.cos(theta)
            d.landing_target = (min(max(tx, m), config.WORLD_W - m),
                                min(max(ty, m), config.WORLD_H - m))
            d.landing_cleared = False
            # out of battery while waiting: emergency landing where it is
            # (-10 points outside the zone beats -50 for a crash)
            if d.battery < world.battery_to_home(d) + 2.0:
                d.landing_target = (d.x, d.y)
                d.landing_cleared = True
                if not (d.failsafe or "").startswith("EMERGENCY LAND"):
                    world._log("safety", f"{d.id} emergency landing outside the pad")
                d.failsafe = "EMERGENCY LAND: pad busy, battery critical"

    def summary(self):
        return {"conflicts_predicted": self.conflicts,
                "resolutions": len(self.resolutions),
                "min_separation_m": None if self.min_sep == float("inf")
                else round(self.min_sep, 1),
                "min_separation_away_from_pad_m": None if self.min_sep_away == float("inf")
                else round(self.min_sep_away, 1)}
