"""Battery planning by flight phase.

Every battery decision in the brain goes through here: what one tick of
flying costs, what a delivery costs, what getting home costs, and how much
must be left over. Before 10 Dec the brain charged the same %/s for
everything and kept a flat 9 % reserve.

Phase model
  A multirotor's power depends on what it is doing. DRAIN_BASE is the drain
  in level cruise at SPEED; PHASE_POWER scales it for the other phases. The
  default ratios are the median of our three ArduPilot SITL flight logs
  (evidence/flight_log_sitl_2026-12-09: cruise 30.9 A, hover 28.8 A, climb
  31.9 A, descend 27.6 A). `python -m fieldtest.flight_log <log>.BIN` prints
  the real drone's ratios to paste into config.py or flight_profile.json.

Delivery
  One delivery = descend to the confirm height, look, descend to the release
  height, release, watch the kit, climb back. The time of each leg comes from
  config (DESCEND_TO_CONFIRM_S ... CLIMB_AFTER_DROP_S, measured from logs), so
  the auction no longer treats a delivery as free once the drone is there.

Return and reserve (distance-based)
  Getting home = climb out (if low) + cruise home + the landing descent.
  Required battery = that x (1 + RETURN_MARGIN) + RESERVE, where RESERVE is
  what must still be in the pack on the pad. Close to home the drone keeps
  working longer; far away it turns back earlier. (Same idea as the
  distance/altitude battery failsafe discussed in the ArduPilot community.)
"""

import math

import config

PHASES = ("cruise", "hover", "climb", "descend")


def _pf(phase):
    return config.PHASE_POWER.get(phase, 1.0) / config.PHASE_POWER.get("cruise", 1.0)


def rate(world, drone, phase="cruise"):
    """Battery %/s for this drone in this phase right now (wind, load included)."""
    return world.drain_rate() * getattr(drone, "drain_mult", 1.0) * _pf(phase)


def cruise_cost(world, drone, metres):
    return metres / config.SPEED * rate(world, drone, "cruise")


def climb_out_s(drone):
    """Seconds to climb back to cruise height from where the drone is now
    (0 at cruise height)."""
    if drone.state == "DROP" or getattr(drone, "low", False) or getattr(drone, "low_hop", False):
        ph = getattr(drone, "phase", None)
        if drone.state == "DROP" and ph == "CONFIRM":
            return config.CLIMB_AFTER_DROP_S * _frac(config.CONFIRM_ALT)
        if getattr(drone, "low_hop", False):
            return config.CLIMB_AFTER_DROP_S * _frac(config.CONFIRM_ALT)
        return config.CLIMB_AFTER_DROP_S
    return 0.0


def _frac(from_alt):
    """Share of the release->cruise climb still left from `from_alt`."""
    full = max(1.0, config.SCOUT_ALT - config.RELEASE_ALT)
    return max(0.0, min(1.0, (config.SCOUT_ALT - from_alt) / full))


def drop_cost(world, drone):
    """Battery % for the vertical part of one delivery (once over the survivor)."""
    r = lambda p: rate(world, drone, p)   # noqa: E731
    return (config.DESCEND_TO_CONFIRM_S * r("descend")
            + config.CONFIRM_DWELL * r("hover")
            + config.DESCEND_TO_RELEASE_S * r("descend")
            + config.VERIFY_DWELL * r("hover")
            + config.CLIMB_AFTER_DROP_S * r("climb"))


def drop_left(world, drone):
    """Battery % still to spend on the delivery the drone is in the middle of
    (DROP), or a whole delivery if it has not started yet."""
    if drone.state != "DROP":
        return drop_cost(world, drone)
    r = lambda p: rate(world, drone, p)   # noqa: E731
    ph, dwell = getattr(drone, "phase", None), max(0.0, getattr(drone, "dwell", 0.0))
    climb_s = getattr(drone, "climb_s", config.CLIMB_AFTER_DROP_S)
    tail = config.VERIFY_DWELL * r("hover") + climb_s * r("climb")
    if ph == "VERIFY":
        return min(dwell, climb_s) * r("climb") + max(0.0, dwell - climb_s) * r("hover")
    if ph == "RELEASE":
        return config.DESCEND_TO_RELEASE_S * r("descend") + tail
    look = min(dwell, config.CONFIRM_DWELL)
    return (max(0.0, dwell - look) * r("descend") + look * r("hover")
            + config.DESCEND_TO_RELEASE_S * r("descend") + tail)


def home_cost(world, drone, frm=None):
    """Battery % to get home from `frm` (default: where the drone is): climb
    out if low, cruise to the pad, land."""
    x, y = frm if frm is not None else (drone.x, drone.y)
    metres = math.hypot(x - config.HOME[0], y - config.HOME[1])
    climb = climb_out_s(drone) if frm is None else 0.0
    return (climb * rate(world, drone, "climb") + cruise_cost(world, drone, metres)
            + config.LAND_S * rate(world, drone, "descend"))


def with_reserve(cost):
    """Battery % that must be in the pack to spend `cost` and still land with RESERVE."""
    return cost * (1.0 + config.RETURN_MARGIN) + config.RESERVE


def pad_turn_s():
    """How long one drone occupies the pad: approach from its hold point and the
    full landing. (A drone that waited has pre-descended and lands faster; the
    first one in usually has not, so planning does not count on it.)"""
    return config.HOLD_RING_R / config.SPEED + config.LAND_S


def _margin(world, d):
    return d.battery - with_reserve(home_cost(world, d))


def pad_wait_s(world, drone):
    """Hover time to expect at the pad. The pad goes to the drone with the
    lowest battery margin first (brain/traffic.py), so this drone waits one
    turn for every other flying drone with a smaller margin, plus one for a
    drone already landing."""
    mine = _margin(world, drone)
    n = 0
    for o in world.drones:
        if o is drone or not o.flying:
            continue
        if _margin(world, o) < mine or (o.state == "RTH" and getattr(o, "landing_cleared", False)
                                        and getattr(o, "landing_target", None) is not None):
            n += 1
    return n * pad_turn_s()


def need_home(world, drone):
    """Below this battery % the drone must head home now (trip home, the
    expected wait for the pad, margin and reserve)."""
    return with_reserve(home_cost(world, drone)
                        + pad_wait_s(world, drone) * rate(world, drone, "hover"))


def finish_and_home(world, drone, task_xy):
    """Battery % needed to finish the delivery in hand at task_xy, then get home
    with margin, pad wait and reserve (the drone climbs out after the drop, so
    no extra climb-out is counted on top)."""
    leg = cruise_cost(world, drone, math.hypot(task_xy[0] - drone.x, task_xy[1] - drone.y))
    home = home_cost(world, drone, frm=task_xy) + pad_wait_s(world, drone) * rate(world, drone, "hover")
    return leg + drop_left(world, drone) + with_reserve(home)


def route_cost(world, drone, points, start=None):
    """Battery % that must be in the pack to fly to every point in order,
    deliver at each, then get home: the work itself, plus the trip home from
    the last point with its margin, the expected pad wait and the reserve.
    Includes climbing out first if the drone is low now."""
    px, py = start if start is not None else (drone.x, drone.y)
    cost = climb_out_s(drone) * rate(world, drone, "climb") if start is None else 0.0
    for qx, qy in points:
        cost += cruise_cost(world, drone, math.hypot(qx - px, qy - py)) + drop_cost(world, drone)
        px, py = qx, qy
    home = home_cost(world, drone, frm=(px, py)) + pad_wait_s(world, drone) * rate(world, drone, "hover")
    return cost + with_reserve(home)


def phase_now(drone, moved):
    """Flight phase of this tick, from what the executor did."""
    if drone.state == "DROP":
        ph = getattr(drone, "phase", None)
        if ph == "CONFIRM" and not moved and drone.dwell > config.CONFIRM_DWELL:
            return "descend"
        if ph == "RELEASE" and (getattr(drone, "descend_left", None) or 0) > 0:
            return "descend"
        if ph == "VERIFY" and 0 < drone.dwell <= getattr(drone, "climb_s", config.CLIMB_AFTER_DROP_S):
            return "climb"
    if getattr(drone, "climb_left", 0) > 0:
        return "climb"
    if drone.state == "RTH" and ((getattr(drone, "land_left", None) or 0) > 0
                                 or getattr(drone, "prelanding", False)):
        return "descend"
    return "cruise" if moved else "hover"
