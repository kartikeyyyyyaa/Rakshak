"""Mission executor -- per-drone behaviour (Phase 3 with delivery queues).

States: SWEEP -> DELIVER -> DROP -> (next queued, or back to SWEEP), plus
RTH -> LANDED and DEAD. The executor follows the planned serpentine route
while sweeping and works through its delivery queue in route order. It only
ever *requests* motion; the safety supervisor has already had its say this
step, and a learned policy (Phase 5) may *advise* a revisit but never
commands. Authority stays below, in safety and the flight controller.
"""

import config
from sim.world import dist
from brain.coverage import CELL


def step(drone, world, registry, coverage, dt, policy=None):
    if drone.state in ("DEAD", "LANDED"):
        return
    drone.battery -= world.drain_rate() * dt

    if drone.state == "SWEEP":
        _sweep(drone, world, registry, coverage, dt, policy)
    elif drone.state == "DELIVER":
        _deliver(drone, world, registry, coverage, dt)
    elif drone.state == "DROP":
        _drop(drone, world, registry, dt)
    elif drone.state == "RTH":
        _return(drone, world, dt)

    if drone.flying:
        coverage.mark(drone.x, drone.y, world.detect_radius(), who=drone.id)


def _sweep(drone, world, registry, coverage, dt, policy):
    # a queued delivery preempts sweeping
    if drone.queue:
        drone.state = "DELIVER"
        return
    # optional advisory: a learned/rule policy may send us to revisit a
    # fuzzy track before we keep sweeping (never overrides safety)
    if policy is not None:
        hint = policy.suggest(drone, world, registry, coverage)
        if hint is not None:
            world.move_toward(drone, hint[0], hint[1], dt)
            drone.act = "Revisiting for a better fix"
            return
    wp = coverage.next_waypoint(drone)
    if wp is None:
        wp = coverage.nearest_unswept(drone)
    if wp is None:
        if any(t.confirmed and not t.delivered for t in registry.tracks):
            drone.act = "Standing by for tasking"
        else:
            drone.state = "RTH"
            drone.act = "Search complete -- returning"
        return
    world.move_toward(drone, wp[0], wp[1], dt)
    drone.act = f"Sweeping sector {_band_name(drone)}"


def _deliver(drone, world, registry, coverage, dt):
    _prune_queue(drone, registry)
    if not drone.queue:
        drone.state = "SWEEP"
        return
    t = registry.get(drone.queue[0])
    if t is None or t.delivered:
        drone.queue.pop(0)
        return
    drone.act = f"Delivering to {t.id} (+{len(drone.queue)-1} queued)"
    coverage.mark(drone.x, drone.y, world.detect_radius(), who=drone.id)
    if world.move_toward(drone, t.x, t.y, dt):
        drone.state = "DROP"
        drone.dwell = config.DROP_DWELL


def _drop(drone, world, registry, dt):
    drone.act = "Releasing payload"
    drone.dwell -= dt
    if drone.dwell <= 0:
        if drone.queue:
            t = registry.get(drone.queue[0])
            if t and not t.delivered:
                t.delivered = True
                t.assigned = None
                drone.kits -= 1
                _mark_served(world, t)
                world._log("rescue", f"{t.id} rescued by {drone.id} "
                                     f"({drone.kits} kits left)")
            if drone.queue:
                drone.queue.pop(0)
        drone.state = "DELIVER" if drone.queue else "SWEEP"


def _return(drone, world, dt):
    drone.act = drone.failsafe or "Returning to pad"
    if world.move_toward(drone, config.HOME[0], config.HOME[1], dt):
        drone.state = "LANDED"
        drone.act = "Landed safely"
        world._log("land", f"{drone.id} landed")


def _prune_queue(drone, registry):
    drone.queue = [tid for tid in drone.queue
                   if (registry.get(tid) and not registry.get(tid).delivered)]


def _mark_served(world, track):
    best, bd = None, 1e18
    for s in world.survivors:
        if s.served:
            continue
        d = dist(track.x, track.y, s.x, s.y)
        if d < bd:
            bd, best = d, s
    if best and bd < 20.0:
        best.served = True


def _band_name(drone):
    idx = round(drone.band[0] * 3)
    return ["A", "B", "C", "B"][max(0, min(3, idx))]
