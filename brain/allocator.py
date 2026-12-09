"""Task allocator -- a greedy auction with per-drone delivery queues (Phase 3).

Phase 0 assigned one survivor to one drone at a time. Phase 3 runs a global
greedy auction: every confirmed, undelivered, unassigned survivor is offered
to whichever drone can serve it cheapest, where cost = distance from that
drone's current route end plus the energy to still get home. A drone can hold
a small queue, and its queue is ordered nearest-neighbour so it flies a
sensible delivery route instead of criss-crossing. Delivery runs while other
drones keep sweeping (pipelined). Freed tasks (a lost drone) are re-auctioned
on the next call.

Still greedy, not optimal -- but re-planned every tick, which beats a one-shot
optimal assignment when drones die and survivors keep appearing.
"""

import config
from sim.world import dist


def _queue_end(drone, registry):
    """Where the drone will be after finishing its current queue."""
    if drone.queue:
        t = registry.get(drone.queue[-1])
        if t:
            return t.x, t.y
    return drone.x, drone.y


def _route_energy(drone, registry, world, extra=None):
    """Approx battery %% to service the queue (+ optional extra track) + RTH."""
    pts = []
    for tid in drone.queue:
        t = registry.get(tid)
        if t:
            pts.append((t.x, t.y))
    if extra:
        pts.append(extra)
    px, py = drone.x, drone.y
    legs = 0.0
    for (qx, qy) in pts:
        legs += dist(px, py, qx, qy)
        px, py = qx, qy
    legs += dist(px, py, config.HOME[0], config.HOME[1])   # return home
    return (legs / config.SPEED) * world.drain_rate() + config.RESERVE


def lease_seconds(drone, registry, track):
    """How long `drone` may hold `track`: travel along its queue up to this
    track (x LEASE_TRAVEL_FACTOR for traffic holds and wind) + LEASE_BASE_S."""
    px, py, legs = drone.x, drone.y, 0.0
    for tid in drone.queue:
        q = registry.get(tid)
        if q is None:
            continue
        legs += dist(px, py, q.x, q.y)
        px, py = q.x, q.y
        if q is track:
            break
    stops = max(0, drone.queue.index(track.id)) if track.id in drone.queue else 0
    return (config.LEASE_BASE_S + config.LEASE_TRAVEL_FACTOR * legs / config.SPEED
            + stops * config.LEASE_DROP_S / 2)


def expire_leases(registry, drones, world, mesh=None):
    """Return stalled tasks to the pool. A lease is renewed while its drone is
    low over the survivor (DROP); otherwise it runs out and the survivor is
    re-auctioned -- a drone stuck in a traffic hold or a failing GPS cannot
    sit on a survivor for ever."""
    for t in registry.tracks:
        if t.assigned is None or t.delivered or t.lease_until is None:
            continue
        d = next((x for x in drones if x.id == t.assigned), None)
        if d is not None and d.state == "DROP" and d.queue and d.queue[0] == t.id:
            t.lease_until = max(t.lease_until, world.t + config.LEASE_DROP_S)
            continue
        if world.t <= t.lease_until:
            continue
        if d is not None and t.id in d.queue:
            d.queue.remove(t.id)
        t.lease_block[t.assigned] = world.t + config.LEASE_COOLDOWN_S
        world._log("task", f"lease on {t.id} by {t.assigned} expired -- back to the auction")
        if mesh is not None:
            mesh.send(t.assigned, "ALL", "RELEASE", f"{t.id} lease expired")
        t.assigned = None
        t.lease_until = None
        if t.status == "LEASED":
            t.status = "CONFIRMED"


def allocate(registry, drones, world, mesh=None, payload=None, coverage=None):
    """Run one auction round. With a mesh, every bid and award goes on the air.

    Hard feasibility gates come first (alive, no failsafe, queue room, a FREE
    kit in a HEALTHY bay, battery for the whole queue + this task + home);
    only drones that pass every gate are ranked by cost."""
    if (config.DEFER_DELIVERY is True and coverage is not None
            and coverage.fraction() < 0.999):
        return                       # strategy: finish the whole search first
    pending = registry.pending_delivery()
    for t in sorted(pending, key=lambda tr: min(
            (dist(d.x, d.y, tr.x, tr.y) for d in drones
             if d.state in ("SWEEP", "DELIVER", "DROP")), default=1e18)):
        bids = []
        for d in drones:
            if d.state in ("DEAD", "LANDED", "RTH"):
                continue
            if d.failsafe:                      # a drone in a failsafe won't take work
                continue
            if getattr(d, "role", "both") == "scout":
                continue                          # search-only drone carries no kits
            if (config.DEFER_DELIVERY == "own" and getattr(d, "role", "both") == "both"
                    and d.route_i < len(d.route)):
                continue                          # strategy: finish own lanes first
            if len(d.queue) >= config.QUEUE_MAX:
                continue
            if t.lease_block.get(d.id, -1.0) > world.t:
                continue                          # its lease on this one just expired
            if d.kits <= len(d.queue):           # need a spare kit for this one
                continue
            bay = payload.bays.get(d.id) if payload is not None else None
            if bay is not None and not bay.healthy:
                continue                          # jammed / faulty release bay
            if world.drain_rate() and d.battery < _route_energy(
                    d, registry, world, extra=(t.x, t.y)):
                continue
            ex, ey = _queue_end(d, registry)
            bids.append((dist(ex, ey, t.x, t.y), d))
        if not bids:
            continue
        bids.sort(key=lambda b: b[0])
        if mesh is not None:
            for cost, d in bids:
                mesh.send(d.id, "ALL", "BID", f"{t.id} cost {cost:.0f} m "
                                              f"(bat {d.battery:.0f}%, q{len(d.queue)})")
        best = bids[0][1]
        best.queue.append(t.id)
        t.assigned = best.id
        t.status = "LEASED"
        _order_queue(best, registry)
        t.lease_until = world.t + lease_seconds(best, registry, t)
        world._log("task", f"{best.id} queued {t.id} (queue {len(best.queue)})")
        if mesh is not None:
            mesh.send(best.id, "ALL", "AWARD",
                      f"{t.id} -> {best.id} ({len(bids)} bid{'s' if len(bids) > 1 else ''}, "
                      f"queue {len(best.queue)})")


def _order_queue(drone, registry):
    """Nearest-neighbour ordering of the queue from the drone's position."""
    remaining = [tid for tid in drone.queue if registry.get(tid)]
    ordered, px, py = [], drone.x, drone.y
    while remaining:
        nxt = min(remaining, key=lambda tid: dist(
            px, py, registry.get(tid).x, registry.get(tid).y))
        ordered.append(nxt)
        t = registry.get(nxt)
        px, py = t.x, t.y
        remaining.remove(nxt)
    drone.queue = ordered
