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


def allocate(registry, drones, world, mesh=None, payload=None):
    """Run one auction round. With a mesh, every bid and award goes on the air.

    Hard feasibility gates come first (alive, no failsafe, queue room, a FREE
    kit in a HEALTHY bay, battery for the whole queue + this task + home);
    only drones that pass every gate are ranked by cost."""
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
            if len(d.queue) >= config.QUEUE_MAX:
                continue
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
