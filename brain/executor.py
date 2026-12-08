"""Mission executor -- per-drone behaviour (Phase 3 with delivery queues).

States: SWEEP -> DELIVER -> DROP -> (next queued, or back to SWEEP), plus
RTH -> LANDED and DEAD. The executor follows the planned serpentine route
while sweeping and works through its delivery queue in route order. It only
ever *requests* motion; the safety supervisor has already had its say this
step, and a learned policy (Phase 5) may *advise* a revisit but never
commands. Authority stays below, in safety and the flight controller.

v2 -- DROP is a closed loop with three phases (drone.phase):

  CONFIRM  hover over the fused fix at the confirm stage and look again from
           low altitude (rakshak-ml's precision-first "confirm" threshold).
           Nobody there on two looks -> the track is REJECTED and no kit is
           spent (decoys, false alarms). Somebody there -> the fix is
           replaced by the precise low-altitude (visual-servo) one.
  RELEASE  fly to the wind-compensated release point (brain/drop_model.py)
           and release exactly once, under a unique nonce (brain/payload.py)
  VERIFY   watch the kit land -> DELIVERED / UNVERIFIED / FAILED.
           UNVERIFIED never triggers a second kit automatically. FAILED with
           the kit still aboard (jam) re-offers the task to another drone;
           FAILED far from the target retries once if a spare kit exists.
"""

import config
from brain.coverage import CELL  # noqa: F401  (kept for callers importing it here)
from brain import drop_model
from brain.payload import ReleaseEvent, DELIVERED, UNVERIFIED, FAILED


def step(drone, world, registry, coverage, dt, policy=None, payload=None, hold=False):
    """One tick of behaviour. `hold` = the traffic manager asked this drone to
    yield this tick: it hovers in place but keeps its plan."""
    if drone.state in ("DEAD", "LANDED"):
        return
    drone.battery -= world.drain_rate() * dt

    if hold and drone.state in ("SWEEP", "DELIVER", "RTH"):
        drone.act = "Holding for traffic"
    elif drone.state == "SWEEP":
        _sweep(drone, world, registry, coverage, dt, policy)
    elif drone.state == "DELIVER":
        _deliver(drone, world, registry, coverage, dt)
    elif drone.state == "DROP":
        _drop(drone, world, registry, dt, payload)
    elif drone.state == "RTH":
        _return(drone, world, dt)

    # a cell only counts as searched while the camera + detector are healthy,
    # and not while the drone is low over a survivor at the confirm stage
    if drone.flying and getattr(drone, "perception_ok", True) and drone.state != "DROP":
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
    if world.move_toward(drone, t.x, t.y, dt):
        drone.state = "DROP"
        drone.phase = "CONFIRM"
        drone.dwell = config.CONFIRM_DWELL
        drone.confirm_misses = 0
        drone.confirm_hits = 0
        t.status = "LEASED"


# --- the closed-loop drop ---------------------------------------------------
LOW_CONF = 0.6      # scout confidence below this needs two positive confirm looks
DUP_RADIUS = 2.5    # m; a precise fix this close to a served survivor is that survivor


def _finish_task(drone):
    drone.confirm_hits = 0
    if drone.queue:
        drone.queue.pop(0)
    drone.phase = None
    drone.release = None
    drone.state = "DELIVER" if drone.queue else "SWEEP"


def _drop(drone, world, registry, dt, payload):
    _prune_queue(drone, registry)
    if not drone.queue:
        drone.phase = None
        drone.state = "SWEEP"
        return
    t = registry.get(drone.queue[0])
    phase = getattr(drone, "phase", None) or "CONFIRM"

    if phase == "CONFIRM":
        drone.act = f"Confirming {t.id} from {config.CONFIRM_ALT:.0f} m"
        # servo over the fix; the look only starts once we are there (on real
        # vehicles that includes the descent to the confirm height)
        if not world.move_toward(drone, t.x, t.y, dt):
            return
        drone.dwell = getattr(drone, "dwell", 0.0) - dt
        if drone.dwell > 0:
            return
        present, fix = world.confirm_look(drone, t)
        if present and t.conf < LOW_CONF and getattr(drone, "confirm_hits", 0) < 1:
            # a weak scout candidate must be confirmed on two looks, not one
            drone.confirm_hits = 1
            drone.dwell = config.CONFIRM_DWELL
            return
        if not present:
            drone.confirm_misses = getattr(drone, "confirm_misses", 0) + 1
            if drone.confirm_misses < 2:
                drone.dwell = config.CONFIRM_DWELL            # one more look
                return
            t.rejected = True
            t.status = "REJECTED"
            t.assigned = None
            world._log("confirm", f"{drone.id}: nobody at {t.id} on two low looks "
                                  f"-- rejected, kit kept")
            _finish_task(drone)
            return
        if fix is not None:                                   # precise low-altitude fix
            t.x, t.y = fix
            v = config.CONFIRM_SIGMA ** 2
            t.sxx, t.syy, t.sxy = v, v, 0.0
            # the precise fix can reveal that this "new" survivor is someone who
            # already has a kit (a ghost track, or a decoy next to a real person)
            twin = next((o for o in registry.tracks
                         if o is not t and o.delivered and not o.rejected
                         and ((o.x - t.x) ** 2 + (o.y - t.y) ** 2) ** 0.5 <= DUP_RADIUS), None)
            if twin is not None:
                t.delivered = True
                t.assigned = None
                t.status = "DUPLICATE"
                world._log("confirm", f"{drone.id}: {t.id} is {twin.id} (already served) "
                                      f"-- no second kit")
                _finish_task(drone)
                return
        wind = world.wind_estimate()
        drone.release = drop_model.release_point(t.x, t.y, config.RELEASE_ALT, wind=wind)
        drone.phase = "RELEASE"
        return

    if phase == "RELEASE":
        rx, ry = drone.release
        drone.act = f"Lining up drop on {t.id}"
        if not world.move_toward(drone, rx, ry, dt):
            return
        nonce = payload.new_nonce(drone.id) if payload else f"{drone.id}@{world.t:.1f}"
        jam = world.rng.random() < config.BAY_JAM_PROB
        impact = None if jam else world.kit_impact(drone, (rx, ry))
        ev = ReleaseEvent(nonce=nonce, drone=drone.id, track=t.id, t=round(world.t, 2),
                          target=(round(t.x, 2), round(t.y, 2)),
                          release_at=(round(drone.x, 2), round(drone.y, 2)),
                          predicted=(round(t.x, 2), round(t.y, 2)))
        if payload and not payload.record_release(ev, kit_left_bay=not jam):
            world._log("payload", f"{drone.id}: duplicate release {nonce} ignored")
            _finish_task(drone)
            return
        if not jam:
            drone.kits -= 1
            t.attempts += 1
            t.status = "RELEASED"
            ev.error_true = world.kit_landed(impact, t)
        drone.pending_event = (ev, impact, jam)
        drone.phase = "VERIFY"
        drone.dwell = config.VERIFY_DWELL
        drone.act = "Releasing payload"
        return

    # VERIFY
    drone.act = f"Verifying kit at {t.id}"
    drone.dwell -= dt
    if drone.dwell > 0:
        return
    ev, impact, jam = drone.pending_event
    observed = None if jam else world.observe_kit(drone, impact)
    if payload:
        outcome = payload.classify(ev, kit_left_bay=not jam, observed=observed)
    else:
        outcome = FAILED if jam else DELIVERED
        ev.outcome = outcome
    drone.pending_event = None
    if outcome in (DELIVERED, UNVERIFIED):
        t.delivered = True
        t.assigned = None
        t.status = outcome
        world._log("rescue", f"{t.id} kit {outcome.lower()} by {drone.id} "
                             f"({ev.nonce}, {drone.kits} kits left)")
        _finish_task(drone)
        return
    if jam:                                       # kit still aboard: bay out of service
        if payload:
            payload.mark_unhealthy(drone.id)
        t.assigned = None
        t.status = "CONFIRMED"
        drone.kits = 0
        drone.queue = []
        drone.phase = None
        drone.state = "SWEEP"
        world._log("payload", f"{drone.id} bay jammed on {t.id} -- task re-offered")
        return
    if config.RETRY_ON_FAILED and t.attempts < 2 and drone.kits > 0:
        world._log("payload", f"{t.id}: kit landed off target ({ev.reason}) -- retrying")
        drone.phase = "CONFIRM"
        drone.dwell = config.CONFIRM_DWELL
        drone.confirm_misses = 0
        return
    t.delivered = True
    t.assigned = None
    t.status = FAILED
    world._log("payload", f"{t.id}: delivery FAILED ({ev.reason})")
    _finish_task(drone)


def _return(drone, world, dt):
    drone.act = drone.failsafe or "Returning to pad"
    target = getattr(drone, "landing_target", None) or config.HOME
    cleared = getattr(drone, "landing_cleared", True)
    if not cleared:
        drone.act = (drone.failsafe or "Returning") + " -- holding for the pad"
    if world.move_toward(drone, target[0], target[1], dt) and cleared:
        drone.state = "LANDED"
        drone.act = "Landed safely"
        drone.landed_at = (round(drone.x, 2), round(drone.y, 2))
        world._log("land", f"{drone.id} landed")


def _prune_queue(drone, registry):
    drone.queue = [tid for tid in drone.queue
                   if (registry.get(tid) and not registry.get(tid).delivered)]


def _band_name(drone):
    idx = round(drone.band[0] * 3)
    return ["A", "B", "C", "B"][max(0, min(3, idx))]
