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
from brain import drop_model, energy, release_height
from brain.payload import ReleaseEvent, DELIVERED, UNVERIFIED, FAILED


def step(drone, world, registry, coverage, dt, policy=None, payload=None, hold=False):
    """One tick of behaviour. `hold` = the traffic manager asked this drone to
    yield this tick: it hovers in place but keeps its plan."""
    if drone.state in ("DEAD", "LANDED"):
        return
    x0, y0 = drone.x, drone.y

    if getattr(drone, "climb_left", 0) > 0:
        # climbing back to cruise height in place (a low hop that was called off).
        # Real vehicles: until the autopilot reports the height (climb_left caps the wait)
        drone.climb_left -= dt
        if getattr(world, "real_altitude", False) and getattr(drone, "alt", None) is not None \
                and drone.alt >= world.target_alt(drone) - 2.0:
            drone.climb_left = 0.0
        world.move_toward(drone, drone.x, drone.y, dt)    # hold position (real: climb to cruise)
        drone.act = "Climbing to cruise height"
    elif hold and drone.state in ("SWEEP", "DELIVER", "RTH"):
        drone.act = "Holding for traffic"
    elif drone.state == "SWEEP":
        _sweep(drone, world, registry, coverage, dt, policy)
    elif drone.state == "DELIVER":
        _deliver(drone, world, registry, coverage, dt)
    elif drone.state == "DROP":
        _drop(drone, world, registry, dt, payload)
    elif drone.state == "RTH":
        _return(drone, world, dt)

    # battery: what this tick cost in the phase the drone was actually in
    moved = ((drone.x - x0) ** 2 + (drone.y - y0) ** 2) ** 0.5 > 0.3 * config.SPEED * dt
    ph = energy.phase_now(drone, moved)
    drone.battery -= energy.rate(world, drone, ph) * dt
    pt = drone.__dict__.setdefault("phase_s", {})
    pt[ph] = pt.get(ph, 0.0) + dt
    if not moved and ph == "hover" and _waiting(drone):
        pt["waiting"] = pt.get("waiting", 0.0) + dt

    # a cell only counts as searched while the camera + detector are healthy,
    # and not while the drone is low over a survivor at the confirm stage
    if (drone.flying and getattr(drone, "perception_ok", True) and drone.state != "DROP"
            and not getattr(drone, "low_hop", False) and not getattr(drone, "preland_s", 0)):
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
    if getattr(drone, "role", "both") == "deliver":
        _stand_by(drone, world, registry, coverage, dt)
        return
    wp = coverage.next_waypoint(drone)
    if wp is None:
        wp = coverage.nearest_unswept(drone)
    if wp is None:
        if drone.kits > 0 and any(t.confirmed and not t.delivered and not t.rejected
                                  for t in registry.tracks):
            drone.act = "Standing by for tasking"
        else:
            drone.state = "RTH"
            drone.act = "Search complete -- returning"
        return
    world.move_toward(drone, wp[0], wp[1], dt)
    drone.act = f"Sweeping sector {_band_name(drone)}"


def _stand_by(drone, world, registry, coverage, dt):
    """A delivery-only drone waits at the staging point (camera still on)
    until the auction hands it a survivor; it goes home once the search is
    finished and nothing is left to deliver."""
    if drone.kits <= 0 or (coverage.fraction() >= 0.999 and not any(
            t.confirmed and not t.delivered and not t.rejected for t in registry.tracks)):
        drone.state = "RTH"
        drone.act = "Search complete -- returning"
        return
    sx, sy = config.STAGING or _centre(coverage)
    world.move_toward(drone, sx, sy, dt)
    drone.act = "Staging for deliveries"


def _centre(coverage):
    poly = coverage.poly
    return (sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly))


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
    drone.task_xy = _inside(t.x, t.y)
    if getattr(drone, "low_hop", False):
        hx, hy = _inside(t.x, t.y)
        if ((hx - drone.x) ** 2 + (hy - drone.y) ** 2) ** 0.5 > config.LOW_HOP_R * 1.2:
            _end_hop(drone, world)                   # the queue changed under us: climb first
            return
        for o in world.drones:                # another drone went low on our way: climb
            if o is drone or not o.flying:
                continue
            if (o.state == "DROP" or getattr(o, "low", False) or getattr(o, "low_hop", False)) and min(
                    ((o.x - drone.x) ** 2 + (o.y - drone.y) ** 2) ** 0.5,
                    ((o.x - hx) ** 2 + (o.y - hy) ** 2) ** 0.5) < config.SEP_PLAN:
                _end_hop(drone, world)
                return
        drone.act = f"Low hop to {t.id} at {config.CONFIRM_ALT:.0f} m (+{len(drone.queue)-1} queued)"
    tx, ty = _inside(t.x, t.y)
    # Near the drop point, before going any closer: two survivors close together
    # can pull two drones down side by side. Only one drone may be low around a
    # drop point, and nobody may be beside a drone while it goes down or climbs
    # out -- wait clear while another drone is low within SEP_PLAN of us or of the
    # drop point, or any drone is within SEPARATION_MIN of either.
    if ((tx - drone.x) ** 2 + (ty - drone.y) ** 2) ** 0.5 < config.SEP_PLAN + 10.0:
        busy = _blocking(drone, world, tx, ty)
        if busy is not None:
            if getattr(drone, "low_hop", False):
                _end_hop(drone, world)               # never wait low next to another low drone
                return
            drone.act = f"Waiting clear of {busy.id}"
            drone.waiting_on = (busy.id, world.t)     # the low drone must not wait for us
            # Wait out of the way: leave the SEP_PLAN zone of EVERY low drone (so each
            # can climb out -- otherwise three drones can wait on each other in a
            # circle), and keep SEPARATION_MIN + 2 m from drones at our height (the
            # lower id keeps its place when two arrive at neighbouring points).
            rx = ry = 0.0
            for o in world.drones:
                if o is drone or not o.flying:
                    continue
                dx, dy = drone.x - o.x, drone.y - o.y
                dd = (dx * dx + dy * dy) ** 0.5
                low = o.state == "DROP" or getattr(o, "low_hop", False) or getattr(o, "low", False)
                if (low and dd < config.SEP_PLAN + 1.0) or (
                        not low and dd < config.SEPARATION_MIN + 2.0 and o.id < drone.id):
                    ux, uy = (dx / dd, dy / dd) if dd > 0.1 else (1.0, 0.0)
                    rx, ry = rx + ux, ry + uy
            rn = (rx * rx + ry * ry) ** 0.5
            if rn > 1e-6:
                world.move_toward(drone, *_inside(drone.x + 5.0 * rx / rn, drone.y + 5.0 * ry / rn), dt)
            else:
                world.move_toward(drone, drone.x, drone.y, dt)      # hold here
            return
    if world.move_toward(drone, tx, ty, dt):
        drone.state = "DROP"
        drone.phase = "CONFIRM"
        # after a low hop the drone is already at the confirm height
        drone.dwell = config.CONFIRM_DWELL + (0.0 if getattr(drone, "low_hop", False)
                                              else _vt(world, config.DESCEND_TO_CONFIRM_S))
        drone.low_hop = False
        drone.confirm_misses = 0
        drone.confirm_hits = 0
        t.status = "LEASED"


# --- the closed-loop drop ---------------------------------------------------
LOW_CONF = 0.6      # scout confidence below this needs two positive confirm looks
DUP_RADIUS = 2.5    # m; a precise fix this close to a served survivor is that survivor
STRONG_HITS = 6     # sightings that make a track "strong" even if each box was weak


HOVER_KEEP_IN = 4.0   # m beyond the breach margin a hover point must stay inside (arrival tolerance + drift)


def _inside(x, y):
    """Pull a hover point (confirm / release) inside the geofence margin.

    A survivor lying right at the edge of the field must not drag the drone
    across the fence (a breach costs 20 points and sends it home with its
    remaining kits); the kit lands a couple of metres off instead."""
    m = config.GEOFENCE_MARGIN + HOVER_KEEP_IN
    if not config.BOUNDARY:
        return (min(max(x, m), config.WORLD_W - m), min(max(y, m), config.WORLD_H - m))
    from mission import geometry as geo
    poly = config.BOUNDARY
    if geo.inside_with_margin(poly, x, y, m):
        return x, y
    cx = sum(p[0] for p in poly) / len(poly)
    cy = sum(p[1] for p in poly) / len(poly)
    for k in range(1, 41):
        f = k / 40.0
        px, py = x + f * (cx - x), y + f * (cy - y)
        if geo.inside_with_margin(poly, px, py, m):
            return px, py
    return cx, cy


def _traffic_above(drone, world):
    """A drone at cruise height within SEP_PLAN of this low drone, if any.

    A drone that is itself waiting for THIS drone to climb away does not
    count: otherwise both wait for each other forever (seen in the 1 ha
    study: three drones stuck for 5 minutes until the mission clock)."""
    for o in world.drones:
        if o is drone or not o.flying or o.state == "DROP" or getattr(o, "low", False):
            continue
        w = getattr(o, "waiting_on", None)
        if w is not None and w[0] == drone.id and world.t - w[1] <= 1.0:
            continue
        if ((o.x - drone.x) ** 2 + (o.y - drone.y) ** 2) ** 0.5 < config.SEP_PLAN:
            return o
    return None


def _kit_point(track):
    """Where this track's kit was aimed (falls back to the fused position)."""
    return getattr(track, "aim", None) or (track.x, track.y)


def _finish_task(drone):
    drone.confirm_hits = 0
    drone.task_xy = None
    if drone.queue:
        drone.queue.pop(0)
    drone.phase = None
    drone.release = None
    drone.release_h = None
    drone.surface_rel = 0.0
    drone.surface_known = False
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
        if not world.move_toward(drone, *_inside(t.x, t.y), dt):
            return
        drone.dwell = getattr(drone, "dwell", 0.0) - dt
        if drone.dwell > 0:
            return
        served = [_kit_point(o) for o in registry.tracks
                  if o is not t and o.delivered and not o.rejected and o.status != "DUPLICATE"]
        try:
            present, fix = world.confirm_look(drone, t, served=served)
        except TypeError:                       # older confirm hooks
            present, fix = world.confirm_look(drone, t)
        if present and t.conf < LOW_CONF and getattr(drone, "confirm_hits", 0) < 1:
            # a weak scout candidate must be confirmed on two looks, not one
            drone.confirm_hits = 1
            drone.dwell = config.CONFIRM_DWELL
            return
        if not present:
            drone.confirm_misses = getattr(drone, "confirm_misses", 0) + 1
            # a strong scout track (confident, or seen many times) gets a third
            # look before it is thrown away
            # (rejecting a real person costs far more than 1.5 s of hover)
            strong = t.conf >= LOW_CONF or getattr(t, "hits", 0) >= STRONG_HITS
            if drone.confirm_misses < (3 if strong else 2):
                drone.dwell = config.CONFIRM_DWELL            # one more look
                return
            t.rejected = True
            t.status = "REJECTED"
            t.assigned = None
            world._log("confirm", f"{drone.id}: nobody at {t.id} on {drone.confirm_misses} low looks "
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
                         and o.status != "DUPLICATE"
                         and ((_kit_point(o)[0] - t.x) ** 2
                              + (_kit_point(o)[1] - t.y) ** 2) ** 0.5 <= DUP_RADIUS), None)
            if twin is not None:
                t.delivered = True
                t.assigned = None
                t.status = "DUPLICATE"
                world._log("confirm", f"{drone.id}: {t.id} is {twin.id} (already served) "
                                      f"-- no second kit")
                _finish_task(drone)
                return
        wind = world.wind_estimate()
        t.aim = (t.x, t.y)        # frozen: later sightings may nudge t.x/t.y, the kit stays put
        # we are hovering over the survivor: a downward rangefinder (if fitted)
        # tells where the surface is, so release heights are measured from it
        surf = world.surface_alt(drone) if hasattr(world, "surface_alt") else None
        drone.surface_rel = surf if surf is not None else 0.0
        drone.surface_known = surf is not None     # else the LiDAR may still find it lower down
        ws = world.wind_sigma() if hasattr(world, "wind_sigma") else None
        ch = release_height.choose(wind=wind, wind_sigma=ws)
        drone.release_h = ch.height
        drone.release = _inside(*drop_model.release_point(t.x, t.y, ch.height, wind=wind))
        if config.RELEASE_ADAPTIVE:
            world._log("drop", f"{drone.id}: {t.id} release from {ch.height:.1f} m -- {ch.reason}")
        drone.phase = "RELEASE"
        return

    if phase == "RELEASE":
        h = getattr(drone, "release_h", None) or config.RELEASE_ALT
        # cannot get that low here (tree / roof under the drone, or a stalled
        # descent): release from the height we can reach, re-aimed for it
        blocked = world.descent_blocked(drone) if hasattr(world, "descent_blocked") else None
        if blocked is not None and blocked > h + 0.5:
            wind = world.wind_estimate()
            ws = world.wind_sigma() if hasattr(world, "wind_sigma") else None
            h = drone.release_h = round(blocked, 1)
            ax, ay = _kit_point(t)
            drone.release = _inside(*drop_model.release_point(ax, ay, h, wind=wind))
            p = release_height.expected_points(h, wind, ws)
            world._log("drop", f"{drone.id}: cannot get below {h:.1f} m at {t.id} -- releasing "
                               f"from there, re-aimed ({p:.1f} of 20 pts expected)")
        rx, ry = drone.release
        drone.act = f"Lining up drop on {t.id} ({h:.1f} m)"
        if not world.move_toward(drone, rx, ry, dt):
            return
        down_s = config.DESCEND_TO_RELEASE_S * _down_frac(h)
        if _vt(world, down_s) > 0:                        # descend to the release height
            left = getattr(drone, "descend_left", None)
            if left is None:
                drone.descend_left = down_s
            drone.descend_left -= dt
            if drone.descend_left > 0:
                return
            drone.descend_left = None
        if getattr(world, "real_altitude", False):     # what the autopilot says, not the plan
            h = round(drone.alt - (getattr(drone, "surface_rel", 0.0) or 0.0), 1)
        nonce = payload.new_nonce(drone.id) if payload else f"{drone.id}@{world.t:.1f}"
        # Real drones: the magazine switch count (flight/drone_agent.py) is read again at
        # VERIFY; until then assume the kit left. Simulation: a dice roll per release.
        bay_sensor = getattr(world, "bay_count", None)
        drone.bay0 = bay_sensor(drone) if bay_sensor else None
        jam = False if drone.bay0 is not None else world.rng.random() < config.BAY_JAM_PROB
        impact = None if jam else world.kit_impact(drone, (rx, ry))
        ev = ReleaseEvent(nonce=nonce, drone=drone.id, track=t.id, t=round(world.t, 2),
                          target=(round(t.x, 2), round(t.y, 2)),
                          release_at=(round(drone.x, 2), round(drone.y, 2)),
                          release_h=h,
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
        # next survivor close by and clear: climb only to the confirm height and
        # hop across low, instead of climbing to cruise and descending again
        drone.hop_next = not jam and _can_hop(drone, world, registry)
        up = energy._frac(h)              # share of the release->cruise climb from this height
        drone.climb_s = _vt(world, config.CLIMB_AFTER_DROP_S * max(0.0, up - energy._frac(config.CONFIRM_ALT))
                            if drone.hop_next else config.CLIMB_AFTER_DROP_S * up)
        drone.dwell = config.VERIFY_DWELL + drone.climb_s
        drone.act = f"Releasing payload from {h:.1f} m"
        return

    # VERIFY
    drone.act = f"Verifying kit at {t.id}"
    drone.dwell -= dt
    if drone.dwell > 0:
        return
    # climbing back to cruise height: only when nobody is passing overhead,
    # and never for longer than HOLD_LOW_MAX_S (a hovering drone above is not
    # "passing"; the altitude layers still keep the climb clear of it)
    above = None if getattr(drone, "hop_next", False) else _traffic_above(drone, world)
    if above is not None:
        if getattr(drone, "hold_low_since", None) is None:
            drone.hold_low_since = world.t
        if world.t - drone.hold_low_since < config.HOLD_LOW_MAX_S:
            drone.dwell = 0.0
            drone.act = f"Holding low: {above.id} passing above"
            return
    drone.hold_low_since = None
    ev, impact, jam = drone.pending_event
    bay0 = getattr(drone, "bay0", None)
    if bay0 is not None:
        now = world.bay_count(drone)
        if now is not None and now == bay0:       # no kit passed the switch: still aboard
            jam = True
            drone.kits += 1                       # the release was booked; undo it
            if payload:
                payload.release_failed(ev)
            world._log("payload", f"{drone.id}: magazine switch saw no kit leave ({ev.nonce})")
        drone.bay0 = None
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
        hop = getattr(drone, "hop_next", False)
        drone.hop_next = False
        _finish_task(drone)
        if hop and drone.state == "DELIVER":
            drone.low_hop = True
            world._log("energy", f"{drone.id}: low hop to {drone.queue[0]} "
                                 f"(no climb to cruise and back)")
        elif hop:
            drone.climb_left = config.CLIMB_AFTER_DROP_S - drone.climb_s if not getattr(world, "real_altitude", False) else 30.0
        return
    if getattr(drone, "hop_next", False):         # no hop after all: finish the climb
        drone.hop_next = False
        drone.climb_left = config.CLIMB_AFTER_DROP_S - drone.climb_s if not getattr(world, "real_altitude", False) else 30.0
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
    drone.prelanding = False
    land_real = getattr(world, "begin_landing", None)
    if getattr(drone, "landing", False):              # real vehicle: autopilot is landing it
        drone.act = "Landing"
        if land_real(drone):
            _landed(drone, world)
        return
    target = getattr(drone, "landing_target", None) or config.HOME
    cleared = getattr(drone, "landing_cleared", True)
    if not cleared:
        drone.act = (drone.failsafe or "Returning") + " -- holding for the pad"
    arrived = world.move_toward(drone, target[0], target[1], dt)
    if arrived and not cleared and not drone.failsafe and config.PRELAND_ALT:
        # waiting for the pad: use the wait to descend to PRELAND_ALT at the hold
        # point (descending draws less than hovering, and the turn on the pad is
        # shorter by that much, so every drone behind waits less)
        done = getattr(drone, "preland_s", 0.0)
        if done < config.DESCEND_TO_CONFIRM_S:
            drone.preland_s = done + dt
            drone.prelanding = True
            drone.act += f", descending to {config.PRELAND_ALT:.0f} m"
        return
    if arrived and cleared:
        if land_real is not None:                     # real vehicle: LAND, wait for touchdown
            drone.landing = True
            drone.act = "Landing"
            if land_real(drone):
                _landed(drone, world)
            return
        if config.LAND_S > 0:                         # the descent onto the pad
            left = getattr(drone, "land_left", None)
            pre = min(getattr(drone, "preland_s", 0.0), config.DESCEND_TO_CONFIRM_S)
            drone.land_left = (max(0.0, config.LAND_S - pre) if left is None else left) - dt
            if drone.land_left > 0:
                drone.act = "Landing"
                return
        _landed(drone, world)


def _landed(drone, world):
    drone.state = "LANDED"
    drone.landing = False
    drone.act = "Landed safely"
    drone.landed_at = (round(drone.x, 2), round(drone.y, 2))
    world._log("land", f"{drone.id} landed")


def _down_frac(h):
    """Share of the confirm->RELEASE_ALT descent needed to reach height h."""
    span = max(0.5, config.CONFIRM_ALT - config.RELEASE_ALT)
    return max(0.0, min(1.0, (config.CONFIRM_ALT - h) / span))


def _vt(world, seconds):
    """Simulated vertical-leg time. In the simulator the executor waits this long
    for a climb or descent; a real vehicle (LinkedWorld) reports its altitude
    and the executor waits for that instead, so these become 0 there (the
    measured times still feed the battery estimates in brain/energy.py)."""
    return 0.0 if getattr(world, "real_altitude", False) else seconds


def _blocking(drone, world, tx, ty):
    """Another drone that must be clear before this one descends at (tx, ty)."""
    for o in world.drones:
        if o is drone or not o.flying:
            continue
        d = min(((o.x - drone.x) ** 2 + (o.y - drone.y) ** 2) ** 0.5,
                ((o.x - tx) ** 2 + (o.y - ty) ** 2) ** 0.5)
        low = o.state == "DROP" or getattr(o, "low_hop", False) or getattr(o, "low", False)
        if (low and d < config.SEP_PLAN) or d < config.SEPARATION_MIN:
            return o
    return None


def _can_hop(drone, world, registry):
    """May this drone go to its next queued survivor at the confirm height?
    Only if it is close (LOW_HOP_R), the straight line stays inside the fence,
    and no other drone is low near the next survivor."""
    if config.LOW_HOP_R <= 0 or len(drone.queue) < 2:
        return False
    nxt = registry.get(drone.queue[1])
    if nxt is None or nxt.delivered:
        return False
    nx, ny = _inside(nxt.x, nxt.y)
    if ((nx - drone.x) ** 2 + (ny - drone.y) ** 2) ** 0.5 > config.LOW_HOP_R:
        return False
    from brain.safety import outside_fence
    for k in range(1, 5):
        f = k / 5.0
        if outside_fence(drone.x + f * (nx - drone.x), drone.y + f * (ny - drone.y),
                         margin=config.GEOFENCE_MARGIN + HOVER_KEEP_IN):
            return False
    for o in world.drones:
        if o is drone or not o.flying:
            continue
        d = ((o.x - nx) ** 2 + (o.y - ny) ** 2) ** 0.5
        if (o.state == "DROP" or getattr(o, "low", False) or getattr(o, "low_hop", False)) and \
                d < config.SEP_PLAN:
            return False
        if d < config.SEP_PLAN:        # a drone up there: the hop would end climbing beside it
            return False
    return True


def _end_hop(drone, world=None):
    """Call off a low hop: climb to cruise height in place, then carry on."""
    drone.low_hop = False
    drone.climb_left = (30.0 if getattr(world, "real_altitude", False)
                        else config.CLIMB_AFTER_DROP_S * energy._frac(config.CONFIRM_ALT))
    drone.act = "Low hop called off: climbing"


def _waiting(drone):
    """Hovering only because of traffic or the pad (not looking, not dropping)."""
    a = drone.act or ""
    return a.startswith(("Holding", "Waiting above")) or "holding for the pad" in a


def _prune_queue(drone, registry):
    drone.queue = [tid for tid in drone.queue
                   if (registry.get(tid) and not registry.get(tid).delivered)]


def _band_name(drone):
    idx = round(drone.band[0] * 3)
    return ["A", "B", "C", "B"][max(0, min(3, idx))]
