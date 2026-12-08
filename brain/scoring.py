"""NIDAR 2.0 RescueSwarm Final Mission score (rulebook v2.2), computed from a
simulated mission's ground truth.

    Survivor detection + geotagging   25 per survivor              (max 250)
    Kit delivery accuracy             20 <=1 m, 14 <=2 m, 8 <=3 m  (max 200)
    Multi-drone collaboration         50 yes/no
    Single GCS interface              50 yes/no
    Fast completion (<= half max)     50 yes/no
    Penalties (capped at 150 total, safety-critical excepted):
      landing outside the zone -10 per drone; geofence breach -20 per
      instance (repeat by the same drone another -20); manual input -50;
      crash -50

The rulebook does not publish a geotag error tolerance. We count a survivor
as geotagged when a confirmed track sits within GEOTAG_TOL_M of the person
-- change it when the organisers say what they will accept. Delivery
accuracy is the distance from where the kit landed to the person.

Sim time is NOT real flight time (the sim compresses battery and speed), so
the fast-completion check here uses `time_scale` to convert; use
feasibility.py for the real-time budget.
"""

import math

import config

GEOTAG_TOL_M = 5.0


def _inside_pad(x, y, home=None, pad=None):
    home = config.HOME if home is None else home
    pad = config.PAD_SIZE_M if pad is None else pad
    return abs(x - home[0]) <= pad / 2 and abs(y - home[1]) <= pad / 2


def score(world, registry, *, manual_inputs=0, single_gcs=True, time_scale=1.0):
    survivors = world.survivors
    tracks = [t for t in registry.tracks if t.confirmed]

    # --- detection + geotagging (one track per person, no double counting)
    used, geotagged = set(), 0
    for s in survivors:
        best, bd = None, GEOTAG_TOL_M
        for t in tracks:
            if t.id in used:
                continue
            d = math.hypot(t.x - s.x, t.y - s.y)
            if d <= bd:
                bd, best = d, t
        if best is not None:
            used.add(best.id)
            geotagged += 1
    detection = min(250, 25 * geotagged)

    # --- delivery accuracy: best kit per person
    best_err = {}
    for (_, _, err, pid) in world.kit_drops:
        if pid is None or err is None:
            continue
        best_err[pid] = min(err, best_err.get(pid, 1e9))
    rings = {"<=1m": 0, "<=2m": 0, "<=3m": 0, ">3m": 0}
    delivery = 0
    for pid, e in best_err.items():
        if e <= 1.0:
            delivery += 20
            rings["<=1m"] += 1
        elif e <= 2.0:
            delivery += 14
            rings["<=2m"] += 1
        elif e <= 3.0:
            delivery += 8
            rings["<=3m"] += 1
        else:
            rings[">3m"] += 1
    delivery = min(200, delivery)

    # --- yes/no items
    collab = 50 if len(world.drones) >= 2 else 0
    gcs = 50 if single_gcs else 0
    real_time = world.t * time_scale
    all_down = all(d.state in ("LANDED", "DEAD") for d in world.drones)
    fast = 50 if (all_down and real_time <= config.FAST_BONUS_S) else 0

    # --- penalties
    outside = sum(1 for d in world.drones
                  if d.state == "LANDED" and d.landed_at
                  and not _inside_pad(*d.landed_at))
    crashes = sum(1 for d in world.drones if d.state == "DEAD")
    breaches = {}
    for (_, did) in getattr(world, "geofence_breaches", []):
        breaches[did] = breaches.get(did, 0) + 1
    fence_pen = sum(20 * n + 20 * max(0, n - 1) for n in breaches.values())
    pen = 10 * outside + fence_pen + 50 * manual_inputs + 50 * crashes
    pen = min(150, pen)

    total = detection + delivery + collab + gcs + fast - pen
    return {
        "total": total, "max": 600,
        "detection": detection, "geotagged": geotagged,
        "delivery": delivery, "rings": rings,
        "collaboration": collab, "single_gcs": gcs, "fast_completion": fast,
        "penalties": pen, "landed_outside": outside, "crashes": crashes,
        "geofence_breaches": sum(breaches.values()),
    }
