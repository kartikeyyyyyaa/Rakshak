"""End-of-mission report: the geotag list, delivery outcomes and fleet state.

Geotagging is scored per survivor (25 points each), so the swarm's output has
to be something an organiser can check: one row per survivor with WGS-84
coordinates, uncertainty, confidence, who saw it, when, and the evidence
frames. Written as JSON (full record), CSV (the geotag table) and GeoJSON
(drop it on any GCS / map tool).

    from brain.report import write_report
    write_report(swarm, "results/mission_001", frame=arena_frame)

`frame` is a flight.geo.ArenaFrame (or anything with to_gps(x, y)); without
one, coordinates are reported in arena metres only.
"""

import csv
import json
import math
import os
import time


def survivor_rows(swarm, frame=None):
    rows = []
    for t in swarm.registry.tracks:
        if not (t.confirmed or t.rejected):
            continue
        lat = lon = None
        if frame is not None:
            lat, lon = frame.to_gps(t.x, t.y)
        # 95 % horizontal radius from the 2x2 covariance (largest axis)
        a, b, c = t.sxx, t.sxy, t.syy
        lam = (a + c) / 2 + math.sqrt(((a - c) / 2) ** 2 + b * b)
        rows.append(dict(
            survivor_id=t.id, status=t.status if t.status != "CANDIDATE" else "CONFIRMED",
            lat=None if lat is None else round(lat, 7), lon=None if lon is None else round(lon, 7),
            x_m=round(t.x, 2), y_m=round(t.y, 2), sigma_m=round(t.sigma, 2),
            r95_m=round(2.448 * math.sqrt(max(lam, 0.0)), 2), confidence=round(t.conf, 3),
            sightings=t.hits, first_seen_s=t.t_first, last_seen_s=t.t_last,
            seen_by=";".join(t.seen_by), kits_released=t.attempts,
            evidence=";".join(t.evidence[:3])))
    return rows


def delivery_rows(swarm):
    out = []
    for e in swarm.payload.events:
        out.append(dict(nonce=e.nonce, drone=e.drone, survivor_id=e.track, t_s=e.t,
                        outcome=e.outcome, error_est_m=e.error_est, reason=e.reason,
                        target=e.target, release_at=e.release_at,
                        release_h_m=e.release_h))
    return out


def build(swarm, frame=None, mission=None):
    w = swarm.world
    m = swarm.metrics()
    return {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mission": mission.summary() if mission is not None else None,
        "outcome": m["outcome"], "mission_time_s": m["time"],
        "coverage_pct": m["coverage"],
        "survivors": survivor_rows(swarm, frame),
        "deliveries": delivery_rows(swarm),
        "payload_inventory": swarm.payload.inventory(),
        "drones": [dict(id=d.id, state=d.state, battery_pct=round(d.battery, 1),
                        kits_left=d.kits, landed_at=d.landed_at, failsafe=d.failsafe)
                   for d in w.drones],
        "traffic": swarm.traffic.summary(),
        "geofence_breaches": list(getattr(w, "geofence_breaches", [])),
        "events": [dict(t=round(t, 1), kind=k, msg=msg) for (t, k, msg) in w.events],
        "mesh": dict(messages=m["mesh_msgs"], bytes=m["mesh_bytes"]),
        "sim_score": m.get("score_detail"),
    }


def write_report(swarm, out_dir, frame=None, mission=None):
    os.makedirs(out_dir, exist_ok=True)
    rep = build(swarm, frame, mission)
    with open(os.path.join(out_dir, "mission_report.json"), "w") as f:
        json.dump(rep, f, indent=2, default=str)
    rows = rep["survivors"]
    cols = ["survivor_id", "status", "lat", "lon", "x_m", "y_m", "sigma_m", "r95_m",
            "confidence", "sightings", "first_seen_s", "last_seen_s", "seen_by",
            "kits_released", "evidence"]
    with open(os.path.join(out_dir, "geotags.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k) for k in cols})
    if frame is not None:
        fc = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
             "properties": {k: r[k] for k in ("survivor_id", "status", "r95_m", "confidence",
                                               "sightings", "seen_by")}}
            for r in rows if r["lat"] is not None]}
        with open(os.path.join(out_dir, "geotags.geojson"), "w") as f:
            json.dump(fc, f, indent=2)
    return rep
