"""Record a REAL brain mission to JSON, for the browser replay viewer.

Runs the actual Swarm and snapshots it every few steps: drone poses, states,
battery, delivery queues, planned routes (when they change), the brain's
survivor tracks with covariance, coverage deltas, events and metrics. The
viewer (viewer/) plays these back -- so what a sponsor watches in the browser
is exactly what this code decided, not an animation of it.

    python record.py                     # every scenario + the failsafe demo
    python record.py drone_loss --seed 4
    python record.py failsafe_demo

Writes traces/<name>.json. Then: python build_viewer.py
"""

import argparse
import json
import os

import config
import scenarios
from swarm import Swarm
from brain import failsafes

STATE_CODE = {"SWEEP": 0, "DELIVER": 1, "DROP": 2, "RTH": 3, "LANDED": 4, "DEAD": 5}
FAILSAFE_SCRIPT = [(3.0, "LINK_LOSS"), (7.0, "GEOFENCE"),
                   (11.0, "LOW_BATTERY"), (20.0, "RECALL")]


def _r(v, n=1):
    return round(v, n)


def record(name, seed=0, every=2):
    scripted = name == "failsafe_demo"
    world, kills = scenarios.build("calm" if scripted else name, seed=seed)
    swarm = Swarm(world, kill_events=[] if scripted else kills)
    schedule = list(FAILSAFE_SCRIPT) if scripted else []

    G = config.GRID_N
    prev_swept = [False] * (G * G)
    prev_routes = {}
    ev_seen = mesh_seen = 0
    prev_lost, prev_leader = [], None
    frames, step = [], 0

    def snap():
        nonlocal ev_seen, mesh_seen, prev_lost, prev_leader
        f = {"t": _r(world.t, 2), "w": _r(world.wind, 2), "l": 1 if world.comms else 0}
        f["d"] = [[_r(d.x), _r(d.y), _r(d.hx, 2), _r(d.hy, 2), STATE_CODE[d.state],
                   _r(d.battery), d.kits, list(d.queue), d.act, d.failsafe or "",
                   d.route_i] for d in world.drones]
        routes = {}
        for d in world.drones:
            rt = [[_r(x), _r(y)] for (x, y) in d.route]
            if prev_routes.get(d.id) != rt:
                routes[d.id] = rt
                prev_routes[d.id] = rt
        if routes:
            f["R"] = routes
        f["tr"] = [[t.id, _r(t.x), _r(t.y), _r(t.sxx, 2), _r(t.syy, 2), _r(t.sxy, 2),
                    (1 if t.confirmed else 0) | (2 if t.delivered else 0)]
                   for t in swarm.registry.tracks]
        f["sv"] = [i for i, s in enumerate(world.survivors) if s.served]
        new = [i for i, v in enumerate(swarm.coverage.swept) if v and not prev_swept[i]]
        for i in new:
            prev_swept[i] = True
        if new:
            f["c"] = new
        if len(world.events) > ev_seen:
            f["e"] = [[_r(t, 1), k, m] for (t, k, m) in world.events[ev_seen:]]
            ev_seen = len(world.events)
        # mesh traffic since the last frame, and what the swarm believes
        log = swarm.mesh.log
        if len(log) > mesh_seen:
            f["M"] = log[mesh_seen:]
            mesh_seen = len(log)
        lost = sorted(swarm.mesh.lost)
        if lost != prev_lost:
            f["L"] = lost
            prev_lost = lost
        if swarm.mesh.leader != prev_leader:
            f["ld"] = swarm.mesh.leader
            prev_leader = swarm.mesh.leader
        m = swarm.metrics()
        f["m"] = [m["found"], m["rescued"], m["coverage"], m["drones_alive"]]
        frames.append(f)

    snap()
    while not swarm.ended and world.t < config.MAX_TIME:
        for (t_fire, fs) in list(schedule):
            if world.t >= t_fire:
                swarm.recall() if fs == "RECALL" else failsafes.trigger(swarm.monitor, world, fs)
                schedule.remove((t_fire, fs))
        swarm.step(config.DT)
        step += 1
        if step % every == 0 or swarm.ended:
            snap()

    cfg = scenarios.SCENARIOS["calm" if scripted else name]
    return {
        "meta": {
            "name": name, "seed": seed, "frame_dt": config.DT * every,
            "W": config.WORLD_W, "H": config.WORLD_H, "home": list(config.HOME),
            "grid": G, "detect": config.DETECT, "wind0": cfg["wind"],
            "drain": cfg["batt"], "survivors": [[_r(s.x), _r(s.y), 1 if s.is_dummy else 0]
                                                for s in world.survivors],
            "drones": [d.id for d in world.drones],
            "kills": [[t, did] for (t, did) in (kills if not scripted else [])],
            "script": FAILSAFE_SCRIPT if scripted else [],
            "final": swarm.metrics(),
        },
        "frames": frames,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="scenario names (default: all + failsafe_demo)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=2, help="record every N sim steps")
    args = ap.parse_args()
    names = args.names or list(scenarios.SCENARIOS) + ["failsafe_demo"]
    os.makedirs("traces", exist_ok=True)
    for n in names:
        tr = record(n, seed=args.seed, every=args.every)
        path = os.path.join("traces", f"{n}.json")
        with open(path, "w") as f:
            json.dump(tr, f, separators=(",", ":"))
        fm = tr["meta"]["final"]
        print(f"{n:<14} {len(tr['frames']):>4} frames  {os.path.getsize(path)/1024:6.0f} KB  "
              f"{fm['outcome']:<8} {fm['rescued']}/{fm['total']} in {fm['time']:.0f}s")


if __name__ == "__main__":
    main()
