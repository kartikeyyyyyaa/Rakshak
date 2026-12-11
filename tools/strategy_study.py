"""Which 3-drone split is fastest?  Scout / delivery role study.

Every strategy flies the SAME brain over the SAME randomised flood zones
(one seed = one zone: 10 survivors + 3 decoys placed at random in 10 ha), with
the real-world timings the plain simulator leaves out:

  * 10 m/s cruise, 15-minute battery (0.111 %/s), 15 % landing reserve
  * camera footprint at 40 m: 2304 px, 66 deg HFOV -> 52 m wide, so the
    search radius is 26 m
  * descend 40 -> 15 m to confirm (~12 s), 15 -> 4 m to release (~7 s),
    climb back to 40 m after the drop (~14 s), land on the pad (~15 s)
  * a drone with more kits on board is heavier and drains faster:
    drain x ((2.68 kg + 0.2 kg per kit) / 3.68 kg) ^ 1.5

The clock that matters is NIDAR's: the mission ends when every drone is back
on the pad; finishing inside 15 minutes earns the fast-completion bonus.

    python3 tools/strategy_study.py --seeds 20
"""

import argparse
import json
import os
import statistics as st
import sys
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402

STUDY = dict(SPEED=10.0, DRAIN_BASE=0.111, RESERVE=28.0, DETECT=26.0,
             MISSION_SOFT_LIMIT=config.MISSION_MAX_S - 300.0,   # real recall at 25 min, not the sim's 8
             LANE_FACTOR=1.6, MAX_TIME=config.MISSION_MAX_S,
             DESCEND_TO_CONFIRM_S=12.5, DESCEND_TO_RELEASE_S=7.3,
             CLIMB_AFTER_DROP_S=14.4, LAND_S=15.0)

# name, label, [(role, kits) x 3], defer delivery?  Every strategy carries the
# same 12 kits: 10 survivors + 2 spare (a fooled decoy or an unverified drop
# spends one).
STRATEGIES = [
    ("S1", "3 all-rounders (search + deliver), 4/4/4 kits",
     [("both", 4), ("both", 4), ("both", 4)], False),
    ("S2", "2 scouts + 1 delivery drone (12 kits)",
     [("scout", 0), ("scout", 0), ("deliver", 12)], False),
    ("S3", "1 scout + 2 delivery drones (6/6 kits)",
     [("scout", 0), ("deliver", 6), ("deliver", 6)], False),
    ("S4", "3 all-rounders, search everything first, then deliver",
     [("both", 4), ("both", 4), ("both", 4)], True),
    ("S5", "2 all-rounders + 1 delivery drone, 4/4/4 kits",
     [("both", 4), ("both", 4), ("deliver", 4)], False),
    ("S6", "3 all-rounders, each finishes its own lanes, then delivers",
     [("both", 4), ("both", 4), ("both", 4)], "own"),
]


def _apply(overrides):
    old = {k: getattr(config, k) for k in overrides}
    for k, v in overrides.items():
        setattr(config, k, v)
    return old


MIN_GAP = 8.0   # m between two survivors (two people closer than this share one kit's reach)


def drain_mult(kits):
    return ((2.68 + config.KIT_MASS_KG * kits) / 3.68) ** 1.5


def build(roles, seed):
    import scenarios
    from sim.world import World, Decoy
    from sim.world import Survivor
    rng = random.Random(seed)
    survivors = []
    while len(survivors) < 10:          # people at least MIN_GAP m apart
        x, y = scenarios._spot(rng)
        if all((x - o.x) ** 2 + (y - o.y) ** 2 >= MIN_GAP ** 2 for o in survivors):
            survivors.append(Survivor(f"GT{len(survivors)+1}", x, y,
                                      is_dummy=rng.random() < 0.5))
    decoys = [Decoy(f"Z{i+1}", *scenarios._spot(rng)) for i in range(3)]
    drones = scenarios.make_drones(3)
    for d, (role, kits) in zip(drones, roles):
        d.role, d.kits, d.drain_mult = role, kits, drain_mult(kits)
    return World(survivors, drones, wind=0.3, batt_mult=1.0, comms=True,
                 seed=seed, decoys=decoys)


AREA = dict()          # filled from --size (side of the square search area, m)


def area_overrides(side):
    if side is None or abs(side - 316.0) < 1:
        return {}
    return dict(WORLD_W=float(side), WORLD_H=float(side), HOME=(side / 2, side - 14.0))


def run(code, roles, defer, seed, trace=None):
    from swarm import Swarm
    old = _apply(dict(STUDY, DEFER_DELIVERY=defer, **AREA))
    try:
        world = build(roles, seed)
        sw = Swarm(world)
        t_cov = t_last = t_found_all = None
        served = 0
        while not sw.ended and world.t < config.MAX_TIME:
            sw.step(config.DT)
            if trace is not None and int(round(world.t / config.DT)) % 5 == 0:
                trace.append(snapshot(sw))
            if t_cov is None and sw.coverage.fraction() >= 0.999:
                t_cov = world.t
            r = sw.rescued()
            if r > served:
                served, t_last = r, world.t
            if t_found_all is None and sw.found() == len(world.survivors):
                t_found_all = world.t
        m = sw.metrics()
        return dict(strategy=code, seed=seed, mission_s=round(world.t, 1),
                    last_kit_s=round(t_last, 1) if t_last else None,
                    all_found_s=round(t_found_all, 1) if t_found_all else None,
                    search_done_s=round(t_cov, 1) if t_cov else None,
                    rescued=m["rescued"], total=m["total"], score=m["score"],
                    coverage=m["coverage"], outcome=m["outcome"],
                    min_batt=round(min(d.battery for d in world.drones), 1),
                    fast_bonus=world.t <= config.FAST_BONUS_S and m["rescued"] == m["total"])
    finally:
        _apply(old)
        config.DEFER_DELIVERY = False


def snapshot(sw):
    w = sw.world
    return dict(
        t=round(w.t, 1),
        drones=[(d.id, round(d.x, 1), round(d.y, 1), d.state, getattr(d, "role", "both"),
                 d.kits, round(d.battery, 1)) for d in w.drones],
        found=[(round(t.x, 1), round(t.y, 1), t.delivered) for t in sw.registry.tracks
               if t.confirmed and not t.rejected],
        served=[s.id for s in w.survivors if s.served],
        cov=round(sw.coverage.fraction(), 3))


def timings_from_log(path, with_drain=False):
    with open(path) as f:
        logs = json.load(f)
    out = {}
    for key in ("DESCEND_TO_CONFIRM_S", "DESCEND_TO_RELEASE_S", "CLIMB_AFTER_DROP_S", "LAND_S"):
        vals = []
        for lg in logs:
            v = lg.get("legs", {}).get(key)
            if not v:
                continue
            val = v.get("measured_s", v.get("from_rates_s"))
            if (key == "CLIMB_AFTER_DROP_S" and v.get("from_rates_s") and val
                    and val > 1.5 * v["from_rates_s"]):
                val = v["from_rates_s"]          # same rule as fieldtest.flight_log.advice
            vals.append(val)
        vals = [v for v in vals if v is not None]
        if vals:
            out[key] = round(st.median(vals), 1)
    if with_drain:
        d = [lg["battery"]["drain_pct_per_s"] for lg in logs if lg.get("battery", {}).get("drain_pct_per_s")]
        sp = [lg["cruise_speed"]["median"] for lg in logs if lg.get("cruise_speed")]
        if d:
            out["DRAIN_BASE"] = round(st.median(d), 4)
        if sp:
            out["SPEED"] = round(st.median(sp), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default="results/strategy_study")
    ap.add_argument("--size", type=float, default=316.0,
                    help="side of the square search area in m (316 = NIDAR 10 ha, 100 = 1 ha)")
    ap.add_argument("--from-log", default=None,
                    help="flight_log.json from fieldtest.flight_log: use the measured leg "
                         "timings (median over drones) instead of the built-in estimates")
    ap.add_argument("--with-drain", action="store_true",
                    help="with --from-log, also take DRAIN_BASE and SPEED from the log "
                         "(only for real-hardware logs; SITL batteries are not real)")
    args = ap.parse_args()
    if args.from_log:
        STUDY.update(timings_from_log(args.from_log, args.with_drain))
        print("timings from", args.from_log, {k: STUDY[k] for k in
              ("DESCEND_TO_CONFIRM_S", "DESCEND_TO_RELEASE_S", "CLIMB_AFTER_DROP_S", "LAND_S",
               "SPEED", "DRAIN_BASE")})
    AREA.update(area_overrides(args.size))
    print(f"search area {args.size:.0f} x {args.size:.0f} m, 10 survivors + 3 decoys, "
          f"{args.seeds} random layouts per strategy\n")
    os.makedirs(args.out, exist_ok=True)

    rows, summary = [], []
    for code, label, roles, defer in STRATEGIES:
        runs = [run(code, roles, defer, s) for s in range(args.seeds)]
        rows += runs
        ok = [r for r in runs if r["rescued"] == r["total"]]
        summary.append(dict(
            strategy=code, label=label,
            mission_s=round(st.mean(r["mission_s"] for r in runs), 1),
            mission_s_worst=max(r["mission_s"] for r in runs),
            last_kit_s=round(st.mean(r["last_kit_s"] for r in runs if r["last_kit_s"]), 1),
            all_found_s=round(st.mean(r["all_found_s"] for r in runs if r["all_found_s"]), 1)
            if any(r["all_found_s"] for r in runs) else None,
            rescued=round(st.mean(r["rescued"] for r in runs), 2),
            all_rescued_pct=round(100 * len(ok) / len(runs)),
            fast_bonus_pct=round(100 * sum(r["fast_bonus"] for r in runs) / len(runs)),
            score=round(st.mean(r["score"] for r in runs), 1),
            min_batt=min(r["min_batt"] for r in runs)))

    hdr = f"{'':4}{'mission':>9}{'worst':>7}{'last kit':>10}{'all found':>11}{'kits/10':>9}{'all%':>6}{'<15min%':>9}{'score':>7}{'minbat':>8}"
    print(hdr)
    for s in summary:
        print(f"{s['strategy']:4}{s['mission_s']:>8}s{s['mission_s_worst']:>6.0f}s"
              f"{s['last_kit_s']:>9}s{str(s['all_found_s']):>10}s{s['rescued']:>9}"
              f"{s['all_rescued_pct']:>5}%{s['fast_bonus_pct']:>8}%{s['score']:>7}{s['min_batt']:>7}%"
              f"   {s['label']}")
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out, "runs.csv"), "w") as f:
        cols = list(rows[0])
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")
    print(f"\nSaved {args.out}/summary.json and runs.csv")


if __name__ == "__main__":
    main()
