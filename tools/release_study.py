"""Release height study: fixed RELEASE_ALT vs the adaptive release height
(brain/release_height.py), on the strategy-study mission (10 survivors, 3
all-rounders, real vertical leg times), over many seeds and wind levels; and
with trees / roofs over some drop spots (the drone cannot reach 4 m there).

    python3 tools/release_study.py --seeds 20 --out evidence/release_height_2026-12-11
"""

import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from tools import strategy_study as ss  # noqa: E402

ROLES = [("both", 4), ("both", 4), ("both", 4)]
WINDS = (0.05, 0.3, 0.6, 0.9)            # sim wind; x WIND_REF_MS = 0.3 / 1.8 / 3.6 / 5.4 m/s


def one(seed, wind, adaptive, obstacles=0.0, time_value=None):
    from swarm import Swarm
    from brain.scoring import score
    over = dict(ss.STUDY, RELEASE_ADAPTIVE=adaptive, SIM_OBSTACLE_FRAC=obstacles)
    if time_value is not None:
        over["DROP_TIME_VALUE"] = time_value
    old = ss._apply(over)
    try:
        world = ss.build(ROLES, seed)
        world.wind = wind
        sw = Swarm(world)
        while not sw.ended and world.t < config.MAX_TIME:
            sw.step(config.DT)
        sc = score(world, sw.registry)
        hs = [e.release_h for e in sw.payload.events if e.release_h is not None]
        errs = [s.kit_error for s in world.survivors if s.kit_error is not None]
        return dict(mission_s=world.t, kit_points=sc["delivery"], rescued=sw.rescued(),
                    total=len(world.survivors), mean_h=st.mean(hs) if hs else None,
                    mean_err=st.mean(errs) if errs else None,
                    blocked=sum(1 for (_, k, m) in world.events if k == "drop" and "cannot get below" in m))
    finally:
        ss._apply(old)


def summary(rows):
    f = lambda k: round(st.mean(r[k] for r in rows if r[k] is not None), 2)  # noqa: E731
    return dict(mission_s=f("mission_s"), kit_points=f("kit_points"), rescued=f("rescued"),
                mean_release_h=f("mean_h"), mean_kit_err_m=f("mean_err"),
                blocked_per_mission=f("blocked"), all_rescued_pct=round(
                    100 * sum(r["rescued"] == r["total"] for r in rows) / len(rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out")
    a = ap.parse_args()
    res = []
    cases = [(f"fixed {config.RELEASE_ALT:.0f} m", False, 0.0, None),
             (f"adaptive (DROP_TIME_VALUE {config.DROP_TIME_VALUE})", True, 0.0, None),
             ("adaptive, time-hungry (0.1)", True, 0.0, 0.1)]
    for wind in WINDS:
        for label, adaptive, obst, lam in cases:
            rows = [one(s, wind, adaptive, obst, lam) for s in range(a.seeds)]
            res.append(dict(wind_ms=round(wind * config.WIND_REF_MS, 1), case=label, **summary(rows)))
            print(res[-1], flush=True)
    for label, adaptive in ((f"fixed {config.RELEASE_ALT:.0f} m", False), ("adaptive", True)):
        rows = [one(s, 0.3, adaptive, 0.3) for s in range(a.seeds)]
        res.append(dict(wind_ms=round(0.3 * config.WIND_REF_MS, 1),
                        case=f"{label}, trees over 30 % of drop spots" + (" (+ new cannot-reach fallback)" if not adaptive else ""), **summary(rows)))
        print(res[-1], flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "summary.json"), "w") as f:
            json.dump(dict(seeds=a.seeds, study=ss.STUDY, results=res), f, indent=1, default=str)
        L = ["| wind m/s | case | kit points (of 200) | kit error m | release h m | mission s | "
             "all rescued | blocked drops / mission |", "|---|---|---|---|---|---|---|---|"]
        for r in res:
            L.append(f"| {r['wind_ms']} | {r['case']} | {r['kit_points']} | {r['mean_kit_err_m']} | "
                     f"{r['mean_release_h']} | {r['mission_s']} | {r['all_rescued_pct']} % | "
                     f"{r['blocked_per_mission']} |")
        with open(os.path.join(a.out, "table.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        print("\n".join(L))


if __name__ == "__main__":
    main()
