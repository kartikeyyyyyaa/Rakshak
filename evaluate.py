"""Phase 5 -- evaluate the brain across situations, over many seeds.

Training will come later; this is the scoreboard that training optimises
against and that proves an improvement is real (not luck on one seed). It runs
every scenario over N random seeds and reports mean end-to-end metrics --
rescued, time, coverage, drones recovered, and double-deliveries (should be
zero). Results are printed and saved to results/ as CSV + JSON.

    python3 evaluate.py                 # all scenarios, 10 seeds each
    python3 evaluate.py --seeds 25
    python3 evaluate.py --scenario storm --seeds 50

Swap in a trained detector or a LearnedPolicy later and re-run: if these
numbers don't move, the change wasn't worth shipping.
"""

import argparse
import json
import os
import statistics as st

import config
import scenarios
from swarm import Swarm


def run_seed(name, seed):
    world, kills = scenarios.build(name, seed=seed)
    swarm = Swarm(world, kill_events=kills)
    while not swarm.ended and world.t < config.MAX_TIME:
        swarm.step(config.DT)
    return swarm.metrics()


def summarise(name, seeds):
    runs = [run_seed(name, s) for s in range(seeds)]
    total = runs[0]["total"]
    rescued = [r["rescued"] for r in runs]
    doubles = [max(0, r["kits_used"] - r["rescued"]) for r in runs]
    return {
        "scenario": name,
        "seeds": seeds,
        "survivors": total,
        "rescued_mean": round(st.mean(rescued), 2),
        "rescued_rate": round(100 * st.mean(rescued) / max(1, total)),
        "time_mean": round(st.mean(r["time"] for r in runs), 1),
        "coverage_mean": round(st.mean(r["coverage"] for r in runs)),
        "drones_mean": round(st.mean(r["drones_alive"] for r in runs), 2),
        "double_deliveries": round(st.mean(doubles), 2),
        "success_rate": round(100 * sum(
            1 for r in runs if r["outcome"] == "success") / seeds),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--scenario", default=None)
    args = ap.parse_args()

    names = [args.scenario] if args.scenario else list(scenarios.SCENARIOS)
    rows = [summarise(n, args.seeds) for n in names]

    hdr = (f"{'scenario':<12}{'resc%':>7}{'resc/n':>9}{'time':>8}"
           f"{'cov%':>7}{'drones':>8}{'dbl':>6}{'succ%':>7}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['scenario']:<12}{r['rescued_rate']:>6}%"
              f"{r['rescued_mean']:>6}/{r['survivors']:<2}{r['time_mean']:>7}s"
              f"{r['coverage_mean']:>6}%{r['drones_mean']:>8}"
              f"{r['double_deliveries']:>6}{r['success_rate']:>6}%")
    print()

    os.makedirs("results", exist_ok=True)
    with open("results/eval.json", "w") as f:
        json.dump(rows, f, indent=2)
    with open("results/eval.csv", "w") as f:
        cols = list(rows[0].keys())
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")
    print("Saved results/eval.json and results/eval.csv")


if __name__ == "__main__":
    main()
