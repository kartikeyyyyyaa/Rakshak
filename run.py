"""Run one mission and print the result.

    python run.py                # calm baseline
    python run.py storm          # a named scenario
    python run.py drone_loss -v  # verbose: periodic status line
    python run.py --all          # run every scenario, print a summary table
    python run.py --failsafe-test   # trigger each failsafe on cue, show the log

Phase 0 has no GPU, no dataset and no dependencies beyond the standard
library -- it is the whole brain flying a mission in simulation.
"""

import sys

import config
import scenarios
from swarm import Swarm


def run_one(name, seed=0, verbose=False):
    world, kills = scenarios.build(name, seed=seed)
    swarm = Swarm(world, kill_events=kills)
    next_report = 0.0
    while not swarm.ended and world.t < config.MAX_TIME:
        swarm.step(config.DT)
        if verbose and world.t >= next_report:
            m = swarm.metrics()
            print(f"  t={m['time']:>5.1f}s  found={m['found']}/{m['total']}  "
                  f"rescued={m['rescued']}  cov={m['coverage']}%  "
                  f"drones={m['drones_alive']}/{m['drones_total']}")
            next_report += 5.0
    return swarm


def print_log(world):
    print("\n  Mission log")
    print("  " + "-" * 52)
    for (t, kind, msg) in world.events:
        print(f"  {t:>5.1f}s  [{kind:>7}]  {msg}")


def print_metrics(m):
    print("\n  Result")
    print("  " + "-" * 52)
    print(f"  outcome        : {m['outcome'].upper()}")
    print(f"  mission time   : {m['time']}s")
    print(f"  survivors found: {m['found']}/{m['total']}")
    print(f"  rescued (kits) : {m['rescued']}/{m['total']}  "
          f"({m['kits_used']} kits used)")
    print(f"  coverage       : {m['coverage']}%")
    print(f"  drones recovered: {m['drones_alive']}/{m['drones_total']}")
    if m.get("score_detail"):
        sc = m["score_detail"]
        print(f"  deliveries     : {m['deliveries']}  rejected false alarms: {m['rejected']}")
        print(f"  kit error mean : {m['kit_error_mean']} m   rings {sc['rings']}")
        print(f"  NIDAR score    : {sc['total']}/600  (detect {sc['detection']}, "
              f"deliver {sc['delivery']}, collab {sc['collaboration']}, "
              f"GCS {sc['single_gcs']}, fast {sc['fast_completion']}, "
              f"penalties -{sc['penalties']})")


def run_all(seed=0):
    print(f"\n{'scenario':<12} {'outcome':<9} {'time':>6} "
          f"{'found':>7} {'rescued':>8} {'cov':>5} {'drones':>7}")
    print("-" * 62)
    for name in scenarios.SCENARIOS:
        swarm = run_one(name, seed=seed)
        m = swarm.metrics()
        print(f"{name:<12} {m['outcome']:<9} {m['time']:>5.0f}s "
              f"{m['found']:>4}/{m['total']:<2} {m['rescued']:>5}/{m['total']:<2} "
              f"{m['coverage']:>4}% {m['drones_alive']:>3}/{m['drones_total']}")
    print()


def run_failsafe_test(seed=0):
    """Fire each failsafe on cue during a live mission and print the log."""
    from brain import failsafes
    world, kills = scenarios.build("calm", seed=seed)
    swarm = Swarm(world)
    schedule = [(3.0, "LINK_LOSS"), (7.0, "GEOFENCE"),
                (11.0, "LOW_BATTERY"), (20.0, "RECALL")]
    print("\nFailsafe test -- calm mission with scripted failsafes\n")
    print("  Registered failsafes:")
    for name, desc in failsafes.CATALOG:
        print(f"    - {name:<12} {desc}")
    while not swarm.ended and world.t < config.MAX_TIME:
        for (t_fire, name) in list(schedule):
            if world.t >= t_fire:
                if name == "RECALL":
                    swarm.recall()
                else:
                    failsafes.trigger(swarm.monitor, world, name)
                schedule.remove((t_fire, name))
        swarm.step(config.DT)
    print_log(swarm.world)
    print_metrics(swarm.metrics())


def main(argv):
    argv = list(argv)
    if "--mission" in argv:                    # fly inside an organiser mission file
        i = argv.index("--mission")
        from mission import mission_file
        m = mission_file.load(argv[i + 1])
        mission_file.apply_to_config(m, config)
        print(f"Mission file: {m.summary()}")
        del argv[i:i + 2]
        globals()["_MISSION"] = m
    report_dir = None
    if "--report" in argv:                     # write geotags.csv / .geojson / mission_report.json
        i = argv.index("--report")
        report_dir = argv[i + 1]
        del argv[i:i + 2]
    args = [a for a in argv[1:] if not a.startswith("-")]
    flags = [a for a in argv[1:] if a.startswith("-")]
    if "--all" in flags:
        run_all()
        return
    if "--failsafe-test" in flags:
        run_failsafe_test()
        return
    name = args[0] if args else "calm"
    verbose = "-v" in flags or "--verbose" in flags
    if name not in scenarios.SCENARIOS:
        print(f"unknown scenario '{name}'. "
              f"choose from: {', '.join(scenarios.SCENARIOS)}  (or --all)")
        return
    print(f"\nRescue Swarm brain -- scenario: {name}")
    swarm = run_one(name, verbose=verbose)
    print_log(swarm.world)
    print_metrics(swarm.metrics())
    if report_dir:
        from brain.report import write_report
        from flight.geo import ArenaFrame
        m = globals().get("_MISSION")
        frame = m.frame if m else ArenaFrame.from_home(23.2599, 77.4126)
        write_report(swarm, report_dir, frame=frame, mission=m)
        print(f"\n  Report written to {report_dir}/ (mission_report.json, geotags.csv, geotags.geojson)")


if __name__ == "__main__":
    main(sys.argv)
