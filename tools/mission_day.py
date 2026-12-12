"""Mission day, one command: pre-flight GO / NO-GO, operator confirmation, then the
autonomous mission, with everything logged in one folder.

    python tools/mission_day.py --connect COM5,COM6,COM7 \
        --mission missions/<organiser file>.plan --cells 4 --capacity 5200

What it does, in order:
  1. runs tools/preflight.py against every drone (links, GPS, battery, fence,
     failsafes, drone agent + model) and saves preflight.json;
  2. stops on NO-GO (unless --force, which is logged);
  3. waits for the operator to type GO (the only human input; --yes skips it,
     for SITL);
  4. starts fly.py: fence upload, GUIDED, arm, take off, search, deliver, land,
     with the GCS (ABORT / RECALL and live video) on --gcs;
  5. leaves preflight.json, fly.log, geotags.csv / .geojson and
     mission_report.json in runs/<date-time>/ and prints the result.

Nothing here touches autopilot settings: run tools/fc_setup.py --write the
day before (see docs/MISSION_DAY.md).
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_commands(a, out):
    py = sys.executable
    pre = [py, os.path.join(ROOT, "tools", "preflight.py"), "--connect", a.connect] + \
        (["--min-fps", str(a.min_fps)] if a.min_fps is not None else []) + \
        (["--fleet", a.fleet] if a.fleet else []) + (["--speed", str(a.speed)] if a.speed else []) + [
           "--link", a.link, "--baud", str(a.baud), "--json", os.path.join(out, "preflight.json")]
    if a.mission:
        pre += ["--mission", a.mission]
    if a.cells:
        pre += ["--cells", str(a.cells)]
    if a.capacity:
        pre += ["--capacity", str(a.capacity)]
    fly = [py, os.path.join(ROOT, "fly.py"), "--mavlink", a.connect, "--baud", str(a.baud),
           "--telemetry", a.telemetry,
           "--perception", "agent-" + a.link if a.link != "none" else "none",
           "--report", out, "--alt", str(a.alt)]
    if a.mission:
        fly += ["--mission", a.mission]
    if a.gcs:
        fly += ["--gcs", str(a.gcs)]
    if a.max_time:
        fly += ["--max-time", str(a.max_time)]
    if a.profile:
        fly += ["--profile", a.profile]
    return pre, fly


def run_logged(cmd, log_path, echo=True):
    """Run cmd, echo its output and keep a copy. Returns the exit code."""
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        try:
            for line in p.stdout:
                log.write(line)
                log.flush()
                if echo:
                    sys.stdout.write(line)
                    sys.stdout.flush()
            return p.wait()
        except KeyboardInterrupt:
            # Ctrl+C on the ground laptop: let fly.py shut down (it stops sending the
            # brain heartbeat, so every Pixhawk's GCS failsafe brings its drone home)
            p.terminate()
            p.wait(10)
            raise


def summary(out):
    path = os.path.join(out, "mission_report.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--connect", required=True,
                    help="comma-separated MAVLink URLs in drone order D1,D2,D3 (COM5 / /dev/ttyUSB0 / tcp:...)")
    ap.add_argument("--mission", help="organiser mission file (.plan / .kml / .csv)")
    ap.add_argument("--cells", type=int)
    ap.add_argument("--capacity", type=int, help="pack mAh")
    ap.add_argument("--baud", type=int, default=57600)
    ap.add_argument("--telemetry", choices=("lean", "all", "keep"), default="lean",
                    help="autopilot telemetry rates on the brain link (fly.py --telemetry)")
    ap.add_argument("--link", choices=("mavlink", "udp", "none"), default="mavlink",
                    help="how detections come down: tunnelled through the radio (default) or UDP")
    ap.add_argument("--alt", type=float, default=40.0)
    ap.add_argument("--gcs", type=int, default=8080, help="GCS port (0 = no GCS)")
    ap.add_argument("--max-time", type=float)
    ap.add_argument("--speed", type=float, help="cruise m/s if fc_setup --speed was used (pre-flight checks it)")
    ap.add_argument("--min-fps", type=float, default=None,
                    help="pre-flight detector frame rate for GO (default: from the search speed)")
    ap.add_argument("--fleet", help="fleet file for the pre-flight settings check "
                                    "(hardware/fleet_rakshakx.json = the parts list)")
    ap.add_argument("--profile", help="flight profile (default hardware/flight_profile.json if present)")
    ap.add_argument("--out", help="run folder (default runs/<date-time>)")
    ap.add_argument("--yes", action="store_true", help="no GO prompt (SITL / rehearsal)")
    ap.add_argument("--force", action="store_true", help="launch on NO-GO (logged; never in competition)")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    a = ap.parse_args(argv)
    if a.mission:                      # child processes run from the repo root
        a.mission = os.path.abspath(a.mission)
    if a.profile:
        a.profile = os.path.abspath(a.profile)

    out = os.path.abspath(a.out) if a.out else os.path.join(ROOT, "runs", dt.datetime.now().strftime("%Y-%m-%d_%H%M%S"))
    pre, fly = build_commands(a, out)
    if a.dry_run:
        print("preflight:", " ".join(pre))
        print("mission:  ", " ".join(fly))
        return 0
    os.makedirs(out, exist_ok=True)
    events = []

    def note(msg):
        stamp = dt.datetime.now().strftime("%H:%M:%S")
        events.append(f"{stamp}  {msg}")
        print(f"\n[mission_day {stamp}] {msg}")
        with open(os.path.join(out, "mission_day.log"), "a", encoding="utf-8") as f:
            f.write(events[-1] + "\n")

    note(f"run folder {out}")
    if not a.skip_preflight:
        note("pre-flight checks")
        code = run_logged(pre, os.path.join(out, "preflight.log"))
        if code != 0:
            note("pre-flight: NO-GO")
            if not a.force:
                print("\nFix the NO-GO items above and run this again. Nothing was armed.")
                return 1
            note("--force given: launching despite NO-GO")
        else:
            note("pre-flight: GO")
    else:
        note("pre-flight skipped (--skip-preflight)")

    if not a.yes:
        print("\nArea clear, safety switches off, RC on, kits loaded?")
        try:
            answer = input("Type GO to launch, anything else to stop: ").strip()
        except EOFError:
            answer = ""
        if answer.upper() != "GO":
            note("operator did not confirm: not launched")
            return 1
    note("LAUNCH: the mission is autonomous from here. GCS: ABORT / RECALL only"
         + (f" at http://localhost:{a.gcs}" if a.gcs else ""))
    t0 = time.monotonic()
    try:
        code = run_logged(fly, os.path.join(out, "fly.log"))
    except KeyboardInterrupt:
        note("Ctrl+C: brain stopped, drones fall back to their GCS failsafe (RTL)")
        return 130
    note(f"fly.py exited with {code} after {time.monotonic() - t0:.0f} s")
    rep = summary(out)
    if rep is not None:
        note(f"report: {rep.get('outcome')}, {len(rep.get('deliveries') or [])} kits delivered, "
             f"coverage {rep.get('coverage_pct')} %, {len(rep.get('survivors') or [])} geotags, "
             f"{rep.get('mission_time_s')} s")
    print(f"\nEverything for the judges is in {out}")
    return code


if __name__ == "__main__":
    sys.exit(main())
