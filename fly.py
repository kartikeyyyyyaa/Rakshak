"""Fly the brain on vehicles -- the same brain, a different world.

    python fly.py --fake                       # software-in-the-loop, no hardware
    python fly.py --fake --kill D2@20 --survivors 8
    python fly.py --mavlink udpin:127.0.0.1:14550,udpin:127.0.0.1:14560,udpin:127.0.0.1:14570 \
                  --home-lat 23.2599 --home-lon 77.4126       # ArduPilot SITL / real drones

What happens:
  1. every vehicle arms and climbs to mission altitude
  2. each tick: pull telemetry -> step the brain -> turn its intent into commands
       * movement      -> guided goto (LinkedWorld.move_toward)
       * a kit used    -> release_payload
       * LANDED / DEAD -> land (DEAD = disabled or failsafe: put it down now)
       * operator ABORT -> land everyone immediately
  3. Ctrl+C at any time = emergency recall: every vehicle is sent RTL

Perception: --fake uses the fake controller's hidden survivors + synthetic
sensor. With --mavlink there are no cameras wired in yet (plug RealPerception
from detector/adapter.py into `perceive`), so the swarm will fly its search
pattern and failsafes, but will not detect anyone. Read flight/FLIGHT.md first.
"""

import argparse
import os
import time

import config
from swarm import Swarm
from flight.linked_world import LinkedWorld


def parse_kills(items):
    out = []
    for it in items or []:
        did, t = it.split("@")
        out.append((float(t), did))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fake", action="store_true", help="software-in-the-loop fleet")
    g.add_argument("--mavlink", help="comma-separated MAVLink URLs, one per drone")
    ap.add_argument("--home-lat", type=float, help="pad latitude (mavlink)")
    ap.add_argument("--home-lon", type=float, help="pad longitude (mavlink)")
    ap.add_argument("--alt", type=float, default=config.ALT_NOMINAL)
    ap.add_argument("--wind", type=float, default=0.15, help="planning estimate 0-1")
    ap.add_argument("--batt-mult", type=float, default=0.4,
                    help="--fake only: battery drain multiplier (sim time is compressed)")
    ap.add_argument("--mission", help="organiser mission file: sets the arena, pad and "
                                      "uploads the polygon geofence to every flight controller")
    ap.add_argument("--perception", choices=["none", "udp", "agent-udp", "agent-mavlink"],
                    default="none",
                    help="udp: take detections from rakshak-ml's service on each drone "
                         "(port 14650 + 10 * index)")
    ap.add_argument("--report", help="write geotags.csv / geojson / mission_report.json here")
    ap.add_argument("--baud", type=int, default=57600,
                    help="serial telemetry radios (SiK/RFD900 default 57600); ignored for tcp/udp")
    ap.add_argument("--telemetry", choices=("lean", "all", "keep"), default="lean",
                    help="autopilot telemetry on the brain's link: lean = only what the brain uses "
                         "(4.5 kbit/s per drone, fits SiK / ExpressLRS MAVLink); all = every stream at "
                         "10 Hz (80 kbit/s); keep = leave the rates alone (mavlink-router on the Pi)")
    ap.add_argument("--profile", help="real drone's speed / battery / leg times "
                    "(fieldtest.flight_log --profile); default hardware/flight_profile.json "
                    "if it exists. --mavlink only")
    ap.add_argument("--gcs", type=int, metavar="PORT",
                    help="serve the single-operator GCS on this port (ABORT / RECALL only)")
    ap.add_argument("--survivors", type=int, default=6, help="--fake only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kill", action="append", help="disable a drone, e.g. D2@20")
    ap.add_argument("--max-time", type=float, default=None,
                    help="hard stop, s (default config.MAX_TIME; 30 min with a flight profile)")
    ap.add_argument("--realtime", action="store_true",
                    help="pace the loop at wall-clock time (always on for --mavlink)")
    args = ap.parse_args()

    mission = None
    if args.mission:
        from mission import mission_file
        home = (args.home_lat, args.home_lon) if args.home_lat is not None else None
        mission = mission_file.load(args.mission, home=home)
        mission_file.apply_to_config(mission, config)
        print(f"Mission {mission.mission_id}: {mission.area_ha:.2f} ha, "
              f"{len(mission.boundary_ll)} vertices, pad {mission.home_ll}")
        for w_ in mission.warnings:
            print(f"  WARNING: {w_}")

    sensor = None
    frame = None
    if args.fake:
        from flight.fake_fc import FakeFlightController, SyntheticSensor
        fc = FakeFlightController(wind=args.wind, batt_mult=args.batt_mult)
        sensor = SyntheticSensor(n=args.survivors, seed=args.seed)
        realtime = args.realtime
        frame = mission.frame if mission is not None else None
    else:
        from flight.geo import ArenaFrame
        from flight.mavlink_fc import MavlinkFlightController
        from flight import profile as fprofile
        ppath = args.profile or (fprofile.DEFAULT_PATH if os.path.exists(fprofile.DEFAULT_PATH) else None)
        if ppath:
            prof = fprofile.load(ppath)
            fprofile.apply(prof)
            print(f"flight profile {ppath}: {fprofile.describe(prof)}")
        else:
            print("WARNING: no flight profile -- battery planning uses SIMULATOR numbers "
                  f"({config.DRAIN_BASE} %/s, {config.SPEED} m/s). Make one from a test flight: "
                  "python -m fieldtest.flight_log <log>.BIN --profile hardware/flight_profile.json")
        if mission is not None:
            frame = mission.frame
        elif args.home_lat is None or args.home_lon is None:
            ap.error("--mavlink needs --mission, or --home-lat and --home-lon (surveyed pad)")
        else:
            frame = ArenaFrame.from_home(args.home_lat, args.home_lon)
        fc = MavlinkFlightController(args.mavlink.split(","), frame, baud=args.baud,
                                     telemetry=args.telemetry)
        realtime = True
        if mission is not None:
            for did in fc.drone_ids():
                ok = fc.upload_fence(did, mission.boundary_ll)
                print(f"{did}: geofence upload {'OK' if ok else 'FAILED -- do not arm'}")
                if not ok:
                    raise SystemExit("geofence upload failed: fix the link and retry")

    world = LinkedWorld(fc, alt=args.alt, wind=args.wind, seed=args.seed,
                        batt_mult=args.batt_mult if args.fake else 1.0)
    links = {}
    if args.perception == "udp":
        from flight.perception_link import PerceptionLink, make_perceive
        for k, did in enumerate(fc.drone_ids()):
            links[did] = PerceptionLink(did, pose_at=lambda t, d=did: fc.pose_at(d, t),
                                        port=config.PERCEPTION_PORT + 10 * k,
                                        height_port=config.HEIGHT_PORT + 10 * k,
                                        mission_clock=lambda: world.t)
        sensor = make_perceive(links)
        world.confirm = lambda d, t: links[d.id].confirm(t) if d.id in links else (True, None)
    elif args.perception.startswith("agent"):
        # detector + projection on each drone's Pi (flight/drone_agent.py); only GPS fixes
        # come down, over UDP (agent-udp) or tunnelled through the Pixhawk (agent-mavlink)
        from flight.agent_link import AgentLink
        from flight.perception_link import make_perceive
        for k, did in enumerate(fc.drone_ids()):
            if args.perception == "agent-udp":
                links[did] = AgentLink(did, frame, udp_port=config.AGENT_PORT + 10 * k,
                                       mission_clock=lambda: world.t)
            else:
                links[did] = AgentLink(did, frame, inbox=lambda d=did: fc.tunnel_payloads(d),
                                       mission_clock=lambda: world.t)
        # magazine microswitch count from each drone's agent (None if not fitted)
        world.bay_count = lambda d: links[d.id].bay if d.id in links else None
        sensor = make_perceive(links)
        world.confirm = lambda d, t: links[d.id].confirm(t) if d.id in links else (True, None)
    swarm = Swarm(world, kill_events=parse_kills(args.kill), perceive=sensor)
    gcs = None
    if args.gcs:
        from gcs.server import GCS
        gcs = GCS(swarm, port=args.gcs, frame=frame,
                  video_ports={did: config.PERCEPTION_PORT + 1 + 10 * k
                               for k, did in enumerate(fc.drone_ids())}).start()

    # 1. take off
    print(f"Taking off {len(world.drones)} drones to {args.alt:.0f} m ...")
    for d in world.drones:
        fc.arm_and_takeoff(d.id, args.alt)
    t0 = time.monotonic()
    while True:
        fc.poll()
        world.sync()
        if gcs is not None:
            gcs.update()
        if all(getattr(d, "alt", 0) >= 0.9 * args.alt for d in world.drones):
            break
        if realtime:
            time.sleep(config.DT)
            if time.monotonic() - t0 > 90:
                raise SystemExit("takeoff timed out -- check the vehicles, then retry")
    print("All drones at altitude. Mission running (Ctrl+C = emergency recall).")

    # 2. fly the mission
    prev = {d.id: (d.state, d.kits) for d in world.drones}
    aborted_sent, next_status = False, 0.0
    try:
        max_time = args.max_time or config.MAX_TIME
        while not swarm.ended and world.t < max_time:
            tick = time.monotonic()
            fc.poll()
            world.sync()
            swarm.step(config.DT)
            if gcs is not None:
                for c in gcs.update():
                    print(f"GCS operator: {c}")
                    swarm.abort() if c == "ABORT" else swarm.recall()
            for d in world.drones:
                st0, k0 = prev[d.id]
                if d.kits < k0:
                    fc.release_payload(d.id)
                    if args.fake and sensor:
                        sensor.serve_near(d.x, d.y)
                if d.state != st0 and d.state in ("LANDED", "DEAD"):
                    fc.land(d.id)
                prev[d.id] = (d.state, d.kits)
            if swarm.monitor.aborted and not aborted_sent:
                for d in world.drones:
                    fc.land(d.id)
                aborted_sent = True
            if world.t >= next_status:
                m = swarm.metrics()
                print(f"  t={world.t:5.1f}s  delivered={m['delivered']}  cov={m['coverage']}%  "
                      + "  ".join(f"{d.id}:{d.state[:4]} {d.battery:4.0f}%" for d in world.drones))
                next_status += 5.0
            if realtime:
                time.sleep(max(0.0, config.DT - (time.monotonic() - tick)))
    except KeyboardInterrupt:
        print("\nEMERGENCY RECALL -- sending every vehicle RTL")
        for d in world.drones:
            try:
                fc.rtl(d.id)
            except Exception as e:                       # keep going for the others
                print(f"  {d.id}: RTL failed: {e}")
        fc.close()
        return

    if not swarm.ended and not args.fake:
        # hard time limit with drones still up: hand each one to its autopilot's RTL
        # (own height layer) rather than leaving it hovering at its last waypoint
        print(f"\nHARD TIME LIMIT {max_time:.0f} s -- sending every airborne vehicle RTL")
        world._log("failsafe", "hard time limit: autopilot RTL for every airborne drone")
        for d in world.drones:
            if d.state not in ("LANDED", "DEAD"):
                try:
                    fc.rtl(d.id)
                except Exception as e:
                    print(f"  {d.id}: RTL failed: {e}")
    # let everyone finish landing
    for _ in range(600):
        fc.poll()
        if all(fc.telemetry(d.id).landed for d in world.drones):
            break
        if realtime:
            time.sleep(config.DT)

    if args.report:
        from brain.report import write_report
        write_report(swarm, args.report, frame=frame, mission=mission)
        print(f"report written to {args.report}/")
    m = swarm.metrics()
    print("\nMission log")
    for (t, kind, msg) in world.events:
        print(f"  {t:5.1f}s  [{kind:>8}]  {msg}")
    print(f"\nResult: {m['outcome']}  delivered {m['delivered']} kits  "
          f"coverage {m['coverage']}%  drones up {m['drones_alive']}/{m['drones_total']}")
    if args.fake and sensor:
        print(f"Ground truth (fake fleet only): {sum(sensor.served)}/{len(sensor.people)} "
              f"hidden survivors actually reached")
    fc.close()


if __name__ == "__main__":
    main()
