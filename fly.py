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
    ap.add_argument("--survivors", type=int, default=6, help="--fake only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kill", action="append", help="disable a drone, e.g. D2@20")
    ap.add_argument("--max-time", type=float, default=config.MAX_TIME)
    ap.add_argument("--realtime", action="store_true",
                    help="pace the loop at wall-clock time (always on for --mavlink)")
    args = ap.parse_args()

    sensor = None
    if args.fake:
        from flight.fake_fc import FakeFlightController, SyntheticSensor
        fc = FakeFlightController(wind=args.wind)
        sensor = SyntheticSensor(n=args.survivors, seed=args.seed)
        realtime = args.realtime
    else:
        if args.home_lat is None or args.home_lon is None:
            ap.error("--mavlink needs --home-lat and --home-lon (surveyed pad position)")
        from flight.geo import ArenaFrame
        from flight.mavlink_fc import MavlinkFlightController
        frame = ArenaFrame.from_home(args.home_lat, args.home_lon)
        fc = MavlinkFlightController(args.mavlink.split(","), frame)
        realtime = True

    world = LinkedWorld(fc, alt=args.alt, wind=args.wind, seed=args.seed)
    swarm = Swarm(world, kill_events=parse_kills(args.kill), perceive=sensor)

    # 1. take off
    print(f"Taking off {len(world.drones)} drones to {args.alt:.0f} m ...")
    for d in world.drones:
        fc.arm_and_takeoff(d.id, args.alt)
    t0 = time.monotonic()
    while True:
        fc.poll()
        world.sync()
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
        while not swarm.ended and world.t < args.max_time:
            tick = time.monotonic()
            fc.poll()
            world.sync()
            swarm.step(config.DT)
            for d in world.drones:
                st0, k0 = prev[d.id]
                if d.kits < k0:
                    fc.release_payload(d.id)
                    if sensor:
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

    # let everyone finish landing
    for _ in range(600):
        fc.poll()
        if all(fc.telemetry(d.id).landed for d in world.drones):
            break
        if realtime:
            time.sleep(config.DT)

    m = swarm.metrics()
    print("\nMission log")
    for (t, kind, msg) in world.events:
        print(f"  {t:5.1f}s  [{kind:>8}]  {msg}")
    print(f"\nResult: {m['outcome']}  delivered {m['delivered']} kits  "
          f"coverage {m['coverage']}%  drones up {m['drones_alive']}/{m['drones_total']}")
    if sensor:
        print(f"Ground truth (fake fleet only): {sum(sensor.served)}/{len(sensor.people)} "
              f"hidden survivors actually reached")
    fc.close()


if __name__ == "__main__":
    main()
