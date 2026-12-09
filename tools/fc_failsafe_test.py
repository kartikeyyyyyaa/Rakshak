"""Prove the flight controller's own safety net works -- ArduPilot SITL ONLY.

Run tools/fc_setup.py --write on the SITL vehicle first, then:

    python tools/fc_failsafe_test.py --connect tcp:127.0.0.1:5760 --out evidence/fc_failsafe_<date>

Each test takes off, creates one failure and measures what the autopilot does
on its own, with no help from the brain:

  brain_crash  brain heartbeat stops          -> expect RTL within FS_GCS_TIMEOUT
  battery      simulated pack voltage drops   -> expect RTL (BATT_FS_LOW_ACT = 2)
  fence        commanded outside the polygon  -> expect RTL (FENCE_ACTION = 1)
  servo        kit release command            -> servo 9 goes to 1900 then back to 1100
  landing      LAND from cruise height        -> seconds to touchdown (strategy-study input)

Refuses to run on anything that is not SITL (it looks for SIM_* parameters):
these tests deliberately make a drone fail.
"""

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flight import fc_params as fp  # noqa: E402
from flight.geo import ArenaFrame  # noqa: E402
from flight.mavlink_fc import MavlinkFlightController  # noqa: E402


def wait(fc, did, cond, timeout, step=0.1):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        fc.poll()
        if cond(fc.telemetry(did)):
            return time.monotonic() - t0
        time.sleep(step)
    return None


def texts(m, seconds=0.0):
    out, t0 = [], time.monotonic()
    while True:
        x = m.recv_match(type="STATUSTEXT", blocking=False)
        if x is None:
            if time.monotonic() - t0 >= seconds:
                return out
            time.sleep(0.05)
            continue
        out.append(x.text)


def param(m, name, value=None):
    if value is not None:
        m.mav.param_set_send(m.target_system, m.target_component, name.encode(), float(value), 9)
    m.mav.param_request_read_send(m.target_system, m.target_component, name.encode(), -1)
    x = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=3)
    return None if x is None else x.param_value


def up(fc, did, alt):
    fc.arm_and_takeoff(did, alt)
    return wait(fc, did, lambda t: t.alt >= 0.92 * alt, 90)


def landed(fc, did, timeout=180):
    return wait(fc, did, lambda t: not t.armed, timeout)


def test_brain_crash(fc, did, alt):
    up(fc, did, alt)
    for _ in range(30):
        fc.poll(); time.sleep(0.1)
    fc.heartbeats = False                       # the brain "crashes"
    t = wait(fc, did, lambda tl: tl.mode == "RTL", 30)
    fc.heartbeats = True
    timeout = param(fc.links[did], "FS_GCS_TIMEOUT")
    res = dict(rtl_after_s=None if t is None else round(t, 1), fs_gcs_timeout_s=timeout,
               passed=t is not None and t <= (timeout or 5) + 3)
    landed(fc, did)
    return res


def test_battery(fc, did, alt):
    m = fc.links[did]
    low = param(m, "BATT_LOW_VOLT")
    timer = param(m, "BATT_LOW_TIMER")
    up(fc, did, alt)
    old = param(m, "SIM_BATT_VOLTAGE")
    param(m, "SIM_BATT_VOLTAGE", (low or 10.5) - 0.3)
    t = wait(fc, did, lambda tl: tl.mode == "RTL", (timer or 10) + 20)
    param(m, "SIM_BATT_VOLTAGE", old or 12.6)
    res = dict(low_volt=low, low_timer_s=timer, rtl_after_s=None if t is None else round(t, 1),
               passed=t is not None)
    landed(fc, did)
    return res


def test_fence(fc, did, alt, frame):
    # a 60 m square around home; then command a point 80 m north
    hx, hy = frame.to_local(*fc_home(fc, did))
    sq = [(hx - 30, hy - 30), (hx + 30, hy - 30), (hx + 30, hy + 30), (hx - 30, hy + 30)]
    ok = fc.upload_fence(did, [frame.to_gps(x, y) for x, y in sq])
    up(fc, did, alt)
    # 1) a GUIDED target outside the fence: ArduPilot should refuse to go there
    fc.goto(did, hx, hy - 80, alt)
    wait(fc, did, lambda tl: False, 8)
    tl = fc.telemetry(did)
    refused = math.hypot(tl.x - hx, tl.y - hy) < 10
    # 2) push it out with velocity commands (not destination-checked) -> breach -> RTL
    m, mav = fc.links[did], fc.mavutil.mavlink
    t0, t, far = time.monotonic(), None, 0.0
    while time.monotonic() - t0 < 45:
        if fc.telemetry(did).mode == "GUIDED":
            m.mav.set_position_target_local_ned_send(
                0, m.target_system, m.target_component, mav.MAV_FRAME_LOCAL_NED,
                0b110111000111, 0, 0, 0, 5.0, 0, 0, 0, 0, 0, 0, 0)     # 5 m/s north
        wait(fc, did, lambda tl: False, 0.3)
        tl = fc.telemetry(did)
        far = max(far, math.hypot(tl.x - hx, tl.y - hy))
        if tl.mode == "RTL":
            t = time.monotonic() - t0
            break
    res = dict(fence_accepted=bool(ok), outside_goto_refused=refused,
               rtl_after_s=None if t is None else round(t, 1),
               max_dist_from_home_m=round(far, 1), fence_half_width_m=30,
               passed=bool(ok) and refused and t is not None)
    landed(fc, did)
    param(fc.links[did], "FENCE_ENABLE", 0)     # leave the vehicle usable for other tests
    return res


def test_servo(fc, did):
    m = fc.links[did]
    seen = []
    fc.release_payload(did)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 3.0:
        fc.poll()
        x = m.recv_match(type=["SERVO_OUTPUT_RAW", "COMMAND_ACK"], blocking=True, timeout=0.2)
        if x is None:
            continue
        if x.get_type() == "SERVO_OUTPUT_RAW":
            v = getattr(x, f"servo{fp.RELEASE_SERVO}_raw", None)
            if v and (not seen or seen[-1] != v):
                seen.append(v)
    return dict(pwm_sequence=seen, passed=fp.PWM_RELEASE in seen and seen[-1] == fp.PWM_HOLD)


def test_landing(fc, did, alt):
    up(fc, did, alt)
    for _ in range(20):
        fc.poll(); time.sleep(0.1)
    fc.land(did)
    t = landed(fc, did)
    return dict(from_alt_m=alt, seconds_to_disarm=None if t is None else round(t, 1),
                study_assumed_s=39.1, passed=t is not None)


_home = {}


def fc_home(fc, did):
    if did not in _home:
        wait(fc, did, lambda t: True, 2)
        c = fc.cache[did]
        _home[did] = (c["lat"], c["lon"])
    return _home[did]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--connect", default="tcp:127.0.0.1:5760")
    ap.add_argument("--alt", type=float, default=20.0)
    ap.add_argument("--land-alt", type=float, default=40.0)
    ap.add_argument("--tests", default="servo,brain_crash,battery,fence,landing")
    ap.add_argument("--out", default="results/fc_failsafe")
    a = ap.parse_args(argv)

    from pymavlink import mavutil
    probe = mavutil.mavlink_connection(a.connect, source_system=200)
    probe.wait_heartbeat(timeout=30)
    if param(probe, "SIM_SPEEDUP") is None:
        raise SystemExit("not ArduPilot SITL (no SIM_SPEEDUP parameter): refusing to run failsafe tests")
    probe.close()

    fc = MavlinkFlightController([a.connect], frame=ArenaFrame(0.0, 0.0))   # re-anchored on home below
    did = fc.drone_ids()[0]
    # GLOBAL_POSITION_INT reports 0,0 until the GPS/EKF has a fix: wait for a real one
    wait(fc, did, lambda t: fc.cache[did]["lat"] and abs(fc.cache[did]["lat"]) > 0.01, 120)
    frame = ArenaFrame(*fc_home(fc, did))
    fc.frame = frame
    results = {}
    for name in a.tests.split(","):
        print(f"--- {name}")
        if name == "brain_crash":
            r = test_brain_crash(fc, did, a.alt)
        elif name == "battery":
            r = test_battery(fc, did, a.alt)
        elif name == "fence":
            r = test_fence(fc, did, a.alt, frame)
        elif name == "servo":
            r = test_servo(fc, did)
        elif name == "landing":
            r = test_landing(fc, did, a.land_alt)
        else:
            continue
        r["autopilot_said"] = texts(fc.links[did])[-8:]
        results[name] = r
        print(json.dumps({k: v for k, v in r.items() if k != "autopilot_said"}))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "fc_failsafe.json"), "w") as f:
        json.dump(results, f, indent=1)
    lines = ["# Flight-controller failsafe test (ArduPilot SITL)", "",
             "| test | passed | result |", "|---|---|---|"]
    for k, r in results.items():
        detail = ", ".join(f"{a}={b}" for a, b in r.items() if a not in ("passed", "autopilot_said"))
        lines.append(f"| {k} | {'yes' if r['passed'] else 'NO'} | {detail} |")
    with open(os.path.join(a.out, "fc_failsafe.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    fc.close()
    return 0 if all(r["passed"] for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
