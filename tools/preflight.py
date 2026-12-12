"""Pre-flight GO / NO-GO for every drone, from the ground laptop. Changes nothing.

    python tools/preflight.py --connect COM5,COM6,COM7 --link mavlink
    python tools/preflight.py --connect udp:0.0.0.0:14550 --ids D2 --link udp --cells 6

Per drone, in about 30 s:
  link        heartbeat from the autopilot, disarmed, mode
  gps         3D fix or better, >= 10 satellites, HDOP <= 1.5
  battery     >= 4.0 V per cell (a fresh pack)
  settings    every flight/fc_params.py setting as required (tools/fc_setup.py --write fixes it)
  prearm      the autopilot's own pre-arm checks pass (its failure text is shown)
  perception  the drone agent reports the detector "ok", frames arriving, model checksum
              (the same model on every drone)
  radio       RADIO_STATUS RSSI and remote RSSI, if the radio reports them

Exit code 0 only if every drone is GO. Use it as the last step of the 5-minute setup.
"""

import argparse
import math
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from flight import fc_params as fp  # noqa: E402
from flight import fix_wire  # noqa: E402
from tools.fc_setup import fleet_info, read_all  # noqa: E402

PREARM_BIT = 0x10000000          # MAV_SYS_STATUS_PREARM_CHECK


MIN_FPS = None           # detector frames/s needed for GO; None = from the search speed (fps_needed)
SPEED = None             # WP_SPD the autopilots were set to (fc_setup --speed); None = default 10

def along_track_m(alt=None):
    """Ground length of one camera frame along the flight direction (40 m: 29 m)."""
    alt = alt or config.SCOUT_ALT
    across = 2 * alt * math.tan(math.radians(config.CAM_HFOV_DEG / 2))
    return across * config.CAM_H / config.CAM_W


def fps_needed(speed_ms, alt=None):
    """Frames/s so every point on the ground is seen in VIEWS_MIN frames."""
    return config.VIEWS_MIN * speed_ms / along_track_m(alt)


def max_search_speed(fps, alt=None):
    return fps * along_track_m(alt) / config.VIEWS_MIN


def check_drone(m, did, k, n, cells, cap, agent_udp=None, link="mavlink", listen_s=6.0, hw=None):
    from pymavlink import mavutil
    mav = mavutil.mavlink
    res = {}
    hb = m.wait_heartbeat(timeout=10)
    if hb is None:
        return {"link": (False, "no heartbeat")}
    armed = bool(hb.base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED)
    res["link"] = (not armed, f"{mavutil.mode_string_v10(hb)}, {'ARMED' if armed else 'disarmed'}")
    m.mav.request_data_stream_send(m.target_system, m.target_component,
                                   mav.MAV_DATA_STREAM_ALL, 4, 1)
    # Talk like the brain: we connect as its sysid (245), and the Pixhawk's GCS
    # failsafe watches that id. Without our heartbeat it would (rightly) report
    # "PreArm: GCS failsafe on". Heartbeat for 3 s, then ask for the pre-arm checks.
    last_hb = [0.0]

    def heartbeat():
        if time.monotonic() - last_hb[0] >= 1.0:
            last_hb[0] = time.monotonic()
            m.mav.heartbeat_send(mav.MAV_TYPE_ONBOARD_CONTROLLER, mav.MAV_AUTOPILOT_INVALID,
                                 0, 0, mav.MAV_STATE_ACTIVE)
    t_hb = time.monotonic()
    while time.monotonic() - t_hb < 3.0:
        heartbeat()
        m.recv_match(blocking=True, timeout=0.2)
    m.mav.command_long_send(m.target_system, m.target_component, 401, 0, 0, 0, 0, 0, 0, 0, 0)
    gps = batt = radio = sys_status = None
    texts, status, frames0, t_frames0 = [], None, None, None
    t0 = time.monotonic()
    while time.monotonic() - t0 < listen_s:
        heartbeat()
        x = m.recv_match(blocking=True, timeout=0.2)
        if agent_udp is not None:
            try:
                while True:
                    data, _ = agent_udp.recvfrom(4096)
                    _agent_msg(data, did)
            except (BlockingIOError, OSError):
                pass
        if x is None:
            continue
        t = x.get_type()
        if t == "GPS_RAW_INT":
            gps = x
        elif t == "SYS_STATUS":
            sys_status = x
            batt = x.voltage_battery / 1000.0
        elif t == "RADIO_STATUS":
            radio = x
        elif t == "STATUSTEXT" and ("PreArm" in x.text or "Arm" in x.text):
            texts.append(x.text)
        elif t == "TUNNEL" and x.payload_type == fix_wire.TUNNEL_PAYLOAD_TYPE:
            _agent_msg(bytes(x.payload[:x.payload_length]), did)
    st = _AGENT.get(did)
    if gps is None:
        res["gps"] = (False, "no GPS_RAW_INT")
    else:
        ok = gps.fix_type >= 3 and gps.satellites_visible >= 10 and gps.eph / 100.0 <= 1.5
        res["gps"] = (ok, f"fix {gps.fix_type}, {gps.satellites_visible} sats, HDOP {gps.eph / 100.0:.2f}")
    if batt is None:
        res["battery"] = (False, "no SYS_STATUS")
    elif cells:
        per = batt / cells
        res["battery"] = (per >= 4.0, f"{batt:.2f} V = {per:.2f} V/cell ({cells}S)")
    else:
        res["battery"] = (True, f"{batt:.2f} V (give --cells or fill hardware/fleet.json to check)")
    params = read_all(m, timeout=30)
    rows = fp.compare(fp.settings_for(k, n, cells, cap, speed=SPEED, hw=hw), params)
    # informational: release height (brain/release_height.py) needs the EKF wind
    # estimate, which a multicopter only makes with drag fusion; without it every
    # kit goes from RELEASE_ALT, and a downward radar/lidar measures the surface
    drag = params.get("EK3_DRAG_BCOEF_X", 0) or 0
    res["wind estimate"] = (True, f"on (EK3_DRAG_BCOEF_X {drag:g})" if drag > 1.0 else
                            "off (set EK3_DRAG_BCOEF_X/Y + EK3_DRAG_MCOEF): kits released at "
                            f"{config.RELEASE_ALT:g} m")
    rng = params.get("RNGFND1_TYPE", 0) or 0
    res["rangefinder"] = (True, f"type {rng:g}, orient {params.get('RNGFND1_ORIENT', '?')}" if rng else
                          "none: release heights are measured from home level")
    bad = [r for r in rows if r.status in ("differs", "missing", "check-failed")]
    res["settings"] = (not bad, "all as required" if not bad else
                       "; ".join(f"{r.param or r.key} has {r.have} want {r.want}" for r in bad[:4]) +
                       (f" (+{len(bad) - 4} more)" if len(bad) > 4 else ""))
    healthy = sys_status is not None and bool(sys_status.onboard_control_sensors_health & PREARM_BIT)
    res["prearm"] = (healthy, "passing" if healthy else (texts[-1] if texts else "not passing"))
    if st is None:
        res["perception"] = (False, f"no drone-agent status over {link} (is rakshak-agent@{did} running?)")
    else:
        fps = st.get("fps")
        need = MIN_FPS if MIN_FPS is not None else fps_needed(SPEED or 10.0)
        ok = st["state"] == "ok" and (fps is None or fps >= need)
        msg = (f"{st['state']}, model {st['model'] or '?'}, "
               f"{st['frames']} frames" + (f", {fps:.2f} fps" if fps is not None else ""))
        if fps is not None:
            msg += (f" (need {need:.2f} at {SPEED or 10.0:g} m/s; this detector allows up to "
                    f"{max_search_speed(fps):.1f} m/s"
                    + (f" -> fc_setup --speed {max_search_speed(fps):.0f}" if fps < need else "") + ")")
        res["perception"] = (ok, msg)
        # informational: a missing switch or video link does not block the flight
        res["kit switch"] = (True, "no sensor fitted (jams found by the camera only)"
                             if st.get("bay") is None else f"fitted, {st['bay']} kits counted out")
        res["video"] = (True, "not forwarded (telemetry radio only: GCS shows no live video)"
                        if not st.get("video") else f"{st['video']} frames sent to the GCS")
    if radio is not None:
        res["radio"] = (radio.rssi > 0, f"RSSI {radio.rssi}, remote {radio.remrssi}, "
                                        f"noise {radio.noise}, rx errors {radio.rxerrors}")
    return res


_AGENT = {}


def _agent_msg(payload, did):
    try:
        msg = fix_wire.decode(payload)
    except ValueError:
        return
    if msg["kind"] != "status":
        return
    now = time.monotonic()
    prev = _AGENT.get(did)
    # frame rate over everything heard so far (>= 2 s), not between two status
    # messages: those come once a second, so a slow detector would read 0 fps
    first = (prev or {}).get("first")
    if first is None or msg["frames"] < first[1]:
        first = (now, msg["frames"])
    fps = None
    if now - first[0] >= 2.0:
        fps = (msg["frames"] - first[1]) / (now - first[0])
    _AGENT[did] = dict(state=msg["state"], model=msg["model"], frames=msg["frames"], t=now,
                       fps=fps, first=first, bay=msg.get("bay"), video=msg.get("video"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--connect", required=True, help="comma-separated MAVLink URLs (D1, D2, ...)")
    ap.add_argument("--ids")
    ap.add_argument("--n-drones", type=int, default=3)
    ap.add_argument("--link", choices=("mavlink", "udp", "none"), default="mavlink",
                    help="how the drone agents send to the ground (same as fly.py --perception agent-*)")
    ap.add_argument("--cells", type=int)
    ap.add_argument("--capacity", type=int, help="pack mAh (overrides hardware/fleet.json)")
    ap.add_argument("--mission", help="organiser mission file: upload its boundary as the "
                                      "autopilot fence first, as fly.py does, so pre-arm sees it")
    ap.add_argument("--baud", type=int, default=57600)
    ap.add_argument("--json", help="save the result here")
    ap.add_argument("--speed", type=float, help="cruise m/s set with fc_setup --speed (default 10)")
    ap.add_argument("--min-fps", type=float, default=None,
                    help="detector frame rate needed for GO; default: enough for config.VIEWS_MIN "
                         "looks at every point at the search speed (10 m/s at 40 m: 1.03 fps)")
    ap.add_argument("--fleet", help="fleet file (default hardware/fleet.json); "
                                    "hardware/fleet_rakshakx.json checks the parts-list settings too")
    a = ap.parse_args(argv)
    global MIN_FPS, SPEED
    MIN_FPS, SPEED = a.min_fps, a.speed
    if MIN_FPS is not None and MIN_FPS < fps_needed(SPEED or 10.0):
        print(f"NOTE: detector frame-rate limit lowered to {MIN_FPS} fps (desktop test, not for flight)")
    from pymavlink import mavutil
    import socket
    urls = a.connect.split(",")
    ids = a.ids.split(",") if a.ids else [f"D{i + 1}" for i in range(len(urls))]
    all_ids = [f"D{i + 1}" for i in range(a.n_drones)]
    batt, _ = fleet_info(all_ids, a.fleet)
    out, go_all, models = {}, True, set()
    if a.mission:
        from mission.mission_file import load
        from flight.mavlink_fc import MavlinkFlightController
        mission = load(a.mission)
        fc = MavlinkFlightController(urls, mission.frame, ids=ids, baud=a.baud)
        for did in ids:
            print(f"{did}: fence upload {'OK' if fc.upload_fence(did, mission.boundary_ll) else 'FAILED'}")
        fc.close()
        time.sleep(1.0)
    for url, did in zip(urls, ids):
        k = all_ids.index(did) if did in all_ids else ids.index(did)
        cells, cap, hw = batt.get(did, (None, None, None))
        cells, cap = a.cells or cells, a.capacity or cap
        sock = None
        if a.link == "udp":
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.bind(("0.0.0.0", config.AGENT_PORT + 10 * k))
            sock.setblocking(False)
        m = mavutil.mavlink_connection(url, baud=a.baud, source_system=fp.BRAIN_SYSID,
                                       source_component=fp.BRAIN_COMPID)
        res = check_drone(m, did, k, a.n_drones, cells, cap, agent_udp=sock, link=a.link, hw=hw)
        if a.link == "none":
            res.pop("perception", None)
        m.close()
        if sock:
            sock.close()
        go = all(ok for ok, _ in res.values())
        go_all &= go
        if did in _AGENT and _AGENT[did]["model"]:
            models.add(_AGENT[did]["model"])
        out[did] = dict(go=go, checks={c: dict(ok=ok, detail=d) for c, (ok, d) in res.items()})
        print(f"\n{did}: {'GO' if go else 'NO-GO'}")
        for c, (ok, d) in res.items():
            print(f"  {'ok ' if ok else 'XX '} {c:11} {d}")
    if len(models) > 1:
        go_all = False
        print(f"\nNO-GO: drones run different models {sorted(models)}")
    print(f"\nFLEET: {'GO' if go_all else 'NO-GO'}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(go=go_all, drones=out), f, indent=1)
    return 0 if go_all else 1


if __name__ == "__main__":
    sys.exit(main())
