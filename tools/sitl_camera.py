"""Stand-in for rakshak-ml's perception service, for ArduPilot SITL runs.

SITL has no camera and no people. This tool hides survivors (and decoys) in
the mission area, reads each SITL vehicle's real position and attitude over
MAVLink (SERIAL1, tcp 5762 + 10*i), projects every person that is inside the
camera frustum into PIXELS, and sends rakshak-ml schema-v1 UDP messages to
the brain exactly as the real service would (127.0.0.1:14650 + 10*i):
role "scout" above 25 m, role "confirm" below. It also watches the payload
servo (SERVO_OUTPUT_RAW) to book where kits were released, and prints a
ground-truth score at the end.

So a SITL run exercises the real pipeline end to end:
pixels -> pose_at(t_exposure) -> camera projection -> registry -> auction ->
confirm -> wind-compensated release -> verify -> RTL -> pad slot.

    python tools/sitl_camera.py --mission missions/sample_flood_zone.plan --survivors 6
"""

import argparse
import json
import math
import os
import random
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config                                                      # noqa: E402
from brain.camera import _body_to_ned, _cam_to_body, _matmul       # noqa: E402
from mission import mission_file, geometry as geo                  # noqa: E402

W, H = config.CAM_W, config.CAM_H
FX = (W / 2.0) / math.tan(math.radians(config.CAM_HFOV_DEG) / 2.0)


def to_pixel(px, py, x, y, alt, roll, pitch, yaw, tilt=0.0):
    """World point on the ground -> (u, v) pixel, or None if behind / outside."""
    n, e, d = -(py - y), px - x, alt
    r = _matmul(_body_to_ned(roll, pitch, yaw), _cam_to_body(tilt))
    xc = r[0][0] * n + r[1][0] * e + r[2][0] * d          # R^T . ned
    yc = r[0][1] * n + r[1][1] * e + r[2][1] * d
    zc = r[0][2] * n + r[1][2] * e + r[2][2] * d
    if zc <= 0.5:
        return None
    u, v = FX * xc / zc + W / 2, FX * yc / zc + H / 2
    if 0 <= u < W and 0 <= v < H:
        return u, v
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mission", required=True)
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--survivors", type=int, default=6)
    ap.add_argument("--decoys", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--recall", type=float, default=0.85, help="per-frame detection probability")
    ap.add_argument("--duration", type=float, default=900)
    ap.add_argument("--out", default="results/sitl_truth.json")
    a = ap.parse_args()

    from pymavlink import mavutil
    m = mission_file.load(a.mission)
    poly = m.boundary_xy
    rng = random.Random(a.seed)

    def spot():
        x0, y0, x1, y1 = geo.bbox(poly)
        while True:
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            if geo.inside_with_margin(poly, x, y, 15.0):
                return x, y
    people = [spot() for _ in range(a.survivors)]
    decoys = [spot() for _ in range(a.decoys)]
    print("hidden people:", [(round(x), round(y)) for x, y in people])

    links = []
    for i in range(a.instances):
        url = f"tcp:127.0.0.1:{5762 + 10 * i}"
        c = mavutil.mavlink_connection(url, source_system=200 + i)
        c.wait_heartbeat(timeout=60)
        c.mav.request_data_stream_send(c.target_system, c.target_component,
                                       mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1)
        links.append(dict(c=c, id=f"D{i + 1}", pos=None, att=(0, 0, 0), alt=0.0, frame=0,
                          servo=1100, port=config.PERCEPTION_PORT + 10 * i))
        print(f"D{i + 1}: watching {url}")
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    releases = []
    t_end = time.monotonic() + a.duration
    next_frame = time.monotonic()
    while time.monotonic() < t_end:
        for L in links:
            while True:
                msg = L["c"].recv_match(blocking=False)
                if msg is None:
                    break
                t = msg.get_type()
                if t == "GLOBAL_POSITION_INT":
                    L["pos"] = m.frame.to_local(msg.lat / 1e7, msg.lon / 1e7)
                    L["alt"] = msg.relative_alt / 1000.0
                elif t == "ATTITUDE":
                    L["att"] = (msg.roll, msg.pitch, msg.yaw)
                elif t == "SERVO_OUTPUT_RAW":
                    pwm = msg.servo9_raw
                    if pwm >= 1800 and L["servo"] < 1800 and L["pos"]:
                        x, y = L["pos"]
                        near = min(people, key=lambda p: math.dist(p, (x, y)))
                        releases.append(dict(drone=L["id"], x=round(x, 2), y=round(y, 2),
                                             alt=round(L["alt"], 1),
                                             err_m=round(math.dist(near, (x, y)), 2)))
                        print(f"{L['id']}: kit released at ({x:.1f},{y:.1f}) alt {L['alt']:.1f} m, "
                              f"{math.dist(near, (x, y)):.2f} m from the nearest person")
                    L["servo"] = pwm
        now = time.monotonic()
        if now >= next_frame:
            next_frame = now + 1.0 / a.fps
            for L in links:
                if not L["pos"]:
                    continue
                x, y = L["pos"]
                roll, pitch, yaw = L["att"]
                dets = []
                # like the real service: frames (empty on the pad) stream from power-on,
                # so pre-flight sees the detector running before take-off
                for k, (px, py) in enumerate(people + decoys if L["alt"] >= 8.0 else []):
                    if rng.random() > a.recall * (0.5 if k >= len(people) else 1.0):
                        continue
                    uv = to_pixel(px, py, x, y, L["alt"], roll, pitch, yaw)
                    if uv is None:
                        continue
                    u, v = uv[0] + rng.gauss(0, 2.0), uv[1] + rng.gauss(0, 2.0)
                    size = 0.5 * FX / L["alt"]
                    conf = 0.85 if k < len(people) else 0.4
                    dets.append(dict(cx=round(u, 2), cy=round(v, 2), w=round(size, 1),
                                     h=round(3 * size, 1), conf=conf, cls=0, tile=-1))
                L["frame"] += 1
                role = "confirm" if L["alt"] < 25.0 else "scout"
                msg = {"v": 1, "type": "detections", "drone": L["id"], "role": role,
                       "frame": L["frame"], "t_exposure": now - 0.03, "img_w": W, "img_h": H,
                       "gsd_cm": round(100 * max(L["alt"], 1.0) / FX, 3), "model": "sitl_camera@00000000",
                       "conf_threshold": 0.3, "detections": dets, "timing_ms": {"total": 30.0}}
                tx.sendto((json.dumps(msg) + "\n").encode(), ("127.0.0.1", L["port"]))
                tx.sendto(json.dumps({"v": 1, "type": "status", "drone": L["id"], "role": role,
                                      "state": "ok", "reason": ""}).encode(),
                          ("127.0.0.1", L["port"]))
        time.sleep(0.01)
        if all(not L["pos"] or L["alt"] < 0.3 for L in links) and releases and now > t_end - a.duration + 60:
            break
    served = {}
    for r in releases:
        near = min(range(len(people)), key=lambda k: math.dist(people[k], (r["x"], r["y"])))
        served[near] = min(served.get(near, 1e9), r["err_m"])
    print(f"\nGround truth: {len([e for e in served.values() if e <= 3.0])}/{len(people)} people "
          f"got a kit within 3 m; {len(releases)} releases; errors "
          f"{sorted(round(e, 2) for e in served.values())}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(dict(people=people, decoys=decoys, releases=releases,
                       best_error_per_person=served), f, indent=2)


if __name__ == "__main__":
    main()
