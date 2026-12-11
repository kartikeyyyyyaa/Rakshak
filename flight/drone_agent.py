"""Drone agent: runs on each drone's Raspberry Pi, next to rakshak-ml's detector.

Why it exists: rakshak-ml stamps every frame with the Pi's own clock
(t_exposure, CLOCK_MONOTONIC). The pose for that instant must come from the
same clock. A brain on a ground laptop stamps poses with the laptop's clock,
so it cannot project the Pi's frames. The agent therefore keeps a pose buffer
on the Pi, fed straight from the Pixhawk (TELEM2, a few ms away). It projects
each box to GPS with full uncertainty, using the brain's own camera model and
person-class filter (flight/perception_link.py). Only those small fixes go
down to the ground brain.

    python -m flight.drone_agent --drone D1 --fc /dev/serial0 --baud 921600 \
        --to udp:192.168.4.10:14670          # team Wi-Fi / IP mesh
    python -m flight.drone_agent --drone D1 --fc /dev/serial0 --baud 921600 \
        --to mavlink                         # tunnel through the Pixhawk + telemetry radio

The agent never commands the aircraft. It only reads the Pixhawk's position
and attitude and tells the detector its height. It uses the drone's own
system id with component 191 (onboard computer) and sends no heartbeat, so it
can never stand in for the brain's heartbeat in the Pixhawk's GCS failsafe
(that would stop a dead brain from triggering RTL).
"""

import argparse
import os
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from flight import fix_wire  # noqa: E402
from flight.fc_params import BRAIN_SYSID, BRAIN_COMPID  # noqa: E402
from flight.geo import ArenaFrame  # noqa: E402
from flight.perception_link import PerceptionLink, decode  # noqa: E402
from flight.pose_buffer import PoseBuffer, PoseSample  # noqa: E402


class UdpOut:
    def __init__(self, host, port):
        self.addr = (host, int(port))
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, payload):
        self.s.sendto(payload, self.addr)


class TunnelOut:
    """MAVLink TUNNEL to the brain (sysid 245): the Pixhawk routes it to the
    link it last heard the brain's heartbeat on (the telemetry radio)."""
    def __init__(self, mav):
        self.mav = mav

    def send(self, payload):
        data = list(payload) + [0] * (fix_wire.TUNNEL_MAX - len(payload))
        self.mav.mav.tunnel_send(BRAIN_SYSID, BRAIN_COMPID, fix_wire.TUNNEL_PAYLOAD_TYPE,
                                 len(payload), data)


class PreviewForward:
    """Live video for the GCS: rakshak-ml sends a small annotated JPEG per frame
    to localhost:14651 on the Pi; forward it to the ground station's video port
    (fly.py --gcs listens on 14651 + 10 per drone). Needs an IP link (team
    Wi-Fi / mesh): a SiK/RFD telemetry radio is far too slow for video."""
    def __init__(self, listen_port, dest, max_fps=5.0, sock=None):
        self.dest = dest
        self.min_gap = 1.0 / max_fps if max_fps else 0.0
        self.last = -1e9
        if sock is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", listen_port))
        self.sock = sock
        self.sock.setblocking(False)
        self.out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.stats = dict(frames_in=0, forwarded=0)

    def pump(self, now):
        while True:
            try:
                data, _ = self.sock.recvfrom(65535)
            except (BlockingIOError, InterruptedError, OSError):
                break
            if data[:2] == b"\xff\xd8":            # JPEG
                self.stats["frames_in"] += 1
                self.pending = data               # only the newest frame matters
        if getattr(self, "pending", None) is not None and now - self.last >= self.min_gap:
            self.last = now
            try:
                self.out.sendto(self.pending, self.dest)
                self.stats["forwarded"] += 1
            except OSError:
                pass                              # Wi-Fi down: video is best effort
            self.pending = None

    def close(self):
        for s in (self.sock, self.out):
            try:
                s.close()
            except OSError:
                pass


class BaySwitch:
    """Magazine microswitch: each kit leaving the bay presses it once. Counted
    on the Pi (falling edges, 50 ms debounce) and reported with every status,
    so the brain can tell a real release from a jam."""
    def __init__(self, pin):
        from gpiozero import Button           # Raspberry Pi OS ships gpiozero
        self.count = 0
        self.button = Button(pin, pull_up=True, bounce_time=0.05)
        self.button.when_pressed = self._hit

    def _hit(self):
        self.count += 1


class DroneAgent:
    def __init__(self, drone_id, drone_idx, out, mav=None, link=None, clock=time.monotonic,
                 link_latency=0.002, pose_offset=0.0, preview=None, bay=None):
        self.drone_id, self.idx = drone_id, drone_idx
        self.out, self.mav, self.clock = out, mav, clock
        self.link_latency = link_latency
        self.poses = PoseBuffer(offset=pose_offset)
        self.frame = None                      # local tangent plane, anchored on the first fix
        self.alt = None
        self.seq = 0
        self._last_status = 0.0
        self.link = link or PerceptionLink(drone_id, pose_at=self.poses.pose_at, clock=clock)
        self.preview = preview                 # PreviewForward or None
        self._waiting = []                     # (t_rx, msg): frame newer than the newest pose
        self.max_wait = 0.5                    # s to wait for the pose that brackets a frame
        self.bay = bay                         # BaySwitch (or anything with .count) or None
        self._bay_sent = None
        self.stats = dict(frames=0, fixes_sent=0, messages=0, no_pose=0)

    # --- pose from the Pixhawk ----------------------------------------------
    def on_mavlink(self, msg, t_rx=None):
        t_rx = self.clock() if t_rx is None else t_rx
        k = msg.get_type()
        if k == "GLOBAL_POSITION_INT" and abs(msg.lat) > 0:
            self._lat, self._lon = msg.lat / 1e7, msg.lon / 1e7
            self.alt = msg.relative_alt / 1000.0
            if self.frame is None:
                self.frame = ArenaFrame(self._lat, self._lon)
        elif k == "ATTITUDE" and self.frame is not None and self.alt is not None:
            x, y = self.frame.to_local(self._lat, self._lon)
            self.poses.add(PoseSample(t=t_rx - self.link_latency, x=x, y=y, alt=self.alt,
                                      roll=msg.roll, pitch=msg.pitch, yaw=msg.yaw))

    def pump_mavlink(self):
        if self.mav is None:
            return
        while True:
            m = self.mav.recv_match(type=["GLOBAL_POSITION_INT", "ATTITUDE"], blocking=False)
            if m is None:
                return
            self.on_mavlink(m)

    # --- detections from rakshak-ml -------------------------------------------
    def pump_perception(self):
        while True:
            try:
                data, _ = self.link.sock.recvfrom(65535)
            except (BlockingIOError, InterruptedError, OSError):
                break
            try:
                msg = decode(data)
            except ValueError:
                continue
            if msg.get("drone") not in (None, self.drone_id):
                continue
            self.link.last_rx = self.clock()
            if msg["type"] == "status":
                self.link.state = msg.get("state", "unknown")
                continue
            if msg["type"] != "detections" or self.frame is None:
                continue
            self.link.state = "ok" if self.link.state in ("unknown", "ok") else self.link.state
            self.stats["frames"] += 1
            self._waiting.append((self.clock(), msg))
        # A frame stamped after the newest pose sample cannot be interpolated yet:
        # keep it (up to max_wait) until the next ATTITUDE brackets it, instead of
        # dropping it. Frames older than the pose history are dropped at once.
        newest = self.poses.newest()
        keep = []
        for t_rx, msg in self._waiting:
            t_exp = msg["t_exposure"] + self.poses.offset
            if newest is not None and t_exp > newest and self.clock() - t_rx < self.max_wait:
                keep.append((t_rx, msg))
                continue
            self._send_frame(msg)
        self._waiting = keep

    # --- test mode: recorded footage placed at one spot in the field ----------
    def place_footage(self, lat, lon, radius_m=30.0):
        """TEST ONLY (tools/footage_mission.py). The camera is a recorded video that
        was not shot from this drone. Treat it as the view over one ground point:
        frames count only while this drone is within radius_m of that point, and
        they are projected from straight above it (the drone's own height and
        heading, level). Real imagery and detector, placed geometry."""
        self.footage_at = (lat, lon, radius_m)
        self.stats["out_of_view"] = 0

    def _placed_pose(self, t, tilt=0.0, gps_sigma=1.2):
        import dataclasses
        p = self.poses.pose_at(t, tilt=tilt, gps_sigma=gps_sigma)
        if p is None or self.frame is None:
            return p
        ax, ay = self.frame.to_local(self.footage_at[0], self.footage_at[1])
        if ((p.x - ax) ** 2 + (p.y - ay) ** 2) ** 0.5 > self.footage_at[2]:
            self._out_of_view = True
            return None
        return dataclasses.replace(p, x=ax, y=ay, roll=0.0, pitch=0.0)

    def _send_frame(self, msg):
        if getattr(self, "footage_at", None) is not None:
            self._out_of_view = False
            self.link.pose_at = self._placed_pose
        before = self.link.stats["no_pose"]
        fixes = self.link._project(msg)
        if getattr(self, "_out_of_view", False):       # placed footage: not over it
            self.link.stats["no_pose"] = before
            self.stats["out_of_view"] += 1
            return
        self.stats["no_pose"] += self.link.stats["no_pose"] - before
        if not fixes:
            return
        rows = []
        for f in fixes:
            lat, lon = self.frame.to_gps(f.x, f.y)
            rows.append((lat, lon, f.sxx, f.syy, f.sxy, f.confidence))
        for p in fix_wire.encode_fixes(self.idx, msg.get("role", "scout"), self.seq,
                                       msg.get("frame", 0), int(self.clock() * 1000), rows):
            self.out.send(p)
            self.seq = (self.seq + 1) & 0xFFFF
            self.stats["messages"] += 1
        self.stats["fixes_sent"] += len(rows)

    def tick(self):
        self.pump_mavlink()
        self.pump_perception()
        if self.preview is not None:
            self.preview.pump(self.clock())
        if self.alt is not None:
            self.link.send_height(self.alt)
        now = self.clock()
        bay = None if self.bay is None else self.bay.count
        if bay != self._bay_sent:                   # a kit left the bay: tell the brain now
            self._last_status = -1e9
        if now - self._last_status >= 1.0:          # 1 Hz: perception health to the ground
            self._last_status = now
            state = self.link.state if self.link.healthy else (
                "failed" if self.link.last_rx is not None else "unknown")
            self.out.send(fix_wire.encode_status(
                self.idx, self.seq, int(now * 1000), state, self.stats["frames"], self.link.model,
                bay=bay, video=self.preview.stats["forwarded"] if self.preview else 0))
            self._bay_sent = bay
            self.seq = (self.seq + 1) & 0xFFFF


def make_link(drone_id, port, calib=None):
    """The agent's link to its detector. Height goes to the detector's port + 2
    (rakshak-ml's convention), so several drones' detectors on one computer
    (SITL, footage tests) each get their own drone's height -- and with it the
    right scout / confirm role for each frame."""
    return PerceptionLink(drone_id, pose_at=None, port=port, height_port=port + 2, calib=calib)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drone", required=True, help="D1 / D2 / D3")
    ap.add_argument("--fc", default="/dev/serial0", help="MAVLink to the Pixhawk (TELEM2)")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--to", required=True, help="udp:<ground ip>:<port>  or  mavlink")
    ap.add_argument("--port", type=int, default=config.PERCEPTION_PORT,
                    help="rakshak-ml detections port on this Pi")
    ap.add_argument("--pose-offset", type=float, default=0.0,
                    help="bench-measured camera-vs-pose clock offset, s")
    ap.add_argument("--perception-timeout", type=float, default=None,
                    help="seconds of detector silence before it counts as down (default "
                         "config.PERCEPTION_TIMEOUT = 2 s; raise only for slow desktop tests)")
    ap.add_argument("--place-footage", metavar="LAT,LON[,R]",
                    help="TEST ONLY: the camera is recorded footage; treat it as the view over "
                         "this point, seen only within R m (default 30). tools/footage_mission.py")
    ap.add_argument("--calib", default=None,
                    help="camera_calib.json from fieldtest/calibrate_camera.py (lens + focal length)")
    ap.add_argument("--bay-pin", type=int, default=None,
                    help="GPIO (BCM) of the magazine microswitch, to ground when a kit passes")
    ap.add_argument("--video-to", default="auto",
                    help="udp:<gcs ip>:<port> for the live preview; auto = same host as --to on "
                         "port 14651 + 10 per drone; none = off (needed with --to mavlink)")
    a = ap.parse_args(argv)
    if a.perception_timeout:
        config.PERCEPTION_TIMEOUT = a.perception_timeout
    from pymavlink import mavutil
    idx = int(a.drone.lstrip("Dd")) if a.drone[1:].isdigit() else 0
    mav = mavutil.mavlink_connection(a.fc, baud=a.baud, source_system=idx or 1,
                                     source_component=BRAIN_COMPID)
    mav.wait_heartbeat(timeout=60)
    mav.mav.request_data_stream_send(mav.target_system, mav.target_component,
                                     mavutil.mavlink.MAV_DATA_STREAM_ALL, 20, 1)
    if a.to == "mavlink":
        out = TunnelOut(mav)
    else:
        _, host, port = a.to.split(":")
        out = UdpOut(host, port)
    link = make_link(a.drone, a.port, a.calib)
    preview = None
    video = a.video_to
    if video == "auto":
        video = (f"udp:{a.to.split(':')[1]}:{config.PERCEPTION_PORT + 1 + 10 * max(idx - 1, 0)}"
                 if a.to.startswith("udp:") else "none")
    if video != "none":
        _, vhost, vport = video.split(":")
        preview = PreviewForward(config.PERCEPTION_PORT + 1, (vhost, int(vport)))
    else:
        print(f"{a.drone}: no live video to the GCS (fixes go over the telemetry radio, which "
              f"cannot carry video; use team Wi-Fi with --to udp:... or a separate video link)")
    bay = BaySwitch(a.bay_pin) if a.bay_pin is not None else None
    agent = DroneAgent(a.drone, idx, out, mav=mav, link=link, pose_offset=a.pose_offset,
                       preview=preview, bay=bay)
    link.pose_at = agent.poses.pose_at
    if a.place_footage:
        v = [float(x) for x in a.place_footage.split(",")]
        agent.place_footage(v[0], v[1], v[2] if len(v) > 2 else 30.0)
        print(f"{a.drone}: TEST MODE -- footage placed at {v[0]:.6f},{v[1]:.6f}")
    if a.perception_timeout:
        # a slow detector delivers frames late: keep enough pose history to place them
        agent.poses.horizon = max(agent.poses.horizon, 2.0 * a.perception_timeout)
    print(f"{a.drone}: agent up, detections on :{a.port}, fixes -> {a.to}")
    last = time.monotonic()
    while True:
        agent.tick()
        if time.monotonic() - last > 10:
            last = time.monotonic()
            print(f"{a.drone}: {agent.stats}")
        time.sleep(0.01)


if __name__ == "__main__":
    main()
