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


class DroneAgent:
    def __init__(self, drone_id, drone_idx, out, mav=None, link=None, clock=time.monotonic,
                 link_latency=0.002, pose_offset=0.0):
        self.drone_id, self.idx = drone_id, drone_idx
        self.out, self.mav, self.clock = out, mav, clock
        self.link_latency = link_latency
        self.poses = PoseBuffer(offset=pose_offset)
        self.frame = None                      # local tangent plane, anchored on the first fix
        self.alt = None
        self.seq = 0
        self._last_status = 0.0
        self.link = link or PerceptionLink(drone_id, pose_at=self.poses.pose_at, clock=clock)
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
            before = self.link.stats["no_pose"]
            fixes = self.link._project(msg)
            self.stats["no_pose"] += self.link.stats["no_pose"] - before
            if not fixes:
                continue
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
        if self.alt is not None:
            self.link.send_height(self.alt)
        now = self.clock()
        if now - self._last_status >= 1.0:          # 1 Hz: perception health to the ground
            self._last_status = now
            state = self.link.state if self.link.healthy else (
                "failed" if self.link.last_rx is not None else "unknown")
            self.out.send(fix_wire.encode_status(self.idx, self.seq, int(now * 1000), state,
                                                 self.stats["frames"], self.link.model))
            self.seq = (self.seq + 1) & 0xFFFF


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
    a = ap.parse_args(argv)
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
    link = PerceptionLink(a.drone, pose_at=None, port=a.port)
    agent = DroneAgent(a.drone, idx, out, mav=mav, link=link, pose_offset=a.pose_offset)
    link.pose_at = agent.poses.pose_at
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
