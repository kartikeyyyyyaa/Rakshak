"""Ground side of the drone agent: GPS fixes from each drone's Pi -> the brain.

Drop-in replacement for flight.perception_link.PerceptionLink when the brain
runs on the ground (fly.py) and the detector runs on each drone's Pi:

  Pi:     rakshak-ml service --UDP localhost--> flight/drone_agent.py
          (projects boxes with the Pi's own pose buffer: one clock, no sync)
  link:   compact fixes (flight/fix_wire.py) over UDP (Wi-Fi / IP mesh) or
          MAVLink TUNNEL through the Pixhawk and the telemetry radio
  ground: AgentLink.poll() -> world Fixes for the Swarm, confirm() for drops

Same methods the brain already uses: poll(), healthy, confirm(track),
send_height() (a no-op here: the agent tells the service its height on board).
"""

import math
import socket
import time

import config
from brain.geolocation import Fix
from flight import fix_wire


class AgentLink:
    def __init__(self, drone_id, frame, udp_port=None, inbox=None, host="0.0.0.0",
                 clock=time.monotonic, mission_clock=None, confirm_conf=0.5, sock=None):
        """frame: flight.geo.ArenaFrame of the mission (GPS -> arena metres).
        udp_port: listen for UDP datagrams from the agent, or
        inbox: callable returning a list of raw payloads (MAVLink TUNNEL bytes,
        e.g. lambda: fc.tunnel_payloads("D1"))."""
        self.drone_id = drone_id
        self.frame = frame
        self.clock = clock
        self.mission_clock = mission_clock
        self.confirm_conf = confirm_conf
        self.inbox = inbox
        self.sock = sock
        if udp_port is not None and sock is None:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, udp_port))
            self.sock = s
        if self.sock is not None:
            self.sock.setblocking(False)
        self.last_rx = None
        self.state = "unknown"
        self.model = None
        self.confirm_dets = []
        self.bay = None                   # kits counted out by the magazine switch (None = no sensor)
        self.video_frames = None
        self._last_seq = None
        self.stats = dict(messages=0, fixes=0, bad=0, lost=0, frames_on_pi=0)

    # --- health ----------------------------------------------------------
    @property
    def healthy(self):
        if self.last_rx is None or self.state == "failed":
            return False
        return self.clock() - self.last_rx <= config.PERCEPTION_TIMEOUT

    def _payloads(self):
        out = []
        if self.sock is not None:
            while True:
                try:
                    data, _ = self.sock.recvfrom(4096)
                except (BlockingIOError, InterruptedError, OSError):
                    break
                out.append(data)
        if self.inbox is not None:
            out.extend(self.inbox())
        return out

    def poll(self):
        fixes = []
        for p in self._payloads():
            try:
                msg = fix_wire.decode(p)
            except ValueError:
                self.stats["bad"] += 1
                continue
            self.stats["messages"] += 1
            self.last_rx = self.clock()
            if self._last_seq is not None:
                gap = (msg["seq"] - self._last_seq - 1) & 0xFFFF
                if gap < 1000:
                    self.stats["lost"] += gap
            self._last_seq = msg["seq"]
            if msg["kind"] == "status":
                self.state = msg["state"]
                self.model = msg["model"] or self.model
                self.stats["frames_on_pi"] = msg["frames"]
                self.bay = msg.get("bay")
                self.video_frames = msg.get("video")
                continue
            out = self._to_fixes(msg)
            if msg["role"] == "confirm":
                self.confirm_dets.append((self.last_rx, out))
                self.confirm_dets = self.confirm_dets[-10:]
            else:
                fixes.extend(out)
        return fixes

    def _to_fixes(self, msg):
        t = self.mission_clock() if self.mission_clock else self.clock()
        out = []
        for f in msg["fixes"]:
            x, y = self.frame.to_local(f["lat"], f["lon"])
            out.append(Fix(x=x, y=y, sxx=f["sxx"], syy=f["syy"], sxy=f["sxy"],
                           confidence=f["conf"], drone_id=self.drone_id, t=round(t, 3),
                           evidence=f"{self.drone_id}/f{msg['frame']}@{self.model or 'agent'}"))
        self.stats["fixes"] += len(out)
        return out

    def send_height(self, height_agl_m):
        return False                      # the agent sends height to the service on board

    def confirm(self, track, within=6.0, max_age=None):
        now = self.clock()
        max_age = config.CONFIRM_MAX_AGE_S if max_age is None else max_age
        best, bd = None, within
        for t_rx, fixes in self.confirm_dets:
            if now - t_rx > max_age:
                continue
            for f in fixes:
                if f.confidence < self.confirm_conf:
                    continue
                d = math.hypot(f.x - track.x, f.y - track.y)
                if d < bd:
                    bd, best = d, f
        return (best is not None), (None if best is None else (best.x, best.y))

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
