"""Single-operator Ground Control Station -- one interface for every drone.

The brief requires that "mission data from all drones must be reported to a
single operator interface" (separate GCSs are not permitted) with a live
video feed display. This is that interface, served from the same process as
the brain (fly.py) on the GCS laptop, over the team's own local link:

    python fly.py --fake --gcs 8080            # then open http://localhost:8080
    python fly.py --mavlink ... --mission m.plan --perception udp --gcs 8080

What the operator sees: the mission boundary, every drone (state, battery,
kits, failsafe, perception health), coverage, survivors with uncertainty and
delivery status, the mesh traffic and the event log, plus the latest preview
JPEG from each drone's perception service (rakshak-ml sends it to UDP 14651).

What the operator can do: ABORT (land now) and RECALL (return to pad). That
is all the rules allow after start -- there is deliberately no waypoint
editing, survivor tagging or manual drop button.

Standard library only (http.server + threading).
"""

import json
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import config

HERE = os.path.dirname(os.path.abspath(__file__))


def snapshot(swarm, frame=None):
    """Everything the page draws, as one JSON-able dict."""
    w = swarm.world
    cov = swarm.coverage
    m = swarm.metrics()
    drones = []
    for d in w.drones:
        drones.append(dict(id=d.id, x=round(d.x, 1), y=round(d.y, 1), state=d.state,
                           phase=getattr(d, "phase", None), act=d.act,
                           battery=round(d.battery, 1), kits=d.kits, queue=list(d.queue),
                           failsafe=d.failsafe, perception=getattr(d, "perception_ok", True),
                           lost=d.id in swarm.mesh.lost, alt=round(getattr(d, "alt", 0.0), 1),
                           route=[(round(a, 1), round(b, 1)) for a, b in d.route[d.route_i:]][:40]))
    tracks = []
    for t in swarm.registry.tracks:
        if not (t.confirmed or t.rejected):
            continue
        ll = frame.to_gps(t.x, t.y) if frame is not None else None
        tracks.append(dict(id=t.id, x=round(t.x, 1), y=round(t.y, 1), sigma=round(t.sigma, 2),
                           status=t.status, hits=t.hits, conf=round(t.conf, 2),
                           assigned=t.assigned, seen_by=t.seen_by,
                           lat=round(ll[0], 7) if ll else None, lon=round(ll[1], 7) if ll else None))
    swept = [i for i, (s, v) in enumerate(zip(cov.swept, cov.valid)) if s and v]
    return dict(t=round(w.t, 1), W=config.WORLD_W, H=config.WORLD_H, home=config.HOME,
                pad=config.PAD_SIZE_M, boundary=cov.poly, grid=len(cov.swept) ** 0.5,
                swept=swept, coverage=m["coverage"], drones=drones, tracks=tracks,
                comms=w.comms, leader=swarm.mesh.leader, outcome=m["outcome"],
                deliveries=m["deliveries"], rejected=m["rejected"],
                events=[[round(t, 1), k, msg] for (t, k, msg) in w.events[-14:]],
                mesh=[m_[:5] for m_ in swarm.mesh.log[-12:] if m_[3] not in ("HB",)],
                aborted=swarm.monitor.aborted, recalled=swarm.monitor.recalled)


class VideoTap:
    """Latest preview JPEG per drone from rakshak-ml (UDP, one datagram per frame)."""

    def __init__(self, ports, host="0.0.0.0"):
        self.latest = {}
        self.socks = {}
        for did, port in ports.items():
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
            except OSError:
                continue
            s.setblocking(False)
            self.socks[did] = s

    def poll(self):
        for did, s in self.socks.items():
            while True:
                try:
                    data, _ = s.recvfrom(65535)
                except (BlockingIOError, OSError):
                    break
                if data[:2] == b"\xff\xd8":                    # JPEG magic
                    self.latest[did] = data


class GCS:
    def __init__(self, swarm, port=8080, frame=None, video_ports=None, host="127.0.0.1"):
        self.swarm, self.frame = swarm, frame
        self.lock = threading.Lock()
        self.commands = []                       # ("ABORT"|"RECALL"), consumed by fly.py
        self.video = VideoTap(video_ports or {})
        self._state = b"{}"
        gcs = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    with open(os.path.join(HERE, "index.html"), "rb") as f:
                        return self._send(200, f.read(), "text/html; charset=utf-8")
                if self.path == "/state":
                    with gcs.lock:
                        return self._send(200, gcs._state, "application/json")
                if self.path.startswith("/video/"):
                    did = self.path.split("/")[-1].split(".")[0]
                    img = gcs.video.latest.get(did)
                    if img:
                        return self._send(200, img, "image/jpeg")
                    return self._send(404, b"", "text/plain")
                self._send(404, b"not found", "text/plain")

            def do_POST(self):
                if self.path in ("/cmd/abort", "/cmd/recall"):
                    with gcs.lock:
                        gcs.commands.append(self.path.split("/")[-1].upper())
                    return self._send(200, b'{"ok":true}', "application/json")
                self._send(404, b"", "text/plain")

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        print(f"GCS: http://{self.httpd.server_address[0]}:{self.httpd.server_address[1]}  "
              "(ABORT / RECALL only)")
        return self

    def update(self):
        """Call once per brain tick (from the brain's thread)."""
        self.video.poll()
        snap = json.dumps(snapshot(self.swarm, self.frame), default=str).encode()
        with self.lock:
            self._state = snap
            cmds, self.commands = self.commands, []
        return cmds

    def stop(self):
        self.httpd.shutdown()
