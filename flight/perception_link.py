"""Perception link -- rakshak-ml's on-drone detector service -> the brain.

rakshak-ml (`python -m rakshak_ml.runtime.service`) runs the YOLO26 person
detector on the drone's Pi and sends ONE JSON datagram per processed frame
to UDP localhost:14650 (schema v1, see rakshak-ml docs/HANDOFF.md):

  {"v":1,"type":"detections","drone":"D1","role":"scout","frame":812,
   "t_exposure":1532.481233,"img_w":2304,"img_h":1296,"gsd_cm":2.25,
   "model":"rakshak_person@1a2b3c4d","conf_threshold":0.30,
   "detections":[{"cx":..,"cy":..,"w":..,"h":..,"conf":..,"cls":0,"tile":7}], ...}
  {"v":1,"type":"status","drone":"D1","role":"scout","state":"ok|degraded|failed",...}

This module is the flight-software half of that contract:

  * boxes are projected with the pose AT EXPOSURE TIME (flight/pose_buffer.py
    via `fc.pose_at`) and the camera model, giving world Fixes with full
    covariance and provenance (drone, frame, model checksum)
  * frames whose pose cannot be interpolated are DROPPED, never guessed
  * silence for PERCEPTION_TIMEOUT s, or state "failed", means perception is
    DOWN -- the drone keeps flying, but its coverage stops counting, so the
    area is re-searched by someone with a working camera
  * height above ground goes back to the service on :14652 so it can rescale
    frames for the confirm stage
  * "confirm"-role messages (low altitude, precision-first threshold) are kept
    separately and answer the executor's confirm look before a drop

Standard library only (socket + json).
"""

import json
import math
import socket
import time

import config
from brain.camera import CameraModel
from detector.yolo_detector import PixelDetection

SCHEMA_VERSION = 1


def decode(data):
    msg = json.loads(data)
    if msg.get("v") != SCHEMA_VERSION:
        raise ValueError(f"unsupported perception schema v{msg.get('v')}")
    return msg


class PerceptionLink:
    def __init__(self, drone_id, pose_at, port=config.PERCEPTION_PORT,
                 height_port=config.HEIGHT_PORT, host="127.0.0.1", hfov_deg=config.CAM_HFOV_DEG,
                 tilt=0.0, clock=time.monotonic, sock=None, mission_clock=None,
                 thresholds=None, confirm_conf=0.5, calib=None):
        """pose_at(t_exposure) -> DronePose | None  (e.g. lambda t: fc.pose_at("D1", t))
        mission_clock() -> float: mission time to stamp fixes with (optional).
        thresholds: path to rakshak-ml's models/deploy/thresholds.json; its
        `confirm_conf` (precision-first, chosen on held-out flights) gates the
        confirm look before a kit is released."""
        if thresholds:
            with open(thresholds) as f:
                confirm_conf = float(json.load(f).get("confirm_conf", confirm_conf))
        self.confirm_conf = confirm_conf
        self.drone_id = drone_id
        self.pose_at = pose_at
        self.hfov = hfov_deg
        self.tilt = tilt
        self.clock = clock
        self.mission_clock = mission_clock
        self.height_addr = (host, height_port)
        if sock is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
        sock.setblocking(False)
        self.sock = sock
        self._out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._cams = {}
        if isinstance(calib, str):                 # path to fieldtest's camera_calib.json
            from brain.camera import load_calibration
            calib = load_calibration(calib)
        self.calib = calib
        self.last_rx = None
        self.state = "unknown"
        self.reason = ""
        self.model = None
        self.stats = dict(frames=0, boxes=0, fixes=0, no_pose=0, horizon=0, bad=0)
        self.confirm_dets = []          # (t_rx, [Fix]) from role=confirm frames
        self._last_height = None

    # --- health ----------------------------------------------------------
    @property
    def healthy(self):
        if self.last_rx is None or self.state == "failed":
            return False
        return self.clock() - self.last_rx <= config.PERCEPTION_TIMEOUT

    def _camera(self, w, h):
        key = (w, h)
        if key not in self._cams:
            self._cams[key] = CameraModel(w, h, hfov_deg=self.hfov, calib=self.calib)
        return self._cams[key]

    # --- receive ---------------------------------------------------------
    def poll(self):
        """Drain the socket. Returns this tick's scout Fixes (world frame)."""
        fixes = []
        while True:
            try:
                data, _ = self.sock.recvfrom(65535)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                break
            try:
                msg = decode(data)
            except (ValueError, json.JSONDecodeError):
                self.stats["bad"] += 1
                continue
            if msg.get("drone") not in (None, self.drone_id):
                continue
            self.last_rx = self.clock()
            if msg["type"] == "status":
                self.state, self.reason = msg.get("state", "unknown"), msg.get("reason", "")
                continue
            if msg["type"] != "detections":
                continue
            self.state = "ok" if self.state in ("unknown", "ok") else self.state
            out = self._project(msg)
            if msg.get("role") == "confirm":
                self.confirm_dets.append((self.last_rx, out))
                self.confirm_dets = self.confirm_dets[-10:]
            else:
                fixes.extend(out)
        return fixes

    def _project(self, msg):
        self.stats["frames"] += 1
        self.model = msg.get("model")
        pose = self.pose_at(msg["t_exposure"])
        if pose is None:
            self.stats["no_pose"] += 1
            return []
        if pose.alt < config.MIN_PROJECT_ALT:
            # on the pad, taking off or landing: the crew and the pad are in view and a
            # projection from a few metres up is unreliable -- no geotags from here
            self.stats["low_alt"] = self.stats.get("low_alt", 0) + 1
            return []
        cam = self._camera(msg["img_w"], msg["img_h"])
        t = self.mission_clock() if self.mission_clock else msg["t_exposure"]
        out = []
        for d in msg.get("detections", []):
            self.stats["boxes"] += 1
            if d.get("cls", 0) not in config.PERSON_CLASSES:
                self.stats["other_class"] = self.stats.get("other_class", 0) + 1
                continue                      # boat / buoy / car is not a survivor
            det = PixelDetection(cx=d["cx"], cy=d["cy"], w=d["w"], h=d["h"],
                                 conf=d["conf"], cls=d.get("cls", 0), tile=d.get("tile", -1))
            f = cam.project(det, pose)
            if f is None:
                self.stats["horizon"] += 1
                continue
            f.drone_id = self.drone_id
            f.t = round(t, 3)
            f.evidence = f"{self.drone_id}/f{msg.get('frame')}@{msg.get('model')}"
            out.append(f)
        self.stats["fixes"] += len(out)
        return out

    # --- send ------------------------------------------------------------
    def send_height(self, height_agl_m):
        """Tell the service our height above ground (only when it moved > 1 m)."""
        if self._last_height is not None and abs(height_agl_m - self._last_height) < 1.0:
            return False
        self._last_height = height_agl_m
        self._out.sendto(json.dumps({"height_agl_m": round(height_agl_m, 2)}).encode(),
                         self.height_addr)
        return True

    # --- confirm stage ---------------------------------------------------
    def confirm(self, track, within=6.0, max_age=None):
        """Did a recent confirm-stage frame see a person near `track`?
        Returns (present, (x, y) | None). `max_age`: how old a confirm frame may
        be (config.CONFIRM_MAX_AGE_S, 3 s for the 3 fps camera)."""
        now = self.clock()
        max_age = config.CONFIRM_MAX_AGE_S if max_age is None else max_age
        best, bd = None, within
        for (t_rx, fixes) in self.confirm_dets:
            if now - t_rx > max_age:
                continue
            for f in fixes:
                if f.confidence < self.confirm_conf:
                    continue
                d = math.hypot(f.x - track.x, f.y - track.y)
                if d < bd:
                    bd, best = d, f
        if best is None:
            return False, None
        return True, (best.x, best.y)

    def close(self):
        for s in (self.sock, self._out):
            try:
                s.close()
            except OSError:
                pass


def make_perceive(links):
    """Swarm(perceive=...) adapter: {drone_id: PerceptionLink} -> perceive(world, drone)."""
    def perceive(world, drone):
        link = links.get(drone.id)
        if link is None:
            drone.perception_ok = False
            return []
        fixes = link.poll()
        drone.perception_ok = link.healthy
        alt = getattr(drone, "alt", None)
        if alt is not None:
            link.send_height(alt)
        return fixes
    return perceive
