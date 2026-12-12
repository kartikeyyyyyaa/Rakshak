"""MavlinkFlightController -- the brain flying ArduPilot vehicles.

One MAVLink connection per drone (ArduPilot SITL or real flight controllers
over your private radio link). Commands used:

  arm + takeoff ... GUIDED mode, arm, MAV_CMD_NAV_TAKEOFF
  goto ............ SET_POSITION_TARGET_GLOBAL_INT (relative altitude, position only)
  rtl / land ...... flight modes RTL / LAND
  payload ......... MAV_CMD_DO_SET_SERVO on the release servo channel
  telemetry ....... GLOBAL_POSITION_INT, SYS_STATUS, HEARTBEAT, ATTITUDE
  camera pose ..... ATTITUDE + position into a PoseBuffer; pose_at() per frame

pymavlink is imported lazily, so nothing else in the project needs it.
    pip install pymavlink

Keep ArduPilot's own failsafes (fence, battery, EKF) ENABLED underneath this.
The brain's safety supervisor is a second layer, not a replacement. See
flight/FLIGHT.md before any real flight.
"""

import math
import time

import config

from flight.interface import FlightController, Telemetry
from flight.pose_buffer import PoseBuffer, PoseSample

POSITION_ONLY = 0b110111111000   # ignore velocity, accel, yaw, yaw-rate


# What the brain needs from each autopilot, and how often (Hz). Everything else is
# switched off on this link: "ALL streams at 10 Hz" measured 80 kbit/s per drone in
# SITL -- more than a SiK radio carries for three drones and far beyond ExpressLRS
# MAVLink (a few kbit/s). This set measured 4.5 kbit/s. TUNNEL (GPS fixes from the
# Pi), STATUSTEXT, acks and mission/fence traffic are not streams and still flow.
LEAN_RATES = {
    33: 5,     # GLOBAL_POSITION_INT: position, height, heading
    30: 5,     # ATTITUDE: only for ground-side perception (--perception link)
    1: 1,      # SYS_STATUS: battery
    168: 1,    # WIND: EKF wind estimate (drop aiming, release height)
    132: 5,    # DISTANCE_SENSOR: downward LiDAR / radar (release height)
}


def set_telemetry_rates(m, telemetry="lean"):
    """telemetry: "lean" (LEAN_RATES only), "all" (every stream at 10 Hz, the old
    behaviour), or "keep" (do not touch: a mavlink-router on the Pi shares this
    serial link with the drone agent, which sets its own rates)."""
    from pymavlink import mavutil
    if telemetry == "keep":
        return
    if telemetry == "all":
        m.mav.request_data_stream_send(m.target_system, m.target_component,
                                       mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1)
        return
    m.mav.request_data_stream_send(m.target_system, m.target_component,
                                   mavutil.mavlink.MAV_DATA_STREAM_ALL, 0, 0)
    for msg_id, hz in LEAN_RATES.items():
        m.mav.command_long_send(m.target_system, m.target_component,
                                mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                msg_id, 1e6 / hz, 0, 0, 0, 0, 0)


class MavlinkFlightController(FlightController):
    def __init__(self, urls, frame, ids=None, servo=9, pwm_release=1900,
                 pwm_hold=1100, heartbeat_timeout=30, link_latency=0.0,
                 pose_offset=0.0, source_system=None, baud=57600, telemetry="lean"):
        """link_latency: seconds from autopilot to companion, subtracted from
        receipt time when stamping poses. pose_offset: bench-measured
        camera-vs-pose clock offset (see flight/pose_buffer.py)."""
        from pymavlink import mavutil          # lazy: only for real/SITL flights
        from flight.fc_params import BRAIN_SYSID, BRAIN_COMPID
        self.mavutil = mavutil
        # The brain talks as system BRAIN_SYSID and sends a 1 Hz heartbeat. Each
        # Pixhawk treats that id as its GCS (MAV_GCS_SYSID / SYSID_MYGCS) and RTLs
        # when it goes quiet (FS_GCS_ENABLE=1): brain crash = every drone flies home.
        self.sysid = BRAIN_SYSID if source_system is None else source_system
        self._hb_last = 0.0
        self.heartbeats = True                 # tests set False to simulate a brain crash
        self.tunnel = {}                       # did -> [payload bytes] from that drone's agent
        self.frame = frame
        self.servo, self.pwm_release, self.pwm_hold = servo, pwm_release, pwm_hold
        self.links, self.cache, self._rel, self.poses = {}, {}, {}, {}
        self.link_latency = link_latency
        ids = ids or [f"D{i + 1}" for i in range(len(urls))]
        for did, url in zip(ids, urls):
            m = mavutil.mavlink_connection(url, baud=baud, source_system=self.sysid,
                                           source_component=BRAIN_COMPID)
            hb = m.wait_heartbeat(timeout=heartbeat_timeout)
            if hb is None:
                raise RuntimeError(f"{did}: no heartbeat on {url} within {heartbeat_timeout}s")
            set_telemetry_rates(m, telemetry)
            self.links[did] = m
            self.send_heartbeats(force=True)
            self.cache[did] = dict(lat=None, lon=None, alt=0.0, battery=100.0,
                                   armed=False, mode="UNKNOWN",
                                   roll=0.0, pitch=0.0, yaw=0.0, wind=(0.0, 0.0),
                                   wind_t=None, range=None, range_t=None)
            self.poses[did] = PoseBuffer(offset=pose_offset)
            print(f"{did}: connected on {url} (sysid {m.target_system})")

    # --- helpers -----------------------------------------------------
    def _mode(self, did, name):
        m = self.links[did]
        mapping = m.mode_mapping() or {}
        if name not in mapping:
            raise ValueError(f"{did}: flight mode {name} not available")
        m.set_mode(mapping[name])

    def _cmd(self, did, command, *params):
        m = self.links[did]
        p = list(params) + [0.0] * (7 - len(params))
        m.mav.command_long_send(m.target_system, m.target_component, command, 0, *p)

    # --- FlightController --------------------------------------------
    def drone_ids(self):
        return list(self.links)

    def arm_and_takeoff(self, did, alt, timeout=180.0):
        """GUIDED, arm (retrying while pre-arm checks -- EKF, GPS, fence --
        are not yet happy), then take off. Never blocks forever: raises after
        `timeout` so the operator sees which drone refused and why."""
        m = self.links[did]
        mav = self.mavutil.mavlink
        t0 = time.monotonic()
        last_text = ""
        while True:
            try:
                self._mode(did, "GUIDED")
            except ValueError:
                pass
            m.arducopter_arm()
            t_try = time.monotonic()
            while time.monotonic() - t_try < 2.0:
                self.send_heartbeats()             # drones already flying must keep hearing us
                msg = m.recv_match(type=["HEARTBEAT", "STATUSTEXT"], blocking=True, timeout=0.5)
                if msg is None:
                    continue
                if msg.get_type() == "STATUSTEXT":
                    last_text = msg.text
                elif msg.type != mav.MAV_TYPE_GCS and msg.base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED:
                    self.cache[did]["armed"] = True
                    self._cmd(did, mav.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, float(alt))
                    print(f"{did}: armed after {time.monotonic() - t0:.0f}s, taking off to {alt:.0f} m")
                    return
            if time.monotonic() - t0 > timeout:
                raise RuntimeError(f"{did}: would not arm in {timeout:.0f}s ({last_text})")

    def goto(self, did, x, y, alt):
        m = self.links[did]
        lat, lon = self.frame.to_gps(x, y)
        m.mav.set_position_target_global_int_send(
            0, m.target_system, m.target_component,
            self.mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, POSITION_ONLY,
            int(lat * 1e7), int(lon * 1e7), float(alt),
            0, 0, 0, 0, 0, 0, 0, 0)

    def rtl(self, did):
        self._mode(did, "RTL")

    def land(self, did):
        self._mode(did, "LAND")

    def release_payload(self, did):
        self._cmd(did, self.mavutil.mavlink.MAV_CMD_DO_SET_SERVO,
                  self.servo, self.pwm_release)
        self._rel[did] = time.monotonic()      # re-arm the servo after 0.6 s in poll()

    def send_heartbeats(self, force=False):
        """1 Hz brain heartbeat to every drone (called from poll())."""
        now = time.monotonic()
        if not self.heartbeats or (not force and now - self._hb_last < 1.0):
            return
        self._hb_last = now
        mav = self.mavutil.mavlink
        for m in self.links.values():
            m.mav.heartbeat_send(mav.MAV_TYPE_ONBOARD_CONTROLLER, mav.MAV_AUTOPILOT_INVALID,
                                 0, 0, mav.MAV_STATE_ACTIVE)

    def poll(self):
        mav = self.mavutil.mavlink
        self.send_heartbeats()
        for did, m in self.links.items():
            c = self.cache[did]
            while True:
                msg = m.recv_match(type=["GLOBAL_POSITION_INT", "SYS_STATUS",
                                         "HEARTBEAT", "ATTITUDE", "WIND", "TUNNEL",
                                         "DISTANCE_SENSOR", "RANGEFINDER"],
                                   blocking=False)
                if msg is None:
                    break
                t = msg.get_type()
                if t == "TUNNEL":
                    # drone agent on the Pi -> Pixhawk -> radio -> us (flight/drone_agent.py)
                    from flight.fix_wire import TUNNEL_PAYLOAD_TYPE
                    if msg.payload_type == TUNNEL_PAYLOAD_TYPE and msg.target_system == self.sysid:
                        self.tunnel.setdefault(did, []).append(
                            bytes(msg.payload[:msg.payload_length]))
                    continue
                if t == "GLOBAL_POSITION_INT":
                    c["lat"], c["lon"] = msg.lat / 1e7, msg.lon / 1e7
                    c["alt"] = msg.relative_alt / 1000.0
                elif t == "ATTITUDE":
                    c["roll"], c["pitch"], c["yaw"] = msg.roll, msg.pitch, msg.yaw
                    if c["lat"] is not None:
                        x, y = self.frame.to_local(c["lat"], c["lon"])
                        self.poses[did].add(PoseSample(
                            t=time.monotonic() - self.link_latency, x=x, y=y,
                            alt=c["alt"], roll=msg.roll, pitch=msg.pitch,
                            yaw=msg.yaw))
                elif t == "WIND":
                    # ArduPilot WIND: direction the wind comes FROM (deg), speed m/s.
                    # Arena frame: x east, y south; the air moves toward dir + 180.
                    a = math.radians(msg.direction)
                    north, east = -msg.speed * math.cos(a), -msg.speed * math.sin(a)
                    c["wind"] = (east, -north)
                    if msg.speed > 0.01:
                        # a multicopter EKF reports exactly 0 unless drag fusion
                        # (EK3_DRAG_*) is on: 0 is "unknown", not "calm"
                        c["wind_t"] = time.monotonic()
                elif t == "DISTANCE_SENSOR":
                    # downward radar / lidar (MAV_SENSOR_ROTATION_PITCH_270 = 25);
                    # readings at the sensor's min or max are "nothing measured"
                    if (msg.orientation == 25
                            and msg.min_distance < msg.current_distance < msg.max_distance):
                        c["range"], c["range_t"] = msg.current_distance / 100.0, time.monotonic()
                elif t == "RANGEFINDER" and msg.distance > 0.05:
                    if c["range_t"] is None or time.monotonic() - c["range_t"] > 0.3:
                        c["range"], c["range_t"] = float(msg.distance), time.monotonic()
                elif t == "SYS_STATUS" and msg.battery_remaining >= 0:
                    c["battery"] = float(msg.battery_remaining)
                elif t == "HEARTBEAT" and msg.type != mav.MAV_TYPE_GCS:
                    c["armed"] = bool(msg.base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED)
                    c["mode"] = self.mavutil.mode_string_v10(msg)
            if did in self._rel and time.monotonic() - self._rel[did] > 0.6:
                self._cmd(did, mav.MAV_CMD_DO_SET_SERVO, self.servo, self.pwm_hold)
                del self._rel[did]

    def tunnel_payloads(self, did):
        """Drain the drone agent's tunnelled messages for one drone."""
        out = self.tunnel.get(did, [])
        self.tunnel[did] = []
        return out

    def telemetry(self, did):
        c = self.cache[did]
        if c["lat"] is None:
            x, y = 0.0, 0.0
        else:
            x, y = self.frame.to_local(c["lat"], c["lon"])
        fresh = c["range_t"] is not None and time.monotonic() - c["range_t"] <= config.RANGE_FRESH_S
        return Telemetry(x, y, c["alt"], c["battery"], c["armed"], c["mode"],
                         landed=(not c["armed"] and c["alt"] < 0.5),
                         roll=c["roll"], pitch=c["pitch"], yaw=c["yaw"],
                         range_m=c["range"] if fresh else None)

    def pose_at(self, did, t_frame, tilt=0.0):
        """Interpolated pose at exposure time t_frame (companion monotonic
        seconds), or None if telemetry does not bracket the frame."""
        return self.poses[did].pose_at(t_frame, tilt=tilt)

    # --- v2: wind, parameters, geofence upload ------------------------
    def wind_estimate(self):
        """Mean EKF wind over the fleet (arena frame, m/s) for the drop model."""
        ws = [c["wind"] for c in self.cache.values()]
        return (sum(w[0] for w in ws) / len(ws), sum(w[1] for w in ws) / len(ws))

    def wind_sigma(self):
        """How far to trust wind_estimate(): WIND_EST_SIGMA while the EKF reports
        wind, WIND_UNKNOWN_SIGMA when no drone has reported any (non-zero) wind
        in the last 10 s."""
        now = time.monotonic()
        ok = any(c["wind_t"] is not None and now - c["wind_t"] < 10.0 for c in self.cache.values())
        return config.WIND_EST_SIGMA if ok else config.WIND_UNKNOWN_SIGMA

    def set_param(self, did, name, value):
        m = self.links[did]
        m.mav.param_set_send(m.target_system, m.target_component, name.encode(),
                             float(value), self.mavutil.mavlink.MAV_PARAM_TYPE_REAL32)

    def upload_fence(self, did, boundary_ll, action=1, margin=2.0, alt_max=60.0,
                     timeout=10.0):
        """Upload the organiser boundary as an ArduPilot inclusion polygon fence
        (MAVLink 2 mission protocol, mission_type = FENCE), then enable it.

        FENCE_ACTION 1 = RTL (or LAND if RTL is impossible). This is the flight
        controller's INDEPENDENT geofence: it acts even if the companion
        computer has crashed. Returns True on MISSION_ACK accepted."""
        mav = self.mavutil.mavlink
        m = self.links[did]
        n = len(boundary_ll)
        ftype = mav.MAV_MISSION_TYPE_FENCE
        m.mav.mission_count_send(m.target_system, m.target_component, n, ftype)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            self.send_heartbeats()
            msg = m.recv_match(type=["MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"],
                               blocking=True, timeout=1.0)
            if msg is None:
                continue
            if msg.get_type() == "MISSION_ACK":
                if getattr(msg, "mission_type", ftype) != ftype:
                    continue
                ok = msg.type == mav.MAV_MISSION_ACCEPTED
                if ok:
                    for k, v in (("FENCE_TYPE", 5), ("FENCE_ACTION", action),
                                 ("FENCE_MARGIN", margin), ("FENCE_ALT_MAX", alt_max),
                                 ("FENCE_ENABLE", 1)):
                        self.set_param(did, k, v)
                return ok
            seq = msg.seq
            lat, lon = boundary_ll[seq]
            m.mav.mission_item_int_send(
                m.target_system, m.target_component, seq, mav.MAV_FRAME_GLOBAL,
                mav.MAV_CMD_NAV_FENCE_POLYGON_VERTEX_INCLUSION, 0, 1,
                float(n), 0, 0, 0, int(lat * 1e7), int(lon * 1e7), 0.0, ftype)
        return False

    def close(self):
        for m in self.links.values():
            try:
                m.close()
            except Exception:
                pass
