"""MavlinkFlightController -- the brain flying ArduPilot vehicles.

One MAVLink connection per drone (ArduPilot SITL or real flight controllers
over your private radio link). Commands used:

  arm + takeoff ... GUIDED mode, arm, MAV_CMD_NAV_TAKEOFF
  goto ............ SET_POSITION_TARGET_GLOBAL_INT (relative altitude, position only)
  rtl / land ...... flight modes RTL / LAND
  payload ......... MAV_CMD_DO_SET_SERVO on the release servo channel
  telemetry ....... GLOBAL_POSITION_INT, SYS_STATUS, HEARTBEAT

pymavlink is imported lazily, so nothing else in the project needs it.
    pip install pymavlink

Keep ArduPilot's own failsafes (fence, battery, EKF) ENABLED underneath this.
The brain's safety supervisor is a second layer, not a replacement. See
flight/FLIGHT.md before any real flight.
"""

import time

from flight.interface import FlightController, Telemetry

POSITION_ONLY = 0b110111111000   # ignore velocity, accel, yaw, yaw-rate


class MavlinkFlightController(FlightController):
    def __init__(self, urls, frame, ids=None, servo=9, pwm_release=1900,
                 pwm_hold=1100, heartbeat_timeout=30):
        from pymavlink import mavutil          # lazy: only for real/SITL flights
        self.mavutil = mavutil
        self.frame = frame
        self.servo, self.pwm_release, self.pwm_hold = servo, pwm_release, pwm_hold
        self.links, self.cache, self._rel = {}, {}, {}
        ids = ids or [f"D{i + 1}" for i in range(len(urls))]
        for did, url in zip(ids, urls):
            m = mavutil.mavlink_connection(url)
            hb = m.wait_heartbeat(timeout=heartbeat_timeout)
            if hb is None:
                raise RuntimeError(f"{did}: no heartbeat on {url} within {heartbeat_timeout}s")
            m.mav.request_data_stream_send(m.target_system, m.target_component,
                                           mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1)
            self.links[did] = m
            self.cache[did] = dict(lat=None, lon=None, alt=0.0, battery=100.0,
                                   armed=False, mode="UNKNOWN")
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

    def arm_and_takeoff(self, did, alt):
        m = self.links[did]
        self._mode(did, "GUIDED")
        m.arducopter_arm()
        m.motors_armed_wait()
        self._cmd(did, self.mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
                  0, 0, 0, 0, 0, 0, float(alt))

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

    def poll(self):
        mav = self.mavutil.mavlink
        for did, m in self.links.items():
            c = self.cache[did]
            while True:
                msg = m.recv_match(type=["GLOBAL_POSITION_INT", "SYS_STATUS", "HEARTBEAT"],
                                   blocking=False)
                if msg is None:
                    break
                t = msg.get_type()
                if t == "GLOBAL_POSITION_INT":
                    c["lat"], c["lon"] = msg.lat / 1e7, msg.lon / 1e7
                    c["alt"] = msg.relative_alt / 1000.0
                elif t == "SYS_STATUS" and msg.battery_remaining >= 0:
                    c["battery"] = float(msg.battery_remaining)
                elif t == "HEARTBEAT" and msg.type != mav.MAV_TYPE_GCS:
                    c["armed"] = bool(msg.base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED)
                    c["mode"] = self.mavutil.mode_string_v10(msg)
            if did in self._rel and time.monotonic() - self._rel[did] > 0.6:
                self._cmd(did, mav.MAV_CMD_DO_SET_SERVO, self.servo, self.pwm_hold)
                del self._rel[did]

    def telemetry(self, did):
        c = self.cache[did]
        if c["lat"] is None:
            x, y = 0.0, 0.0
        else:
            x, y = self.frame.to_local(c["lat"], c["lon"])
        return Telemetry(x, y, c["alt"], c["battery"], c["armed"], c["mode"],
                         landed=(not c["armed"] and c["alt"] < 0.5))

    def close(self):
        for m in self.links.values():
            try:
                m.close()
            except Exception:
                pass
