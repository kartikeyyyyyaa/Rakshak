"""What every RakshakX Pixhawk must be set to, for both ArduPilot generations.

The brain is a second safety layer. The flight controller's own failsafes
must stay on underneath it, and they must agree with what the brain expects
(cruise heights, speeds, payload servo, who counts as "the GCS"). This module
is the single list of those settings. `tools/fc_setup.py` checks a vehicle
against it, writes it, and exports Mission Planner .param files.

ArduPilot renamed many parameters in 4.7+/master (e.g. RTL_ALT in cm became
RTL_ALT_M in m, SYSID_THISMAV became MAV_SYSID). Each setting therefore lists
the names to try, each with its own unit scale; the first name the vehicle
actually has is used.

Brain-crash protection (the most important line here)
------------------------------------------------------
The brain connects as MAVLink system BRAIN_SYSID (245) and sends a heartbeat
every second. The Pixhawk is told that 245 is its GCS (MAV_GCS_SYSID /
SYSID_MYGCS) and to RTL when that GCS goes quiet for FS_GCS_TIMEOUT seconds
(FS_GCS_ENABLE = 1). So if the brain process, the laptop/Pi or the link to it
dies, every drone flies home on its own. ArduPilot arms this failsafe only
after it has heard the brain once, so manual test flights with Mission
Planner (sysid 255) and no brain are not affected.
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import config

BRAIN_SYSID = 245             # MAVLink system id the brain uses (not 255 = Mission Planner)
BRAIN_COMPID = 191            # MAV_COMP_ID_ONBOARD_COMPUTER
RELEASE_SERVO = 9             # matches MavlinkFlightController(servo=9)
PWM_RELEASE, PWM_HOLD = 1900, 1100


@dataclass
class Setting:
    key: str                                   # stable id used in reports
    names: List[Tuple[str, float]]             # (param name, scale from SI value) in try-order
    value: Optional[float]                     # SI value to set; None = check only
    why: str
    check: Optional[str] = None                # "nonzero" / "zero": check-only rule
    tol: float = 0.01                          # relative tolerance for "already right"

    def resolve(self, available):
        """(name, scale) the vehicle actually has, or None."""
        for n, s in self.names:
            if n in available:
                return n, s
        return None


def _new_old(new, old, old_scale=1.0):
    return [(new, 1.0), (old, old_scale)]


def layer_alt(index, n_drones=3):
    """Cruise height of drone `index` (0-based), as brain/traffic.py assigns it."""
    mid = (n_drones - 1) / 2.0
    return config.SCOUT_ALT + (index - mid) * config.ALT_LAYER_STEP


def settings_for(index, n_drones=3, cells=None, capacity_mah=None, speed=None, hw=None):
    """The full list for drone `index` (0-based). cells / capacity_mah come
    from hardware/fleet.json; without them the battery voltages are only checked.
    hw: that drone's "hardware" block (power module, ESC protocol, rangefinder,
    receiver); its settings replace the generic ones with the same key."""
    sysid = index + 1
    rtl_alt = layer_alt(index, n_drones)
    S = [
        # --- identity -------------------------------------------------------
        Setting("sysid", _new_old("MAV_SYSID", "SYSID_THISMAV"), sysid,
                "unique MAVLink id per drone (D1=1, D2=2, D3=3)"),
        Setting("gcs_sysid", _new_old("MAV_GCS_SYSID", "SYSID_MYGCS"), BRAIN_SYSID,
                "the brain is this drone's 'GCS': its heartbeat is what the GCS failsafe watches"),
        # --- brain / link loss ----------------------------------------------
        Setting("fs_gcs", [("FS_GCS_ENABLE", 1)], 1,
                "brain heartbeat lost -> RTL (brain crash, laptop/Pi dead, link lost)"),
        Setting("fs_gcs_timeout", [("FS_GCS_TIMEOUT", 1)], 5,
                "seconds without the brain's heartbeat before RTL"),
        Setting("fs_thr", [("FS_THR_ENABLE", 1)], 1,
                "safety pilot's RC lost -> RTL"),
        # --- battery --------------------------------------------------------
        Setting("batt_monitor", [("BATT_MONITOR", 1)], None,
                "power module configured (4 = analog voltage + current)", check="nonzero"),
        Setting("batt_fs_low", [("BATT_FS_LOW_ACT", 1)], 2, "low battery -> RTL"),
        Setting("batt_fs_crt", [("BATT_FS_CRT_ACT", 1)], 1, "critical battery -> land now"),
        Setting("batt_fs_voltsrc", [("BATT_FS_VOLTSRC", 1)], 1,
                "low-voltage failsafe on sag-compensated voltage: a hard climb with a loaded "
                "pack must not trigger a false low-battery RTL"),
        # --- position failsafes ---------------------------------------------
        Setting("fs_ekf", [("FS_EKF_ACTION", 1)], 1, "bad position estimate -> land"),
        Setting("fs_crash", [("FS_CRASH_CHECK", 1)], 1, "disarm after a crash"),
        Setting("fs_vibe", [("FS_VIBE_ENABLE", 1)], 1, "high vibration -> safer altitude hold"),
        # --- geofence (the brain uploads the polygon; these make it bite) ---
        Setting("fence_enable", [("FENCE_ENABLE", 1)], 1, "fence on"),
        Setting("fence_type", [("FENCE_TYPE", 1)], 5, "max altitude + polygon"),
        Setting("fence_action", [("FENCE_ACTION", 1)], 1, "breach -> RTL (or land)"),
        Setting("fence_alt_max", _new_old("FENCE_ALT_MAX", "FENCE_ALT_MAX"), 60,
                "hard ceiling 60 m (cruise layers are 37-43 m)"),
        Setting("fence_margin", [("FENCE_MARGIN", 1)], 2, "metres inside the fence to react"),
        # --- return home: each drone on its own height layer ----------------
        Setting("rtl_alt", _new_old("RTL_ALT_M", "RTL_ALT", 100), rtl_alt,
                f"failsafe RTL at this drone's cruise layer ({rtl_alt:.0f} m) so "
                f"simultaneous RTLs stay {config.ALT_LAYER_STEP:.0f} m apart"),
        Setting("rtl_alt_final", _new_old("RTL_ALT_FINAL_M", "RTL_ALT_FINAL", 100), 0,
                "land at home after RTL"),
        # --- speeds the brain and the strategy study assume -----------------
        Setting("wp_speed", _new_old("WP_SPD", "WPNAV_SPEED", 100), speed or 10.0,
                f"cruise {speed or 10.0:g} m/s" + (" (best-range speed from tools/optimal_speed.py "
                                                    "/ the test-day speed sweep)" if speed else
                                                    " (strategy study and SITL timings)")),
        Setting("wp_speed_up", _new_old("WP_SPD_UP", "WPNAV_SPEED_UP", 100), 3.0,
                "climb back to cruise after a drop"),
        Setting("wp_speed_dn", _new_old("WP_SPD_DN", "WPNAV_SPEED_DN", 100), 2.0,
                "descent to the 15 m confirm height (2 m/s keeps clear of vortex ring)"),
        Setting("land_speed", _new_old("LAND_SPD_MS", "LAND_SPEED", 100), 0.5,
                "final touchdown speed"),
        Setting("land_speed_high", _new_old("LAND_SPD_HIGH_MS", "LAND_SPEED_HIGH", 100), 2.0,
                "descent speed above LAND_ALT_LOW (SITL: 0 = WP_SPD_DN made landing take 39 s)"),
        Setting("land_alt_low", _new_old("LAND_ALT_LOW_M", "LAND_ALT_LOW", 100), 5.0,
                "switch to the slow touchdown speed at 5 m (was 10 m)"),
        # --- payload --------------------------------------------------------
        Setting("servo_fn", [(f"SERVO{RELEASE_SERVO}_FUNCTION", 1)], 0,
                f"servo {RELEASE_SERVO} free for MAV_CMD_DO_SET_SERVO (kit release)"),
        Setting("servo_min", [(f"SERVO{RELEASE_SERVO}_MIN", 1)], PWM_HOLD, "release servo range"),
        Setting("servo_max", [(f"SERVO{RELEASE_SERVO}_MAX", 1)], PWM_RELEASE, "release servo range"),
        Setting("servo_trim", [(f"SERVO{RELEASE_SERVO}_TRIM", 1)], PWM_HOLD,
                "hold position as the resting value"),
        # --- links ----------------------------------------------------------
        Setting("serial1", [("SERIAL1_PROTOCOL", 1)], 2, "TELEM1 = MAVLink2 (radio to the brain/GCS)"),
        Setting("serial2", [("SERIAL2_PROTOCOL", 1)], 2, "TELEM2 = MAVLink2 (Raspberry Pi)"),
        Setting("serial2_baud", [("SERIAL2_BAUD", 1)], 921, "Pi link at 921600 baud"),
        # --- arming: all checks on ------------------------------------------
        Setting("arming_skip", [("ARMING_SKIPCHK", 1)], 0, "no arming check skipped"),
        Setting("arming_check", [("ARMING_CHECK", 1)], 1, "all arming checks (older firmware)"),
        # --- calibration done? (check only) ---------------------------------
        Setting("accel_cal", [("INS_ACCOFFS_X", 1)], None, "accelerometer calibrated", check="nonzero"),
        Setting("compass_cal", [("COMPASS_OFS_X", 1)], None, "compass calibrated", check="nonzero"),
        Setting("frame", [("FRAME_CLASS", 1)], None, "frame class set", check="nonzero"),
    ]
    if capacity_mah:
        S.append(Setting("batt_capacity", [("BATT_CAPACITY", 1)], capacity_mah, "pack capacity (mAh)"))
        S.append(Setting("batt_low_mah", [("BATT_LOW_MAH", 1)],
                         round(capacity_mah * config.FC_LOW_PCT / 100.0),
                         f"low-battery failsafe at {config.FC_LOW_PCT:.0f} % left (mAh); the brain "
                         f"plans to land above this (flight/profile.py), so it is only a backstop"))
    else:
        S.append(Setting("batt_capacity", [("BATT_CAPACITY", 1)], None,
                         "pack capacity set (fill hardware/fleet.json)", check="nonzero"))
    if cells:
        S.append(Setting("batt_low_volt", [("BATT_LOW_VOLT", 1)], round(3.5 * cells, 2),
                         f"low battery at 3.5 V/cell ({cells}S)"))
        S.append(Setting("batt_crt_volt", [("BATT_CRT_VOLT", 1)], round(3.3 * cells, 2),
                         f"critical at 3.3 V/cell ({cells}S)"))
    else:
        S.append(Setting("batt_low_volt", [("BATT_LOW_VOLT", 1)], None,
                         "low-battery voltage set (fill cells in hardware/fleet.json)", check="nonzero"))
    extra = hardware_settings(hw)
    if extra:
        keys = {x.key for x in extra}
        S = [x for x in S if x.key not in keys] + extra
    return S


# --- hardware layer ------------------------------------------------------------
# hardware/fleet_rakshakx.json lists each drone's parts ("hardware": {...}). These
# settings follow from the parts, so they are added only when a fleet file names
# them (SITL and the example fleet are unaffected). Pixhawk 6X serial ports
# (ArduPilot hwdef SERIAL_ORDER): 1 TELEM1, 2 TELEM2, 3 GPS1, 4 GPS2, 5 TELEM3, 6 UART4.
RANGEFINDER_TYPES = {          # model -> (RNGFND1_TYPE, outdoor max m, min m, baud/1000)
    "TF02-Pro": (27, 13.0, 0.1, 115),   # ArduPilot: TF02-Pro uses the BenewakeTF03 driver
    "TF03": (27, 50.0, 1.0, 115),
    "US-D1": (11, 50.0, 0.5, 115),      # Ainstein radar, works over water
}
POWER_MODULES = {"PM02D": (21, 1, 0)}   # BATT_MONITOR, BATT_I2C_BUS, BATT_I2C_ADDR (0 = auto)
DSHOT = {"PWM": 0, "OneShot125": 2, "DShot150": 4, "DShot300": 5, "DShot600": 6}


def hardware_settings(hw):
    """Settings that follow from the parts list `hw` (one drone's "hardware" block)."""
    if not hw:
        return []
    S = []
    pm = POWER_MODULES.get(str(hw.get("power_module", "")).upper().replace(" HV", ""))
    if pm:
        S += [Setting("batt_monitor", [("BATT_MONITOR", 1)], pm[0],
                      f"{hw['power_module']}: digital I2C power module (INA2xx) on POWER1"),
              Setting("batt_i2c_bus", [("BATT_I2C_BUS", 1)], pm[1], "POWER1 is I2C bus 1"),
              Setting("batt_i2c_addr", [("BATT_I2C_ADDR", 1)], pm[2], "0 = auto-detect (ArduPilot 4.4+)")]
    esc = hw.get("esc_protocol")
    if esc in DSHOT:
        S.append(Setting("mot_pwm_type", [("MOT_PWM_TYPE", 1)], DSHOT[esc],
                         f"ESC protocol {esc} (digital: no ESC calibration, no drift)"))
        if DSHOT[esc] >= 4 and hw.get("fc") == "Pixhawk 6X":
            S.append(Setting("brd_io_dshot", [("BRD_IO_DSHOT", 1)], 1,
                             "DShot on the 6X MAIN outputs (I/O co-processor DShot firmware)"))
    if hw.get("frame") in ("quad-x", "quadx"):
        S += [Setting("frame_class", [("FRAME_CLASS", 1)], 1, "quadcopter"),
              Setting("frame_type", [("FRAME_TYPE", 1)], 1, "X layout")]
    rf = hw.get("rangefinder") or {}
    if rf.get("model") in RANGEFINDER_TYPES:
        typ, rmax, rmin, baud = RANGEFINDER_TYPES[rf["model"]]
        port = int(rf.get("serial", 4))
        S += [Setting("rng_serial", [(f"SERIAL{port}_PROTOCOL", 1)], 9,
                      f"SERIAL{port} = rangefinder ({rf['model']})"),
              Setting("rng_baud", [(f"SERIAL{port}_BAUD", 1)], baud, f"{rf['model']} UART speed"),
              Setting("rng_type", [("RNGFND1_TYPE", 1)], typ, f"{rf['model']} driver"),
              Setting("rng_orient", [("RNGFND1_ORIENT", 1)], 25, "pointing down"),
              Setting("rng_max", _new_old("RNGFND1_MAX", "RNGFND1_MAX_CM", 100), rf.get("max_m", rmax),
                      f"reliable outdoor range of the {rf['model']} (less over water)"),
              Setting("rng_min", _new_old("RNGFND1_MIN", "RNGFND1_MIN_CM", 100), rf.get("min_m", rmin),
                      "closest reliable reading")]
    rc = hw.get("rc") or {}
    if str(rc.get("protocol", "")).upper() in ("CRSF", "ELRS"):
        port = int(rc.get("serial", 5))
        S += [Setting("rc_serial", [(f"SERIAL{port}_PROTOCOL", 1)], 23,
                      f"SERIAL{port} = RC input (ELRS/CRSF needs a full UART, not the RCIN pin)"),
              Setting("rssi_type", [("RSSI_TYPE", 1)], 3, "link quality from the receiver protocol")]
    return S


def initial_tune(prop_in, cells):
    """First-flight attitude-controller values for this prop size and pack, from
    the ArduPilot Methodic Configurator / Mission Planner "initial parameters"
    formulas. Write them ONCE before the first hover (fc_setup --initial-tune);
    autotune then replaces them, so they are not part of the pre-flight check."""
    d = float(prop_in)
    gyro = max(20, round(289.22 * d ** -0.838))
    acc_rp = max(10000, round(-2.613267 * d ** 3 + 343.39216 * d ** 2 - 15083.7121 * d + 235771, -2))
    acc_y = max(8000, round(-900 * d + 36000, -2))
    expo = min(0.8, round(0.15686 * math.log(d) + 0.23693, 2))
    S = [Setting("ins_gyro_filter", [("INS_GYRO_FILTER", 1)], gyro, f"{d:g} in props"),
         Setting("ins_accel_filter", [("INS_ACCEL_FILTER", 1)], 10, "10 Hz (default 20 is too high)"),
         Setting("acc_r_max", _new_old("ATC_ACC_R_MAX", "ATC_ACCEL_R_MAX", 100), acc_rp / 100, "deg/s/s"),
         Setting("acc_p_max", _new_old("ATC_ACC_P_MAX", "ATC_ACCEL_P_MAX", 100), acc_rp / 100, "deg/s/s"),
         Setting("acc_y_max", _new_old("ATC_ACC_Y_MAX", "ATC_ACCEL_Y_MAX", 100), acc_y / 100, "deg/s/s"),
         Setting("ang_yaw_p", [("ATC_ANG_YAW_P", 1)], round(0.5 * acc_y / 3000, 1), "yaw angle P"),
         Setting("thst_expo", [("MOT_THST_EXPO", 1)], expo, "thrust curve for this prop size"),
         Setting("thst_hover", [("MOT_THST_HOVER", 1)], 0.2, "start low; hover learn finds the real value"),
         Setting("thr_mix_man", [("ATC_THR_MIX_MAN", 1)], 0.1, "first flights; 0.5 after hover learn")]
    for ax in ("RLL", "PIT"):
        S += [Setting(f"{ax.lower()}_fltd", [(f"ATC_RAT_{ax}_FLTD", 1)], gyro / 2, "INS_GYRO_FILTER / 2"),
              Setting(f"{ax.lower()}_fltt", [(f"ATC_RAT_{ax}_FLTT", 1)], gyro / 2, "INS_GYRO_FILTER / 2"),
              Setting(f"{ax.lower()}_flte", [(f"ATC_RAT_{ax}_FLTE", 1)], 0, "initial")]
    S += [Setting("yaw_fltt", [("ATC_RAT_YAW_FLTT", 1)], gyro / 2, "INS_GYRO_FILTER / 2"),
          Setting("yaw_flte", [("ATC_RAT_YAW_FLTE", 1)], 2, "initial"),
          Setting("yaw_fltd", [("ATC_RAT_YAW_FLTD", 1)], 0, "initial")]
    if cells:
        S += [Setting("mot_bat_max", [("MOT_BAT_VOLT_MAX", 1)], round(4.2 * cells, 2), "4.2 V/cell"),
              Setting("mot_bat_min", [("MOT_BAT_VOLT_MIN", 1)], round(3.3 * cells, 2), "3.3 V/cell")]
    return S


@dataclass
class Row:
    key: str
    param: Optional[str]
    want: Optional[float]                    # in the vehicle's own units
    have: Optional[float]
    status: str                              # ok / differs / missing / check-failed / n/a
    why: str


def compare(settings, params):
    """params: {name: value} read from the vehicle. Returns [Row]."""
    rows = []
    for s in settings:
        r = s.resolve(params)
        if r is None:
            # old/new alternatives where one generation simply lacks it are fine
            st = "n/a" if s.key in ("arming_skip", "arming_check") else "missing"
            rows.append(Row(s.key, None, s.value, None, st, s.why))
            continue
        name, scale = r
        have = params[name]
        if s.value is None:
            ok = (abs(have) > 1e-6) if s.check == "nonzero" else (abs(have) <= 1e-6)
            rows.append(Row(s.key, name, None, have, "ok" if ok else "check-failed", s.why))
            continue
        want = s.value * scale
        same = abs(have - want) <= max(abs(want) * s.tol, 1e-3)
        rows.append(Row(s.key, name, want, have, "ok" if same else "differs", s.why))
    # the arming pair: exactly one generation applies
    keys = {r.key: r for r in rows}
    if "arming_skip" in keys and "arming_check" in keys:
        a, b = keys["arming_skip"], keys["arming_check"]
        if a.status != "n/a" and a.param:
            b.status = "n/a"
    return rows


def to_write(rows):
    return [(r.param, r.want) for r in rows if r.status == "differs" and r.param]


def param_file(settings, generation="new", header=""):
    """Mission Planner / QGC .param text for one drone. generation: 'new'
    (ArduPilot 4.7+/master names) or 'old' (4.5/4.6 names)."""
    lines = [f"# {header}".rstrip(), f"# generation: {generation} parameter names",
             "# check-only items (calibration, power module) are not written"]
    for s in settings:
        if s.value is None:
            continue
        if len(s.names) == 1:
            name, scale = s.names[0]
            if (generation == "new" and name == "ARMING_CHECK") or \
               (generation == "old" and name == "ARMING_SKIPCHK"):
                continue
        else:
            name, scale = s.names[0] if generation == "new" else s.names[-1]
        v = s.value * scale
        v = int(round(v)) if abs(v - round(v)) < 1e-9 else round(v, 3)
        lines.append(f"# {s.why}")              # comment on its own line: MP and QGC both accept it
        lines.append(f"{name},{v}")
    return "\n".join(lines) + "\n"
