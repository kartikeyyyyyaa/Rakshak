# Pixhawk / ArduPilot setup for RakshakX

You do not write firmware for the Pixhawk. It runs **ArduCopter** (open source,
already does stabilisation, GPS navigation, takeoff, landing, RTL and failsafes).
"Pixhawk code" for this project is four things:

| What | Where | State |
| --- | --- | --- |
| 1. Firmware | flash ArduCopter **stable** (4.6.x) with Mission Planner or QGroundControl | per drone, hardware team |
| 2. Settings (parameters): failsafes, fence, heights, speeds, servo, links | `D1/D2/D3_old.param` here (`_new` for ArduPilot 4.7+), generated from `flight/fc_params.py` | done, verified in SITL |
| 3. Commands the brain sends (GUIDED, arm, takeoff, goto, RTL, land, kit servo, fence upload, heartbeat) | `flight/mavlink_fc.py` | done, 2 full 3-drone SITL missions |
| 4. Checking a real drone against (2) | `python tools/fc_setup.py --connect COM5` | done |

No Lua scripts are needed: every safety behaviour below is a built-in ArduPilot failsafe.

## What the settings make the drone do on its own

| Failure | Pixhawk reaction | Setting |
| --- | --- | --- |
| Brain crashes / laptop or Pi dies / link to the brain lost | **RTL after 5 s** | brain = MAVLink sysid 245 with a 1 Hz heartbeat; `MAV_GCS_SYSID`/`SYSID_MYGCS` = 245, `FS_GCS_ENABLE` = 1 |
| Safety pilot's RC lost | RTL | `FS_THR_ENABLE` = 1 |
| Battery low / critical | RTL / land now | `BATT_FS_LOW_ACT` = 2, `BATT_FS_CRT_ACT` = 1, 3.5 / 3.3 V per cell, 25 % mAh; `BATT_FS_VOLTSRC` = 1 (sag-compensated voltage, so a hard climb does not trip a false low-battery RTL) |
| Leaves the mission boundary or climbs past 60 m | RTL | `FENCE_*`; the brain uploads the organiser's polygon before takeoff |
| Bad position estimate / crash / vibration | land / disarm / safe altitude hold | `FS_EKF_ACTION`, `FS_CRASH_CHECK`, `FS_VIBE_ENABLE` |

Each drone returns home at its own cruise layer (D1 37 m, D2 40 m, D3 43 m), so three
simultaneous failsafe RTLs stay 3 m apart vertically.

Speeds match what the brain and the strategy study assume: cruise 10 m/s, climb 3 m/s,
descent 2 m/s. Landing descends at 2 m/s down to 5 m, then 0.5 m/s. In SITL the default
landing (0.5 m/s below 10 m) took 39 s from 40 m.

Verified in ArduPilot SITL (`tools/fc_failsafe_test.py`, `evidence/fc_failsafe_2026-12-09/`).

## Per drone, in this order (props OFF until step 8)

1. **Flash** ArduCopter stable, frame type = Quad X (or yours).
2. **Mandatory calibrations** in Mission Planner: accelerometer, compass, radio, ESC, flight
   modes on the RC switch (include RTL and LOITER for the safety pilot).
3. **Power module**: set `BATT_MONITOR` and calibrate voltage and current against a multimeter.
4. **Fill `hardware/fleet.json`** (copy `fleet_example.json`): real cells and pack mAh per drone.
5. **Load the settings**, either way:
   - Mission Planner → Config → Full Parameter List → Load from file → `D1_old.param` → Write; or
   - `python tools/fc_setup.py --connect COM5 --ids D1 --write` (uses fleet.json for the battery).
6. **Reboot** the Pixhawk, then check: `python tools/fc_setup.py --connect COM5 --ids D1`
   should report 0 to fix. Calibration items it flags (`INS_ACCOFFS_X`, `COMPASS_OFS_X`) mean
   step 2 is not done.
7. **Bench test, props off**: kit release servo on **AUX1 (SERVO9)**: 1900 = release,
   1100 = hold. `fly.py` releases one kit per command; check the magazine drops exactly one.
8. **Field checks** (one drone, open field, safety pilot ready):
   - RC transmitter off → RTL.
   - Start the brain, take off, kill the brain (Ctrl+C) → RTL within ~5 s.
   - Fly towards the boundary → RTL at the fence.
   - Then `AUTOTUNE` and the harmonic notch filter from a hover log (`INS_HNTCH_*`), as the
     ArduPilot docs describe. These depend on the real frame and are not in the files.

## Wiring

| Pixhawk port | Connects to | Setting |
| --- | --- | --- |
| TELEM1 | telemetry radio to the ground station / brain laptop | `SERIAL1_PROTOCOL` 2 (MAVLink2) |
| TELEM2 | Raspberry Pi 5 UART: the drone agent reads pose and tunnels GPS fixes to the brain | `SERIAL2_PROTOCOL` 2, `SERIAL2_BAUD` 921 |
| AUX1 (SERVO9) | kit release servo | `SERVO9_FUNCTION` 0 (free for the brain's command) |
| GPS1 / I2C | GNSS + compass | defaults |
| POWER1 | power module | `BATT_*` |

## Things to know

- With `FENCE_ENABLE` = 1 the drone wants a fence before arming. `fly.py` uploads the
  mission boundary first. For manual test flights without the brain, upload any fence
  from Mission Planner, or set `FENCE_ENABLE` 0 for that flight only.
- The brain-crash failsafe only arms after the Pixhawk has heard the brain once, so
  flying with only Mission Planner (sysid 255) never triggers it.
- Mission Planner still connects and shows everything; it just isn't the "GCS" the
  failsafe watches.
