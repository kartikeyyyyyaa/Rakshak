# Flying the brain: fake fleet → ArduPilot SITL → real drones

The brain code does not change between simulation and hardware. `fly.py` hands
the unchanged `Swarm` a `LinkedWorld`. That world sends guided `goto`
commands to a flight controller and feeds telemetry back each tick.

```
Swarm (brain/, swarm.py) ──move_toward / land / release──▶ LinkedWorld ──▶ FlightController
                                                                          ├─ FakeFlightController  (software-in-the-loop)
                                                                          └─ MavlinkFlightController (SITL or real ArduCopter)
```

Always go up the ladder in order. Don't skip a rung.

## 1. Software-in-the-loop (no hardware, runs anywhere)

```bash
python fly.py --fake
python fly.py --fake --kill D2@20 --survivors 8 --seed 3
```

The fake fleet arms, climbs, flies guided waypoints, drains battery, lands and
counts payload releases. It also hides survivors behind a noisy synthetic
sensor, so it checks the whole command/telemetry path. Expect it to
deliver exactly one kit per hidden person and land every drone.

## 2. ArduPilot SITL (three simulated ArduCopters)

Install ArduPilot's SITL environment (see ArduPilot's "Setting up SITL" docs),
then start three instances. Give each its own instance number, system id,
output port, and a spawn point a few metres apart on the pad:

```bash
# one terminal each, from ardupilot/ArduCopter
sim_vehicle.py -v ArduCopter -I0 --sysid 1 --custom-location=23.25990,77.41250,0,0 --out=udp:127.0.0.1:14550
sim_vehicle.py -v ArduCopter -I1 --sysid 2 --custom-location=23.25990,77.41260,0,0 --out=udp:127.0.0.1:14560
sim_vehicle.py -v ArduCopter -I2 --sysid 3 --custom-location=23.25990,77.41270,0,0 --out=udp:127.0.0.1:14570
```

(Flag names shift between ArduPilot versions. Check `sim_vehicle.py --help`.)

Then:

```bash
pip install pymavlink
python fly.py --mavlink udpin:127.0.0.1:14550,udpin:127.0.0.1:14560,udpin:127.0.0.1:14570 \
              --home-lat 23.25990 --home-lon 77.41260
```

`--home-lat/--home-lon` is the surveyed centre of the launch pad. Arena
metres are anchored on it (see `flight/geo.py`). SITL has no people and
no camera, so the swarm flies its full search pattern, re-plans on loss
and runs its failsafes, but it will not detect anyone. That is expected.

**Ctrl+C at any time sends every vehicle RTL.**

## 3. Real drones: before the first flight

This is a safety-critical system. The brain's safety supervisor is a second
layer. It does not replace the flight controller's own protections.

- **Load the RakshakX flight-controller settings** (`hardware/ardupilot/`, see its
  README): `python tools/fc_setup.py --connect COM5 --ids D1 --write`, or load
  `D1_old.param` in Mission Planner. They keep ArduPilot's own failsafes on
  underneath the brain: fence, battery (RTL, then land), EKF, crash, RC loss.
- **Brain crash = RTL.** The brain connects as MAVLink system 245 and sends a
  1 Hz heartbeat. Each Pixhawk treats 245 as its GCS (`MAV_GCS_SYSID` /
  `SYSID_MYGCS`) with `FS_GCS_ENABLE` = 1, so if the brain process, its computer
  or the link to it dies, every drone RTLs after 5 s at its own height layer.
  Verified in SITL: `evidence/fc_failsafe_2026-12-09/`.
- **Payload release**: `release_payload()` sends `MAV_CMD_DO_SET_SERVO` on the
  configured channel (default 9, PWM 1900 to release, 1100 to hold). The
  servo output must be free for this command (not assigned another function).
  Bench-test the magazine with props off.
- **Safety pilot**: keep an RC transmitter with a pilot able to take over.
  Check the NIDAR rules and India's current drone regulations for what is
  required.
- **Order of tests**: props-off bench test, then a single drone at low
  altitude in an open field, then one drone at mission altitude, then two,
  then the full swarm.

## 4. Adding the cameras (real perception)

Each drone's Pi runs two services, installed by `deploy/pi/install_pi.sh D1` (see `deploy/pi/`):

| Service | What it does |
| --- | --- |
| `rakshak-perception@auto-D1` (ml/) | camera -> YOLO26 (Hailo) -> detections on UDP localhost:14650; `--role auto` labels frames below 27.5 m as confirm |
| `rakshak-agent@D1` (`flight/drone_agent.py`) | reads the Pixhawk on TELEM2, projects every box with the Pi's own pose buffer (same clock as the camera), sends GPS fixes to the ground |

On the ground: `python fly.py --mavlink ... --mission ... --perception agent-mavlink` (fixes
tunnelled through the Pixhawk and the telemetry radio, works with SiK/RFD900) or `agent-udp`
(team Wi-Fi / IP mesh, ports 14670/14680/14690).

Why on the Pi: rakshak-ml stamps frames with the Pi's clock, and a laptop on the ground keeps its
poses on a different clock, so it cannot match a frame to its pose. The agent projects on board and
sends only small fixes (7 per 128-byte MAVLink TUNNEL). SITL test:
`evidence/drone_agent_sitl_2026-12-09/` (all 26 fixes routed by ArduPilot, 0.08 m from truth).
`--perception udp` (detector straight to the brain) still works when the brain runs on the same
computer as the camera.

Last step before every flight: `python tools/preflight.py --connect ... --mission ...`. It reports
GO or NO-GO per drone: GPS, battery, settings, autopilot pre-arm, perception fps and model.

## Known limits (be upfront about these with judges)

- The brain plans in 2D at a fixed altitude (`ALT_NOMINAL`). Climb and landing
  are left to the flight controller.
- Geolocation assumes flat ground and a nadir camera; a DEM and full lens
  calibration come with real flight data.
- The mesh is modelled as reliable broadcast. On real radios add
  acknowledgements or retries for AWARD and DROP.
- No obstacle avoidance beyond drone-to-drone separation. The mission altitude
  is chosen to clear buildings and trees.
