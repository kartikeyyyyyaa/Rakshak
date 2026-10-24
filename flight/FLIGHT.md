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

- **Keep ArduPilot's own failsafes ON underneath the brain**: geofence around
  the arena, battery failsafe (RTL/land on low battery), and EKF failsafe.
  Look up the exact parameter names (`FENCE_*`, `BATT_FS_*`, and so on) in the
  ArduPilot docs for your firmware version.
- **Decide the ground-link failsafe on purpose.** The brain is designed to
  finish the mission on its own mesh when the GCS link drops. ArduPilot's GCS
  failsafe may RTL instead. Choose one behaviour, write it down, and make
  sure it matches the competition rules.
- **Have something catch a crashed companion computer.** If the Jetson running
  the brain stops sending commands, the vehicle must not hover forever. Set up
  a timeout or failsafe for lost guided commands (see the ArduPilot docs).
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

The swarm accepts a `perceive(world, drone) -> [Fix]` hook. On hardware you
wire each drone's camera frames through `RealPerception`:

```python
from detector.yolo_detector import YoloDetector
from detector.adapter import RealPerception
from brain.camera import CameraModel, DronePose

percep = RealPerception(YoloDetector("runs/detect/sar/weights/best.pt"),
                        CameraModel(img_w=1920, img_h=1080, hfov_deg=66))

def perceive(world, drone):
    frame = latest_frame[drone.id]            # from that drone's video stream
    pose = DronePose(drone.x, drone.y, getattr(drone, "alt", 50.0),
                     yaw=math.atan2(drone.hy, drone.hx))
    return percep.fixes_from_frame(frame, pose)

swarm = Swarm(world, perceive=perceive)
```

Run the detector on the drone itself (Jetson) and send only the Fixes over
the mesh. Send video to the GCS on a separate stream.

## Known limits (be upfront about these with judges)

- The brain plans in 2D at a fixed altitude (`ALT_NOMINAL`). Climb and landing
  are left to the flight controller.
- Geolocation assumes flat ground and a nadir camera; a DEM and full lens
  calibration come with real flight data.
- The mesh is modelled as reliable broadcast. On real radios add
  acknowledgements or retries for AWARD and DROP.
- No obstacle avoidance beyond drone-to-drone separation. The mission altitude
  is chosen to clear buildings and trees.
