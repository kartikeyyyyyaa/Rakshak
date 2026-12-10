# Full 3-drone mission through the drone agents, launched by `mission_day.py` (SITL, 10 Dec 2026)

Three ArduCopter SITL autopilots (sysid 1-3). Each one has:
- a drone agent (`flight/drone_agent.py`, the "Pi") on SERIAL2;
- the camera stand-in (`tools/sitl_camera.py`) on SERIAL1;
- the ground brain on SERIAL0, standing in for the telemetry radio.

Detections are projected on each "Pi". Only GPS fixes reach the brain, tunnelled through the
autopilot (MAVLink TUNNEL).

The camera stand-in hides 8 people and 2 decoys in the sample flood zone (seed 4, `truth.json`).
It sees them from the drones' real SITL position and attitude, and it records where each kit
leaves the drone.

```bash
python tools/fc_setup.py --connect tcp:127.0.0.1:5760 --ids D1 --cells 3 --capacity 20000 --write   # x3
python -m flight.drone_agent --drone D1 --fc tcp:127.0.0.1:5763 --to mavlink --port 14650           # x3
python tools/sitl_camera.py --mission missions/sample_flood_zone.plan --survivors 8 --decoys 2 --seed 4
python tools/mission_day.py --connect tcp:127.0.0.1:5760,tcp:127.0.0.1:5770,tcp:127.0.0.1:5780 \
    --mission missions/sample_flood_zone.plan --cells 3 --capacity 20000 --gcs 0 --yes
```

## Pre-flight

- **First attempt: NO-GO.** The launcher stopped and nothing was armed. D1 was still waiting
  for its position estimate under the new fence, and the stand-in sent no frames on the pad.
  The stand-in now streams empty frames from power-on, like the real service.
- **Second attempt: GO on all three drones** (`preflight.log` / `preflight.json`), covering
  link, GPS, battery, all settings, ArduPilot pre-arm, and the detector running at 3 fps with
  the model checksum.

## Result

| What | Result |
| --- | --- |
| Outcome | complete, 100 % coverage, all 3 drones landed, 326 s mission time |
| People found and kitted (ground truth, within 3 m) | **8 / 8** |
| Release point vs person (stand-in's record) | 0.02-0.06 m. This is SITL: perfect GPS, no wind, no kit drift |
| Decoys | both rejected after 3 low looks, no kit spent |
| Frames projected without a pose on the "Pi" | **0** (the 9-10 Dec run without the fix lost 215-222 of ~900 per drone, about 25 %) |
| Fixes sent per drone | 216 / 167 / 347 (before the fix: 157 / 119 / 306) |

Outcomes in `mission_report.json` are UNVERIFIED because SITL cannot see a kit land. The
VERIFY camera look and the kit switch decide this on the real drones.

## Files

| File | Content |
| --- | --- |
| `mission_day.log` | timeline |
| `fly.log` | brain events |
| `geotags.*` | geotags in the organiser's format |
| `mission_report.json` | full report |
| `agent_D*.log` | final agent counters |
| `ground_truth.log` / `truth.json` | hidden people and measured release errors |
