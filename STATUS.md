# RakshakX / NIDAR RescueSwarm — brain status (9 Dec 2026)

Status words follow the task-allocation document's definition of done:

- **DESIGNED**: we have the logic or a design note.
- **IMPLEMENTED**: the code exists in this repo and the unit tests pass.
- **SIM-VALIDATED**: repeatable simulation results back it up (`evaluate.py`, 20 seeds × 8 scenarios).
- **VALIDATED in SITL**: ran in ArduPilot SITL, logs in `evidence/`. **VALIDATED**: measured on real hardware.

Nothing below is VALIDATED on a real drone yet. Do not report a SIM-VALIDATED feature as flight-proven.

```bash
python -m unittest discover          # 98 tests, standard library only
python evaluate.py --seeds 20        # scoreboard incl. the NIDAR score (600 max)
python feasibility.py --sweep        # mass / endurance / coverage / time budget
python run.py dense --mission missions/sample_flood_zone.plan --report results/demo
python fly.py --fake --mission missions/sample_flood_zone.plan
```

## What changed in v2 (this commit)

| Area | Change | Why |
| --- | --- | --- |
| Geolocation (from rakshak-ml) | Applied `integration/rakshak-perception-geometry-fixes.patch`. Projection now uses full roll, pitch, yaw and mount tilt. The image-axis mirror bug is fixed. `flight/pose_buffer.py` interpolates the pose at exposure time. NMS now catches people cut by a tile seam. | About 8.8 m of error per 10° of bank at 50 m, and a mirrored north/south. |
| Perception link (from rakshak-ml) | `flight/perception_link.py` consumes rakshak-ml's UDP schema v1 on :14650. It projects each box with the pose at `t_exposure`, tracks perception health (no message for 2 s means DOWN), sends height above ground to :14652, and uses confirm-stage frames with `thresholds.json`. | This is the contract in rakshak-ml `docs/HANDOFF.md`. Before v2, nothing consumed it. |
| Mission file | `mission/mission_file.py` reads .plan, .waypoints, .poly, .kml, .geojson and .csv, and fails closed: wrong frame or units, self-intersection, more than 10 ha, pad outside the area. `mission/geometry.py` handles the polygon geometry. | The organiser hands over the boundary only at setup (5 min). |
| Polygon coverage | Lanes are clipped to the polygon, with a perpendicular margin of `GEOFENCE_MARGIN + GEOFENCE_PLAN_MARGIN`. Bands are balanced by area, not width. Cells outside the area are not counted. | Each geofence breach costs −20 points. |
| Geofence | `safety.py` checks a polygon fence and logs every breach. `mavlink_fc.upload_fence()` uploads an ArduPilot inclusion fence (FENCE_ACTION = RTL), so the flight controller enforces the fence on its own. | The flight controller keeps independent safety authority. |
| Closed-loop delivery | `executor.py` runs CONFIRM (low-altitude second look, two looks for weak candidates, duplicate check), then RELEASE at a wind-compensated point (`drop_model.py`), then VERIFY. The result is DELIVERED, UNVERIFIED or FAILED. | Delivery accuracy scores 20/14/8 points at 1/2/3 m. Decoys must not get a kit. |
| Payload inventory | `payload.py` tracks per-bay kits, reservations, health, and a unique release nonce. A jammed bay drops out of the auction and its task is re-offered. | 2 kits can never be awarded 3 survivors. A retried radio message cannot fire twice. |
| Traffic manager | `traffic.py` forecasts closest point of approach (CPA) over 6 s, applies a fixed right of way (HOLD or SIDESTEP), assigns per-drone altitude layers and per-drone landing slots inside the 12 ft pad, and lets one drone at a time into the pad approach. Drones land outside the pad only in a battery emergency. | Splitting the area is not collision avoidance. Landing outside the pad costs −10. |
| Protocol | `protocol.py` gives every message an envelope: source, sequence number, epoch, time-to-live (TTL) and priority. ACK and retry are used for AWARD, DROP, CMD and PLAN. Duplicates, expired messages and stale epochs are dropped. A binary frame with CRC32 runs over UDP or serial (SiK / RFD900x / XBee). | Slide 34 of the deck ("identity, freshness, acknowledgement"). |
| Scoring | `scoring.py` computes the rulebook v2.2 Final Mission score from each simulated mission, and `evaluate.py` now optimises it. | Optimise what is actually scored. |
| Feasibility | `feasibility.py` reports mass ledger, thrust-to-weight, hover power, endurance, footprint and GSD, pixels on a person, motion blur, views per point, P(detect), delivery time per kit, total time and energy. | "Prove 10 ha in 30 min", not claim it. |
| Report | `brain/report.py` writes `geotags.csv`, `geotags.geojson` and `mission_report.json`, including WGS-84 position, r95, confidence, sightings, which drones saw each survivor, and evidence frames. | Geotagging is 25 points per survivor. |
| Realistic end | A mission now ends when every drone is down, not when the simulator knows everyone is served. Coverage reaches 100 % before the drones return. | The old end condition used ground truth the drones can't have. |
| Altitude | `ALT_NOMINAL` changed from 50 to 40 m, matching rakshak-ml's 2.25 cm/px training scale. | Detector recall depends on scale (rakshak-ml: within ±6 m). |

## Simulation scoreboard (20 seeds, `python evaluate.py --seeds 20`)

| Scenario | Rescued | NIDAR score (mean / min) | Kit error | Kits ≤ 1 m | False alarms rejected | Fence breaches | Min separation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| calm (6) | 100 % | 418 / 414 of 420 possible | 0.53 m | 5.8 / 6 | – | 0 | 10.0 m |
| dense (10) | 99 % | 595 / 568 of 600 | 0.56 m | 9.3 / 10 | – | 0 | 8.0 m |
| decoys (6 + 4 decoys) | 99 % | 415 / 375 | 0.55 m | 5.5 | 3.8 / 4 | 0 | 9.9 m |
| nidar_max (10, 2 drones × 5 kits) | 88 % | 561 / 498 | 0.56 m | 8.3 | – | 0 | 8.2 m |
| drone_loss (8, D2 dies) | 94 % | 444 / 394 | 0.57 m | 6.9 | – | 0 | 9.9 m |
| comms_loss | 100 % | 418 / 414 | 0.55 m | 5.6 | – | 0 | 9.9 m |
| storm | 58 % | 287 / 175 | 0.68 m | 2.9 | – | 0 | 9.5 m |

The simulator compresses battery life (about 2.7 min) and has no 3D flight. That is why `storm` and `nidar_max` run out of battery. Use `feasibility.py` for the real-time and energy budget. The kit error assumes the confirm-stage visual fix has σ = 0.35 m, which is an estimate. Measure it.

## Task-allocation checklist (from *NIDAR_RescueSwarm_Task_Allocation_4_Members.pdf*)

### Member 1: Hardware, Pixhawk and flight safety

| Task | Status | Evidence / next step |
| --- | --- | --- |
| Airframe, propulsion, battery, power | ☐ not started in repo | Fill in `hardware/fleet.json` from the real build |
| AUW + fleet mass ledger, ≤ 25 kg check | IMPLEMENTED (calculator) | `feasibility.py`; needs measured masses |
| Camera / GNSS / IMU / companion integration | DESIGNED | rakshak-ml `deploy/` + `HANDOFF.md` |
| Pixhawk integration, Pi ↔ Pixhawk link | VALIDATED in SITL | `flight/mavlink_fc.py`; `evidence/sitl_2026-12-09/` |
| Autonomous execution, takeoff, land, RTH | VALIDATED in SITL | 2 full 3-drone missions, all landed in the pad (run 2) |
| FC independent safety authority | IMPLEMENTED | `upload_fence()` + FENCE_*; BATT_FS / FS_GCS params still to set |
| Calibration (compass, accel, radio) | ☐ | Hardware task |
| Low-battery / C2-loss / geofence / abort / recall | SIM-VALIDATED (brain) | `run.py --failsafe-test`; FC-side params ☐ |
| Pi crash / watchdog behaviour | DESIGNED | `FLIGHT.md`: guided-command timeout on the FC |
| 12 ft pad, landing queue | SIM-VALIDATED | `traffic.py` slots; 0 landings outside in all runs |

### Member 2: AI, computer vision and geolocation (rakshak-ml + `brain/camera.py`)

| Task | Status | Evidence / next step |
| --- | --- | --- |
| Dataset builder, splits, hard negatives | IMPLEMENTED + tested | rakshak-ml `data/` |
| Train / evaluate / export ONNX / Hailo | IMPLEMENTED | Public-data model: run the Colab notebook ☐. Mission model needs our own flights ☐ |
| Edge benchmark | IMPLEMENTED | `rakshak_ml.bench` on Pi + HAT ☐. Scout needs ≥ 3 fps (CPU gives 0.88) |
| Tiling, NMS, seam merge | IMPLEMENTED + tested | patch applied |
| Tracking across frames | IMPLEMENTED (world-frame tracker) | Ultralytics BoT-SORT for image-level IDs is optional |
| Pose at exposure, attitude, frames, covariance | IMPLEMENTED + tested | `camera.py`, `pose_buffer.py` |
| Camera calibration, distortion, clock offset | ☐ | Needs the real camera (checkerboard + bench spin test) |
| Geotag accuracy vs surveyed markers | ☐ | Joint acceptance test: 95th percentile ≤ 5 m at 40 m |
| Same / different / uncertain, Kalman fusion, evidence | IMPLEMENTED + tested | `registry.py` (+ v2 provenance) |

### Member 3: Communication and swarm intelligence

| Task | Status | Evidence / next step |
| --- | --- | --- |
| Protocol: IDs, timestamps, sequence numbers, ACK, expiry, dedupe | IMPLEMENTED + tested | `brain/protocol.py` |
| Radio hardware selection, link tests | ☐ | SiK/RFD900x multipoint, XBee DigiMesh, mLRS, or a team-owned local Wi-Fi / ESP-NOW mesh (the brief bans *public* Wi-Fi and external networks, not your own local link) |
| Heartbeat, peer loss, GCS-vs-peer link loss | SIM-VALIDATED | `mesh.py`, `failsafes.py` |
| Partition autonomy, resync after reconnect | partial | Store-and-forward resync not yet written |
| Registry, roles, bidding, award | SIM-VALIDATED | `allocator.py`: 0 double deliveries |
| Task lease, epoch | IMPLEMENTED | Status LEASED + protocol epochs; lease-expiry timer still to add |
| Cell allocation, gap repair, ledger | SIM-VALIDATED | `coverage.py` (polygon, area-balanced) |
| Traffic: CPA, right of way, pad reservation | SIM-VALIDATED | `traffic.py` |

### Member 4: Mission planning, coverage and payload

| Task | Status | Evidence / next step |
| --- | --- | --- |
| Mission-file parser + validation + area + pad + ID | IMPLEMENTED + tested | `mission/mission_file.py` (6 formats) |
| Geofence: convert, validate routes, breach log | IMPLEMENTED + tested | `mission/geometry.py`, `safety.py` |
| FC fence integration | VALIDATED in SITL | accepted by 3 autopilots, 0 breaches |
| Boundary on GCS map | partial | `geotags.geojson` / replay viewer; live GCS ☐ |
| Coverage planner, lanes, overlap, ledger | SIM-VALIDATED | `coverage.py` + `feasibility.py` |
| Payload interface, inventory, events, outcomes | SIM-VALIDATED | `payload.py`, `executor.py` |
| Mechanism feedback (kit-left-bay switch) | DESIGNED | `kit_left_bay` input exists; needs a microswitch on the magazine |
| Mission report, logs, evidence | IMPLEMENTED | `brain/report.py` |

### Competition compliance (rulebook v2.2)

| Requirement | Status |
| --- | --- |
| At least 2 autonomous drones, one fleet | SIM-VALIDATED (`nidar_max` = 2 drones) |
| Up to 10 ha, organiser boundary | IMPLEMENTED (polygon + validation) |
| Up to 10 survivors geotagged | SIM-VALIDATED + `geotags.csv` |
| 200 g, 20 × 10 × 5 cm kit | drop model uses it; physical magazine ☐ |
| Fleet AUW ≤ 25 kg | calculator ✔, measured ☐ |
| Custom airframe | ☐ hardware |
| 5-min setup | `mission_file.load` + `fly.py --mission` ✔; timed rehearsal ☐ |
| No manual replanning after start | ✔ by design (only ABORT / RECALL / Ctrl+C) |
| No GSM / LTE / 5G / public Wi-Fi / internet / cloud | ✔ software (local links only); radio choice ☐ |
| One GCS, one operator, live video display | **gap**: the brief *requires* one operator interface for all drones (separate GCSs are not permitted) incl. a live video feed. Today: fly.py console + QGC/Mission Planner multi-vehicle. Worth 50 pts and mandatory |
| 12 ft × 12 ft pad | SIM-VALIDATED (landing slots) |
| Geofence, RTH, low battery, C2 loss, abort, recall | SIM-VALIDATED in the brain; FC-side ☐ |
| 30-min max, fast bonus ≤ 15 min | feasibility: about 9.5 min estimate for 10 ha with 2 drones |

## Open risks (in order)

1. **No measured hardware numbers.** Mass, thrust, endurance and drop drift are estimates.
2. **Detector not trained on our own data.** The COCO model finds 0 % of people under 16 px (rakshak-ml). At 40 m a person is about 20 px wide.
3. **Delivery accuracy rests on the confirm-stage visual fix.** GPS alone (σ about 1–2 m) cannot reliably hit the 1 m ring. RTK or visual servoing over the person is needed.
4. **Brain runs centralised in `fly.py`.** Per-drone execution over `protocol.py` and a serial mesh is the next step.
5. **Single GCS interface with live video** is required by the brief (separate GCSs are not permitted) and is not built yet (also 50 points).
