# RakshakX / NIDAR RescueSwarm — brain status (12 Dec 2026)

Status words follow the task-allocation document's definition of done:

- **DESIGNED**: we have the logic or a design note.
- **IMPLEMENTED**: the code exists in this repo and the unit tests pass.
- **SIM-VALIDATED**: repeatable simulation results back it up (`evaluate.py`, 20 seeds × 8 scenarios).
- **VALIDATED in SITL**: ran in ArduPilot SITL, logs in `evidence/`. **VALIDATED**: measured on real hardware.

Nothing below is VALIDATED on a real drone yet. Do not report a SIM-VALIDATED feature as flight-proven.

```bash
python -m unittest discover -s tests # 199 tests (calibration test needs opencv)
python evaluate.py --seeds 20        # scoreboard incl. the NIDAR score (600 max)
python feasibility.py --sweep        # mass / endurance / coverage / time budget
python run.py dense --mission missions/sample_flood_zone.plan --report results/demo
python fly.py --fake --mission missions/sample_flood_zone.plan
```

## Our hardware list (12 Dec)

Checked the code against the team's parts list (Pixhawk 6X, PM02D, RD5008 340KV + P17 props, DShot300 ESCs,
6S 10 Ah, M10 GNSS, TF02-Pro LiDAR, ELRS BR3, Pi 5 without accelerator, Camera Module 3). Details:
[docs/HARDWARE_FIT.md](docs/HARDWARE_FIT.md). **IMPLEMENTED, VALIDATED in SITL where possible; not measured on the parts.**

- `fc_setup --fleet hardware/fleet_rakshakx.json` writes the power module, DShot, quad-X frame, LiDAR and CRSF
  settings; `--initial-tune` writes first-flight values for 17 in props. SITL accepted all of them (after a reboot)
  except `BRD_IO_DSHOT`, which SITL lacks.
- Pi 5 CPU: detector runs once on the whole frame (NCNN, 1408 × 2496) instead of 15 tiles. Est. 0.9 → 1.5 fps,
  max search speed 8.7 → ~14 m/s. Test video 1: recall 0.29 → 0.24, false alarms 0.33 → 0.17 per frame.
- Pre-flight now says the fastest safe search speed for the measured fps (3 looks at every point).
- Telemetry: lean MAVLink streams, 80 → 4.5 kbit/s per drone (SITL).
- TF02-Pro reads only ~13 m outdoors: the ground height is now latched from the first reading on the way down.
- Frame study (3,240 designs) and parametric CAD: quad X 733 mm, 4 kits, 4.66 kg, T/W 2.6, ~24 min
  ([hardware/design/README.md](hardware/design/README.md)).

## Adaptive release height (11 Dec)

The kit is no longer always released at 4 m. At the confirm look the brain picks the height with the
best value: expected kit points (NIDAR rings, drop physics, wind, and what we don't know about them)
minus `DROP_TIME_VALUE` x the seconds spent going down and back up. If the drone **cannot get that
low** (a radar/lidar sees a tree or roof under it, or the descent stalls for 8 s), it releases from
where it is, re-aimed for that height. Before, it kept trying to reach 4 m. Details:
[docs/RELEASE_HEIGHT.md](docs/RELEASE_HEIGHT.md).

| Check | Result |
| --- | --- |
| Simulator, 30 layouts x 4 winds (`tools/release_study.py`) | light wind: about 10 s faster per mission for about 1 kit point in 200; 3.6 m/s and up: same as fixed 4 m; trees over 30 % of drop spots: everyone kitted, released 3 m above the tree |
| ArduPilot SITL, 3 autopilots, 2 m/s wind, EKF wind + SITL rangefinder | EKF wind 1.4-1.7 m/s, heights chosen 5.0-5.5 m, 8/8 people kitted, predicted landing 0.03-0.35 m from the person |
| Unit tests | `tests/test_v4_release_height.py` (13) |

Found on the way: **ArduCopter reports no wind unless drag fusion is on** (`EK3_DRAG_BCOEF_X/Y`,
`EK3_DRAG_MCOEF`). Without it, the old drop model also got 0 wind. The brain now treats 0 as
"unknown" (release at 4 m), and pre-flight shows whether the wind estimate and a rangefinder are present.
Aerospace team: set the drag parameters, and fit a downward radar (Ainstein US-D1 / Nanoradar NRA24);
see the doc.

## More test footage: test video 2 and a conditions sweep (11 Dec)

Two new labelled sets, built from real flood photos and real people (`tools/flood_test/compose_hard.py`,
`conditions_sweep.py`; results in `evidence/test_video2_2026-12-11/`):
- **Test video 2:** 65 people in haze, rain, evening light, sun glare, motion blur, and at 34 m and 46 m.
- **Conditions sweep:** the same frames under each condition.

With the 4-epoch model, **motion blur cuts recall from 0.21 to 0.04**, and rain streaks double the false
alarms. The training data build now puts one of these effects on 25 % of the training tiles
(`ml/rakshak_ml/data/weather.py`, `weather_aug`). Re-score both sets after the GPU training.

## Real flood footage through the whole system (11 Dec)

We ran the detector on two free-licence (Pexels) drone flood clips:
- a boat rescue in the Punjab monsoon floods;
- a crowd beside a flooding river in India.

Then we ran the whole mission-day stack on them: 3 ArduPilot SITL autopilots, the drone agents, the
rakshak-ml perception service playing the video, the brain and the GCS. See `docs/FOOTAGE_TEST.md`
and `evidence/footage_test_2026-12-11/`.

| What we checked | Result |
| --- | --- |
| Our model on the boat clip (oblique, 2-3 people) | person in 75 % of frames; essentially no false alarms; median confidence 0.36 |
| Our model on the crowd clip (top-down, like our camera) | 81 people low, **89 people from higher up where YOLO26n (COCO) finds 0**; 2 weak false alarms on rocks (below the 0.5 confirm threshold) |
| Whole system, YOLO26n as a stand-in for a trained model | real detections → geotags → confirm look at 15 m → **2 kits released**; low hops, pad sequencing, 24 m minimum separation away from the pad |
| Whole system, our 4-epoch model | geotags and tasking work; confirm looks reject (the model rarely reaches 0.5): kits kept, none wasted. Training is what moves this |

**Bugs this found and fixed**

| Bug | Effect | Fix |
| --- | --- | --- |
| Drone agent sent the height to port 14652 whatever its drone | several drones on one computer (SITL, tests): only D1's detector got a height, so D2/D3 never produced confirm frames | height goes to the detector's port + 2 (`drone_agent.make_link`) |
| Detections from the pad became geotags | the crew standing at the pad could be geotagged at take-off | no projection below 10 m (`MIN_PROJECT_ALT`) |
| Pre-flight read a slow detector as 0 fps | fps was taken between two status messages 1 s apart | measured over the whole listening window |
| Pre-flight required WP_SPD 10 | a team that sets another speed (`fc_setup --speed`) could never launch | `mission_day.py --speed` / `preflight.py --speed` |
| Real flights used the simulator's clocks | recall at 8 min and end of `fly.py`'s loop at 10 min on a real 30-min mission | the flight profile sets 25 / 30 min; at the hard limit every airborne drone gets an RTL |
| Survivors close together (within 15 m) | two drones descended side by side; separation down to 1.3 m (0.7 m at 8 m spacing) | a drone waits clear (out of every low drone's 15 m zone, 10 m from others) until nobody is within 8 m of its drop point; low hops don't end under a waiting drone. Separation below 8 m in 1 of 40 clustered runs (was 23), worst 7.2 m |
| SITL flight profile drain | made from a 5-min SITL pack; the SITL setup uses 20 Ah | measured drain for the 20 Ah setup |

Also new: `tools/footage_view.py` (detector on any video, annotated output) and
`tools/footage_mission.py` (the whole system on recorded footage).

## Battery (10 Dec, second half)

Every step now plans and saves battery by flight phase (`brain/energy.py`). Measured on the realistic
strategy study (S1, 20 layouts of 10 ha, SITL-measured leg times), same harness before and after:

| | Before | After |
| --- | --- | --- |
| Mission time mean / worst | 7:50 / 8:24 | **7:08 / 7:48** |
| Battery used per drone (phase model) | 51.4 % | 48.3 % |
| Hovering while waiting for the pad / traffic, per drone | 36 s | 27 s |
| Lowest battery left at landing | 37 % | 44 % |
| Short battery (5-8 min pack): drones that ran flat, of 60 flights | 2-20 | **0** (every drone lands on the pad above 28 %) |

| Change | Where | What it saves |
| --- | --- | --- |
| Power by flight phase (cruise / hover / climb / descend), from our SITL logs; real values from `fieldtest.flight_log` | `brain/energy.py`, `config.PHASE_POWER` | correct estimates: a climb costs more than a cruise, a descent less than a hover |
| Auction and "go home" count every delivery's descents, hover and climb, the landing, and the expected wait for the pad (lowest margin lands first) | `allocator._route_energy`, `safety.supervise`, `traffic._pad` | no task a drone cannot finish and still land with the reserve |
| Distance-based reserve: trip home × 1.15 + reserve. Real flights: reserve = Pixhawk low-battery level + 3 % | `energy.with_reserve`, `flight/profile.py` | near home the drone keeps working longer; the Pixhawk's own RTL never takes over |
| A delivery in hand is finished first if it still fits with the reserve | `safety.supervise` | no turning home 3 s from a survivor |
| Low hop: next survivor within 60 m → climb only to 15 m and fly there low | `executor._can_hop` | ~26 s and a 22 m descent + 22 m climb per pair; called off if another drone goes low nearby |
| Waiting for the pad: descend to 15 m at the hold point | `executor._return` | descending draws less than hovering; each drone's turn on the pad is shorter |
| Real vehicles: the pad is held until the autopilot reports touchdown | `LinkedWorld.begin_landing` | safety: before, the next drone could descend into the slot 1-2 m away while the first was still landing |
| Flight profile: the real drone's speed, cruise drain, phase power and leg times for `fly.py` | `flight/profile.py`, `fieldtest.flight_log --profile`, `fly.py --profile` | real flights no longer plan with the simulator's 2.7-min battery |
| Best-range cruise speed: physics estimate + measured speed sweep | `tools/optimal_speed.py`, `fieldtest.flight_log` speed sweep, `fc_setup.py --speed` | estimate for the example quad: ~15 m/s uses ~28 % less energy per metre than 10 m/s; confirm on test day |
| Sag-compensated low-voltage failsafe | `BATT_FS_VOLTSRC = 1` (`fc_params.py`) | no false low-battery RTL during a hard climb |

Evidence: `evidence/strategy_study_2026-12-10/`, `evidence/battery_sitl_2026-12-10/`; tests `tests/test_v3_energy.py`.

## What changed on 10 Dec (code complete; detector training is the last step)

| Area | Change | Evidence |
| --- | --- | --- |
| Mission day | `tools/mission_day.py`: pre-flight GO/NO-GO → stop on NO-GO → operator types GO → `fly.py` → everything in `runs/<date-time>/`. Runbook: `docs/MISSION_DAY.md` | SITL: stopped on a real NO-GO, then GO and a full mission, `evidence/agent_mission_sitl_2026-12-10/` |
| Radio baud | `fly.py --baud` (default 57600). Before, `fly.py` opened serial radios at pymavlink's 115200 and would not have connected to SiK/RFD900 | — |
| Frames lost on the Pi | A frame stamped after the newest ATTITUDE sample now waits (≤ 0.5 s) for the pose that brackets it instead of being dropped | 3-drone SITL: frames without a pose 25 % → 0 % |
| Kit-left-bay switch | `--bay-pin` on the agent counts magazine switch presses and reports them in the status message; the brain compares the count at VERIFY and treats "no kit left" as a jam (kit kept, task re-offered) | `tests/test_v3_bay_video.py` |
| Live video over Wi-Fi | agent forwards rakshak-ml's preview JPEGs (newest only, ≤ 5 fps) to the GCS video port when the link is IP | same tests |
| Lens distortion | `--calib` (output of `fieldtest.calibrate_camera`): Brown-Conrady undistortion before projection, K scaled to the flying resolution. Ignoring a k1 = −0.28 lens costs 0.5–3.9 m at 40 m near the image edge | `tests/test_v3_lens.py` |
| SITL camera stand-in | streams (empty) frames on the pad like the real service, so pre-flight sees the detector before take-off | — |

## What changed in v2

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
| calm (6) | 100 % | 419 / 408 | 0.51 m | 5.8 | – | 0 | 9.7 m |
| dense (10) | 100 % | 596 / 588 | 0.55 m | 9.35 | – | 0 | 9.9 m |
| decoys (6 + 4 decoys) | 100 % | 417 / 408 | 0.55 m | 5.55 | 3.8 | 0 | 9.2 m |
| nidar_max (10, 2 drones × 5 kits) | 94 % | 577 / 484 | 0.55 m | 8.9 | – | 0 | 9.2 m |
| drone_loss (8, D2 dies) | 97 % | 447 / 397 | 0.54 m | 7.05 | – | 0 | 9.9 m |
| comms_loss | 100 % | 418 / 408 | 0.54 m | 5.6 | – | 0 | 9.9 m |
| storm | 67 % | 323 / 255 | 0.58 m | 3.7 | – | 0 | 9.6 m |

The simulator compresses battery life (about 2.7 min) and has no 3D flight. That is why `storm` and `nidar_max` run out of battery. Min separation is horizontal, between drones at the same height band. A drone low over a survivor is now tracked as "low" until it has climbed clear (`traffic.update_low`), and it waits low while another drone is passing overhead (at most `HOLD_LOW_MAX_S` = 15 s, and never for a drone that is itself waiting for it). Every scenario now keeps at least 9.2 m (was 5.7 m in `nidar_max`). Use `feasibility.py` for the real-time and energy budget. The kit error assumes the confirm-stage visual fix has σ = 0.35 m, which is an estimate. Measure it.

## Scouts vs delivery drones: which 3-drone split is fastest? (`tools/strategy_study.py`)

Same brain, same randomised flood zones (10 survivors at least 8 m apart + 3 decoys). Every strategy carries
12 kits. Clock = until every drone is back on the pad. Vertical timings are **measured from our own 3-drone
ArduPilot SITL mission logs** with `fieldtest/flight_log.py` (`evidence/flight_log_sitl_2026-12-09/`):
descend to confirm height 16.2 s, confirm to release 6.8 s, climb back 14.5 s, **landing 39.1 s** (the
earlier estimate was 15 s). Also 10 m/s cruise, 15-min battery, land with ≥ 28 % (above the Pixhawk's 25 %
low-battery RTL), 26 m search radius (52 m camera swath at 40 m), heavier drones drain faster. 10 ha: 20
layouts; 1 ha: 30 layouts. 10 Dec numbers include the battery work (next section); 9 Dec in brackets.
Command: `python tools/strategy_study.py --from-log evidence/flight_log_sitl_2026-12-09/flight_log.json [--size 100]`.

| | Strategy | 10 ha mean / worst | all 10 kitted | 1 ha mean / worst | all 10 kitted |
| --- | --- | --- | --- | --- | --- |
| **S1** | **3 all-rounders (search + deliver), 4/4/4 kits** | **7:08 / 7:48** (7:50 / 8:24) | **100 %** | **4:23 / 5:05** (5:47 / 6:44) | **100 %** |
| S4 | 3 all-rounders, search everything first, then deliver | 7:10 / 7:56 (8:16 / 8:58) | 100 % | 4:08 / 5:20 | 97 % |
| S6 | 3 all-rounders, each finishes its own lanes first | 7:33 / 8:00 (8:41 / 9:10) | 100 % | 4:16 / 5:18 | 97 % |
| S5 | 2 all-rounders + 1 delivery drone | 8:13 / 8:45 (9:05 / 9:46) | 100 % | 4:22 / 5:22 | 97 % |
| S3 | 1 scout + 2 delivery drones (6/6) | 8:56 / 9:30 (9:42 / 10:16) | 85 % (95 %) | 4:30 / 5:32 | 97 % |
| S2 | 2 scouts + 1 delivery drone (12 kits) | 5:47 / 5:50 | 0 % (avg 4.0) | 5:38 / 5:42 | 20 % |

**Recommendation: S1.** The drone that finds a person is usually the nearest one, so the kit goes down
minutes earlier with no extra flying. A dedicated delivery drone waits idle, flies 55-75 % heavier on the
battery with 10-12 kits, and every delivery dies with it (S2 runs out of battery with kits still on board).
At 1 ha the split hardly matters (S4 is 6 s faster on average but missed someone in 2 of 30 layouts). S4
locates everyone ~2.6x sooner: use it if the judges score geotag time separately. Every S1 run is inside
the 15-min fast bonus.

This rerun also found a deadlock in the new low-drone rule (a drone holding low for traffic above while
that traffic hovered waiting for it): 5 of 30 dense 1 ha layouts stalled until the mission clock. Fixed
(`executor._traffic_above`, `HOLD_LOW_MAX_S`) with a regression test (`tests/test_v2_low_hold.py`); the
10 ha worst case dropped from 9:51 to 8:24 with it.

Roles are now part of the brain: `Drone.role` = `both` (default) / `scout` / `deliver`,
`config.DEFER_DELIVERY` = `False` / `True` / `"own"`, and real vertical-time costs
(`DESCEND_TO_CONFIRM_S`, `DESCEND_TO_RELEASE_S`, `CLIMB_AFTER_DROP_S`, `LAND_S`, default 0 in the plain sim).

## Field-test kit (`fieldtest/`)

Five tools for the first test days, each printing the lines to paste into `config.py`
(test-day order in `fieldtest/README.md`; blank CSVs in `fieldtest/templates/`):

| Tool | Measures | Feeds |
| --- | --- | --- |
| `calibrate_camera` | HFOV/VFOV, distortion, cm/px at 40 m and 15 m | `CAM_HFOV_DEG` |
| `flight_log` | battery drain %/s, cruise speed, each vertical leg, GPS/vibration health (.BIN or .tlog) | `DRAIN_BASE`, `SPEED`, `DESCEND_*`, `CLIMB_AFTER_DROP_S`, `LAND_S` |
| `drop_score` | kit error, NIDAR points per kit, fitted drag coefficient and release scatter | `KIT_DRAG_CD`, `RELEASE_JITTER` |
| `geotag_score` | geotag error vs surveyed markers, bias and its likely cause, r95 honesty | geolocation fixes |
| `range_test` | packet loss and latency per 25 m (UDP echo or SiK RADIO_STATUS) | radio go / no-go |

All five are tested on synthetic data with known answers (`tests/test_fieldtest.py`). `flight_log` was also
run on our own 3-drone SITL logs; the numbers above in the strategy study come from it.
`tools/strategy_study.py --from-log flight_log.json --with-drain` re-runs the study on real-drone numbers.

## Camera in the loop (`tools/camera_loop.py`)

The brain flies on real detector output: each drone renders its 2304 x 1296 camera frame over a generated
flood field with real people photos (from held-out VisDrone frames, never trained on), runs YOLO on it, and
turns the boxes into geotags. The 15 m confirm look is a second, multi-scale YOLO pass (one pass rescaled to
the 2.25 cm/px training GSD). Result with the 4-epoch CPU model, S1, 1 ha: **6/10 people kitted, 0.40 m
mean kit error, 0 kits wasted on false boxes, 187 s**. Of the 4 missed: 3 were never detected from 40 m, 1
was seen from 40 m but missed on all three 15 m confirm looks (the brain kept the kit). Both are detector
limits: the full Colab run, our own 40 m flights and our own 15 m confirm frames (`own_15m` in rakshak-ml's
dataset recipe) are what fix them. This tests the chain end to end; it does not measure field accuracy
(the ground is synthetic, the people are pasted photos).

Detector on real drone footage (`rakshak_ml.demo`, 64 held-out VisDrone frames, 1,236 people, conf 0.25):
stock YOLO26n 305 found / 45 false alarms; fine-tuned (4 CPU epochs, 25 % data) 510 found / 55 false alarms.

Brain fixes found by these runs: two people a few metres apart are no longer merged into one kit (the confirm
look picks the person without a kit beside them, kit points are frozen at release); a strong track gets a
third confirm look before rejection; hover points at the field edge are pulled inside the geofence; the legacy
separation nudge can no longer push a drone through the fence; only one drone may be low over the same spot;
a drone with no kits goes home instead of waiting; residual wind drift is bounded (position loop); a track seen
6+ times gets a third confirm look even if each box was weak.

## Flood video test through our own stack (`tools/video_bench.py`)

`tools/video_bench.py` runs a labelled video through exactly what flies: rakshak-ml's perception service
(`rakshak_ml.runtime.service`, VideoFileSource at the deploy 3 frames/s, 640 px tiles, GSD rescale) sends
schema-v1 UDP, the brain's `flight/perception_link.decode` receives it, and every frame is scored against
the labels. On the flood test video (8 real FloodNet flood photos, 65 pasted people, 352 frames at 3 fps)
our 4-epoch fine-tuned YOLO26n scores **32 % recall at 3.5 false alarms/ha (conf 0.10)**; 95 % of people on
roofs, 51 % standing, 38 % in water, 0-6 % lying / swimming / under trees.
The SeaDronesSee YOLOv8s through the same stack: **70 % recall (97 % swimmers, 86 % in water, 85 % lying)
but 64 false alarms/ha at conf 0.10**; at conf 0.40 it is 45 % recall at 6.2 false alarms/ha. 4.0 s/frame on
this CPU vs 1.3 s for YOLO26n (Pi + Hailo timing still to be measured).

Pretrained rescue models found on GitHub, scored on the same video (offline scorer, 5 fps):

| Model | AP | Recall at <= 3 FP/ha | People seen 3x | Swimming | Lying |
| --- | --- | --- | --- | --- | --- |
| Ours, YOLO26n 4 CPU epochs | 0.29 | 30 % | 35 % | 0 % | 0 % |
| HERIDAL YOLOv8s (asanaaa/People_detection) | 0.36 | 40 % | 56 % | 27 % | 57 % |
| SeaDronesSee YOLOv8s (anhtngc/SeaDronesSee_Object_Detection) | 0.50 | 40 % | 52 % | 31 % | 49 % |
| All three merged (study only) | 0.58 | 52 % | 63 % | 44 % | 61 % |

Neither repo has a licence, so the weights are for testing only; the plan is to train one YOLO26 on
their datasets (HERIDAL, SeaDronesSee, UAV-SAR-human are already selectable in rakshak-ml's Colab notebook)
plus our own flights, with `degrees: 180`. Brain fix from this: PerceptionLink now keeps only
`config.PERSON_CLASSES` boxes, so a multi-class model can never turn a boat or buoy into a survivor.

## Task-allocation checklist (from *NIDAR_RescueSwarm_Task_Allocation_4_Members.pdf*)

### Member 1: Hardware, Pixhawk and flight safety

| Task | Status | Evidence / next step |
| --- | --- | --- |
| Airframe, propulsion, battery, power | ☐ not started in repo | Fill in `hardware/fleet.json` from the real build |
| AUW + fleet mass ledger, ≤ 25 kg check | IMPLEMENTED (calculator) | `feasibility.py`; needs measured masses |
| Camera / GNSS / IMU / companion integration | SITL-VALIDATED | Pi runs the detector (`ml/`, `--role auto`) + `flight/drone_agent.py`: projects boxes with the Pi's own pose clock, sends GPS fixes over UDP or MAVLink TUNNEL via the Pixhawk (SITL: 26/26 routed, 0.08 m); `deploy/pi/install_pi.sh`; `evidence/drone_agent_sitl_2026-12-09/`. On a real Pi ☐ |
| Pixhawk integration, Pi ↔ Pixhawk link | VALIDATED in SITL | `flight/mavlink_fc.py`; `evidence/sitl_2026-12-09/` |
| Autonomous execution, takeoff, land, RTH | VALIDATED in SITL | 2 full 3-drone missions, all landed in the pad (run 2) |
| FC independent safety authority | VALIDATED in SITL | `flight/fc_params.py` + `tools/fc_setup.py` (check / write / export `.param` for ArduPilot 4.5-4.6 and 4.7+); `tools/fc_failsafe_test.py`: brain heartbeat lost → RTL in 5.0 s, low battery → RTL, fence breach → RTL (outside target refused), kit servo 1900→1100; `evidence/fc_failsafe_2026-12-09/`. Real Pixhawks ☐ |
| Calibration (compass, accel, radio) | ☐ | Hardware task |
| Low-battery / C2-loss / geofence / abort / recall | SIM-VALIDATED (brain) + SITL-VALIDATED (FC) | `run.py --failsafe-test`; FC side: `evidence/fc_failsafe_2026-12-09/` |
| Pi crash / watchdog behaviour | VALIDATED in SITL | Brain = MAVLink sysid 245 with 1 Hz heartbeat; FC GCS failsafe watches it → RTL after 5 s (SITL: 5.0 s) |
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
| Camera calibration, distortion, clock offset | TOOL READY; distortion APPLIED (agent `--calib`) | `python -m fieldtest.calibrate_camera` (checkerboard photos or video → HFOV, distortion, cm/px; tested on synthetic views, FOV within 1°). Needs the real camera ☐; clock offset: fly the pattern both ways, `geotag_score` flags direction-dependent bias |
| Geotag accuracy vs surveyed markers | TOOL READY | `python -m fieldtest.geotag_score markers.csv geotags.csv`: error, p95, bias with likely cause, r95 honesty, misses / false tags. Acceptance: p95 ≤ 5 m at 40 m ☐ |
| Same / different / uncertain, Kalman fusion, evidence | IMPLEMENTED + tested | `registry.py` (+ v2 provenance) |

### Member 3: Communication and swarm intelligence

| Task | Status | Evidence / next step |
| --- | --- | --- |
| Protocol: IDs, timestamps, sequence numbers, ACK, expiry, dedupe | IMPLEMENTED + tested | `brain/protocol.py` |
| Radio hardware selection, link tests | ☐ (range-test TOOL READY: `python -m fieldtest.range_test`, UDP echo or SiK RADIO_STATUS, loss and latency per 25 m) | SiK/RFD900x multipoint, XBee DigiMesh, mLRS, or a team-owned local Wi-Fi / ESP-NOW mesh (the brief bans *public* Wi-Fi and external networks, not your own local link) |
| Heartbeat, peer loss, GCS-vs-peer link loss | SIM-VALIDATED | `mesh.py`, `failsafes.py` |
| Partition autonomy, resync after reconnect | IMPLEMENTED + tested | `brain/resync.py`: per-drone ledger (tracks, claims, swept cells, releases), DIGEST/DELTA exchange on reconnect, deterministic merge (released beats earlier award beats lower id; delivered is sticky); `tests/test_v2_leases_resync.py`. Over the real radio ☐ |
| Registry, roles, bidding, award | SIM-VALIDATED | `allocator.py`: 0 double deliveries |
| Task lease, epoch | IMPLEMENTED + tested | Lease sized to the route (`LEASE_BASE_S` + travel + drops); renewed while the drone is over the survivor; on expiry the task returns to the auction and that drone may not re-bid for `LEASE_COOLDOWN_S`. comms_loss: 0 double deliveries |
| Cell allocation, gap repair, ledger | SIM-VALIDATED | `coverage.py` (polygon, area-balanced) |
| Traffic: CPA, right of way, pad reservation | SIM-VALIDATED | `traffic.py` |

### Member 4: Mission planning, coverage and payload

| Task | Status | Evidence / next step |
| --- | --- | --- |
| Mission-file parser + validation + area + pad + ID | IMPLEMENTED + tested | `mission/mission_file.py` (6 formats) |
| Geofence: convert, validate routes, breach log | IMPLEMENTED + tested | `mission/geometry.py`, `safety.py` |
| FC fence integration | VALIDATED in SITL | accepted by 3 autopilots, 0 breaches |
| Boundary on GCS map | IMPLEMENTED | `gcs/server.py` draws the mission boundary live; field test ☐ |
| Coverage planner, lanes, overlap, ledger | SIM-VALIDATED | `coverage.py` + `feasibility.py` |
| Payload interface, inventory, events, outcomes | SIM-VALIDATED | `payload.py`, `executor.py` |
| Mechanism feedback (kit-left-bay switch) | IMPLEMENTED + tested | agent `--bay-pin <GPIO>` counts presses, brain checks the count at VERIFY (no press = jam, kit kept, task re-offered). Microswitch on the magazine ☐ |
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
| 5-min setup | `tools/mission_day.py`: one command, pre-flight GO/NO-GO then launch on the operator's GO (SITL ✔, `docs/MISSION_DAY.md`); timed rehearsal ☐ |
| No manual replanning after start | ✔ by design (only ABORT / RECALL / Ctrl+C) |
| No GSM / LTE / 5G / public Wi-Fi / internet / cloud | ✔ software (local links only); radio choice ☐ |
| One GCS, one operator, live video display | IMPLEMENTED: `fly.py --gcs 8080` serves one web interface for every drone (map, fleet, geotags, ABORT/RECALL only) with each drone's live preview (UDP 14651, forwarded by the drone agent over an IP link; a telemetry-only radio cannot carry video); field test with real cameras ☐ |
| 12 ft × 12 ft pad | SIM-VALIDATED (landing slots) |
| Geofence, RTH, low battery, C2 loss, abort, recall | SIM-VALIDATED in the brain + SITL-VALIDATED on the autopilot (`evidence/fc_failsafe_2026-12-09/`) |
| 30-min max, fast bonus ≤ 15 min | SIM-VALIDATED: 3 all-rounders finish 10 ha in 7:08 mean / 7:48 worst with SITL-measured climb, descent and landing times (20 layouts, `tools/strategy_study.py`); 2 drones about 9.5 min (feasibility). Re-run with real-drone logs ☐ |

## Open risks (in order)

1. **No measured hardware numbers.** Mass, thrust, endurance and drop drift are estimates. The field-test kit (`fieldtest/`, see its README for the test-day order) turns one test day into every missing `config.py` number: camera FOV, battery drain, vertical leg times, cruise speed, kit drag and release scatter, geotag bias, radio range.
2. **Detector not trained yet.** On the flood test video our 4-epoch model finds 30 % of people (0 % lying, 0 % swimming); public rescue models reach 40-52 %. Full Colab training on VisDrone + HERIDAL + SeaDronesSee + KIOS + our own flights is the top ML task.
3. **Delivery accuracy rests on the confirm-stage visual fix.** GPS alone (σ about 1–2 m) cannot reliably hit the 1 m ring. RTK or visual servoing over the person is needed.
4. **Brain runs centralised in `fly.py`** on the ground. Detection and projection now run on each drone's Pi (`flight/drone_agent.py`), so only GPS fixes cross the radio, and the autopilot RTLs on its own if the brain goes quiet. Per-drone planning over `protocol.py` is the next step.
5. **Single GCS interface with live video** is built (`gcs/server.py`) but has only run with simulated drones; it needs a field test with real camera previews over our own radio link.
