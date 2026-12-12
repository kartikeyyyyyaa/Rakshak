# RakshakX drone brain: submission guide (NIDAR RescueSwarm, 12 Dec 2026)

**What this is:** the autonomous brain for a swarm of three drones. They search a flood zone, geotag
survivors, confirm each one from 15 m, drop a 200 g survival kit within 1 m, and land on the
12 ft pad. One operator monitors everything on a single ground station.

- Detector training and the on-drone camera service: [`ml/`](ml/README.md) (rakshak-ml, merged into this repo with its history).
- Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
- Full status checklist: [STATUS.md](STATUS.md).

## Run it in 3 commands (Python 3.9+, standard library only)

```bash
python -m unittest discover -s tests        # 199 tests (the calibration test needs opencv)
python run.py --all                          # every scenario, one summary table
python fly.py --fake --gcs 8080 --realtime   # live single-operator GCS at http://localhost:8080
```

Real or SITL drones, one command (pre-flight GO/NO-GO, operator types GO, autonomous mission, results in `runs/<date-time>/`):
`python tools/mission_day.py --connect COM5,COM6,COM7 --mission <organiser file>.plan --cells 4 --capacity 5200`
(checklist: [docs/MISSION_DAY.md](docs/MISSION_DAY.md); setup: [flight/FLIGHT.md](flight/FLIGHT.md), [hardware/ardupilot/README.md](hardware/ardupilot/README.md)).

## Results

| What | Result | Evidence |
| --- | --- | --- |
| Simulator, 8 scenarios × 20 seeds | dense (10 survivors): 100 % kitted, 596/600 pts mean, kit error 0.55 m; calm, comms loss, decoys: 100 %; one drone dies mid-mission: 97 %; 0 fence breaches anywhere; min separation ≥ 9.2 m | `python evaluate.py --seeds 20` |
| Fastest use of 3 drones | 3 all-rounders: 10 ha in 7:08 mean / 7:48 worst, everyone kitted in 20/20 layouts, all inside the 15-min bonus; scout/delivery splits are slower or fail | `evidence/strategy_study_2026-12-10/` |
| Fit to our parts list | Pixhawk 6X / PM02D / DShot300 / TF02-Pro / ELRS settings and a 17 in first-flight tune written by `fc_setup` (SITL-accepted); Pi 5 CPU detector on the whole frame (est. 1.5 fps → 14 m/s max search); telemetry 80 → 4.5 kbit/s per drone; frame study of 3,240 designs → quad X 733 mm, 4.66 kg, ~24 min, with CAD | `docs/HARDWARE_FIT.md`, `hardware/design/` |
| Adaptive release height | the kit goes from the height worth the most (expected points vs time, wind-aware); if 4 m cannot be reached (tree, roof, stalled descent) it releases from where it is, re-aimed. SITL: 8/8 kitted in 2 m/s wind | `docs/RELEASE_HEIGHT.md`, `evidence/release_height_2026-12-11/` |
| Hard-condition test sets | test video 2 (haze, rain, evening, glare, blur, 34 / 46 m) and a same-frames conditions sweep, labelled; found motion blur as the detector's worst case, so training tiles now get weather augmentation | `evidence/test_video2_2026-12-11/`, `tools/flood_test/` |
| Real flood footage | detector on two real drone flood clips (Punjab boat rescue, Indian river crowd); whole stack on 3 SITL autopilots with the footage as camera: geotags → confirm at 15 m → kits released | `evidence/footage_test_2026-12-11/`, `docs/FOOTAGE_TEST.md` |
| Battery | planned by flight phase: deliveries, landing and pad queue counted; low hops between close survivors; descend while waiting for the pad; lands above the Pixhawk's own low-battery RTL. 10 ha: 42 s faster, 3 % less battery per drone; short-battery stress test: 0 drones run flat (was up to 20 of 60) | `evidence/strategy_study_2026-12-10/`, `STATUS.md` (Battery) |
| Real ArduPilot (SITL, 3 autopilots) | 14/14 people geotagged and kitted within 3 m (release error ≤ 0.07 m), 4/4 decoys rejected, 0 fence breaches; run 2: 3/3 landed inside the 12 ft pad | `evidence/sitl_2026-12-09/` |
| Drone agents + one-command launch (SITL, 3 autopilots) | detection projected on each drone's "Pi", only GPS fixes over the telemetry link; `mission_day.py` stopped on a NO-GO, then GO → 8/8 people kitted within 3 m, decoys rejected, 0 % frames lost | `evidence/agent_mission_sitl_2026-12-10/` |
| Autopilot safety net (SITL) | brain killed → RTL in 5.0 s; low battery → RTL; target outside fence refused, breach → RTL; kit servo 1900→1100 | `evidence/fc_failsafe_2026-12-09/` |
| Detector through our stack | flood test video, 65 people: public-data model training on Colab now (VisDrone + HERIDAL + SeaDronesSee + KIOS, 180° rotation); previous 4-epoch model 30 % recall | `evidence/flood_video_bench_2026-12-09/` |

## Rulebook requirements (v2.2)

| Requirement | Where | State |
| --- | --- | --- |
| ≥ 2 autonomous drones as one fleet | `swarm.py`, `brain/allocator.py`, `brain/protocol.py` | sim + SITL validated (2 and 3 drones) |
| Organiser boundary, up to 10 ha | `mission/mission_file.py` (QGC .plan, KML, GeoJSON), polygon geofence uploaded to each autopilot | SITL validated |
| Detect and geotag up to 10 survivors | rakshak-ml detector → `brain/camera.py` → `brain/registry.py` → `geotags.csv` / GeoJSON | sim + SITL validated; final model training |
| Deliver 200 g kit near each survivor | `brain/drop_model.py` (drag + wind), `brain/executor.py` confirm/release/verify, servo on AUX1 | SITL validated; magazine on hardware |
| No manual replanning after start | GCS has only ABORT and RECALL | by design |
| No GSM / LTE / public Wi-Fi / internet / cloud | local MAVLink + UDP links only | by design; radio choice on hardware |
| One GCS, one operator, live video | `gcs/server.py` via `fly.py --gcs`; drone agent forwards camera previews over an IP link | built; real cameras on hardware |
| Failsafes: geofence, RTH, low battery, link loss, abort, recall | brain: `brain/safety.py`, `brain/failsafes.py`; autopilot: `flight/fc_params.py` | sim + SITL validated, both layers |
| 12 ft × 12 ft pad, safe landing | `brain/traffic.py` landing slots, one drone at a time | sim + SITL validated |
| 30-min limit, ≤ 15-min fast bonus | strategy study | 7:08 mean on 10 ha |
| 5-minute setup | one mission file + one command (`tools/mission_day.py`, pre-flight GO/NO-GO built in) | SITL ✔; timed rehearsal on hardware |
| Fleet AUW ≤ 25 kg, custom airframe | `feasibility.py`, `hardware/fleet.json` | needs weighed parts |

## Still to be done on the real drones

Flash the autopilots and calibrate them, then load `hardware/ardupilot/D1–D3_old.param`. After that,
run one test day with `fieldtest/`: camera calibration, flight logs, kit drops, geotags against
surveyed markers and radio range. Then train on our own labelled 40 m flights. The order is in
[fieldtest/README.md](fieldtest/README.md).
