# Code map: what talks to what, and where to change things

This complements `ARCHITECTURE.md`, which says *why*. This file says *where*. It was generated from the
real imports on 11 Dec 2026, commit `d982f96`. "Lines" counts non-blank lines that are not comments.

## How much is done

| Part | Files | Lines | State |
| --- | --- | --- | --- |
| Brain (`brain/`, `swarm.py`, `config.py`) | 24 | ~4,100 | Code complete for submission |
| Flight link and drone agent (`flight/`) | 13 | ~2,100 | Complete; SITL-validated, Pi hardware run pending |
| Simulator, mission file, GCS (`sim/`, `mission/`, `gcs/`, `scenarios.py`) | 8 | ~740 | Complete |
| Launch, setup, test and video tools (`tools/`, `fly.py`, `run.py`, `evaluate.py` …) | 43 | ~6,600 | Complete |
| Field-test kit (`fieldtest/`) | 7 | ~1,150 | Ready; needs a test day |
| Detector package (`ml/rakshak_ml/`) | 24 | ~3,300 | Pipeline complete; **model not trained yet** |
| Frame study and CAD (`hardware/design/`) | 3 | ~490 | Complete; estimates until the parts are weighed |
| Tests (`tests/`, `ml/tests/`) | 29 | ~3,750 | 199 + 55, all passing |
| Whole repo (Python) | 161 | ~23,500 | |

Not done, and not code: GPU training of the detector, the drone hardware, calibration and field tests.

## 1. The running system (mission day)

```
 ON EACH DRONE (Raspberry Pi + Pixhawk)                         GROUND LAPTOP
 ┌───────────────────────────────────────────────┐            ┌─────────────────────────────────────────┐
 │ camera                                        │            │ tools/mission_day.py  (one command)     │
 │   │ frames                                    │            │   ├─ tools/preflight.py  GO / NO-GO     │
 │   ▼                                           │            │   │    └─ flight/fc_params.py (settings)│
 │ ml/rakshak_ml/runtime/service.py              │            │   └─ fly.py  ─────────────────────┐     │
 │   sources.py → detector.py → schema.py        │            │                                    ▼     │
 │   │ UDP 14650 detections (pixels)             │            │ flight/mavlink_fc.py  telemetry, wind,  │
 │   ▲ UDP 14652 height above ground             │            │   rangefinder, goto/land/servo, TUNNEL  │
 │   ▼                                           │  MAVLink   │ flight/agent_link.py  GPS fixes in      │
 │ flight/drone_agent.py  ("the Pi software")    │◄──radio───►│ flight/linked_world.py  (real drones    │
 │   perception_link.py: pixels → ground GPS     │  TUNNEL    │   look like the sim World to the brain) │
 │     pose_buffer.py (pose at exposure time)    │            │   │                                     │
 │     brain/camera.py (projection, lens)        │            │   ▼                                     │
 │   fix_wire.py: packs fixes for TUNNEL         │            │ swarm.py  Swarm.step()  every tick      │
 │   ▼                                           │            │   (the brain, section 2)                │
 │ Pixhawk / ArduPilot (failsafes on board)      │            │   ▼                                     │
 └───────────────────────────────────────────────┘            │ gcs/server.py + index.html  (operator)  │
                                                               │ brain/report.py  mission_report.json    │
                                                               └─────────────────────────────────────────┘
```

**Important:** the brain never talks to hardware directly. It only calls a few methods on a "world":
`move_toward`, `wind_estimate`, `confirm_look`, `kit_impact`, `descent_blocked` and so on.
- `sim/world.py` answers them from simulated ground truth.
- `flight/linked_world.py` answers them from real (or SITL) autopilots.

So **any brain change can be tested in the simulator first**.

## 2. One brain tick: `swarm.py` → `Swarm.step(dt)`

| Order | What happens | Module(s) |
| --- | --- | --- |
| 0 | Heartbeats; peers notice silent drones | `brain/mesh.py` (+ `brain/protocol.py` message format) |
| 1 | Each flying drone perceives; fixes go into the shared survivor list; new or confirmed tracks are broadcast | `perceive` hook (sim: `brain/perception.py`; real: `flight/agent_link.py`) → `brain/registry.py` (fusion) ← `brain/geolocation.py` |
| 2 | Every 0.4 s: auction. Each survivor is leased to the best drone | `brain/allocator.py` ← `brain/energy.py` (route battery cost) |
| 3 | Mission failsafes: clock limit, link loss, recall | `brain/failsafes.py` |
| 4 | Traffic: closest-approach conflicts, right of way, pad landing slots | `brain/traffic.py` |
| 5 | Per-drone safety check, then the drone's state machine | `brain/safety.py` → `brain/executor.py` |
| 6 | Reconcile tasks, re-plan if a drone is lost, periodic syncs | `swarm.py` itself, `brain/coverage.py` |
| — | Score and report | `brain/scoring.py`, `brain/report.py` |

### Inside `brain/executor.py` (one drone)

`SWEEP` (search lanes from `coverage.py`) → `DELIVER` (fly to the survivor, low hop if close) →
`DROP` with three phases:
- `CONFIRM`: a 15 m look (`world.confirm_look`). Here the release height is chosen by `release_height.py`
  and the release point by `drop_model.py`.
- `RELEASE`: descend and release. If the descent is blocked (`world.descent_blocked`), it re-aims for the
  height it reached. The kit is tracked by `payload.py`.
- `VERIFY`: watch where the kit landed.

Then the next task or `SWEEP` again, then `RTH` → pad slot → `LANDED`. Battery is checked all along by
`energy.py`: `need_home` and `finish_and_home`.

## 3. Every module: job, users, when to touch it

### brain/

| File | Job | Used by | Touch it to… |
| --- | --- | --- | --- |
| `executor.py` | Per-drone state machine (search, deliver, confirm, release, verify, home) | `swarm.py` | change mission behaviour step by step |
| `allocator.py` | Auction: which drone takes which survivor, leases | `swarm.py` | change task assignment |
| `registry.py` | Fuses many sightings into one track per person; confirm counts; merges duplicates | `swarm.py` | change how geotags are fused or confirmed |
| `geolocation.py` | Fix data type + sim position noise | registry, flight links | rarely |
| `camera.py` | Pixel → ground projection (attitude, lens model) | `flight/perception_link.py`, `tools/sitl_camera.py` | camera mounting, FOV, lens calibration |
| `coverage.py` | Search lanes inside the polygon; coverage ledger | executor, `swarm.py` | search pattern / overlap |
| `energy.py` | Battery cost per flight phase; reserve; "can I still get home" | executor, allocator, traffic, safety | battery rules |
| `drop_model.py` | Kit fall physics with drag + wind; release point; NIDAR points | executor, `release_height.py`, `sim/world.py`, `fieldtest/drop_score.py` | kit drag / mass |
| `release_height.py` | Chooses the release height: expected points vs time | executor | trade-off between time and accuracy |
| `payload.py` | Kit inventory, release events, outcomes, no double release | executor, `swarm.py` | kit mechanism logic |
| `traffic.py` | Collision avoidance (closest approach), altitude layers, pad queue | `swarm.py`, failsafes | separation rules |
| `safety.py` | Geofence approval of every target, low-battery RTH | executor, `swarm.py` | fence rules |
| `failsafes.py` | Mission-level failsafes (clock, link loss, recall) | `swarm.py`, `run.py` | failsafe policy |
| `mesh.py`, `protocol.py` | Drone-to-drone messages (simulated mesh; wire format) | `swarm.py` | comms |
| `resync.py` | Ledger merge for the future per-drone brain | tests only (not wired yet) | the decentralised-brain step |
| `policy.py` | Search policy hook (rule-based / revisit / learned) | `swarm.py`, `visualize.py` | learned search later |
| `perception.py` | Simulated detector | `swarm.py` (sim only) | sim realism |
| `scoring.py` | NIDAR points table | `swarm.py`, studies | if the rulebook changes |
| `report.py` | `mission_report.json`, geotags CSV/GeoJSON | `fly.py`, `run.py` | report format |
| `feasibility.py` | Mass / endurance / time budget calculator | `feasibility.py`, `tools/optimal_speed.py` | airframe planning |

### flight/ (real or SITL vehicles)

| File | Job | Touch it to… |
| --- | --- | --- |
| `mavlink_fc.py` | Ground ↔ Pixhawk: telemetry, wind, rangefinder, goto/land/RTL/servo, TUNNEL in | new MAVLink data or commands |
| `linked_world.py` | Makes real drones look like `sim.World` to the brain (target heights, arrival, blocked descent) | how the brain's intent becomes autopilot commands |
| `drone_agent.py` | The Pi program: detector link, projection, fixes → TUNNEL, kit switch, video forwarding | on-drone behaviour |
| `perception_link.py` / `agent_link.py` | Detections → GPS fixes (on the Pi) / fixes → brain (on the ground) | perception plumbing |
| `pose_buffer.py` | Drone pose at the camera's exposure time | camera timing |
| `fix_wire.py` | Compact binary packing of fixes for TUNNEL | wire format |
| `fc_params.py` | Every ArduPilot setting the team requires (written by `fc_setup`, checked by `preflight`) | autopilot settings |
| `profile.py` | Loads `hardware/flight_profile*.json` (measured speed, drain, leg times) | measured numbers |
| `fake_fc.py`, `interface.py`, `geo.py` | Fake fleet for tests; FC interface; lat/lon ↔ metres | rarely |

### Other folders

- **`sim/world.py`, `scenarios.py`:** simulated truth: survivors, decoys, wind, drop physics, trees.
  Add a test situation in `scenarios.SCENARIOS`.
- **`mission/mission_file.py`, `geometry.py`:** reads the organiser's boundary (.plan, .waypoints, KML,
  GeoJSON, CSV), and does the polygon maths.
- **`gcs/server.py`, `index.html`:** the operator's web page (map, fleet, geotags, ABORT/RECALL, live video).
- **`ml/rakshak_ml/`:** the detector.
  - `data/prepare.py` + `data/weather.py`: build the training set.
  - `train.py`: training.
  - `evaluate.py`: thresholds.
  - `export.py`: export for the Hailo.
  - `runtime/service.py`: what runs on the Pi.
- **`fieldtest/`:** turns test-day logs into numbers for `config.py`. It covers the camera, battery and leg
  times, drops, geotags and radio range.
- **`tools/`:** see the next section.

## 4. Entry points

| Command | What it runs |
| --- | --- |
| `python tools/mission_day.py --connect …` | Mission day: pre-flight → `fly.py` on real autopilots |
| `python fly.py --fake` / `--mavlink …` | Brain on a fake fleet / on real or SITL autopilots, with GCS |
| `python run.py <scenario>` | One simulated mission + report |
| `python evaluate.py --seeds 20` | Scoreboard over 8 scenarios × N seeds |
| `python tools/strategy_study.py`, `tools/release_study.py` | Strategy / release-height studies |
| `python tools/footage_mission.py …` | Whole stack on recorded video with SITL |
| `python tools/flood_test/evaluate_video.py …` | Score a detector on a labelled test video |
| `python -m unittest discover -s tests` | 199 brain tests (`cd ml` for the 55 detector tests) |

## 5. Where to change common things

| You want to… | Change | Check with |
| --- | --- | --- |
| Use the newly trained detector | copy `selected.pt` into the Pi's model folder (`ml/configs/deploy.yaml` says where); thresholds come from `rakshak_ml.evaluate` | `tools/flood_test/evaluate_video.py` on test videos 1 and 2 |
| Change search / confirm / release heights | `config.py`: `SCOUT_ALT`, `CONFIRM_ALT`, `RELEASE_ALT` | `evaluate.py`, a SITL run |
| Make drops faster vs more accurate | `config.py`: `DROP_TIME_VALUE` (or `RELEASE_ADAPTIVE = False`) | `tools/release_study.py` |
| Put measured drone numbers in | test day → `python -m fieldtest.flight_log … --profile hardware/flight_profile.json` | `fly.py --profile` |
| Tune battery safety | `config.py`: `RESERVE`, `RETURN_MARGIN`; logic in `brain/energy.py` | `tests/test_v3_energy.py`, strategy study |
| Tune separation | `config.py`: `SEPARATION_MIN`, `SEP_PLAN`, `ALT_LAYER_STEP`; logic in `brain/traffic.py` | `evaluate.py` (minsep column) |
| Change the search pattern | `brain/coverage.py`, `config.LANE_FACTOR` | `evaluate.py` coverage % |
| Change how survivors are assigned | `brain/allocator.py` | `tests/test_v2_*`, `evaluate.py` |
| Add an autopilot setting | `flight/fc_params.py` (`settings_for`) | `tools/fc_setup.py`, pre-flight |
| Change a part (LiDAR, ESC protocol, receiver, props) | `hardware/fleet_rakshakx.json` `hardware` block → `fc_params.hardware_settings` | `fc_setup --fleet … --initial-tune`, `tests/test_v5_hardware.py` |
| Switch detector between whole frame and tiles | `ml/configs/deploy.yaml` `whole_frame`; export size in `rakshak_ml/export.py` | `rakshak_ml.bench --whole-frame --speed 10` |
| Change MAVLink stream rates | `flight/mavlink_fc.py` `LEAN_RATES`; `fly.py --telemetry` | SITL run |
| Change the frame | `hardware/design/frame_study.py`, `hardware/design/cad_drone.py` (`P`) | re-run both, `checks()` |
| Read a new sensor from the Pixhawk | `flight/mavlink_fc.py` `poll()` → `Telemetry` → `flight/linked_world.py` `sync()` | SITL run |
| Change what the operator sees | `gcs/server.py`, `gcs/index.html` | `fly.py --fake --gcs 8080` |

**Rule of thumb:**
1. Change the brain.
2. Run `python -m unittest discover -s tests`.
3. Run `python evaluate.py --seeds 20` and compare with the scoreboard in `STATUS.md`.
4. For anything that touches flight, do one SITL run (`tools/footage_mission.py` or the commands in
   `evidence/agent_mission_sitl_2026-12-10/README.md`).
