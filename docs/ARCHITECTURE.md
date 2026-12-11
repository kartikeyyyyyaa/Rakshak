# RakshakX architecture

File-by-file map of what calls what, and where to change common things: [CODE_MAP.md](CODE_MAP.md).

Three drones search a flooded area. They find people, confirm each one from low height, and drop a
200 g survival kit next to them. One operator watches a single ground station. Two repositories work
together:

- **rescue_brain** (the root of this repo, Rakshak) decides what every drone does.
- **ml/** (in this repo, formerly rakshak-ml) trains the person detector and runs it on each
  drone's Raspberry Pi.

## Data flow

```mermaid
flowchart LR
  subgraph Drone["Each drone (Raspberry Pi 5 + Pixhawk)"]
    CAM[Camera] --> PER["ml/ perception service\n(YOLO26, tiled, Hailo, --role auto)"]
    PER -- "UDP localhost 14650" --> AG["flight/drone_agent.py\nproject with the Pi's own pose clock"]
    FC["Pixhawk / ArduCopter\n(own failsafes, fence)"] -- "TELEM2: pose" --> AG
  end
  AG -- "GPS fixes (fix_wire): UDP Wi-Fi\nor MAVLink TUNNEL via the radio" --> LINK
  subgraph Brain["rescue_brain (ground laptop)"]
    LINK["flight/agent_link.py"] --> GEO["fixes: GPS + 2x2 covariance\n(camera model runs on the Pi)"]
    GEO --> REG["brain/registry.py\nsurvivor tracks, dedupe, Kalman"]
    REG --> ALLOC["brain/allocator.py\nauction, queues, leases"]
    COV["brain/coverage.py\nlanes in the mission polygon"] --> EXE
    ALLOC --> EXE["brain/executor.py\nsweep / confirm / drop / verify / RTH"]
    EXE --> TRAF["brain/traffic.py\nseparation, height layers, pad slots"]
    TRAF --> SAFE["brain/safety.py + failsafes.py\ndeterministic, always wins"]
    SAFE --> MAV["flight/mavlink_fc.py\nGUIDED, servo, fence upload, 1 Hz heartbeat"]
  end
  MAV -- "MAVLink, sysid 245" --> FC
  FC -- "pose, battery, wind" --> MAV
  Brain --> GCS["gcs/server.py\none operator: map, geotags, video,\nABORT / RECALL only"]
```

## Layers and who decides what

| Layer | Modules | Decides | Can be overridden by |
| --- | --- | --- | --- |
| Mission input | `mission/mission_file.py`, `mission/geometry.py` | boundary polygon, home, pad; refuses invalid files | nothing (fails closed) |
| Perception | `ml/rakshak_ml/runtime/`, `flight/drone_agent.py` (on the Pi), `flight/agent_link.py` (ground), `flight/pose_buffer.py` | boxes in pixels, projected with the pose at exposure time on the Pi | person-class filter |
| Geolocation | `brain/camera.py`, `brain/geolocation.py` | GPS position + uncertainty per box | registry gating |
| Shared belief | `brain/registry.py`, `brain/resync.py` | which detections are the same person; confirmed / rejected | confirm looks from 15 m |
| Planning | `brain/coverage.py`, `brain/allocator.py` | lanes per drone; which drone serves which survivor | leases expire -> back to auction |
| Execution | `brain/executor.py`, `brain/drop_model.py`, `brain/payload.py` | confirm, wind-corrected release point, verify kit landed | traffic, safety |
| Traffic | `brain/traffic.py` | separation, height layers (37/40/43 m), one drone low per spot, pad order | safety |
| Battery planning | `brain/energy.py`, `flight/profile.py` | power by flight phase, cost of each delivery, landing and pad queue, distance-based reserve | — |
| Safety (brain) | `brain/safety.py`, `brain/failsafes.py` | battery reserve, geofence, link loss, abort, recall | operator ABORT / RECALL |
| Safety (autopilot) | ArduCopter + `flight/fc_params.py` | RTL if the brain dies (5 s), low battery, fence breach, RC loss, EKF | the safety pilot's RC |
| Swarm messages | `brain/protocol.py`, `brain/mesh.py` | ids, seq, ack, expiry, epochs, CRC; DIGEST/DELTA resync | — |

**No learned component can command a motor.** The detector only produces candidates. The brain needs
repeated sightings and a 15 m confirm look before it spends a kit. Two independent safety layers sit
below everything: the brain's own supervisor, and the autopilot's failsafes, which still work if the
brain crashes.

## Mission phases (per drone)

```mermaid
stateDiagram-v2
  [*] --> SWEEP: takeoff to own height layer
  SWEEP --> DELIVER: awarded a confirmed or candidate survivor
  DELIVER --> DROP: over the survivor (only one drone low per spot)
  state DROP {
    CONFIRM: descend to 15 m, 2-3 looks
    RELEASE: descend to 4 m, wind-corrected release
    VERIFY: look for the kit, climb when the airspace above is clear
    CONFIRM --> RELEASE: person seen
    CONFIRM --> [*]: nobody -> rejected, kit kept
    RELEASE --> VERIFY
  }
  DROP --> DELIVER: more in queue
  DROP --> SWEEP: queue empty, kits left
  SWEEP --> RTH: area covered / no kits / battery reserve / recall
  RTH --> [*]: land in turn on the 12 ft pad
```

## Where the numbers come from

| Claim | Evidence | Reproduce |
| --- | --- | --- |
| Scores, kit error, separation over 8 scenarios | `results/eval.json` | `python evaluate.py --seeds 20` |
| 3 all-rounders fastest, 7:08 mean / 7:48 worst on 10 ha | `evidence/strategy_study_2026-12-10/` | `python tools/strategy_study.py --from-log evidence/flight_log_sitl_2026-12-09/flight_log.json` |
| Full 3-drone missions on real ArduPilot (SITL) | `evidence/sitl_2026-12-09/` | see its README |
| Autopilot failsafes (brain crash, battery, fence, servo, landing) | `evidence/fc_failsafe_2026-12-09/` | `tools/fc_setup.py`, `tools/fc_failsafe_test.py` |
| Vertical timings and drain from flight logs | `evidence/flight_log_sitl_2026-12-09/` | `python -m fieldtest.flight_log <log>.BIN` |
| Detector through the real stack on a flood video | `evidence/flood_video_bench_2026-12-09/` | `tools/video_bench.py` |

## Running it

```bash
python -m unittest discover -s tests                # 136 tests
python run.py dense                                 # one simulated mission
python fly.py --fake --gcs 8080 --realtime          # live ground station on simulated drones
python fly.py --mavlink COM5,COM6,COM7 --mission missions/<zone>.plan --perception udp --gcs 8080
```
