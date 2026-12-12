# Rescue Swarm Brain

> **Submission guide: [SUBMISSION.md](SUBMISSION.md). Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Detector (training, Colab, on-drone service): [ml/](ml/README.md).** v2/v3 (Dec 2026): see [STATUS.md](STATUS.md) for what changed, the task-allocation
> checklist (DESIGNED / IMPLEMENTED / SIM-VALIDATED / VALIDATED) and the open risks.
> New in v2: rakshak-ml geometry fixes + perception link, organiser mission files and
> polygon geofence (uploaded to ArduPilot), closed-loop wind-compensated delivery,
> payload inventory, CPA traffic manager with pad slots, swarm protocol (seq/ack/epoch/CRC),
> NIDAR scoring in `evaluate.py`, feasibility engine, geotag reports and a
> single-operator GCS (`fly.py --gcs 8080`).

The autonomous brain for the RakshakX / NIDAR flood search-and-rescue swarm.
It covers perception, fusion, planning, the task auction, swarm messaging,
safety and flight control. It also comes with three ways to watch it work:
a live simulator, a browser replay built like a ground-control station, and a
flight bridge that flies the same code on ArduPilot drones.

The core runs on **plain Python 3.9+ with no dependencies**. Extra packages
are only needed for the optional pieces (see `requirements.txt`).

## Quick start

```bash
cd rescue_brain
python run.py                 # fly one mission (calm), print the log + result
python run.py --all           # every scenario, one summary table
python run.py --failsafe-test # fire each failsafe on cue
python evaluate.py --seeds 25 # the scoreboard: mean metrics + NIDAR score over many seeds
python -m unittest discover -v   # 136 tests, all layers + whole missions + field-test tools
python feasibility.py --sweep    # can the fleet do 10 ha in 30 min? mass, energy, P(detect)
python run.py dense --mission missions/sample_flood_zone.plan --report results/demo
python fly.py --fake --gcs 8080 --realtime   # live single-operator GCS at http://localhost:8080
python tools/strategy_study.py               # which 3-drone split is fastest (S1 all-rounders)
```

## Pixhawk setup

Settings for every flight controller (failsafes, fence, height layers, speeds, kit servo) and the
tool that checks or writes them: [hardware/ardupilot/README.md](hardware/ardupilot/README.md).

```bash
python tools/fc_setup.py --connect COM5 --ids D1           # check one drone
python tools/fc_setup.py --connect COM5 --ids D1 --write   # write + verify (props off)
```

## Mission day

One command: pre-flight GO/NO-GO for every drone, the operator types GO, the mission runs on its
own and leaves geotags and the report in `runs/<date-time>/`. Checklist: [docs/MISSION_DAY.md](docs/MISSION_DAY.md).

```bash
python tools/mission_day.py --connect COM5,COM6,COM7 --mission missions/<organiser file>.plan --cells 4 --capacity 5200
```

Real footage: `tools/footage_view.py` (what the detector sees in any video) and `tools/footage_mission.py`
(the whole system on recorded footage): see [docs/FOOTAGE_TEST.md](docs/FOOTAGE_TEST.md).

Code map (what calls what, where to change things): [docs/CODE_MAP.md](docs/CODE_MAP.md).

Our parts list (Pixhawk 6X, Pi 5, TF02-Pro, ELRS…): settings, Pi 5 detector speed and wiring in
[docs/HARDWARE_FIT.md](docs/HARDWARE_FIT.md); frame design study and CAD (STEP) in [hardware/design/](hardware/design/README.md).

Release height: the kit is dropped from the height worth the most (expected points vs time, wind-aware),
and from wherever the drone can get to when 4 m is out of reach: [docs/RELEASE_HEIGHT.md](docs/RELEASE_HEIGHT.md).

Battery planning uses `hardware/flight_profile.json` (real speed, drain per flight phase, leg times),
made from a test flight with `python -m fieldtest.flight_log <logs>.BIN --profile hardware/flight_profile.json`.
Best cruise speed for battery: `python tools/optimal_speed.py` (estimate), confirmed by the speed sweep
in `fieldtest/README.md`.

## Field test day

`fieldtest/` turns a day at the test ground into the numbers `config.py` still estimates
(camera FOV, battery drain, climb/descent/landing times, kit drag, geotag bias, radio range).
Order of tests and what to bring: [fieldtest/README.md](fieldtest/README.md).

```bash
python -m fieldtest.calibrate_camera calib.mp4 --cols 9 --rows 6 --square-mm 25
python -m fieldtest.flight_log 00000001.BIN --capacity-mah 5200
python -m fieldtest.drop_score drops.csv
python -m fieldtest.geotag_score markers.csv results/<mission>/geotags.csv
python -m fieldtest.range_test echo            # ground;  `send --to ip:14700` on the drone
```

## Watch it

| What | Command | Needs |
| --- | --- | --- |
| **Live simulator**: the real brain animated, with controls to kill drones, cut the link, change wind, recall or abort | `python visualize.py drone_loss` | matplotlib |
| Still image or GIF for slides | `python visualize.py dense --gif mission.gif` | matplotlib, pillow |
| **GCS replay**: recorded missions in the browser, with a flooded village, live camera feeds and all mesh traffic | `python record.py && python build_viewer.py`, then open `viewer/rescue_swarm_replay.html` | nothing |
| **Fly the brain on vehicles** (software-in-the-loop) | `python fly.py --fake` | nothing |
| Fly ArduPilot SITL or real drones | see `flight/FLIGHT.md` | pymavlink |

Live simulator keys: `space` pause · `1/2/3` or click to disable a drone ·
`L` cut/restore the link · `↑↓` wind · `[ ]` battery drain · `R` recall ·
`A` abort · `F` speed · `P` policy · `G` ground truth · `N` new mission ·
`S` next scenario.

## How the brain is built

Information flows up and authority flows down. No learned component can
command a motor.

```
 camera ─▶ Perception ─▶ Geolocation ─▶ Survivor registry ─▶ Coverage + auction ─▶ Executor ─▶ Safety ─▶ Flight controller
           (YOLO26,      (pixel → GPS,   (multi-target        (lawnmower routes,     (sweep /    (battery,   (ArduPilot via
            tiled)        2×2 covariance) tracker, dedupe)     bids, queues)          deliver /   geofence,   MAVLink)
                                                                                      return)     failsafes)
                      everything the drones must agree on goes over the MESH (brain/mesh.py)
```

```
rescue_brain/
├── config.py            every tunable constant, in one place
├── swarm.py             the loop: wires all layers together each tick
├── run.py · evaluate.py · scenarios.py
├── visualize.py         live simulator (matplotlib)
├── record.py · build_viewer.py · viewer/     browser GCS replay
├── fly.py · flight/     flight layer: fake fleet, MAVLink/ArduPilot, geo, FLIGHT.md
├── sim/world.py         ground truth: arena, people, drones, wind, battery
├── brain/
│   ├── perception.py    mock detector (sim) — the real one is detector/
│   ├── camera.py        pixel → world projection with a 2×2 error ellipse
│   ├── geolocation.py   Fix type + sim geolocation
│   ├── registry.py      multi-target tracker: association, Kalman fusion, ghost merge
│   ├── coverage.py      coverage ledger, band partition, lawnmower routes
│   ├── allocator.py     greedy auction with per-drone delivery queues
│   ├── executor.py      per-drone behaviour (sweep → deliver → drop → return)
│   ├── safety.py        deterministic per-drone supervisor
│   ├── failsafes.py     the six required failsafes + operator commands
│   ├── mesh.py          swarm messaging, heartbeats, loss detection, leader
│   └── policy.py        seam for a learned advisor (trained later)
│   ├── drop_model.py    v2: ballistic kit drop with drag + wind -> release point
│   ├── payload.py       v2: kit inventory, release nonces, DELIVERED/UNVERIFIED/FAILED
│   ├── traffic.py       v2: CPA conflicts, right of way, altitude layers, pad slots
│   ├── protocol.py      v2: message envelope (seq, epoch, TTL, priority, ACK, CRC32)
│   ├── scoring.py       v2: NIDAR 2.0 Final Mission score from a sim run
│   ├── feasibility.py   v2: mass / thrust / endurance / coverage / time budget
│   └── report.py        v2: geotags.csv / .geojson / mission_report.json
├── mission/             v2: organiser mission-file loader (fail-closed) + polygon geometry
├── gcs/                 v2: single-operator GCS (map, fleet, geotags, live video, ABORT/RECALL)
├── flight/perception_link.py   v2: rakshak-ml UDP detections -> pose_at(t) -> world fixes
├── hardware/            v2: fleet mass/propulsion/battery file for feasibility.py
├── missions/            v2: sample organiser files (.plan, .kml, .csv)
├── tools/sitl_camera.py v2: camera stand-in for ArduPilot SITL runs
├── detector/            YOLO26 wrapper, tiled inference, adapter into the brain
├── train/               detector fine-tuning script, data.yaml, DATASET.md
└── tests/               unit + integration tests
```

## The swarm mesh

The drones coordinate by messaging each other over their own radio mesh. The
ground station is just another node that listens while its link is up. Losing
a drone is detected the realistic way: it stops sending heartbeats, its peers
declare it lost after 1.6 s, and the leader re-plans.

| Message | When | Example |
| --- | --- | --- |
| `HB` | every second, per drone | `SRCH 86% (158,120) k3` |
| `SIGHT` / `CONFIRM` | a new contact / enough sightings to be a survivor | `S4 confirmed, 3 sightings ±2.0 m` |
| `BID` / `AWARD` | the auction for each survivor | `S4 cost 28 m` → `S4 -> D3 (3 bids)` |
| `DROP` | kit delivered | `kit delivered to S4, 2 left` |
| `SYNC` / `COV` | batched track updates / coverage ledger | `+14 cells, ledger 62%` |
| `MERGE` | two tracks were the same person | `S9 is S3` |
| `LOST` / `LEADER` / `PLAN` | peer silent → declared lost → bands re-split | `re-plan after losing D2: D1[0-50%] D3[50-100%]` |
| `FS` / `RTB` / `CMD` / `LINK` | failsafes, return to base, operator commands, ground link | `RECALL -- return to pad` |

A 48 s mission uses about 250 messages and 9 KB in total.

## Results

Simulator, 20 seeds per scenario (`python evaluate.py --seeds 20`). Score is NIDAR Final Mission points
(`brain/scoring.py`).

| Scenario | Kitted | Score (mean / 600) | Kit error | Fence breaches | Min separation |
| --- | --- | --- | --- | --- | --- |
| Calm (6 people) | 100 % | 419 | 0.52 m | 0 | 10.0 m |
| Dense (10) | 100 % | 596 | 0.55 m | 0 | 9.9 m |
| Decoys (6 + 4 decoys) | 100 % | 417 | 0.56 m | 0 | 9.2 m |
| Comms loss | 100 % | 417 | 0.55 m | 0 | 9.9 m |
| Drone loss (8, D2 dies) | 97 % | 447 | 0.54 m | 0 | 9.9 m |
| NIDAR max (2 drones, 10 people) | 94 % | 577 | 0.55 m | 0 | 9.2 m |
| Storm (wind 0.85, 1.6x drain) | 67 % | 323 | 0.58 m | 0 | 9.6 m |

The simulator compresses battery life to about 2.7 min, so storm and NIDAR max run out of battery on
purpose. Real-time timings are in the strategy study (3 drones, 10 ha: 7:08 mean, 7:48 worst).
ArduPilot SITL results are in `evidence/` and summarised in [SUBMISSION.md](SUBMISSION.md).

## Build phases

| Phase | Status |
| --- | --- |
| 0. Basic model: the whole brain running in simulation | done |
| 1. Real perception: YOLO26 + tiling + camera projection | done; detector training on Colab in rakshak-ml (`docs/history/PHASE1.md`) |
| 2. Geolocation + fusion: 2x2 covariance, multi-target tracker | done |
| 3. Planning + allocation: lawnmower routes, auction, queues, leases | done |
| 4. Safety: brain failsafes + autopilot failsafes | done; autopilot side verified in SITL (`evidence/fc_failsafe_2026-12-09/`) |
| 5. Evaluate across situations: scoreboard, strategy study, policy seam | done |
| Swarm protocol: seq/ack/epoch/CRC, partition resync | done |
| Flight layer: fake fleet, MAVLink/ArduPilot, fence upload, brain heartbeat | done; 3-drone SITL missions incl. one through the drone agents launched by `mission_day.py`; real drones pending |

## Known limits

- The brain runs as one process for the whole fleet (`fly.py`). Per-drone processes over
  `brain/protocol.py` are designed for, but not the default yet.
- Geolocation assumes flat ground. Lens distortion is measured by `fieldtest/calibrate_camera.py`
  and applied on the drone (`flight.drone_agent --calib calib.json`).
- Detector accuracy is the main open risk until the Colab-trained model and our own 40 m flights are
  in (flood test: 30 % recall with the quick 4-epoch model).
- Kits are released from a hover. Hitting the 1 m ring depends on the 15 m visual confirm fix and
  on the wind estimate; measure both with `fieldtest/drop_score.py`.
