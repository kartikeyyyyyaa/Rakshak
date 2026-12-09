# Rescue Swarm Brain

> **v2 (Dec 2026): see [STATUS.md](STATUS.md)** for what changed, the task-allocation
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

## Results (sim, 10 seeds per scenario, mock detector)

| Scenario | Rescued | Full success | Double deliveries |
| --- | --- | --- | --- |
| Calm (6 people) | 100% | 100% | 0 |
| Dense (10) | 100% | 100% | ~0 |
| Sparse (2) | 100% | 100% | 0 |
| Comms loss | 100% | 100% | 0 |
| Drone loss (8, D2 dies at 18 s) | 96% | 90% | 0 |
| Storm (wind 0.85, 1.6× drain) | 65% | 10% | 0 |

The storm scenario is deliberately hard. It is the number that detector
training and a learned policy should move. Re-run `evaluate.py` after any
change: if these numbers don't improve, the change wasn't worth shipping.

## Build phases

| Phase | Status |
| --- | --- |
| 0. Basic model: the whole brain running in simulation | done |
| 1. Real perception: YOLO26 + tiling + camera projection | code done, **training pending** (`PHASE1.md`, `train/`) |
| 2. Geolocation + fusion: 2×2 covariance, multi-target tracker | done |
| 3. Planning + allocation: lawnmower routes, auction, queues | done |
| 4. Safety + the six failsafes | done (`run.py --failsafe-test`) |
| 5. Evaluate across situations: scoreboard + policy seam | done, **training pending** |
| Mesh messaging + loss detection | done |
| Flight layer: fake fleet, MAVLink/ArduPilot | done, **SITL/real flights pending** (`flight/FLIGHT.md`) |

## Known limits

- The sim is 2D at a fixed 50 m altitude. Climb and landing belong to the
  flight controller.
- The mock detector reads ground truth plus noise. Real detection quality
  comes from Phase 1 training.
- The mesh is modelled as reliable broadcast. Real radios need acknowledgements
  or retries for `AWARD` and `DROP`.
- Two people standing within a few metres of each other can start out as one
  track until a camera sees them side by side in one frame.
