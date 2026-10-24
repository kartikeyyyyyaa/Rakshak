# Phases 2-5 — what's built (training still to come)

All four phases are coded, wired into the mission loop, and runnable today on
the mock detector. No model training has happened yet — that's the one piece
left, and Phase 5 is the scoreboard it will optimise against.

## Phase 2 — Geolocation + fusion

- **`brain/geolocation.py`** — `Fix` now carries a full 2x2 covariance
  `[[sxx, sxy], [sxy, syy]]`, not a single number.
- **`brain/camera.py`** — the projection produces a real covariance *ellipse*:
  isotropic at nadir, stretched along the look direction when the camera tilts.
- **`brain/registry.py`** — a small multi-target tracker. Each camera frame's
  fixes are matched one-to-one to tracks (a chi-square 99.97% gate on the full
  2×2 covariance). Fusion is a proper information-form Kalman update, with a
  1 m variance floor because GPS/calibration error doesn't average away.
  "Ghost" tracks (a sighting that fell just outside the gate) are merged back
  into the real person. People seen side by side in one frame are marked
  distinct and never merged. Merging into an already-served person uses a
  tighter gate, so a neighbour isn't missed. Result: exactly one kit per
  person on the fake flight fleet (it was 10 kits for 6 people before).

## Swarm mesh — `brain/mesh.py`

Every coordination step is a message between drones: heartbeats, sightings,
confirmations, auction bids and awards, deliveries, track and coverage
syncs, failsafes, and operator commands. A drone that dies just goes silent.
Its peers declare it lost after `LOSS_TIMEOUT` (1.6 s), the leader
re-splits the bands, and its tasks go back to auction. `record.py` saves the
traffic, and both simulators draw it as packets moving between drones.

## Phase 3 — Planning + allocation

- **`brain/coverage.py`** — serpentine (lawnmower) route per drone across its
  band, lanes spaced by the sensor swath; bands re-split and routes rebuilt on
  a drone loss (gap repair). Nearest-unswept fallback still guarantees full
  search.
- **`brain/allocator.py`** — a greedy auction: each survivor goes to the drone
  that can serve it cheapest; drones hold a short delivery **queue** ordered
  nearest-neighbour; delivery runs while others keep sweeping (pipelined).
- Effect: mission times dropped ~30% and storm now completes on the seed-0 run.

## Phase 4 — Safety + the six failsafes

- **`brain/safety.py`** — per-drone supervisor: battery reserve, geofence, dead
  battery. Deterministic, and it overrides the executor.
- **`brain/failsafes.py`** — mission-level monitor + operator commands. All six
  named and demonstrable: RTH, low battery, C2 link loss (→ continue on mesh),
  geofence, abort, recall (+ separation). Run the demo:

  ```
  python3 run.py --failsafe-test
  ```

  It fires each on cue and prints the log so you can show a judge exactly what
  each one does.

## Phase 5 — Evaluate across situations (training later)

- **`evaluate.py`** — runs every scenario over N seeds and reports mean
  end-to-end metrics: rescue rate, time, coverage, drones recovered,
  double-deliveries (≈0), and success rate. Saves `results/eval.{json,csv}`.

  ```
  python3 evaluate.py --seeds 25
  ```

- **`brain/policy.py`** — the seam a learned brain plugs into. `RuleBasedPolicy`
  (default, no change), `RevisitPolicy` (example rule), and `LearnedPolicy`
  (stub — load trained weights here after Phase 5 training). The policy only
  *advises* the executor; it can never command or override safety.

## Where training slots in

1. **Detector (Phase 1)** — fine-tune YOLO26 on aerial SAR data, drop `best.pt`
   in. See `PHASE1.md` / `train/`.
2. **Decision policy (Phase 5)** — if the auction leaves points on the table,
   train a policy against `evaluate.py`'s metrics and load it in
   `LearnedPolicy`. Everything else stays as-is.

The rule holds throughout: learned parts advise, deterministic safety commands.
