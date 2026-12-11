# Adaptive release height, 11 Dec 2026

What it does and why: `docs/RELEASE_HEIGHT.md`. Code: `brain/release_height.py`.

## 1. Simulator study (`table.md`, `summary.json`)

```bash
python tools/release_study.py --seeds 30 --out evidence/release_height_2026-12-11
```

Setup: the strategy-study mission (10 survivors, 3 all-rounders with 4 kits each, real climb and descent times),
30 layouts per row.

| Wind | Fixed 4 m | Adaptive (default, 0.03 pt/s) | Adaptive, time-hungry (0.1 pt/s) |
| --- | --- | --- | --- |
| 0.3 m/s | 196.6 pts, 346 s | 195.2 pts, **336 s**, mean height 6.1 m | 192.8 pts, **325 s**, 9.7 m |
| 1.8 m/s | 195.8 pts, 361 s | 194.8 pts, 353 s, 5.0 m | 194.2 pts, 344 s, 7.7 m |
| 3.6 m/s | 193.9 pts, 368 s | 193.1 pts, 372 s, 4.0 m | 193.2 pts, 372 s, 5.4 m |
| 5.4 m/s | 186.5 pts, 385 s | same as fixed (4.0 m) | 183.7 pts, 382 s |
| 1.8 m/s, trees over 30 % of drop spots | — | all kitted, 3 blocked drops per mission released from above the tree, kit error 0.57 m | |

In light wind the default saves about 10 s per mission for about 1 point in 200; in stronger wind it
behaves like a fixed 4 m. The "fixed 4 m + trees" row in `table.md` already has the new cannot-reach
fallback. The old code had none: it kept descending toward the tree.

## 2. ArduPilot SITL, 3 autopilots (`sitl/`)

This is the agent-mission setup (`../agent_mission_sitl_2026-12-10/`), with `sitl/sitl_extra.parm` added:
- 2 m/s wind from the north-east, with turbulence;
- drag fusion on (`EK3_DRAG_*`), so the EKF estimates wind;
- the SITL downward rangefinder (`RNGFND1_TYPE 100`, `ORIENT 25`).

- Pre-flight shows the new information lines `wind estimate on (EK3_DRAG_BCOEF_X 17.209)` and
  `rangefinder type 100, orient 25`. The first attempt was NO-GO (position estimate after the fence upload),
  the second was GO.
- The EKF reported 1.4–1.7 m/s of wind (the true wind was 2.0 m/s). The brain chose 5.0–5.5 m for all 8 kits
  ("19.5 of 20 pts expected, 1–2 s saved").
- The autopilots released at 5.5–6.3 m (the release fires within 1 m of the target height; the brain now
  records the height the autopilot actually reports).
- **8/8 people kitted.** The release point was 0.14–0.40 m from the person, offset upwind as planned. Using the
  true wind and the drop model, the kits land **0.03–0.35 m** from the person: all inside the 1 m ring.
- 2 decoys were rejected at the confirm look. All 3 drones landed.
