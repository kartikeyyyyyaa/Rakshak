# Real flood footage through the whole system (11 Dec 2026)

Two free-licence Pexels clips (not committed; Pexels licence, credit below) were run
first through the detector alone and then through the full stack: 3 ArduPilot SITL
copters, fc_setup, one rakshak-ml perception service per drone, the drone agents,
mission_day (pre-flight GO/NO-GO) and fly.py with the GCS. How to repeat: `docs/FOOTAGE_TEST.md`.

| Clip | Source | Used as |
|---|---|---|
| A | Pexels 35589680, Elements Interactive (Punjab floods, boat rescue), 1080p, 51 s | detector + full-system runs |
| B | Pexels 39345377, Mustafa Fatemi (crowd at a flooding river, India), 1080p, 25 s | detector |

The footage is "placed": each drone's camera shows the clip only while it is within
60 m of one ground point, so geotags land on one spot like a real survivor group.

## Detector only (`detector/`)

| Clip / model | Frames with a person | Notes |
|---|---|---|
| A, RakshakX (CPU-trained `selected.pt`) | 114 / 153 | boxes on the people in the boat; ~1 false alarm; median conf 0.36, max 0.57 |
| A, YOLO26n (COCO, test only, not shipped) | 145 / 153 | median conf 0.46, max 0.82 |
| B, RakshakX | 58 / 78 | up to 89 people in one frame where YOLO26n finds 0; small false alarms on rocks (<= 0.3) |
| B, YOLO26n | 28 / 78 | |

## Full system (`system_clipA_*`)

| Run | Kits | What happened |
|---|---|---|
| `system_clipA_yolo26n` | 2 | geotags -> tasks -> confirm at 15 m -> release at 4 m; other tracks rejected at confirm, kits kept; all drones landed; closest approach away from the pad 24.1 m |
| `system_clipA_rakshakx` | 0 | 4 geotags, all tasked to D3; all 4 **rejected at the confirm look** ("nobody at S1 on 2 low looks -- rejected, kit kept"); coverage 100 %, all landed |

Why 0 kits with our model: the confirm stage needs a person at conf >= 0.5 (the
default `confirm_conf` while no thresholds file exists). The CPU-trained model reaches
0.5 in only 5 of 153 clip-A frames (YOLO26n: 105). So the safety rule worked as
designed: unsure -> keep the kit. The fix is the planned GPU training, after which
`rakshak_ml.evaluate` writes calibrated `scout_conf` / `confirm_conf` thresholds.

## Bugs this test found (fixed, see STATUS.md)

Height sent to the wrong detector port; confirm frame age too short for a slow CPU;
pre-flight demanded 10 m/s; SITL drain mismatch in the profile; test time limits
applied to real flights; detections from the pad became geotags; clustered-survivor
separation.

Footage credits: Elements Interactive and Mustafa Fatemi on Pexels (pexels.com/license).
