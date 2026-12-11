# Release height: from how high is the kit dropped?

Code: `brain/release_height.py`, `brain/executor.py` (CONFIRM → RELEASE), `flight/linked_world.py`
(target height, blocked descent), `flight/mavlink_fc.py` (rangefinder, wind).
Settings: `config.py`, section "Adaptive release height". Tests: `tests/test_v4_release_height.py`.
Study: `python tools/release_study.py --seeds 30` → `evidence/release_height_2026-12-11/`.

## What the drone does

1. **Confirm look at 15 m over the survivor** (unchanged).
2. **Pick the release height.** Between 4 m (`RELEASE_ALT`) and 15 m (`CONFIRM_ALT`) it takes the height with
   the best value:

   value(h) = expected kit points at h − `DROP_TIME_VALUE` × seconds spent going down to h and climbing back to 15 m.

   Expected kit points use the NIDAR rings (20 / 14 / 8 points within 1 / 2 / 3 m) and the drop physics in
   `brain/drop_model.py`. The release point is already moved upwind by the predicted drift. What costs
   accuracy is the part of the drift we do **not** know, and it grows with height and wind:
   - the wind estimate error (`WIND_EST_SIGMA`, or `WIND_UNKNOWN_SIGMA` when the autopilot reports no wind);
   - the kit's drag (`KIT_CD_SIGMA`, until drop tests fit `KIT_DRAG_CD`);
   - gusts (`GUST_FRAC`);
   - plus the hover-hold error and the confirm fix error, which are the same at every height.
3. **Go down to it, at the re-aimed release point.**
4. **If it cannot get that low, release from where it is.** Two things stop the descent:
   - a downward radar or lidar sees something within `RELEASE_CLEARANCE` (3 m) that is not the surface,
     such as a tree or a roof;
   - the descent makes no progress for `ALT_STALL_S` (8 s) over the release point.

   Either way the brain takes the height it has reached, moves the release point for that height's drift,
   logs "cannot get below X m … releasing from there, re-aimed", and drops. Before this change the drone kept
   trying to reach 4 m.

Every release records its height (`release_h_m` in the mission report's deliveries). The GCS shows
"Lining up drop on S3 (6.5 m)".

## What it chooses (default `DROP_TIME_VALUE` = 0.03, i.e. 1 point is worth 33 s)

| Wind the autopilot reports | Release height | Expected points per kit | Seconds saved per kit |
| --- | --- | --- | --- |
| calm (0 m/s) | 6.5 m | 19.5 (same as at 4 m) | 2.6 |
| 2 m/s | 5 m | 19.5 | 1.0 |
| 4 m/s and up | 4 m | 19.4 → 18.7 | 0 |
| no wind estimate at all | 4 m | 18.8 | 0 |

The study on the 10-survivor mission (30 layouts, real climb and descent times; `evidence/release_height_2026-12-11/`)
gives the same picture. In light wind the adaptive height finishes about 10 s sooner for about 1 kit point
in 200. In 3.6 m/s and above it is the same as a fixed 4 m. Time is cheap for us: the mission ends around
6 minutes, far inside the 15-minute bonus. That is why the default only climbs where it costs almost nothing.
Set `DROP_TIME_VALUE = 0.1` when time matters more, for example a larger area close to the bonus line.
That gives about 10 m in calm air and about 20 s saved per mission. Set `RELEASE_ADAPTIVE = False` to get
the old fixed 4 m back (the cannot-reach rule stays on).

**The main gain is step 4.** When a tree or a roof is over the drop spot, the drone now drops from 3 m above
it, re-aimed for that height. In the study, with trees over 30 % of drop spots, every survivor was still
kitted, with a mean kit error of 0.57 m.

## What the aerospace team has to set

| Item | Why | How |
| --- | --- | --- |
| **Wind estimate on the Pixhawk** | ArduCopter reports wind only with drag fusion on; otherwise the WIND message is 0. The brain treats 0 as "unknown", not "calm", and releases at 4 m. | Set `EK3_DRAG_BCOEF_X`, `EK3_DRAG_BCOEF_Y` (mass ÷ frontal / side area, kg/m²) and `EK3_DRAG_MCOEF`. Tune them with ArduPilot's drag-fusion procedure on a test flight. Pre-flight shows `wind estimate on/off`. |
| **Downward radar altimeter (recommended)** | Measures the real height over water. Infrared lidar and the camera are unreliable over water. Without one, heights are measured from home level. | Ainstein US-D1 (0.5–50 m, 110 g, works over water) or Nanoradar NRA24. `RNGFND1_TYPE` per the ArduPilot page, `RNGFND1_ORIENT = 25` (down). The brain reads DISTANCE_SENSOR / RANGEFINDER on its own; pre-flight shows `rangefinder`. |
| Drop tests | Replace the drag and scatter guesses | `python -m fieldtest.drop_score drops.csv` → `KIT_DRAG_CD`, `RELEASE_JITTER`; then `KIT_CD_SIGMA` can come down |

## Options we looked at and did not use

- **Height from the video alone (monocular depth, e.g. Depth Anything V2).** It is weak on water: reflections,
  no texture. It is also a large model for the Pi, and its outdoor training is road scenes, not views straight down.
- **Visual-inertial odometry (OpenVINS, VINS-Fusion).** It tracks the drone's own motion, not the distance to
  the water, and it needs texture that flood water does not have.
- **Size of the detected people in pixels.** Free, but people vary by ±30 % in size and posture: about ±4 m at
  15 m. Too rough to set a drop height.

## Limits

- Heights are above the surface under the drone at the confirm look. If a radar sees the survivor's boat or
  a branch there, the release is a little higher than planned. That is the safe side.
- Without a radar, a tree or roof is only found when the descent stalls (8 s), or not at all if the autopilot
  keeps descending. The radar is what makes step 4 dependable.
- The kit is aimed at the survivor. From 4 m it hits at about 8 m/s (6 J); from 15 m at about 11.5 m/s (13 J).
  If the team wants it beside the person instead, that is a separate aim offset, not yet done.
