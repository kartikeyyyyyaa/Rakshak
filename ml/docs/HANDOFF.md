# AIML ↔ Aerospace hand-off

This page is the contract between the AIML team (this repo) and the
aerospace / flight-software team. If something is not listed here as ours,
it is theirs, and the other way round.

## Who owns what

| Area | AIML (this repo) | Aerospace / flight software |
| --- | --- | --- |
| Person detector: data, training, evaluation, thresholds | ✅ | |
| INT8 export for the Hailo HAT, deploy bundle | ✅ | |
| Perception service on the Pi (`rakshak_ml.runtime.service`) | ✅ | runs it as a systemd service |
| Camera *settings* (mode, shutter, focus) | ✅ proposes (`configs/deploy.yaml`) | ✅ confirms on the airframe |
| Camera *calibration* (intrinsics, lens distortion) | | ✅ |
| Camera mount: angle, orientation, vibration isolation | | ✅ |
| Clock offset camera ↔ autopilot (bench measurement) | helps | ✅ owns the number |
| Pose at exposure time, pixel → GPS projection | | ✅ (`brain/camera.py`, `flight/pose_buffer.py` in Rakshak) |
| Survivor registry, confirmation rule, auction, drops | | ✅ |
| Power (5.1 V ≥ 5 A for Pi + HAT), cooling, enclosure | | ✅ |
| GCS display of the live preview stream | | ✅ |
| Mass of Pi + HAT + camera + cooler in the 25 kg total | reports it | ✅ owns the budget |

## What AIML delivers

`models/deploy/` (one folder, copied to each drone):

| File | What |
| --- | --- |
| `rakshak_person_hailo_model/` | Hailo-8 (or -8L) INT8 export: `.hef` + `metadata.yaml`. Load the folder, not the `.hef`. |
| `rakshak_person.onnx` | Same model for CPUs (laptop tests, a quad without a HAT) |
| `thresholds.json` | `scout_conf` (recall-first) and `confirm_conf` (precision-first), chosen on held-out flights |
| `model_meta.json` | Training data, config, code version, metrics |
| `BUNDLE.json` | Model checksum; the service reports `rakshak_person@<sha8>` in every message |

Plus the perception service (this repo, installed on the Pi).

## Interfaces

All on the drone's own Pi, UDP on localhost. No external network is used
(NIDAR brief §5).

| Port | Direction | Content |
| --- | --- | --- |
| 14650 | perception → flight | One JSON message per frame: detections or status. Schema in `rakshak_ml/runtime/schema.py`. |
| 14651 | perception → GCS link | Small annotated JPEG (≈480 px wide) per processed frame, for the GCS live view (brief §4). Forward it over your telemetry/video link. |
| 14652 | flight → perception | `{"height_agl_m": 15.2}` whenever height changes by more than ~1 m |

**Detection message** (abridged):

```json
{"v":1,"type":"detections","drone":"D1","role":"scout","frame":812,
 "t_exposure":1532.481233,"img_w":2304,"img_h":1296,"gsd_cm":2.25,
 "model":"rakshak_person@1a2b3c4d","conf_threshold":0.30,
 "detections":[{"cx":1501.2,"cy":688.0,"w":71.5,"h":22.4,"conf":0.81,"cls":0,"tile":7}],
 "timing_ms":{"pre":9.1,"infer":121.7,"post":0.4,"total":131.9}}
```

- Boxes are in **frame pixels** (x right, y down, origin top-left of the
  2304×1296 frame). Project the box centre with the pose at `t_exposure`.
- `t_exposure` is the **middle of the exposure** in seconds on
  `CLOCK_MONOTONIC`, the same clock `time.monotonic()` uses on the Pi.
  Stamp MAVLink poses on that clock too.
- **Status messages** arrive at least once a second: `state` is `ok`,
  `degraded` or `failed`. No message for 2 s, or `failed`, means
  *perception is down*, not *nobody is there*. What to do then is the
  flight software's call. Perception never commands the aircraft.

**Roles.** `--role scout` (40 m, recall-first threshold) and `--role confirm`
(15 m, precision-first) suit dedicated drones. With three all-rounders (the
fastest option in Rakshak's strategy study) run `--role auto`: frames are
labelled `confirm` below `flight.confirm_below_m` (27.5 m) and `scout` above,
using the height sent to port 14652, and the flight software applies
`confirm_conf` before a kit is released. On the drone the flight-side
receiver is Rakshak's `flight/drone_agent.py`, which projects boxes on the Pi
with the Pi's own pose clock and sends only GPS fixes to the ground brain.

## What AIML needs from aerospace

1. **Camera intrinsics**: calibrate the actual lens (checkerboard, OpenCV).
   Give us `fx, fy, cx, cy` and distortion for 2304×1296. Until then the
   service uses the nominal 66° HFOV.
2. **Mount**: the camera looks straight down, and **the top of the image
   points to the nose**. If it's mounted differently, tell us the angle and
   the rotation.
3. **Clock offset**: on the bench, spin or tilt the airframe sharply in
   front of a high-contrast target while logging detections and ATTITUDE.
   Find the time shift that best aligns them. That number goes in
   `pose_offset` (Rakshak `flight/pose_buffer.py`).
4. **Height above ground** to port 14652 during flight, especially during
   the quad's descent. Without it the confirm stage uses the configured
   height and loses scale accuracy.
5. **Survey height and speed**: the model is trained for **40 m**
   (2.25 cm/px). If you change the height, tell us. Within about ±6 m is
   fine; beyond that we retrain or adjust `target.gsd_cm`.
6. **Shutter vs. vibration**: 1 ms exposure is set to keep motion blur
   under 1 px at 15–20 m/s. If frames are still blurred, the mount needs
   damping. We can't fix that in software.
7. **Flight time for data collection** (see `DATA_COLLECTION.md`): the
   model is only as good as our own flights.

## Joint acceptance tests before the competition

| Test | Pass |
| --- | --- |
| `python -m rakshak_ml.bench` on the scout Pi, in its enclosure, 30 min | ≥ 3 frames/s sustained, no thermal throttling |
| Replay a recorded flight through the service, check messages in the flight software | every frame answered, timestamps monotonic |
| Hover over surveyed markers and volunteers at 40 m | geotag error 95th percentile ≤ 5 m |
| Unplug the camera / kill the service in flight (shadow mode) | flight software sees `failed` within 2 s and does not drop |
| Quad descent over a decoy (tarp, log) and over a mannequin | no release on the decoy, release on the mannequin |
