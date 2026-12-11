# Testing on real flood footage

Two tools run the drone software on recorded aerial video. They don't replace a test flight; they
check that a real camera image goes through every part of the system.

## 1. What the camera recognises: `tools/footage_view.py`

```bash
python tools/footage_view.py footage/clip.mp4 --weights <model>.pt --gsd 3.2 --out runs/view_clip
```

It runs the on-drone detector over the video at the camera rate. That is the same code as the
perception service: tiles, rescaling to the training GSD, NMS across tile seams, and the same
threshold. It writes:
- `annotated.mp4`: every person box with its confidence;
- `frames.jsonl`: per-frame detections;
- `summary.json`.

`--gsd` is the footage's cm per pixel. Estimate it from something of known size: an adult's
shoulders are about 45 cm across, and a country boat is 7–9 m long.

## 2. The whole system on footage: `tools/footage_mission.py`

```bash
python tools/footage_mission.py --ardupilot ~/ardupilot --video footage/clip.mp4 \
    --weights <model>.pt --footage-gsd 3.2 --speed 3 --min-fps 0.05 --record --out runs/footage_clip
```

Everything is the mission-day software except the camera:
- 3 ArduPilot SITL autopilots, set up with `fc_setup.py`;
- the rakshak-ml perception service on each drone, playing the video in real time and looping;
- the drone agent on each autopilot, which projects detections with the autopilot's pose and sends GPS fixes through it;
- `mission_day.py`: pre-flight GO/NO-GO, then `fly.py` with the GCS;
- `--record`: a headless browser screenshots the GCS once a second and makes `gcs_replay.mp4`.

**Placed footage.** A recorded video was not filmed from these drones. By default the clip is
placed at one point, the centre of the mission area. A drone "sees" it only while it is within
`--radius` metres (default 60) of that point, and detections are projected from straight above
that point. The imagery and the detector are real; where the people are is chosen.
`--place none` puts the video under every drone everywhere. Then no geotag can ever be confirmed,
because the same person lands somewhere new with every frame.

**Desktop limits, and what the options do about them:**

| Limit | Cause | What the option does |
| --- | --- | --- |
| Detector speed | On a laptop CPU the detector runs about 0.3–1 frames per second per drone; the AI HAT does 3 | `--min-fps` lowers pre-flight's frame-rate floor (it prints a NOTE) |
| Too few looks | Fewer frames per pass over the footage | `--speed 3` slows the autopilots and the flight profile so the CPU detector gets about as many looks as the HAT gets at 10 m/s; pre-flight checks that speed |
| Detector "down" | A slow detector would look down to the agent | The harness raises the agent's timeout and pose history to match (`--perception-timeout`) |

**What it proves:**
- Real imagery and the real detector drive the brain through the same data path as the flight: ports, message schema, pose at exposure, MAVLink tunnel, fusion, tasking, confirm looks, the release decision, the GCS video and map, the pre-flight checks, traffic and landing.

**What it does not prove:**
- Geotag accuracy (the placement is chosen);
- the detector's real frame rate on the Pi;
- kit drops.

Those come from the SITL runs with the simulated camera, from `fieldtest/`, and from the test flight.

Footage used (Pexels licence: free to use and modify; the clips are not stored in this repo):
- "Aerial view of boat rescuing people in flooded area", Elements Interactive, Pexels 35589680 (Punjab floods);
- "Aerial view of flooded river and crowd", Mustafa Fatemi, Pexels 39345377 (India monsoon, Chhattisgarh).
