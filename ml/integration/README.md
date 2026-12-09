# Integration with the Rakshak flight software

`rakshak-perception-geometry-fixes.patch` applies to
[kartikeyyyyyaa/Rakshak](https://github.com/kartikeyyyyyaa/Rakshak) at
commit `0109e63`. It fixes the pixel → ground projection that turns this
repo's detections into survivor positions:

- the image's vertical axis was mirrored (people north of the drone were
  placed south);
- roll, pitch and camera mount tilt were ignored (about 8.8 m of error per
  10° of bank at 50 m). Projection now uses the full attitude, and MAVLink
  ATTITUDE is read into `flight/pose_buffer.py` so each frame is projected
  with the pose at its exposure time;
- a person cut by a tile edge could become two survivors;
- the "keep FP16" note is replaced by the INT8 workflow for the Hailo HAT.

```bash
cd Rakshak && git apply rakshak-perception-geometry-fixes.patch
python -m unittest discover        # 51 tests
```

The flight side consumes this repo's UDP messages (see `docs/HANDOFF.md`),
projects `detections[].cx, cy` with `pose_at(t_exposure)`, and feeds the
fixes to its survivor registry.
