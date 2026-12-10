# Field-test kit

Five tools that turn a test day into numbers for `config.py`. Everything runs
on a laptop with the repo's normal requirements (`opencv-python`, `pymavlink`,
`numpy`; `scipy` optional). Each tool writes a `.json` and a `.md` next to its
input. Run any of them with `-h` for all options.

| Tool | You bring | You get | Goes into |
|---|---|---|---|
| `calibrate_camera` | 20-40 views of a printed checkerboard (photos or video) | HFOV, distortion, cm/px at 40 m and 15 m | `CAM_HFOV_DEG` |
| `flight_log` | `.BIN` from the SD card or a `.tlog` | battery drain %/s, cruise speed, time for each vertical leg | `DRAIN_BASE`, `SPEED`, `DESCEND_*`, `CLIMB_AFTER_DROP_S`, `LAND_S` |
| `geotag_score` | surveyed marker positions + `geotags.csv` from the mission report | geotag error, bias with likely cause, r95 honesty, misses | geolocation fixes |
| `drop_score` | target / landed (and release) positions of 10+ kit drops | error, NIDAR points per kit, fitted drag | `KIT_DRAG_CD`, `RELEASE_JITTER` |
| `range_test` | a walk or flight straight out from the GCS | loss and latency per 25 m | go / no-go for the arena |

## Test-day order

1. **Camera (bench, 15 min).** Print a 9 x 6 inner-corner checkerboard, 25 mm
   squares, glue it flat. Record 30 s at the flying resolution, moving the
   board into every corner and tilting it.
   `python -m fieldtest.calibrate_camera calib.mp4 --cols 9 --rows 6 --square-mm 25`
   Aim for under 0.5 px reprojection error. Put the printed `CAM_HFOV_DEG` in `config.py`.
2. **Range (walk, 20 min).** Ground laptop: `python -m fieldtest.range_test echo`.
   Drone computer: `python -m fieldtest.range_test send --to <laptop-ip>:14700 --mav udp:127.0.0.1:14551 --home <pad lat,lon>`.
   Walk it out past 450 m (the arena diagonal from a corner pad). For the SiK
   radio use the `radio` mode instead.
3. **One hover-and-legs flight per drone (10 min each).** Take off, cruise one
   lap, descend to 15 m, hold 5 s, descend to 4 m, hold 5 s, climb, land.
   **Speed sweep in the same flight (5 min):** fly straight level passes of
   at least 15 s each at 6, 8, 10, 12 and 14 m/s at 40 m with the kits loaded
   (Mission Planner: change speed between passes). The battery is the same
   for every pass, so the current per speed is a fair comparison.
   Pull the `.BIN` off the SD card:
   `python -m fieldtest.flight_log 00000001.BIN --capacity-mah <pack mAh> --profile hardware/flight_profile.json`.
   Pass `--capacity-mah`: the autopilot's battery % is often uncalibrated.
   `--profile` writes what `fly.py` plans with (speed, cruise drain, power per
   flight phase, leg times). The speed sweep prints the best-range speed;
   compare it with `python tools/optimal_speed.py` and set it with
   `python tools/fc_setup.py --speed <m/s> --write` (then fly again so the
   profile's leg times match the new speed).
4. **Drops (30 min).** 10+ drops of the real 200 g kit at 4 m onto a marker.
   Measure each landing point with a tape from the marker (or GPS), note wind
   from a hand anemometer, and take the release position from the flight log.
   Fill `templates/drops.csv`. Then run `python -m fieldtest.drop_score drops.csv`.
5. **Full mission over markers.** Lay out 6-10 mannequins, survey each (RTK, or
   a phone averaged for 2 minutes), and fly the real mission. Then score:
   `python -m fieldtest.geotag_score markers.csv results/<mission>/geotags.csv`.
   If it reports a bias, follow its diagnosis (lever arm, time lag or yaw),
   fix it and fly again.

Then re-run the strategy study on your own timings:
`python tools/strategy_study.py --from-log <folder>/flight_log.json --with-drain`.

## Already checked

- Every tool is tested on synthetic data with known answers (`tests/test_fieldtest.py`):
  - the drag coefficient is recovered within 0.15;
  - a 1.5 m geotag bias is found;
  - the camera FOV is recovered within 1 degree;
  - loopback range test shows zero loss.
- `flight_log` has been run on our own 3-drone ArduPilot SITL mission logs
  (`evidence/flight_log_sitl_2026-12-09/`).
  - Measured: landing from cruise takes 37-41 s; descent to 15 m takes 14-18 s; descent from 15 m to 4 m takes 7 s; climb rate is about 2.4 m/s; cruise speed is about 10 m/s.
  - The strategy study had assumed a 15 s landing.
  - SITL battery numbers are not real: measure drain on the real drone.
