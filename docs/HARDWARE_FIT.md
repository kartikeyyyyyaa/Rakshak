# Our code on our hardware (12 Dec 2026)

This doc checks the code against the team's airborne parts list (section A) and records what was changed
to make it fit. Everything was tested in software: SITL ArduCopter 4.8, a 2-core x86 machine standing in for
the Pi 5, and published Pi 5 benchmarks. **Nothing here has been measured on the real parts yet.**

The parts list we received stops after the wires. Still unknown: the telemetry radio, whether the Pi has an
AI accelerator (Hailo), the frame, and the kit-drop mechanism. The assumptions below cover that gap:
no accelerator, Wi-Fi from the Pi to the ground, a quad frame.

## Part by part

| Part | Fits? | What the code does with it / what changed |
| --- | --- | --- |
| Pixhawk 6X (ArduCopter) | yes | Port map from the 6X hwdef. `fc_setup --fleet hardware/fleet_rakshakx.json` writes every setting below. |
| PM02D HV power module | yes | `BATT_MONITOR=21` (I2C), bus 1, address auto. It needs a reboot before the bus/address params exist, so `fc_setup` says "reboot, then run --write again". |
| RD D-Pro 60A ESCs, DShot300 | yes | `MOT_PWM_TYPE=5`; `BRD_IO_DSHOT=1` so the IO co-processor outputs (MAIN 1-4) can send DShot. |
| RD5008 340KV + T-Motor P17×5.8 | yes | New `fc_setup --initial-tune`: first-flight filter and acceleration values for 17 in props (gyro filter 27 Hz, roll/pitch accel 657 °/s², yaw 207, thrust expo 0.68, 6S voltage limits). Then autotune. |
| 6S 10000 mAh LiPo | yes | Battery planner reads cells and capacity from the fleet file. Estimated 24-33 min, about 28 % used on a 10 ha mission. |
| BotNavigator GNSS (u-blox M10) | yes | GPS1 (`SERIAL3`). No code change. |
| Benewake TF02-Pro LiDAR | yes, with a change | `RNGFND1_TYPE=27`, on GPS2 (`SERIAL4`), 115200 baud, max 13 m (outdoor range), min 0.1 m. **Change:** the brain used to need a ground reading from 15 m; the TF02-Pro only sees about 13 m in sunlight, so the drone now locks the ground height from the first LiDAR reading on the way down and uses it for the release height. |
| ELRS BR3 receiver (CRSF) | yes | `SERIAL5` (TELEM3) protocol 23, `RSSI_TYPE=3`. ELRS can also carry MAVLink, but only ~0.1-20 kbit/s. |
| Raspberry Pi 5 8 GB (CPU only) | yes, with a change | See "Detector speed" below. |
| Pi Camera Module 3 | yes | 66° horizontal FOV is what `config.py` already uses. Field calibration still needed (`fieldtest.calibrate_camera`). |
| 5 V 5 A UBEC for the Pi | yes | The Pi 5 wants 5 A under load with the cooler; keep USB loads small. |

### Wiring map (Pixhawk 6X)

| Port | Param | Connected to |
| --- | --- | --- |
| TELEM1 | SERIAL1 | spare / telemetry radio, if one is added |
| TELEM2 | SERIAL2 | Raspberry Pi 5 (MAVLink 2, 921600) |
| GPS1 | SERIAL3 | BotNavigator GNSS + compass |
| GPS2 | SERIAL4 | TF02-Pro LiDAR |
| TELEM3 | SERIAL5 | ELRS BR3 (CRSF) |
| I2C / POWER1 | - | PM02D |
| MAIN 1-4 | - | ESCs (DShot300) |
| AUX | - | kit-drop servo |

## Detector speed on the Pi 5 (no accelerator)

The old setting cut each frame into 15 tiles. On a Pi 5 CPU that is about 0.9 frames/s, too slow to search at
10 m/s (each point must be seen 3 times: 3 × 10 / 29.2 m footprint = 1.03 frames/s needed).

**Change:** the Pi now runs the detector once on the whole frame, exported to NCNN at 1408 × 2496.

| Mode | Recall at 0.15 | Precision | False alarms / frame | Pi 5 speed (est.) | Max search speed |
| --- | --- | --- | --- | --- | --- |
| 15 tiles | 0.29 | 0.65 | 0.33 | ~0.9 fps | 8.7 m/s |
| Whole frame (new default) | 0.24 | 0.74 | 0.17 | ~1.5 fps | ~14 m/s |

Test video 1, 294 frames. Whole frame misses a few small people but halves the false alarms and keeps 10 m/s.
After training, compare again: if recall drops a lot, either fly slower (`fc_setup --speed`) or add a Hailo-8L.

New pre-flight check: `preflight` measures the detector's fps and says the fastest safe search speed
("need 1.03 fps at 10 m/s; this detector allows up to 14 m/s"). `python -m rakshak_ml.bench --weights <model> --whole-frame --speed 10` (in `ml/`)
gives the same number on the bench.

## Telemetry load

With all MAVLink streams at 10 Hz one drone sends **80 kbit/s**. The brain only needs position, attitude,
battery, wind and the rangefinder: the new "lean" set sends **4.5 kbit/s** (measured in SITL), so three drones
fit even on a slow radio.

`fly.py --telemetry lean` (default) | `all` | `keep`. Use `keep` when mavlink-router on the Pi shares the link
(`deploy/pi/mavlink-router.conf.example`).

## Wind and release height

ArduCopter only reports wind when drag fusion is on. Until a test flight measures it, the code treats wind
as unknown and releases from 4 m (safe default). After the test day set `EK3_DRAG_BCOEF_X/Y` and
`EK3_DRAG_MCOEF` (see the ArduPilot wind estimation page) and the release height starts to adapt.

## Mass and endurance (estimates)

| | Value |
| --- | --- |
| Take-off weight with 4 kits | 4.66 kg (fleet of 3: 14 kg, limit 25 kg) |
| Thrust to weight | 2.6 |
| Hover power | ~446 W |
| Flight time, cruise at 10 m/s | ~24 min on 80 % of the pack |

From `feasibility.py --fleet hardware/fleet_rakshakx.json` and `hardware/design/frame_study.py`.
Frame choice and CAD: [hardware/design/README.md](../hardware/design/README.md).

## Commands

```bash
python tools/fc_setup.py --connect COM5 --fleet hardware/fleet_rakshakx.json --initial-tune --write
# reboot the Pixhawk, then run the same command again
python tools/preflight.py --connect COM5 --fleet hardware/fleet_rakshakx.json
cd ml && python -m rakshak_ml.export ncnn --weights selected.pt   # on the PC, after training
python -m rakshak_ml.bench --weights models/deploy/rakshak_person_ncnn_model --whole-frame --speed 10   # on the Pi
python tools/mission_day.py --connect COM5,COM6,COM7 --fleet hardware/fleet_rakshakx.json --mission <file>.plan
```

## Still to do on the real parts

1. Bench: Pi 5 + camera, measure the NCNN fps (`bench`), and power draw on the 5 A UBEC.
2. Pixhawk: run `fc_setup`, calibrate compass/accel/ESCs, check motor order and direction.
3. First hover with `--initial-tune`, then autotune.
4. Test day (`fieldtest/`): battery drain, leg times, kit drag, drop scatter, EK3 drag coefficients, radio range.
5. Choose the Pi-to-ground link (Wi-Fi or a telemetry radio) and send us the missing parts.
