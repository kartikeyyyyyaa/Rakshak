# Battery work on three ArduPilot autopilots (SITL), 10 Dec 2026

This is the same setup as `../agent_mission_sitl_2026-12-10`:
- three ArduCopter SITL autopilots;
- a drone agent on each one;
- the camera stand-in, with 8 people and 2 decoys (seed 4);
- launched by `tools/mission_day.py`.

This time the brain flies with the flight profile made from our SITL logs (`hardware/flight_profile_sitl.json`) and with all of today's battery changes.

```bash
python tools/fc_setup.py --connect tcp:127.0.0.1:5760 --ids D1 --cells 3 --capacity 20000 --write     # x3
python tools/mission_day.py --connect tcp:127.0.0.1:5760,tcp:127.0.0.1:5770,tcp:127.0.0.1:5780 \
    --mission missions/sample_flood_zone.plan --cells 3 --capacity 20000 --gcs 0 --yes \
    --profile hardware/flight_profile_sitl.json
```

## Results

- `BATT_FS_VOLTSRC = 1` was accepted and read back by all three autopilots: 41 of 41 settings OK (`fc_setup_summary.log`).
- Pre-flight: the first attempt was NO-GO, because two autopilots were still settling their position estimate after the fence upload. The second attempt was GO on all three.

| | Morning run (no profile, no battery changes) | This run |
| --- | --- | --- |
| People kitted within 3 m | 8/8 | 8/8 (release errors 0.02-0.28 m) |
| Low hops between close survivors | — | 3 (S4→S3, S5→S7, S10→S6) |
| S4 → S3, next kit down after | 37.1 s (climb to 37 m and back) | **17.8 s** (low hop at 15 m) |
| Landings | 281.9 / 296.1 / 326.0 s | 272.6 / 300.6 / 328.6 s |
| Pad | released when LAND was **sent**: the second drone came down 14 s after the first, while the first was still descending, into the slot next to it | held until the autopilot reports **touchdown**: one drone at a time, 28 s apart |
| Mission time | 326 s | 328.6 s |
| Camera frames lost (no pose) | 0 | 0 |

The mission takes the same time while landing one drone at a time, which is now safe. The low hops and the pre-landing descent at the hold point buy back the time the safe landing costs.

## A real-vehicle bug found and fixed in this run

`fly_before_real_altitude_fix.log` is the first attempt. With the flight profile loaded, the brain waited the measured climb and descent times on top of the autopilot actually reaching the new height. That added about 35 s of hovering per delivery, and the mission took 425.7 s. Those times are only meant for the battery estimate and for the simulator. On real vehicles the executor now waits for the reported altitude (`executor._vt`, `LinkedWorld.real_altitude`).

The battery percentages here do not mean much. The SITL pack was set to 20 Ah, so the drones landed with about 75 %. The battery planning itself is measured in `../strategy_study_2026-12-10/`.
