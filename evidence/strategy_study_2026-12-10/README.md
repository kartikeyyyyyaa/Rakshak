# Strategy study, 10 Dec 2026: after the battery work

The setup is the same as on 9 Dec (`../strategy_study_2026-12-09`):
- 20 random 10 ha layouts;
- 10 people and 3 decoys per layout;
- climb, descent and landing times measured from our 3-drone ArduPilot SITL logs.

The brain now:
- plans battery by flight phase;
- counts every delivery's descents and climbs in the auction;
- hops low between close survivors;
- descends while waiting for the pad;
- lands the drone with the least spare battery first;
- keeps 28 % in the pack, above the Pixhawk's own 25 % low-battery RTL.

```bash
python tools/strategy_study.py --seeds 20 --from-log evidence/flight_log_sitl_2026-12-09/flight_log.json \
    --out evidence/strategy_study_2026-12-10/10ha_sitl_timings
```

| Strategy | Mission mean, 9 Dec → 10 Dec | Score | Lowest battery left |
| --- | --- | --- | --- |
| **S1: 3 all-rounders** | **470 s → 428 s** (7:50 → 7:08; worst 504 s → 468 s) | 586.6 → 594.5 | 37 % → 44 % |
| S4: search first, then deliver | 496 s → 430 s | 587.6 → 592.0 | 33 % → 43 % |
| S6: own lanes, then deliver | 521 s → 453 s | 587.6 → 593.6 | 31 % → 42 % |
| S5: 2 all-rounders + 1 delivery | 545 s → 493 s | 581.1 → 589.2 | 27 % → 38 % |
| S3: 1 scout + 2 delivery | 582 s → 536 s | 584.5 → 591.2 | 9 % → 29 % |
| S2: 2 scouts + 1 delivery (12 kits) | 432 s → 347 s | 519.4 → 476.1 | **4 % → 32 %** |

S1 is still the fastest plan that kits everyone: 20 of 20 layouts, all inside the 15-minute bonus.
The study now recalls at 25 minutes, as a real flight does (`flight/profile.py`); it used to recall at
the simulator's 8 minutes, which cut the slower strategies short. S1 is unaffected.

S2 shows what the new energy accounting is for. One drone carrying 12 kits is heavy, and each delivery costs about 40 s of descending and climbing. The old planner ignored that and flew the drone down to 4 %. The new planner sees the cost and stops taking survivors it cannot serve and still land with the reserve.

## Where the time and battery went (S1, per drone, mean of 20 layouts)

| | 9 Dec | 10 Dec |
| --- | --- | --- |
| Waiting (hover) for the pad or traffic | 36 s | 27 s |
| Descending | 121 s | 114 s |
| Climbing | 49 s | 44 s |
| Battery used (phase model) | 51.4 % | 48.3 % |

Measured with the same harness on the 9 Dec code and the 10 Dec code. The 9 Dec code was charged with the new phase model so the battery figures are comparable.

## Running short of battery: DRAIN raised to 0.2–0.3 %/s

This is a 5–8 minute pack. Each row covers 20 layouts, so 60 drone flights. Both versions were given the same 28 % reserve setting.

| Drain | 9 Dec: people kitted / drones that ran flat | 10 Dec: people kitted / drones that ran flat / lowest landing battery |
| --- | --- | --- |
| 0.20 %/s | 187/200 / **2** | 136/200 / 0 / 31 % |
| 0.25 %/s | 165/200 / **20** | 84/200 / 0 / 32 % |
| 0.30 %/s | 143/200 / **20** | 52/200 / 0 / 33 % |

The old brain kitted more people on a short battery by flying drones until the pack was empty. A drone that runs flat crashes and loses its remaining kits. On real hardware the Pixhawk's 25 % low-battery RTL would take over long before that, bypassing the brain's pad queue. The new brain brings every drone back to the pad with the reserve intact.

With a real 15-minute pack (0.111 %/s) none of this limits the mission: everyone is kitted, with 44 % or more left. The way to kit more people on a short pack is a bigger battery or more kits per drone, not a thinner reserve.
