# Flight-controller safety net, ArduPilot SITL (ArduCopter 4.8.0-dev), 9 Dec 2026

Settings written by `tools/fc_setup.py --write --cells 3 --capacity 3300` (40/40 verified), then
`tools/fc_failsafe_test.py`, one test per fresh SITL boot (full battery each time).

| Test | Passed | What happened |
|---|---|---|
| servo | yes | kit release servo 9 PWM sequence [1900, 1100] (release, then hold) |
| brain_crash | yes | brain heartbeat stopped at 20 m -> autopilot switched to RTL after 5.0 s (FS_GCS_TIMEOUT 5 s) |
| battery | yes | pack voltage dropped below 10.5 V -> RTL after 10.2 s (BATT_LOW_TIMER 10 s) |
| fence | yes | GUIDED target outside the 60 m fence refused: True; pushed out with velocity commands -> RTL after 12.7 s, 30.2 m from home (fence edge 30 m) |
| landing | yes | LAND from 40 m: disarmed after 32.9 s (ArduPilot defaults took 39.1 s) |

Reproduce: start one SITL copter, then
`python tools/fc_setup.py --connect tcp:127.0.0.1:5760 --cells 3 --capacity 3300 --write` and
`python tools/fc_failsafe_test.py --connect tcp:127.0.0.1:5760 --tests <name>` (restart SITL between tests).
SITL has no real battery chemistry, wind or GPS noise: the reactions are real ArduPilot code, the timings are not field numbers.
