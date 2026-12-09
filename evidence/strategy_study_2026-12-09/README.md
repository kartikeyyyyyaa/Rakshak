Strategy study, 9 Dec 2026, after the low-drone deadlock fix.
Vertical timings measured from our 3-drone ArduPilot SITL logs (../flight_log_sitl_2026-12-09).

    python tools/strategy_study.py --seeds 20 --from-log evidence/flight_log_sitl_2026-12-09/flight_log.json
    python tools/strategy_study.py --seeds 30 --size 100 --from-log evidence/flight_log_sitl_2026-12-09/flight_log.json

S1 (3 all-rounders) 10 ha: 470 s mean / 504 s worst, 100 % kitted. 1 ha: 347 s / 404 s, 100 %.
