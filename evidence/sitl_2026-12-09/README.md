# ArduPilot SITL evidence, 9 Dec 2026

Three ArduCopter SITL instances (ArduPilot master, built from source), `missions/sample_flood_zone.plan`
(8.25 ha), real brain via `fly.py --mavlink ... --mission ... --perception udp`, and
`tools/sitl_camera.py` standing in for rakshak-ml's perception service. That stand-in projects
hidden people into pixels from each vehicle's real MAVLink pose.

| Run | People / decoys | Geotagged + kit within 3 m | Release error | Decoys rejected | Fence breaches | Landed inside 12 ft pad | Time after takeoff |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 6 / 2 | 6 / 6 | 0.00-0.05 m | 2 / 2 | 0 | 2 / 3 (a 3 m arrival tolerance; fixed for run 2) | 284 s |
| 2 | 8 / 2 | 8 / 8 | 0.01-0.07 m | 2 / 2 | 0 | 3 / 3 | 338 s |

The ArduPilot inclusion fence upload was accepted by all three autopilots in both runs.

Limits: SITL does not simulate the kit falling (no drift). The camera stand-in has no lens
distortion, GPS bias or missed frames beyond its 85 % recall. So these numbers prove the
pipeline works end to end, not field accuracy.

Reproduce: build ArduPilot SITL (`./waf configure --board sitl && ./waf copter`), start three
instances with `-I0..2 --sysid 1..3 --home 23.2595745,77.4116134,0,0`. Then run:

    python fly.py --mavlink tcp:127.0.0.1:5760,tcp:127.0.0.1:5770,tcp:127.0.0.1:5780 \
        --mission missions/sample_flood_zone.plan --perception udp --report results/sitl_run --gcs 8080
    python tools/sitl_camera.py --mission missions/sample_flood_zone.plan --survivors 8 --decoys 2
