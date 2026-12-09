# Drone agent through a real ArduPilot (SITL), 9 Dec 2026

One ArduCopter SITL instance:
- the brain (`MavlinkFlightController`, sysid 245) on SERIAL0, standing in for the telemetry radio;
- the drone agent (`flight/drone_agent.py`, sysid 1 / component 191) on SERIAL1, standing in for the
  Pi on TELEM2.

The drone took off to 20 m. A stand-in for rakshak-ml sent a detection at the image centre to the
agent's UDP :14650 ten times a second for 8 s, stamped with the "Pi" clock.

| What | Result |
| --- | --- |
| Frames projected on the "Pi" | 26 of 26 (0 without a pose) |
| Tunnel messages routed by the autopilot from SERIAL1 to the brain on SERIAL0 | 53 (26 fixes + status), 0 lost, 0 corrupt |
| Ground state / model checksum seen | ok / 1a2b3c4d |
| Fix position vs the drone's own position (nadir box) | median 0.08 m |

So MAVLink TUNNEL (payload type 32801, target sysid 245) is routed by ArduPilot to the link where it
heard the brain's heartbeat. A telemetry-only radio (SiK/RFD900) is therefore enough to carry the
detections; no separate IP link is required.

Reproduce: `tunnel_test.py` against a SITL copter started with `-I9` (ports 5850/5852).

## Pre-flight GO / NO-GO (`tools/preflight.py`)

Same SITL copter with the agent on SERIAL1 and a 4 fps stand-in detector, after
`fc_setup.py --write --cells 3 --capacity 3300`:

    python tools/preflight.py --connect tcp:127.0.0.1:5850 --cells 3 --capacity 3300 \
        --mission missions/sample_flood_zone.plan

Result `preflight_go.json`: link, GPS (10 sats, HDOP 1.21), battery 4.20 V/cell, all 40 settings,
autopilot pre-arm passing, perception ok at 4.0 fps with model 1a2b3c4d. FLEET: GO.

Found on the way and fixed: the check talks to the Pixhawk as the brain (sysid 245), so it must
send the brain's heartbeat. Without it the autopilot correctly refused with "PreArm: GCS failsafe
on". The same refusal will appear on the field if the brain is not running when someone tries to
arm. That is intended.
