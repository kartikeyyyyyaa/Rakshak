# Mission day runbook

The mission is fully autonomous from the moment the operator types **GO**. Everything before that
is a checklist. Times are for a 3-drone fleet with a practised crew.

```
 day before            at the field (T-30 min)            T-0                     after
 fc_setup --write  ->  power on, Pis boot, agents up  ->  mission_day.py  ->  GO  ->  runs/<date-time>/
 charge, kits, SD      radios, safety, RC                 pre-flight GO/NO-GO      report to judges
```

## Day before

1. Pixhawk settings on every drone (props off, USB or radio):
   `python tools/fc_setup.py --connect COM5 --ids D1 --cells 4 --capacity 5200 --write`
   then reboot the flight controller. Repeat for D2, D3. Re-run without `--write`: it must say
   `0 to fix`.
2. Failsafes: proven in SITL (`evidence/fc_failsafe_2026-12-09/`). On the real drones, do the
   props-off bench checks in [hardware/ardupilot/README.md](../hardware/ardupilot/README.md)
   (RC off -> RTL, brain heartbeat lost -> RTL).
3. Pis: `sudo deploy/pi/install_pi.sh D1` (D2, D3) once; edit `/etc/rakshak/agent.env`
   (link, `--bay-pin`, `--video-to`, camera calibration `--calib`). Both services
   (`rakshak-perception@auto-D1`, `rakshak-agent@D1`) start on boot by themselves.
4. Same model on all three Pis (pre-flight compares the checksums).
5. **Flight profile** (battery planning): from a test flight's logs,
   `python -m fieldtest.flight_log D1.BIN D2.BIN D3.BIN --capacity-mah 5200 --profile hardware/flight_profile.json`.
   `fly.py` loads it automatically. It holds the real speed, cruise drain, power per flight phase and
   leg times, and makes drones land above the Pixhawk's 25 % low-battery RTL. Without it the brain plans
   with simulator numbers and prints a WARNING at launch.
6. Charge packs, load 4 kits per magazine (the bay switch must click once per kit).

## At the field (T-30 min)

| Step | Who | Check |
| --- | --- | --- |
| Drones on the pad, D1/D2/D3 in their marked slots, props on | crew | slots match the IDs |
| Battery in, wait for the Pi to boot (~40 s) | crew | Pi LED steady; Pixhawk GPS LED green |
| Ground laptop: 3 telemetry radios plugged in, note the COM ports in D1, D2, D3 order | operator | Device Manager |
| Safety pilot's RC on, in the mode the brain expects (not RTL/LAND) | safety pilot | RC failsafe needs the RC on |
| Safety switch on each Pixhawk pressed (solid red) | crew, last thing before stepping back | see note below |
| Area clear, crew behind the line | everyone | |

Safety switch: the Pixhawk will not arm while its safety switch is flashing. Press it on each
drone as the last pad action. (Setting `BRD_SAFETY_DEFLT 0` disables the switch so nobody has to
walk to the pad; only do that if the organisers allow it and the pad is fenced off.)

## T-0: one command

```bash
cd rescue_brain
python tools/mission_day.py --connect COM5,COM6,COM7 \
    --mission missions/<organiser file>.plan --cells 4 --capacity 5200
```

It runs, in order:

1. **Pre-flight** (`tools/preflight.py`, changes nothing except uploading the organiser's fence):
   link, GPS, battery voltage, every Pixhawk setting, ArduPilot pre-arm, drone agent + detector
   running with frames arriving, same model checksum on all drones, kit switch, video.
2. **NO-GO -> stop.** Nothing is armed. Fix the `XX` lines and run the command again.
3. **GO -> prompt.** The operator types `GO`. This is the only human input of the mission.
4. **Mission** (`fly.py`): fence upload, GUIDED, arm, take off to the height layers, search,
   confirm, deliver, land. GCS at http://localhost:8080 shows the map, geotags and live video;
   its only controls are ABORT and RECALL.
5. **Results** in `runs/<date-time>/`: `preflight.json`, `preflight.log`, `fly.log`,
   `geotags.csv`, `geotags.geojson`, `mission_report.json`, `mission_day.log`.

Useful options: `--speed 13` (if `fc_setup.py --speed 13` set a cruise speed other than 10 m/s; pre-flight
checks it), `--link udp` (team Wi-Fi instead of the radios), `--gcs 0` (no GCS),
`--dry-run` (print the two commands), `--yes` (no GO prompt, SITL rehearsals only).

## If something goes wrong in the air

| What | Do | What happens |
| --- | --- | --- |
| Mission must end, drones healthy | GCS **RECALL** | all drones return to the pad and land |
| Anything unsafe | GCS **ABORT** | all drones land where they are |
| Laptop / brain crashes, Ctrl+C | nothing | brain heartbeat stops -> every Pixhawk's GCS failsafe RTLs |
| Telemetry radio lost | nothing | same GCS failsafe -> RTL |
| Low battery | nothing | brain sends it home in time to land with the reserve (it counts the landing and the pad queue); Pixhawk battery failsafe is the backstop |
| Safety pilot needs control | switch the RC out of GUIDED (e.g. LOITER) | Pixhawk follows the RC; ArduPilot ignores the brain's position targets outside GUIDED |

## After landing

Disarm is automatic. Hand the judges `geotags.csv` / `geotags.geojson` and
`mission_report.json` from the run folder; keep the Pixhawk `.BIN` logs and the Pi logs
(`journalctl -u rakshak-agent@D1`) with them.

## Rehearse it in SITL

Same command against three simulated Pixhawks (see `evidence/agent_mission_sitl_2026-12-10/`):

```bash
python tools/mission_day.py --connect tcp:127.0.0.1:5760,tcp:127.0.0.1:5770,tcp:127.0.0.1:5780 \
    --mission missions/sample_flood_zone.plan --cells 3 --capacity 20000 --yes \
    --profile hardware/flight_profile_sitl.json
```
