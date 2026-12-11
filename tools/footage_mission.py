"""Whole-system test on real footage: three ArduPilot SITL autopilots fly the
mission while a recorded flood video plays as each drone's camera.

    python tools/footage_mission.py --ardupilot ~/ardupilot \
        --video footage/flood_clip_a.mp4 --video footage/flood_clip_b.mp4 \
        --weights ml/runs/<run>/weights/selected.pt --footage-gsd 2.0 \
        --mission missions/sample_flood_zone.plan --out runs/footage_test --record

What runs, exactly as on mission day except the camera:
  * N ArduCopter SITL autopilots (real ArduPilot code), set up with tools/fc_setup.py;
  * per drone, rakshak-ml's perception service (the real detector, tiles, GSD
    rescale, UDP schema, preview JPEGs) reading the video in real time, looped,
    instead of the Pi camera;
  * per drone, flight/drone_agent.py: projects each box with the autopilot's
    pose at exposure time and tunnels GPS fixes through the autopilot;
  * tools/mission_day.py: pre-flight GO/NO-GO, then fly.py with the GCS
    (map, geotags, live video of every drone) on --gcs;
  * --record: a headless browser screenshots the GCS once a second and the
    run ends with gcs_replay.mp4.

What it cannot show: the footage was not shot from these drones, so a person
in the video is geotagged wherever the simulated drone happens to be, and a
confirm look at 15 m sees whatever the clip shows then. Detection, the whole
data path, the brain's tasking, the GCS and the failsafes are real; positions
and kit outcomes are not meaningful. Process-only: nothing here writes to a
real autopilot.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


class Procs:
    """Only the processes this script starts; all stopped at the end."""
    def __init__(self, out):
        self.out, self.items = out, []

    def start(self, name, cmd, cwd=ROOT, env=None):
        log = open(os.path.join(self.out, f"{name}.log"), "w")
        p = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        self.items.append((name, p, log))
        return p

    def alive(self, prefix):
        return [n for n, p, _ in self.items if n.startswith(prefix) and p.poll() is None]

    def stop(self):
        for name, p, log in reversed(self.items):
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except OSError:
                    pass
        time.sleep(2.0)
        for name, p, log in self.items:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
            log.close()


def recorder(url, frames_dir, stop, every=1.0, size=(1280, 800)):
    """Screenshot the GCS once a second (headless Chrome via Playwright)."""
    from playwright.sync_api import sync_playwright
    os.makedirs(frames_dir, exist_ok=True)
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=chrome) if chrome else p.chromium.launch()
        page = b.new_page(viewport={"width": size[0], "height": size[1]})
        while not stop.is_set():
            try:
                page.goto(url, timeout=5000)
                break
            except Exception:
                time.sleep(1.0)
        k = 0
        while not stop.is_set():
            t0 = time.monotonic()
            try:
                page.screenshot(path=os.path.join(frames_dir, f"{k:05d}.jpg"), type="jpeg", quality=80)
                k += 1
            except Exception:
                pass
            time.sleep(max(0.0, every - (time.monotonic() - t0)))
        b.close()


def summarise(out, n):
    s = {"drones": {}}
    for i in range(n):
        did = f"D{i + 1}"
        frames = dets = 0
        confs = []
        for root, _, files in os.walk(os.path.join(out, f"perception_{did}", "logs")):
            for f in files:
                for line in open(os.path.join(root, f)):
                    try:
                        m = json.loads(line)
                    except ValueError:
                        continue
                    if m.get("type") == "detections":
                        frames += 1
                        dets += len(m["detections"])
                        confs += [d["conf"] for d in m["detections"]]
        agent = None
        try:
            last = open(os.path.join(out, f"agent_{did}.log")).read().strip().splitlines()[-1]
            agent = last
        except (OSError, IndexError):
            pass
        s["drones"][did] = dict(frames=frames, boxes=dets,
                                frames_per_box=round(frames / dets, 2) if dets else None,
                                mean_conf=round(sum(confs) / len(confs), 3) if confs else None,
                                agent=agent)
    rep = os.path.join(out, "mission_report.json")
    if os.path.exists(rep):
        r = json.load(open(rep))
        s["mission"] = dict(outcome=r.get("outcome"), time_s=r.get("mission_time_s"),
                            coverage=r.get("coverage_pct"), geotags=len(r.get("survivors") or []),
                            kits=len(r.get("deliveries") or []))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", action="append", required=True,
                    help="video file; give 1-3 (drone k plays video k, cycling)")
    ap.add_argument("--weights", required=True, help="detector weights (.pt / ONNX / Hailo dir)")
    ap.add_argument("--footage-gsd", type=float, help="cm per pixel of the footage (default: from height)")
    ap.add_argument("--mission", default=os.path.join(ROOT, "missions", "sample_flood_zone.plan"))
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--ardupilot", help="ArduPilot checkout with build/sitl/bin/arducopter: start SITL")
    ap.add_argument("--connect", help="instead of --ardupilot: MAVLink URLs of running autopilots")
    ap.add_argument("--home", default="23.2595745,77.4116134")
    ap.add_argument("--profile", default=os.path.join(ROOT, "hardware", "flight_profile_sitl.json"))
    ap.add_argument("--place", default="centre", metavar="LAT,LON[,R] | centre | none",
                    help="place the footage at one ground point (default: centre of the mission "
                         "area, seen within --radius m); none = the footage is under every drone everywhere")
    ap.add_argument("--radius", type=float, default=60.0,
                    help="placed footage is seen by a drone within this many metres of the spot")
    ap.add_argument("--speed", type=float, help="cruise m/s for this test (fc_setup --speed and the "
                    "flight profile): slower flight gives a slow CPU detector as many looks as "
                    "the AI HAT gets at 10 m/s")
    ap.add_argument("--gcs", type=int, default=8080)
    ap.add_argument("--min-fps", type=float, default=2.5,
                    help="pre-flight detector rate; a CPU runs the detector far slower than the AI HAT")
    ap.add_argument("--record", action="store_true", help="screen-record the GCS to gcs_replay.mp4")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", time.strftime("footage_%Y%m%d_%H%M%S")))
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    procs = Procs(out)
    stop = threading.Event()
    rec = None
    try:
        # 1. autopilots
        if a.ardupilot:
            binary = os.path.join(a.ardupilot, "build", "sitl", "bin", "arducopter")
            defaults = os.path.join(a.ardupilot, "Tools", "autotest", "default_params", "copter.parm")
            for i in range(a.n):
                d = os.path.join(out, f"sitl_{i}")
                os.makedirs(d, exist_ok=True)
                procs.start(f"sitl_{i}", [binary, "--model", "+", "--speedup", "1", f"-I{i}",
                                          "--sysid", str(i + 1), "--home", a.home + ",0,0",
                                          "--defaults", defaults], cwd=d)
            time.sleep(6.0)
            urls = [f"tcp:127.0.0.1:{5760 + 10 * i}" for i in range(a.n)]
            agent_fc = [f"tcp:127.0.0.1:{5763 + 10 * i}" for i in range(a.n)]
            for i, u in enumerate(urls):
                r = subprocess.run([PY, "tools/fc_setup.py", "--connect", u, "--ids", f"D{i + 1}",
                                    "--cells", "3", "--capacity", "20000", "--write"]
                                   + (["--speed", str(a.speed)] if a.speed else []),
                                   cwd=ROOT, capture_output=True, text=True, timeout=200)
                open(os.path.join(out, f"fc_setup_D{i + 1}.log"), "w").write(r.stdout + r.stderr)
                print(f"D{i + 1}: {(r.stdout.strip().splitlines() or ['?'])[-2:]}")
        elif a.connect:
            urls = a.connect.split(",")
            agent_fc = None
        else:
            ap.error("give --ardupilot (start SITL) or --connect")

        # 2. camera = video, through the real perception service
        env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "ml"))
        cfg = os.path.join(ROOT, "ml", "configs", "deploy.yaml")
        for i in range(a.n):
            did, port = f"D{i + 1}", 14650 + 10 * i
            wd = os.path.join(out, f"perception_{did}")
            os.makedirs(wd, exist_ok=True)
            cmd = [PY, "-m", "rakshak_ml.runtime.service", "--config", cfg, "--drone", did,
                   "--role", "auto", "--source", os.path.abspath(a.video[i % len(a.video)]),
                   "--weights", os.path.abspath(a.weights), "--realtime", "--loop", "--port", str(port)]
            if a.footage_gsd:
                cmd += ["--footage-gsd", str(a.footage_gsd)]
            # lower priority and one thread each: the autopilots must keep real time
            procs.start(f"perception_{did}", ["nice", "-n", "10"] + cmd, cwd=wd,
                        env=dict(env, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
        # 3. drone agents (the Pi software) on each autopilot's second port
        place = None
        if a.place == "centre":
            sys.path.insert(0, ROOT)
            from mission.mission_file import load
            b = load(a.mission).boundary_ll
            place = f"{sum(p[0] for p in b) / len(b):.7f},{sum(p[1] for p in b) / len(b):.7f},{a.radius:g}"
        elif a.place and a.place != "none":
            place = a.place
        if place:
            print("footage placed at", place)
            json.dump({"place": place}, open(os.path.join(out, "footage_place.json"), "w"))
        if agent_fc:
            for i in range(a.n):
                procs.start(f"agent_D{i + 1}", [PY, "-m", "flight.drone_agent", "--drone", f"D{i + 1}",
                                                "--fc", agent_fc[i], "--to", "mavlink",
                                                "--port", str(14650 + 10 * i),
                                                "--perception-timeout",
                                                str(max(2.0, 3.0 / max(a.min_fps, 0.05)))]
                            + (["--place-footage", place] if place else []))
        time.sleep(15.0)                     # model load + first frames
        # 4. the GCS recorder
        if a.record:
            rec = threading.Thread(target=recorder, args=(f"http://127.0.0.1:{a.gcs}/",
                                                          os.path.join(out, "gcs_frames"), stop),
                                   daemon=True)
            rec.start()
        # test profile: the speed flown, and confirm frames as old as a slow CPU detector
        # makes them (a frame every 1/min_fps s plus its processing time)
        prof = json.load(open(a.profile))
        if a.speed:
            prof["SPEED"] = a.speed
        if a.min_fps < 2.5:
            prof["CONFIRM_MAX_AGE_S"] = round(max(3.0, 2.5 / max(a.min_fps, 0.05) / 4), 1)
        profile = os.path.join(out, "flight_profile_test.json")
        json.dump(prof, open(profile, "w"), indent=1)
        # 5. mission day: pre-flight, then the autonomous mission (retry once on NO-GO)
        md = [PY, "tools/mission_day.py", "--connect", ",".join(urls), "--mission", a.mission,
              "--cells", "3", "--capacity", "20000", "--gcs", str(a.gcs), "--yes",
              "--profile", profile, "--out", out, "--min-fps", str(a.min_fps)] \
            + (["--speed", str(a.speed)] if a.speed else [])
        for attempt in (1, 2, 3, 4):
            r = subprocess.run(md, cwd=ROOT, capture_output=True, text=True)
            open(os.path.join(out, f"mission_day_{attempt}.out"), "w").write(r.stdout + r.stderr)
            if r.returncode == 0 or "pre-flight: NO-GO" not in r.stdout:
                break
            print("pre-flight NO-GO, retrying in 25 s")
            time.sleep(25.0)
        print(r.stdout[-800:])
    finally:
        stop.set()
        if rec is not None:
            rec.join(timeout=20)
        procs.stop()
    if a.record and os.path.isdir(os.path.join(out, "gcs_frames")):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "8", "-i",
                        os.path.join(out, "gcs_frames", "%05d.jpg"), "-c:v", "libx264", "-preset",
                        "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                        os.path.join(out, "gcs_replay.mp4")])
    s = summarise(out, a.n)
    json.dump(s, open(os.path.join(out, "footage_summary.json"), "w"), indent=1)
    print(json.dumps(s, indent=1))
    return s


if __name__ == "__main__":
    main()
