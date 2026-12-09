"""Content scenes for the RakshakX brain explainer."""

import math

from PIL import Image

from engine import *  # noqa: F401,F403


# ---------------------------------------------------------------- 1 title
def s_title(t):
    img, d = new_frame()
    a = appear(t, 0.2, 0.8)
    # swarm motif: three drones on arcs
    for k in range(3):
        ang = t * 0.6 + k * 2.09
        cx, cy = 1460 + 170 * math.cos(ang), 540 + 170 * math.sin(ang)
        d.ellipse((cx - 14, cy - 14, cx + 14, cy + 14), fill=mix([ACC, FOUND, OK][k], BG, a))
    d.ellipse((1460 - 230, 540 - 230, 1460 + 230, 540 + 230), outline=mix(LINE, BG, a), width=2)
    d.ellipse((1460 - 8, 540 - 8, 1460 + 8, 540 + 8), fill=mix(INK2, BG, a))
    text(d, (120, 330), "NIDAR 2.0 · TRACK 1 · RESCUESWARM", 26, "SemiBold", ACC, appear(t, 0.1))
    text(d, (120, 380), "RakshakX", 120, "Bold", INK, appear(t, 0.3), display=True)
    text(d, (120, 520), "The drone brain, explained", 56, "SemiBold", INK, appear(t, 0.7), display=True)
    text(d, (120, 610), "What we built, the software we use and why, the architecture, and a live demo",
         28, "Regular", INK2, appear(t, 1.2))
    text(d, (120, 700), "Status as of 9 December 2026", 24, "Regular", INK3, appear(t, 1.6))
    return img


# ---------------------------------------------------------------- 2 mission
RULES = [
    ("Area", "Up to 10 ha flood zone; boundary given only at the 5-min setup"),
    ("Survivors", "Up to 10 people or dummies; find and geotag every one"),
    ("Fleet", "2+ custom drones, all-up mass of the whole fleet <= 25 kg"),
    ("Aid kit", "200 g box, 20 x 10 x 5 cm, dropped near each survivor"),
    ("Autonomy", "No manual steering, tagging or drop commands after start"),
    ("Network", "No GSM, LTE, 5G, public Wi-Fi, internet or cloud"),
    ("Operator", "One GCS for all drones, with live video; 30-min limit"),
]
SCORE = [("Detection + geotagging", 250, ACC), ("Kit delivery accuracy", 200, FOUND),
         ("Multi-drone collaboration", 50, OK), ("Single GCS interface", 50, PURPLE),
         ("Fast completion (<= 15 min)", 50, WARN)]


def s_mission(t):
    img, d = new_frame()
    header(d, t, "The mission", "Find, geotag and supply flood survivors with a swarm")
    y = 230
    for i, (k, v) in enumerate(RULES):
        a = appear(t, 0.6 + i * 0.45)
        text(d, (96, y), k, 26, "SemiBold", ACC, a)
        text(d, (300, y), v, 26, "Regular", INK, a)
        y += 74
    # score bars
    x0, y0 = 1180, 230
    a0 = appear(t, 3.8)
    text(d, (x0, y0 - 6), "Final Mission: 600 points", 30, "SemiBold", INK, a0)
    yy = y0 + 60
    for i, (name, pts, col) in enumerate(SCORE):
        a = appear(t, 4.2 + i * 0.4)
        grow = appear(t, 4.2 + i * 0.4, 0.8)
        text(d, (x0, yy), name, 22, "Regular", INK2, a)
        bw = int(560 * pts / 250 * grow)
        rrect(d, (x0, yy + 34, x0 + max(bw, 4), yy + 62), r=6, fill=col, alpha=a)
        text(d, (x0 + bw + 14, yy + 34), f"{pts}", 24, "SemiBold", INK, a)
        yy += 92
    a = appear(t, 7.0)
    para(d, (x0, yy + 10), "Penalties: landing outside the 12 ft pad -10 per drone, geofence breach "
         "-20 each, manual input -50, crash -50.", 600, 22, fill=BAD, alpha=a)
    footer(d)
    return img


# ---------------------------------------------------------------- 3 architecture
LAYERS = [
    ("Ground station (single operator)", "gcs/server.py · gcs/index.html",
     "Map, fleet, geotags, live video. Only ABORT and RECALL.", PURPLE),
    ("Perception", "rakshak-ml · YOLO26 · Pi 5 + Hailo",
     "Camera frames -> person boxes in pixels, sent over local UDP", ACC),
    ("Geolocation", "brain/camera.py · flight/pose_buffer.py",
     "Pixel + pose at exposure time -> ground position with an error ellipse", ACC),
    ("Survivor registry", "brain/registry.py",
     "Fuses sightings from every drone; one person = one record", ACC),
    ("Coverage + task auction", "brain/coverage.py · brain/allocator.py",
     "Who searches which lanes, who delivers to whom (kits + battery checked)", OK),
    ("Executor", "brain/executor.py · drop_model.py · payload.py",
     "Sweep -> confirm low -> wind-compensated drop -> verify -> return", OK),
    ("Traffic + safety supervisor", "brain/traffic.py · brain/safety.py",
     "Predicts near-misses, assigns pad slots, vetoes anything unsafe", WARN),
    ("Flight controller", "ArduPilot on Pixhawk · flight/mavlink_fc.py",
     "Stabilises the aircraft and keeps its own geofence + failsafes", BAD),
]


def s_arch(t):
    img, d = new_frame()
    header(d, t, "Architecture", "The brain: information flows up, authority flows down")
    x0, x1 = 300, 1430
    y = 196
    hh, gap = 84, 10
    boxes = []
    for i, (name, where, what, col) in enumerate(LAYERS):
        a = appear(t, 0.8 + i * 0.9, 0.6)
        rrect(d, (x0, y, x1, y + hh), r=12, fill=PANEL, outline=mix(col, PANEL, 0.7), width=2, alpha=a)
        d.rectangle((x0 + 2, y + 10, x0 + 8, y + hh - 10), fill=mix(col, BG, a))
        text(d, (x0 + 30, y + 14), name, 27, "SemiBold", INK, a, PANEL)
        text(d, (x0 + 30, y + 51), what, 21, "Regular", INK2, a, PANEL)
        text(d, (x1 - 24, y + 18), where, 19, "Regular", col, a, PANEL, anchor="ra", f=mono(18))
        boxes.append((y, y + hh))
        y += hh + gap
    # side rails
    a = appear(t, 8.4)
    yt, yb = boxes[1][0], boxes[-1][1]
    arrow(d, (210, yb), (210, yt + 10), OK, 4, a)
    arrow(d, (1520, yt + 10), (1520, yb), WARN, 4, a)
    # vertical labels via rotated image
    for label, x, col in (("information rises", 172, OK), ("authority falls", 1558, WARN)):
        lab = Image.new("RGB", (420, 40), BG)
        from PIL import ImageDraw as _D
        ld = _D.Draw(lab)
        ld.text((210, 20), label, font=font(24, "SemiBold"), fill=mix(col, BG, a), anchor="mm")
        lab = lab.rotate(90, expand=True)
        img.paste(lab, (x - 20, (yt + yb) // 2 - 210))
    # mesh rail
    am = appear(t, 9.2)
    mx = 1640
    rrect(d, (mx, boxes[3][0], mx + 210, boxes[6][1]), r=12, fill=PANEL2, outline=ACC, width=2, alpha=am)
    text(d, (mx + 105, boxes[3][0] + 30), "Swarm mesh", 24, "SemiBold", INK, am, PANEL2, anchor="ma")
    para(d, (mx + 18, boxes[3][0] + 74), "brain/protocol.py + mesh.py: heartbeats, sightings, bids, "
         "awards, drops; seq, ACK, epoch, CRC over the team's own radio", 175, 19, fill=INK2,
         alpha=am, under=PANEL2)
    # moving pulses
    if t > 10.0:
        ph = (t - 10.0) % 3.0
        yy = lerp(yb - 20, yt + 20, ph / 3.0)
        d.ellipse((210 - 11, yy - 11, 210 + 11, yy + 11), fill=OK)
        yy2 = lerp(yt + 20, yb - 20, ph / 3.0)
        d.ellipse((1520 - 11, yy2 - 11, 1520 + 11, yy2 + 11), fill=WARN)
    a2 = appear(t, 11.0)
    text(d, (300, boxes[-1][1] + 30), "No learned component can command a motor: every action passes "
         "the safety supervisor, and ArduPilot keeps the final say.", 24, "Regular", INK2, a2)
    return img


# ---------------------------------------------------------------- 4 mission flow
FLOW = [("Search", "coverage.py", "Lawnmower lanes clipped to the organiser boundary"),
        ("Detect", "rakshak-ml", "YOLO26 on 640 px tiles, recall-first threshold"),
        ("Geolocate", "camera.py", "Ray from the pixel to the ground, with uncertainty"),
        ("Coordinate", "allocator.py", "Auction: nearest drone with a spare kit and battery"),
        ("Deliver", "executor.py", "Confirm from 15 m, release at a wind-corrected point"),
        ("Verify", "payload.py", "DELIVERED / UNVERIFIED / FAILED, never a blind 2nd kit"),
        ("Return", "traffic.py", "One drone at a time onto its own slot in the pad")]


def s_flow(t):
    img, d = new_frame()
    header(d, t, "Mission flow", "Seven steps, each owned by one module")
    n = len(FLOW)
    cw, gap = 232, 18
    x = 96
    hot = int((t - 4.0) / 1.4) if t > 4.0 else -1
    for i, (name, mod, what) in enumerate(FLOW):
        a = appear(t, 0.5 + i * 0.35)
        col = ACC if i != hot % n else FOUND
        y = 300
        pts = [(x, y), (x + cw - 26, y), (x + cw, y + 60), (x + cw - 26, y + 120), (x, y + 120),
               (x + 26, y + 60)] if i else [(x, y), (x + cw - 26, y), (x + cw, y + 60),
                                             (x + cw - 26, y + 120), (x, y + 120)]
        d.polygon(pts, fill=mix(mix(col, PANEL, 0.25 if i != hot % n else 0.45), BG, a),
                  outline=mix(col, BG, a))
        text(d, (x + cw // 2 + 6, y + 40), name, 28, "SemiBold", INK, a,
             mix(col, PANEL, 0.25), anchor="ma")
        text(d, (x + cw // 2 + 6, y + 150), mod, 20, "Regular", col, a, anchor="ma", f=mono(19))
        ly = y + 196
        for line in wrap(what, cw - 20, 21):
            text(d, (x + 10, ly), line, 21, "Regular", INK2, a)
            ly += 30
        x += cw + gap
    a = appear(t, 3.4)
    para(d, (96, 720), "The loop repeats: drones keep sweeping while others deliver, and the coverage "
         "ledger makes sure no cell is left unsearched, even when a drone is lost.", 1700, 28,
         fill=INK, alpha=a)
    footer(d)
    return img


# ---------------------------------------------------------------- 5 software cards
CARDS = [
    dict(name="ArduPilot", tag=("IN THE CODE", OK), kind="Flight controller firmware (open source)",
         what="Runs on the Pixhawk. Holds the drone steady, flies the commanded positions, and has "
              "its own geofence, battery and EKF failsafes.",
         why="Safety must not depend on our Pi. We upload the organiser boundary as ArduPilot's "
             "inclusion fence, so the autopilot enforces it even if the brain crashes.",
         where=["flight/mavlink_fc.py  (takeoff, goto, RTL, land, servo drop)",
                "upload_fence()  accepted by 3 autopilots in SITL"],
         alt="PX4: equally capable. We stay on ArduPilot because fence upload, wind estimate and "
             "multi-vehicle SITL are already working and validated."),
    dict(name="MAVLink + pymavlink", tag=("IN THE CODE", OK), kind="Drone message protocol + Python library",
         what="The language the Pi and the Pixhawk speak: position, attitude, battery, wind, commands.",
         why="The brain reads each drone's pose at the exact moment a photo is taken, and sends "
             "guided targets, mode changes and the payload-servo command.",
         where=["flight/mavlink_fc.py", "tools/sitl_camera.py  (SITL camera stand-in)"],
         alt="MAVSDK (simpler, less control over fence upload) or MAVROS / ROS 2 (heavier to deploy)."),
    dict(name="Ultralytics YOLO26", tag=("IN THE CODE + rakshak-ml", OK), kind="Real-time object detector",
         what="Finds people in aerial frames. Small-target label assignment and NMS-free inference "
              "suit tiny, scattered people seen from 40 m.",
         why="It is the detector rakshak-ml trains and exports. At 40 m a person is ~20 px wide; the "
             "off-the-shelf COCO model finds 0% of people under 16 px, so we fine-tune.",
         where=["rakshak-ml: train / evaluate / export", "detector/yolo_detector.py  (tiled inference)"],
         alt="RT-DETR (more accurate on some sets, heavier on a Pi) or YOLO11 (older)."),
    dict(name="ONNX Runtime + Hailo AI HAT+", tag=("IN rakshak-ml", ACC), kind="Edge inference on the drone",
         what="Runs the trained model on each drone's Raspberry Pi 5, with no link to the ground.",
         why="Scouting needs >= 3 frames/s. A Pi CPU gave 0.88 fps, so the Hailo INT8 path is the "
             "plan; ONNX on CPU is the fallback and runs the 15 m confirm stage at ~6 fps.",
         where=["rakshak_ml/export.py, runtime/service.py", "UDP :14650 -> flight/perception_link.py"],
         alt="Jetson Orin + TensorRT: faster, but more power, weight and cost."),
    dict(name="Aerial SAR datasets", tag=("IN rakshak-ml", ACC), kind="HERIDAL · SARD · SeaDronesSee · VisDrone · TinyPerson",
         what="Public drone images of people in fields, water and towns, labelled for detection.",
         why="Teach the model what a person looks like from above before we have our own footage. "
             "Training runs free on Google Colab GPUs.",
         where=["rakshak-ml configs/colab_public.yaml", "notebooks/train_colab.ipynb"],
         alt="Next: our own 40 m flights (essential), plus WiSARD and NOMAD."),
    dict(name="ArduPilot SITL", tag=("USED FOR TESTING", ACC), kind="The real autopilot code, run on a PC",
         what="Simulates complete ArduCopters, talking MAVLink exactly like real Pixhawks.",
         why="Proves the brain flies real ArduPilot before any hardware: 2 runs, 3 copters, "
             "14/14 survivors supplied, 0 geofence breaches.",
         where=["evidence/sitl_2026-12-09/", "tools/sitl_camera.py  (people -> pixels)"],
         alt="PX4 SITL + Gazebo (needs the PX4 stack)."),
    dict(name="Python standard library", tag=("THE BRAIN ITSELF", OK), kind="Our code, no external dependencies",
         what="Registry, planner, auction, executor, traffic, safety, protocol, scoring: plain Python.",
         why="Runs on any Pi or laptop, 98 tests pass in ~3 s, and judges can read every decision.",
         where=["brain/, mission/, flight/, gcs/", "python -m unittest discover"],
         alt="ROS 2 / Aerostack2: powerful frameworks, too heavy to adopt before January."),
    dict(name="Local mesh radio", tag=("PLANNED", WARN), kind="SiK / RFD900x multipoint · XBee DigiMesh · mLRS",
         what="Team-owned radios that link drones to each other and to the GCS with no infrastructure.",
         why="The rules ban external networks. Our protocol frames (seq, ACK, CRC) are sized for "
             "57.6-250 kbit/s serial links.",
         where=["brain/protocol.py  (UdpTransport, SerialTransport)", "Member 3 picks + range-tests the radio"],
         alt="Our own local Wi-Fi / ESP-NOW is also allowed (only PUBLIC Wi-Fi is banned)."),
]


def card_scene(c):
    def draw(t):
        img, d = new_frame()
        text(d, (96, 64), "SOFTWARE WE USE", 22, "SemiBold", ACC, appear(t, 0.0))
        a = appear(t, 0.15, 0.5)
        text(d, (96, 100), c["name"], 64, "Bold", INK, a, display=True)
        nx = 96 + text_w(c["name"], 64, "Bold", display=True) + 30
        chip(d, (int(nx), 118), c["tag"][0], c["tag"][1], 22, a)
        text(d, (96, 186), c["kind"], 28, "Regular", INK2, a)
        cols = [("What it is", c["what"], 0.6), ("Why we use it", c["why"], 1.3)]
        y = 270
        for title, body, st in cols:
            aa = appear(t, st)
            text(d, (96, y), title.upper(), 21, "SemiBold", ACC, aa)
            y = para(d, (96, y + 38), body, 1000, 30, alpha=aa) + 26
        # right panel: where + alternative
        aa = appear(t, 2.0)
        px = 1200
        rrect(d, (px, 270, 1824, 600), r=16, fill=PANEL, outline=LINE, alpha=aa)
        text(d, (px + 32, 300), "WHERE IN THE PROJECT", 21, "SemiBold", OK, aa, PANEL)
        yy = 346
        for w in c["where"]:
            for line in wrap(w, 560, 21, f=mono(20)):
                text(d, (px + 32, yy), line, 20, "Regular", INK, aa, PANEL, f=mono(20))
                yy += 30
            yy += 10
        ab = appear(t, 2.8)
        rrect(d, (px, 630, 1824, 900), r=16, fill=PANEL, outline=LINE, alpha=ab)
        text(d, (px + 32, 660), "ALTERNATIVE", 21, "SemiBold", WARN, ab, PANEL)
        para(d, (px + 32, 704), c["alt"], 560, 25, fill=INK2, alpha=ab, under=PANEL)
        footer(d)
        return img
    return draw


NOT_USED = [("SAHI sliced inference", "our own tiling + seam-aware NMS"),
            ("BoT-SORT / ByteTrack", "world-frame tracker in registry.py"),
            ("Fields2Cover", "our polygon lanes in mission/geometry.py"),
            ("CBBA consensus auction", "greedy auction now; CBBA after submission"),
            ("RVO2 / ORCA", "our CPA traffic manager in traffic.py"),
            ("Aerostack2 (ROS 2)", "reference design only")]


def s_not_used(t):
    img, d = new_frame()
    header(d, t, "Considered, not integrated", "What we compared, and what we built instead", WARN)
    y = 240
    text(d, (96, y), "Open-source option", 24, "SemiBold", INK3, appear(t, 0.4))
    text(d, (760, y), "What the brain uses today", 24, "SemiBold", INK3, appear(t, 0.4))
    y += 56
    for i, (a_, b_) in enumerate(NOT_USED):
        a = appear(t, 0.8 + i * 0.5)
        d.line((96, y - 14, 1824, y - 14), fill=mix(LINE, BG, a), width=1)
        text(d, (96, y), a_, 32, "SemiBold", INK, a)
        arrow(d, (620, y + 20), (720, y + 20), INK3, 3, a)
        text(d, (760, y), b_, 32, "Regular", INK2, a)
        y += 92
    a = appear(t, 4.2)
    para(d, (96, y + 20), "Why: each of ours is small, dependency-free and covered by tests. The "
         "libraries stay on the list for after the 11 Dec submission.", 1700, 28, fill=INK, alpha=a)
    footer(d)
    return img


# ---------------------------------------------------------------- 6 done in v2
DONE = [("Geometry fix", "rakshak-ml patch: full roll/pitch/yaw, mirror bug gone"),
        ("Perception link", "rakshak-ml UDP detections -> world fixes"),
        ("Mission-file loader", "6 formats, rejects bad files at setup"),
        ("Polygon geofence", "lanes kept inside; fence uploaded to ArduPilot"),
        ("Confirm before drop", "second look from 15 m; decoys rejected"),
        ("Wind-corrected drop", "ballistic model for the 200 g kit"),
        ("Payload inventory", "kits, reservations, unique release IDs"),
        ("Delivery outcomes", "DELIVERED / UNVERIFIED / FAILED"),
        ("Traffic manager", "near-miss prediction, right of way, pad slots"),
        ("Swarm protocol", "seq, ACK, retries, epochs, CRC"),
        ("NIDAR scoring", "evaluate.py optimises the real 600 points"),
        ("Feasibility engine", "mass, endurance, coverage, time budget"),
        ("Geotag report", "geotags.csv / .geojson with r95 + evidence"),
        ("Single-operator GCS", "map, fleet, video, ABORT / RECALL")]


def s_done(t):
    img, d = new_frame()
    header(d, t, "Done till now", "Version 2 of the brain: 14 new capabilities", OK)
    cols, cw, ch = 2, 840, 92
    for i, (k, v) in enumerate(DONE):
        c, r = i % cols, i // cols
        x, y = 96 + c * (cw + 48), 220 + r * (ch + 12)
        a = appear(t, 0.6 + i * 0.32, 0.4)
        rrect(d, (x, y, x + cw, y + ch), r=12, fill=PANEL, alpha=a)
        cx, cy = x + 46, y + ch // 2
        d.ellipse((cx - 20, cy - 20, cx + 20, cy + 20), fill=mix(OK, PANEL, a))
        d.line([(cx - 9, cy), (cx - 2, cy + 8), (cx + 10, cy - 8)], fill=mix(BG, PANEL, a), width=4)
        text(d, (x + 86, y + 16), k, 27, "SemiBold", INK, a, PANEL)
        text(d, (x + 86, y + 52), v, 21, "Regular", INK2, a, PANEL)
    a = appear(t, 5.6)
    text(d, (96, 975), "98 automated tests pass on the team laptop (Python 3.10) and in the cloud.",
         26, "SemiBold", OK, a)
    return img


# ---------------------------------------------------------------- 7 status per member
STATUS = [("Member 1 · Hardware + Pixhawk", "MAVLink control, fence upload, pad slots, failsafe logic",
           "Autopilot failsafe parameters", "Airframe, propulsion, weighed mass, calibration"),
          ("Member 2 · AI + geolocation", "Dataset builder, training, export, projection, fusion",
           "Public-data model on Colab, Pi + Hailo benchmark", "Own flight data, camera calibration, accuracy test"),
          ("Member 3 · Comms + swarm", "Protocol, heartbeats, auction, coverage, traffic manager",
           "Lease timer, resync after a network split", "Radio choice and range tests"),
          ("Member 4 · Mission + payload", "Mission file, geofence, lanes, payload, report",
           "GCS live video wiring", "Kit-left-bay switch on the magazine")]


def s_status(t):
    img, d = new_frame()
    header(d, t, "Where we are", "Status against the 4-member task allocation")
    xs = [96, 640, 1130, 1500]
    heads = [("", INK3), ("Done", OK), ("In progress", WARN), ("Not started", BAD)]
    a0 = appear(t, 0.4)
    for (h, c), x in zip(heads[1:], [640, 1130, 1500]):
        text(d, (x, 220), h.upper(), 22, "SemiBold", c, a0)
    y = 270
    for i, (who, done, prog, todo) in enumerate(STATUS):
        a = appear(t, 0.9 + i * 0.7)
        rrect(d, (80, y - 12, 1840, y + 108), r=14, fill=PANEL, alpha=a)
        para(d, (110, y + 8), who, 500, 28, "SemiBold", alpha=a, under=PANEL)
        para(d, (640, y + 8), done, 450, 23, fill=INK, alpha=a, under=PANEL)
        para(d, (1130, y + 8), prog, 330, 23, fill=INK2, alpha=a, under=PANEL)
        para(d, (1500, y + 8), todo, 320, 23, fill=INK2, alpha=a, under=PANEL)
        y += 140
    a = appear(t, 4.4)
    text(d, (96, 860), "Nothing is flight-proven on hardware yet; software is validated in simulation and SITL.",
         24, "Regular", WARN, a)
    return img


# ---------------------------------------------------------------- 8 evidence
SIM = [("dense · 10 people", 595, 600), ("nidar_max · 2 drones", 561, 600), ("drone_loss", 444, 600),
       ("calm · 6 people", 418, 420), ("comms_loss", 418, 420), ("decoys", 415, 420), ("storm", 287, 420)]


def s_evidence(t):
    img, d = new_frame()
    header(d, t, "Evidence", "Simulation scores and two ArduPilot SITL missions")
    a0 = appear(t, 0.4)
    text(d, (96, 220), "NIDAR score in simulation (mean of 20 seeds) vs. the maximum possible", 24,
         "SemiBold", INK2, a0)
    y = 280
    for i, (name, sc, mx) in enumerate(SIM):
        a = appear(t, 0.8 + i * 0.25)
        g = appear(t, 0.8 + i * 0.25, 1.0)
        text(d, (96, y + 4), name, 24, "Regular", INK, a)
        bx = 420
        full = 560 * mx / 600
        rrect(d, (bx, y, bx + full, y + 34), r=6, fill=PANEL2, alpha=a)
        rrect(d, (bx, y, bx + max(6, full * sc / mx * g), y + 34), r=6,
              fill=OK if sc / mx > 0.9 else WARN, alpha=a)
        text(d, (bx + full + 16, y + 4), f"{sc} / {mx}", 24, "SemiBold", INK, a)
        y += 70
    a = appear(t, 2.6)
    para(d, (96, y + 10), "Storm and 2-drone runs are short of battery because the simulator compresses "
         "endurance to ~2.7 min. Real-time budget comes from feasibility.py (~9.5 min for 10 ha).",
         1000, 21, fill=INK3, alpha=a)
    # SITL panel
    ap = appear(t, 3.2)
    px = 1180
    rrect(d, (px, 220, 1824, 900), r=18, fill=PANEL, outline=LINE, alpha=ap)
    text(d, (px + 36, 250), "ARDUPILOT SITL · 3 COPTERS · 2 RUNS", 22, "SemiBold", ACC, ap, PANEL)
    stats = [("14 / 14", "survivors got a kit"), ("0.07 m", "worst release error"),
             ("4 / 4", "decoys rejected, no kit spent"), ("0", "geofence breaches"),
             ("3 / 3", "landed in the pad (run 2)")]
    yy = 310
    for i, (big, small) in enumerate(stats):
        a = appear(t, 3.6 + i * 0.45)
        text(d, (px + 36, yy), big, 52, "Bold", OK, a, PANEL, display=True)
        text(d, (px + 230, yy + 18), small, 24, "Regular", INK, a, PANEL)
        yy += 104
    a = appear(t, 6.2)
    para(d, (px + 36, yy + 4), "SITL has no kit drift or camera error: this proves the pipeline, not "
         "field accuracy.", 560, 20, fill=INK3, alpha=a, under=PANEL)
    footer(d)
    return img


# ---------------------------------------------------------------- 9 demo intro
def s_demo_intro(t):
    img, d = new_frame()
    text(d, (960, 420), "DEMO", 26, "SemiBold", ACC, appear(t, 0.1), anchor="ma")
    text(d, (960, 470), "The real brain, flying one mission", 64, "Bold", INK, appear(t, 0.3),
         anchor="ma", display=True)
    para_lines = ["3 drones · 8.25 ha boundary from a mission file · 8 survivors + 3 decoys · wind",
                  "Every frame below is drawn from the brain's own state, 3x speed"]
    for i, l in enumerate(para_lines):
        text(d, (960, 580 + i * 46), l, 28, "Regular", INK2, appear(t, 0.8 + i * 0.3), anchor="ma")
    return img


# ---------------------------------------------------------------- 10 GCS still
def s_gcs_factory(path):
    shot = Image.open(path).convert("RGB")
    sw = 1560
    shot = shot.resize((sw, int(shot.height * sw / shot.width)), Image.LANCZOS)

    def draw(t):
        img, d = new_frame()
        header(d, t, "Same brain, live", "The single-operator GCS (fly.py --gcs)")
        a = appear(t, 0.4, 0.6)
        x, y = 180, 200
        img.paste(Image.blend(Image.new("RGB", shot.size, BG), shot, a), (x, y))
        d.rectangle((x - 2, y - 2, x + shot.width + 1, y + shot.height + 1), outline=mix(LINE, BG, a), width=2)
        a2 = appear(t, 1.6)
        text(d, (180, y + shot.height + 26), "Map, fleet, geotags with lat/lon, live video tiles, and only "
             "two buttons: RECALL and ABORT, the operator actions the rules allow.", 24, "Regular", INK2, a2)
        return img
    return draw


# ---------------------------------------------------------------- 11 next + end
NEXT = [("Member 1", "Weigh parts, thrust stand, set autopilot failsafes"),
        ("Member 2", "Colab model on public SAR data, Pi + Hailo benchmark"),
        ("Member 3", "Pick the radio, protocol over serial, link test"),
        ("Member 4", "Commit v2, SITL + GCS rehearsal, record the demo"),
        ("11 Dec", "Submit code, STATUS.md, evidence and this video")]


def s_next(t):
    img, d = new_frame()
    header(d, t, "Next 48 hours", "Turn working code into evidence")
    y = 240
    for i, (k, v) in enumerate(NEXT):
        a = appear(t, 0.5 + i * 0.5)
        col = ACC if i < 4 else OK
        text(d, (96, y), k, 34, "SemiBold", col, a)
        text(d, (400, y), v, 34, "Regular", INK, a)
        y += 96
    a = appear(t, 4.0)
    text(d, (96, 820), "Repo: rakshax/rescue_brain · status: STATUS.md · evidence: evidence/sitl_2026-12-09",
         24, "Regular", INK3, a, f=mono(22))
    a = appear(t, 5.0)
    text(d, (96, 900), "RakshakX · built to be demonstrated and defended.", 34, "SemiBold", INK, a)
    return img
