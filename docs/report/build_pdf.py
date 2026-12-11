"""RakshakX drone brain: before vs after development report (PDF)."""
import json

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageBreak,
                                PageTemplate, Paragraph, Preformatted, Spacer, Table, TableStyle)

F = "/usr/share/fonts/truetype/crosextra/"
pdfmetrics.registerFont(TTFont("Body", F + "Carlito-Regular.ttf"))
pdfmetrics.registerFont(TTFont("Body-Bold", F + "Carlito-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Body-Italic", F + "Carlito-Italic.ttf"))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-Bold")
pdfmetrics.registerFont(TTFont("Mono", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"))

INK = colors.HexColor("#191919")
INK2 = colors.HexColor("#5c5c5c")
RULE = colors.HexColor("#d9d9d9")
TINT = colors.HexColor("#f4f6f9")
ACC = colors.HexColor("#1b64be")
GOOD = colors.HexColor("#0a7d1c")
WARN = colors.HexColor("#b26a00")
BAD = colors.HexColor("#c22f30")

ss = {
    "title": ParagraphStyle("title", fontName="Body-Bold", fontSize=26, leading=31, textColor=INK, spaceAfter=6),
    "sub": ParagraphStyle("sub", fontName="Body", fontSize=13, leading=17, textColor=INK2, spaceAfter=4),
    "h1": ParagraphStyle("h1", fontName="Body-Bold", fontSize=17, leading=21, textColor=INK, spaceBefore=4, spaceAfter=7),
    "h2": ParagraphStyle("h2", fontName="Body-Bold", fontSize=12.5, leading=16, textColor=INK, spaceBefore=9, spaceAfter=4),
    "p": ParagraphStyle("p", fontName="Body", fontSize=10.5, leading=14.2, textColor=INK, spaceAfter=6, alignment=TA_LEFT),
    "small": ParagraphStyle("small", fontName="Body", fontSize=8.8, leading=11.5, textColor=INK2, spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=9.2, leading=11.6, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Body-Bold", fontSize=9.2, leading=11.6, textColor=INK),
    "head": ParagraphStyle("head", fontName="Body-Bold", fontSize=9, leading=11.4, textColor=INK2),
    "bullet": ParagraphStyle("bullet", fontName="Body", fontSize=10.5, leading=14.2, textColor=INK, leftIndent=12,
                             bulletIndent=2, spaceAfter=3),
    "kpi": ParagraphStyle("kpi", fontName="Body-Bold", fontSize=16, leading=20, textColor=ACC),
    "kpil": ParagraphStyle("kpil", fontName="Body", fontSize=8.8, leading=11, textColor=INK2),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=7.8, leading=10.2, textColor=INK, backColor=TINT,
                           borderPadding=(4, 5, 4, 5), spaceBefore=2, spaceAfter=8),
}

W_PAGE, H_PAGE = A4
MARGIN = 18 * mm
CONTENT_W = W_PAGE - 2 * MARGIN


def P(t, s="p"):
    return Paragraph(t, ss[s])


def bullets(items):
    return [Paragraph(t, ss["bullet"], bulletText="•") for t in items]


def table(rows, widths, header=True, zebra=True, bold_first=False, pad=4):
    data = []
    for i, r in enumerate(rows):
        st = "head" if (header and i == 0) else "cell"
        data.append([c if not isinstance(c, str) else Paragraph(c, ss["cellb" if (bold_first and j == 0 and i > 0) else st])
                     for j, c in enumerate(r)])
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    cmds = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), pad),
            ("BOTTOMPADDING", (0, 0), (-1, -1), pad), ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5), ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE)]
    if header:
        cmds += [("LINEBELOW", (0, 0), (-1, 0), 0.9, INK2)]
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if (i % 2 == 0):
                cmds.append(("BACKGROUND", (0, i), (-1, i), TINT))
    t.setStyle(TableStyle(cmds))
    return t


def fig(path, width=CONTENT_W, caption=None):
    from PIL import Image as PI
    w, h = PI.open(path).size
    out = [Image(path, width=width, height=width * h / w)]
    if caption:
        out.append(P(caption, "small"))
    return out


def kpis(items):
    cells = [[Paragraph(v, ss["kpi"]), ] for v, _ in items]
    row1 = [Paragraph(v, ss["kpi"]) for v, _ in items]
    row2 = [Paragraph(l, ss["kpil"]) for _, l in items]
    t = Table([row1, row2], colWidths=[CONTENT_W / len(items)] * len(items))
    t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 2),
                           ("BACKGROUND", (0, 0), (-1, -1), TINT), ("LINEAFTER", (0, 0), (-2, -1), 3, colors.white),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
                           ("TOPPADDING", (0, 0), (-1, 0), 8)]))
    return t


def on_page(c, doc):
    c.saveState()
    c.setFont("Body", 8.5)
    c.setFillColor(INK2)
    c.drawString(MARGIN, 10 * mm, "RakshakX · NIDAR RescueSwarm · drone brain: before vs after · 11 Dec 2026")
    c.drawRightString(W_PAGE - MARGIN, 10 * mm, f"{doc.page}")
    c.setStrokeColor(RULE)
    c.line(MARGIN, 13 * mm, W_PAGE - MARGIN, 13 * mm)
    c.restoreState()


def on_cover(c, doc):
    c.saveState()
    c.setFillColor(ACC)
    c.rect(0, H_PAGE - 9 * mm, W_PAGE, 9 * mm, stroke=0, fill=1)
    c.restoreState()


def build(out):
    sc = json.load(open("/home/claude/orig/status_counts.json"))
    bud = json.load(open("/home/claude/flood/out/eval/budget_summary.json"))
    vb_ft = json.load(open("/home/claude/rakshak_upstream/results/video_bench/bench_finetuned_yolo26n.json"))
    vb_sd = json.load(open("/home/claude/rakshak_upstream/results/video_bench/bench_seadronessee_v8s.json"))
    st10 = {s["strategy"]: s for s in json.load(open("/home/claude/rakshak_upstream/results/strategy_study_sitl_timings/summary.json"))}

    doc = BaseDocTemplate(out, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=17 * mm,
                          bottomMargin=19 * mm, title="RakshakX drone brain: before vs after development",
                          author="RakshakX team", subject="NIDAR RescueSwarm progress report, 11 Dec 2026")
    frame = Frame(MARGIN, 19 * mm, CONTENT_W, H_PAGE - 36 * mm, id="f", leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate("cover", [frame], onPage=on_cover),
                          PageTemplate("body", [frame], onPage=on_page)])
    S = []

    # ---------------------------------------------------------------- cover + summary
    S += [Spacer(1, 18 * mm), P("RAKSHAKX · NIDAR RESCUESWARM", "small"),
          P("Drone brain: before vs after", "title"),
          P("What changed since the first Rakshak commit, what was added, why the detector needs more "
            "training data, where we stand, and the remaining work by category", "sub"),
          P("11 December 2026 · drone-brain code submission due 13 Dec", "small"),
          Spacer(1, 8 * mm)]
    S.append(kpis([("3,093 → 12,491", "lines of Python (non-blank)"), ("37 → 188", "automated tests, all passing"),
                   ("11 → 21", "brain modules"),
                   (f"{sc['counts'].get('Validated', 0)} / {sc['total']}", "checklist items validated in tests, sim or SITL")]))
    S += [Spacer(1, 7 * mm), P("Summary", "h1")]
    S += bullets([
        "<b>Before</b> (commit 0109e63, the first Rakshak push): a working swarm brain in a simple simulator: "
        "search lanes, a mock detector, an auction, a mesh model and a rectangular arena fence. No mission "
        "file or polygon boundary, no drop physics, no traffic control, no scoring against the NIDAR rules, "
        "no ground station, and no run against real autopilot software.",
        "<b>After</b> (v2 brain plus today's work): the brain now loads the organiser's boundary, keeps "
        "drones inside it, confirms a person from 15 m before spending a kit, drops with a wind-corrected "
        "ballistic model, verifies the kit landed, deconflicts traffic and lands drones in turn on the pad. "
        "It scores itself with the NIDAR points table and flew 3 ArduPilot SITL autopilots end to end: "
        "14 of 14 people kitted within 0.07 m, 4 of 4 decoys rejected, 0 fence breaches.",
        "<b>Fastest use of 3 drones:</b> three identical all-rounders, each searching its own band and "
        "dropping its own kits: 7:08 mean, 7:48 worst over 20 random 10 ha layouts with climb, descent "
        "and landing times measured from our own SITL logs, every survivor kitted in every run. Splitting into scouts and delivery drones is slower or fails.",
        "<b>The detector is now the weak link.</b> On a realistic flood test video our quickly trained "
        "model finds 30 % of people. Public rescue models trained on other datasets find 40 % each and "
        "52 % combined, and each is strong exactly where its training data was. That is the case for "
        "training one YOLO26 on several datasets plus our own flights.",
        "<b>On the drone and on mission day</b> (10 Dec): detection and geolocation now run on each drone's Pi, "
        "so only GPS fixes cross the telemetry radio; the kit-left-bay switch, lens-distortion correction and "
        "live video forwarding are in; one command (<font name='Mono' size='8.5'>tools/mission_day.py</font>) "
        "runs the pre-flight GO/NO-GO and launches on the operator's GO. In SITL it refused a NO-GO, then flew "
        "3 autopilots through the drone agents: 8 of 8 people kitted, no camera frame lost.",
        "<b>11 Dec:</b> real drone flood footage (Pexels, Punjab boat rescue) ran through the whole stack on 3 SITL "
        "autopilots and found 7 bugs, all fixed. The kit is now dropped from the height worth the most "
        "(expected NIDAR points vs time, wind-aware) and from wherever the drone can get to when 4 m is out of "
        "reach (SITL: 8 of 8 kitted in 2 m/s wind). Two new labelled test sets (haze, rain, evening, glare, "
        "motion blur, 34 / 46 m) showed motion blur cuts the detector's recall from 0.21 to 0.04, so 25 % of "
        "training tiles now get weather effects.",
        "<b>Remaining work</b> is outside the brain code: detector training (the last software step), "
        "hardware, calibration and field tests (section 7).",
    ])
    S += [NextPageTemplate("body"), PageBreak()]

    # ---------------------------------------------------------------- 1. code comparison
    S.append(P("1  The code: then and now", "h1"))
    S.append(P("Both versions measured the same way: Python files outside results, traces and evidence; lines "
               "counted without blanks or comments; tests counted as <font name='Mono' size='8.5'>test_*</font> methods."))
    S.append(table([
        ["", "Before (0109e63)", "After (11 Dec)", "Change"],
        ["Python files", "41", "100", "+59"],
        ["Lines of Python", "3,093", "12,491", "×4.0"],
        ["Automated tests", "37", "188", "+151 (all pass)"],
        ["Brain modules (brain/)", "11", "21", "+10 new"],
        ["Folders", "brain, detector, flight, sim, tests, train",
         "+ mission, gcs, tools, fieldtest, hardware, deploy, missions, evidence", "+8"],
        ["Outside dependencies for the brain", "none (standard library)", "none (standard library)", "unchanged"],
    ], [42 * mm, 46 * mm, 58 * mm, CONTENT_W - 146 * mm], bold_first=True))
    S.append(P("Module by module", "h2"))
    S.append(table([
        ["Area", "Before", "After"],
        ["Mission input", "Hard-coded rectangle in config.py",
         "<b>mission/</b>: reads QGroundControl .plan, Mission Planner .waypoints/.poly, GeoJSON, KML, CSV; "
         "validates the polygon, area (≤ 10 ha), pad and IDs; fails closed on a bad file"],
        ["Geofence", "Rectangular arena margin → return home; nothing on the autopilot",
         "Polygon geofence with planning margin; lanes clipped inside; breach log; same fence uploaded to "
         "every autopilot (MAVLink fence protocol)"],
        ["Search coverage", "Rectangle lanes",
         "Polygon lanes, area-balanced bands per drone, gap repair, edge-safe hover points"],
        ["Detection to location", "Yaw-only projection (no roll/pitch), latest pose",
         "Full camera attitude, pose at the exposure time (pose buffer), error ellipse per geotag, "
         "seam-aware tiling, person-class filter"],
        ["Delivery", "Hover, wait, count as delivered (no drop physics, no check)",
         "CONFIRM (two 15 m looks, duplicate check) → RELEASE (wind-corrected ballistic drop, release nonce, "
         "jam handling) → VERIFY (delivered / unverified / failed, retry)"],
        ["Decoys", "Not modelled", "Mannequin/decoy tracks rejected at the confirm look before a kit is spent"],
        ["Traffic", "Simple separation nudge",
         "Closest-point-of-approach manager: priorities, hold / sidestep, altitude layers, pad reservation, "
         "landing queue, emergency landing; one drone low over a spot at a time"],
        ["Payload", "Counter", "PayloadManager: kits per bay, release events, bay jam retires the bay"],
        ["Comms protocol", "Simulated mesh only",
         "Envelope protocol: sequence, epoch, time-to-live, priority, ACK/retry, CRC32; UDP and serial transports"],
        ["Scoring", "Rescued count", "NIDAR v2.2 points table (600 max), geotag tolerance 5 m, per-run score"],
        ["Roles", "All drones identical",
         "Scout / delivery / all-rounder roles and search-first options, real descent/climb/landing times"],
        ["Ground station", "Console only",
         "<b>gcs/</b>: one web interface for all drones: map, fleet, geotags, live camera preview, "
         "ABORT/RECALL only"],
        ["Autopilot", "Basic MAVLink adapter (GUIDED goto, RTL, servo)",
         "Takeoff retry/timeouts, wind estimate, fence upload, brain heartbeat (autopilot RTLs if the brain "
         "goes quiet), checked parameter set per drone (fc_setup); flown in ArduPilot SITL"],
        ["On the drone", "Nothing", "Drone agent on the Pi: pose at exposure, lens undistortion, projection, "
         "compact GPS fixes tunnelled through the autopilot; kit-left-bay switch; video forwarding; systemd autostart"],
        ["Mission day", "Manual", "mission_day.py: pre-flight GO/NO-GO for every drone, operator GO, autonomous "
         "mission, all logs and the judges' files in one folder"],
        ["Reports", "None", "geotags.csv / .geojson and mission_report.json after every run"],
        ["Test tools", "evaluate.py",
         "+ strategy_study, camera_loop (brain on live YOLO frames), video_bench (video through the real "
         "perception service), sitl_camera, feasibility calculator"],
    ], [30 * mm, 38 * mm, CONTENT_W - 68 * mm], bold_first=True))
    S.append(PageBreak())

    # ---------------------------------------------------------------- 2. results before vs after
    S.append(P("2  Results: before vs after", "h1"))
    S.append(P("Both versions were run on their own simulator with 20 seeds per scenario. The v2 simulator is "
               "harsher (drop physics, wind drift, confirm looks, decoys, real timings), so time is not comparable; "
               "how much of the area each brain actually searched is."))
    S += fig("/home/claude/report/fig/coverage.png", caption=
             "Area searched per scenario, mean of 20 seeds. Before, drones went home with 15-46 % of the field "
             "unsearched. Storm is battery-limited in both versions.")
    S.append(P("What the old brain could not measure at all", "h2"))
    S.append(table([
        ["Scenario", "People kitted", "NIDAR score (of 600)", "Kit to person", "Within 1 m", "Fence breaches",
         "Min separation"],
        ["calm (6)", "100 %", "419", "0.51 m", "5.8 of 6", "0", "9.7 m"],
        ["dense (10)", "100 %", "596", "0.55 m", "9.4 of 10", "0", "9.9 m"],
        ["decoys (6 + 4 decoys)", "100 %", "417", "0.55 m", "5.6 of 6", "0", "9.2 m"],
        ["nidar_max (2 drones, 10)", "94 %", "577", "0.55 m", "8.9 of 10", "0", "9.2 m"],
        ["drone_loss (D2 dies)", "97 %", "447", "0.54 m", "7.1 of 8", "0", "9.9 m"],
        ["storm", "67 %", "323", "0.58 m", "3.7 of 6", "0", "9.6 m"],
    ], [38 * mm, 20 * mm, 26 * mm, 21 * mm, 19 * mm, 21 * mm, CONTENT_W - 145 * mm], bold_first=True))
    S.append(P("Before: none of these columns existed (no scoring, no drop error, no decoys, no fence). "
               "Min separation in nidar_max is horizontal between a searching and a returning drone that are "
               "3 m apart vertically; it is an open item for the traffic owner.", "small"))
    S.append(P("Flown against real autopilot software (ArduPilot SITL, 9 Dec)", "h2"))
    S += bullets([
        "3 ArduCopter instances, MAVLink, the same fence uploaded to each; simulated camera feeding the brain.",
        "14 of 14 people kitted, all within 0.07 m; 4 of 4 decoys rejected; 0 fence breaches; in run 2 every "
        "drone landed inside the 12 ft pad. Logs in <font name='Mono' size='8.5'>evidence/sitl_2026-12-09/</font>.",
    ])
    S.append(PageBreak())

    # ---------------------------------------------------------------- 3. new software
    S.append(P("3  New software and data brought in", "h1"))
    S.append(P("Everything below is open source or public, and used where the table says. The brain itself "
               "still needs only the Python standard library."))
    S.append(table([
        ["Software / data", "What it does for us", "Where", "Status"],
        ["ArduPilot SITL (ArduCopter)", "Real autopilot code in simulation: tests takeoff, GUIDED moves, fence, landing",
         "evidence/sitl_2026-12-09", "Used, 2 full runs"],
        ["MAVLink / pymavlink", "Brain ↔ Pixhawk: commands, telemetry, wind, fence upload, servo release",
         "flight/mavlink_fc.py", "Used in SITL"],
        ["rakshak-ml (our ML repo)", "Dataset builder, training, evaluation, ONNX/Hailo export, on-drone perception "
         "service, UDP detection schema", "flight/perception_link.py", "Integrated"],
        ["Ultralytics YOLO26", "Person detector (nano), tiled 640 px inference", "rakshak-ml, detector/", "Integrated"],
        ["YOLO26l-seg", "Cuts real people out of photos for the flood test video", "flood_test/tools", "Used"],
        ["QGroundControl / Mission Planner formats, GeoJSON, KML",
         "Read the organiser's boundary in whatever format it comes", "mission/mission_file.py", "Integrated"],
        ["VisDrone2019-DET", "Drone images of people; first fine-tune; held-out test frames", "rakshak-ml", "Used"],
        ["FloodNet (Hurricane Harvey UAV photos)", "Real flood backgrounds for the test video", "flood_test/", "Used (test only)"],
        ["HERIDAL / SeaDronesSee pretrained YOLOv8s", "Benchmarks for what more data buys", "flood_test/eval", "Tested only (no licence)"],
        ["FFmpeg, Pillow, Matplotlib", "Videos, replays, charts", "tools, video", "Used"],
        ["Python http.server", "The single-operator ground station, no extra install", "gcs/server.py", "Integrated"],
    ], [42 * mm, 66 * mm, 36 * mm, CONTENT_W - 144 * mm], bold_first=True))
    S.append(P("4  Fastest way to use 3 drones", "h1"))
    S.append(P("20 random 10 ha layouts per option (10 survivors, 3 decoys, 12 kits). Climb, descent and landing "
               "times are measured from our own SITL logs (landing: 39 s). Grey: kitted everyone in under 95 % of runs."))
    S += fig("/home/claude/report/fig/strategy.png")
    s1, s2 = st10["S1"], st10["S2"]
    S.append(P(f"<b>Use S1.</b> The drone that finds a person is usually the nearest one, so the kit goes down with no "
               f"extra flying. A delivery-only drone waits idle, carries 10-12 kits (55-75 % faster battery drain) "
               f"and every delivery depends on it: S2's delivery drone cannot serve everyone and still land with the "
               f"battery reserve (all 10 kitted in "
               f"{s2['all_rescued_pct']} % of runs). S4 locates everyone 2.6× sooner: use it only if geotag time is "
               f"scored separately. At 1 ha S1 averages 4:23, everyone kitted in all 30 layouts."))
    S.append(P("<b>Battery (10 Dec).</b> The brain now plans battery by flight phase (climb, cruise, hover, "
               "descend) and counts each delivery's descents and climbs, the landing and the wait for the pad. "
               "Drones hop low between close survivors, descend while waiting for the pad, and land above the "
               "Pixhawk's own 25 % low-battery RTL. Against the 9 Dec brain on the same layouts: 7:50 → 7:08 mean, "
               "8:24 → 7:48 worst, 3 % less battery per drone, and in a short-battery stress test no drone runs "
               "flat (the 9 Dec brain let up to 20 of 60 run empty). <font name='Mono' size='8.5'>"
               "tools/optimal_speed.py</font> estimates the best cruise speed for battery; a speed sweep on test day "
               "confirms it."))
    S.append(PageBreak())

    # ---------------------------------------------------------------- 5. ML
    S.append(P("5  Why the detector needs training on several datasets", "h1"))
    S.append(P("The brain can only deliver to someone the camera reports. We built a test video to measure this: "
               "8 real drone photos of the Hurricane Harvey floods (FloodNet, about 2 cm/px, close to our 2.25 cm/px "
               "at 40 m) with 65 real people placed standing, on roofs, lying down, waist-deep in water, swimming and "
               "half under trees, flown like our scout and compressed like a real recording. Every person's box in "
               "every frame is known, so recall and false alarms are exact."))
    S += fig("/home/claude/report/fig/situations.png", caption=
             "Recall per situation with at most 3 false alarms per hectare (the team's acceptance limit). "
             "Same frames and scoring for all models.")
    S.append(P("What the chart shows", "h2"))
    S += bullets([
        "<b>Each model is good where its training data was, and blind elsewhere.</b> Ours (VisDrone, city streets) "
        "is best on roofs and standing people, and finds 0 % lying or swimming. The HERIDAL model (mountain "
        "search and rescue: people lying and among vegetation) is best lying and under trees. The SeaDronesSee "
        "model (swimmers at sea) is best in water. None covers a flood on its own.",
        "<b>Combining them helps:</b> recall 30 % → 52 %, people seen 3 times (what the brain needs) 35 % → 63 %, "
        "swimmers 0 % → 44 %, lying 0 % → 61 %. Flying three models triples the computing load on the Pi, so the "
        "practical way is one YOLO26 trained on all of their data.",
        "<b>The size problem:</b> at 40 m a person is 16-64 px. People under 16 px (mostly swimmers, only the head "
        "shows) are found 2 % of the time. Datasets of tiny people (SeaDronesSee, TinyPerson) teach exactly that.",
        "<b>The angle problem:</b> from straight above a lying person can point any way. Training currently "
        "rotates images by up to 15°; it needs 180°.",
        "<b>The false-alarm problem:</b> the sea-trained model fires on flood debris and trees it never saw. "
        "Flood scenes without people (hard negatives) fix that.",
        "<b>The final say:</b> only our own labelled 40 m and 15 m flights over team members and dummies give a "
        "number we can trust; every public dataset differs from the competition field.",
    ])
    S.append(KeepTogether([P("Which dataset teaches what", "h2"), table([
        ["Dataset", "What is in it", "Teaches", "In our pipeline"],
        ["VisDrone2019", "City streets from drones, oblique, 10k images", "Standing / walking people, crowds", "Used (4 CPU epochs)"],
        ["HERIDAL", "Wilderness search and rescue, 40-65 m, CC BY 4.0", "Lying, sitting, partly hidden in vegetation",
         "In Colab notebook"],
        ["SeaDronesSee", "Swimmers and boats in open water", "People in water, only the head visible", "In Colab notebook"],
        ["KIOS small-person", "Small people from drones, CC BY 4.0", "Tiny people", "In Colab notebook"],
        ["SARD", "Search and rescue poses", "Lying / sitting / injured poses", "Drive zip, ready"],
        ["TinyPerson", "Seaside, very small people", "People under 20 px", "In dataset recipe"],
        ["AFO, MOBDrone", "People floating in water, 10-60 m", "Swimmers, floating people", "To add"],
        ["FloodNet", "Flood scenes, no person labels", "What is NOT a person (debris, water, trees)", "Test video; add as negatives"],
        ["Our own 40 m / 15 m flights", "Team members and dummies on our field", "The real competition look", "To film and label"],
    ], [30 * mm, 50 * mm, 52 * mm, CONTENT_W - 132 * mm], bold_first=True)]))

    S.append(P("Measured through our own stack", "h2"))
    S.append(P("The same video was also run through exactly what flies: rakshak-ml's on-drone perception service "
               "(3 frames/s, 640 px tiles) sends its detections over UDP and the brain's own receiver decodes them "
               "(<font name='Mono' size='8.5'>tools/video_bench.py</font>)."))
    f10, s10 = vb_ft["thresholds"]["0.10"], vb_sd["thresholds"]["0.10"]
    s40 = vb_sd["thresholds"]["0.40"]
    S.append(table([
        ["Model, through the flight stack", "Recall", "False alarms / ha", "In water", "Swimming", "Lying", "Time per frame (CPU)"],
        ["Ours, YOLO26n, threshold 0.10", f"{100 * f10['recall']:.0f} %", f"{f10['fp_per_ha']:.1f}",
         f"{100 * f10['recall_by_situation']['water']:.0f} %", f"{100 * f10['recall_by_situation']['swimming']:.0f} %",
         f"{100 * f10['recall_by_situation']['lying']:.0f} %", f"{vb_ft['ms_per_frame'] / 1000:.1f} s"],
        ["SeaDronesSee YOLOv8s, threshold 0.10", f"{100 * s10['recall']:.0f} %", f"{s10['fp_per_ha']:.0f}",
         f"{100 * s10['recall_by_situation']['water']:.0f} %", f"{100 * s10['recall_by_situation']['swimming']:.0f} %",
         f"{100 * s10['recall_by_situation']['lying']:.0f} %", f"{vb_sd['ms_per_frame'] / 1000:.1f} s"],
        ["SeaDronesSee YOLOv8s, threshold 0.40", f"{100 * s40['recall']:.0f} %", f"{s40['fp_per_ha']:.1f}",
         f"{100 * s40['recall_by_situation']['water']:.0f} %", f"{100 * s40['recall_by_situation']['swimming']:.0f} %",
         f"{100 * s40['recall_by_situation']['lying']:.0f} %", f"{vb_sd['ms_per_frame'] / 1000:.1f} s"],
    ], [52 * mm, 15 * mm, 24 * mm, 17 * mm, 18 * mm, 14 * mm, CONTENT_W - 140 * mm], bold_first=True))
    S.append(P("Team acceptance gate (rakshak-ml configs/eval.yaml): recall ≥ 90 % with ≤ 3 false alarms per hectare. "
               "Not met by any model yet. The test video uses real flood photos but pasted people photographed at "
               "an angle in cities, so treat these numbers as a comparison between models, not as field accuracy.",
               "small"))
    S.append(P("Training plan", "h2"))
    S += bullets([
        "In rakshak-ml <font name='Mono' size='8.5'>configs/train.yaml</font> set <font name='Mono' size='8.5'>degrees: 180</font>.",
        "Run <font name='Mono' size='8.5'>notebooks/train_colab.ipynb</font> on a GPU: it already selects VisDrone + "
        "HERIDAL + SeaDronesSee + KIOS; add SARD and TinyPerson zips from Drive.",
        "Add swimmer data (AFO, MOBDrone) and FloodNet frames as person-free negatives.",
        "Film and label 200+ frames of our own 40 m and 15 m flights (own_40m / own_15m), fine-tune from the public model.",
        "Re-score after every run on the flood video and with video_bench; export to Hailo and check ≥ 3 frames/s on the Pi.",
    ])
    S.append(PageBreak())

    # ---------------------------------------------------------------- 6. where we are
    c = sc["counts"]
    S.append(P("6  Where we are right now", "h1"))
    S.append(P(f"The task-allocation checklist in STATUS.md has {sc['total']} items. 'Validated' means passed in unit "
               "tests, the simulator or ArduPilot SITL; nothing has been validated on real hardware yet."))
    S += fig("/home/claude/report/fig/status.png")
    S.append(table([
        ["Area", "State"],
        ["Brain software (planning, swarm, delivery, safety, traffic)", "Code complete for submission; 188 tests; validated in sim and SITL"],
        ["On-drone agent and mission-day launch", "Validated in SITL with 3 autopilots; Pi hardware run pending"],
        ["Mission input, geofence, ground station", "Built; fence validated in SITL; ground station run with simulated drones only"],
        ["Perception pipeline (camera model, tiling, UDP link)", "Built and tested end to end with a video"],
        ["Detector model", "Pipeline ready, model not trained: 30 % recall on the flood test"],
        ["Hardware, calibration, radio", "Mostly outside this repo; fleet sheet and calculator ready, measured numbers missing"],
        ["Field tests", "Not started; the tools are ready (fieldtest/: camera, flight log, drop, geotag, radio range)"],
    ], [72 * mm, CONTENT_W - 72 * mm], bold_first=True))
    S.append(Spacer(1, 4))
    S.append(P(f"Counts: {c.get('Validated', 0)} validated, {c.get('Built, not field-tested', 0)} built but not "
               f"field-tested, {c.get('Partial / designed', 0)} partial or designed, {c.get('Not started', 0)} not started.",
               "small"))
    S.append(PageBreak())

    # ---------------------------------------------------------------- 7/8. remaining work
    S.append(P("7  Remaining work, by category", "h1"))
    S.append(P("Priority: <b>P0</b> before the code submission on 11 Dec · <b>P1</b> before field trials · "
               "<b>P2</b> before the competition."))

    def cat(title, rows):
        return KeepTogether([P(title, "h2"), table([["Task", "Priority", "Done when"]] + rows,
                                                   [86 * mm, 16 * mm, CONTENT_W - 102 * mm])])
    S.append(cat("A. Brain software", [
        ["Push the 10 Dec commit to main (drone agent, bay switch, lens model, video, mission_day.py)", "P0", "main matches this report, 172 tests green"],
        ["Run the brain per drone over protocol.py (today one process for all)", "P2", "3 processes, serial link, same score"],
    ]))
    S.append(cat("B. Detector / ML", [
        ["Full Colab training: VisDrone + HERIDAL + SeaDronesSee + KIOS (+ SARD, TinyPerson), degrees 180", "P1",
         "flood-test recall ≥ 60 % at ≤ 3 false alarms/ha"],
        ["Add swimmer data (AFO, MOBDrone) and flood negatives (FloodNet)", "P1", "swimming and in-water recall ≥ 70 %"],
        ["Film + label own 40 m and 15 m flights (200+ frames), fine-tune", "P1", "own held-out flight: recall ≥ 90 %"],
        ["Hailo export, Pi benchmark, thresholds.json from evaluation", "P1", "≥ 3 frames/s scout, thresholds checked in"],
    ]))
    S.append(cat("C. Hardware and integration", [
        ["Airframe, propulsion, battery; fill hardware/fleet.json with measured masses", "P1", "feasibility.py passes on real numbers"],
        ["Compass / accel / radio calibration; FC failsafe parameters (BATT_FS, FS_GCS)", "P1", "bench check on each drone"],
        ["Camera calibration (distortion, clock offset)", "P1", "checkerboard + spin test; calib.json passed to the agent (--calib)"],
        ["Radio link choice and range test (own local link only)", "P1", "link holds at field range, 3 drones + GCS"],
        ["Kit magazine with kit-left-bay microswitch (software done: agent --bay-pin)", "P1", "release verified by switch, 20/20 bench drops"],
    ]))
    S.append(cat("D. Field validation", [
        ["Geotag accuracy vs surveyed markers at 40 m", "P1", "95th percentile ≤ 5 m"],
        ["Drop accuracy with the real kit and wind", "P1", "most kits within 1 m"],
        ["Ground station with live camera previews over our radio", "P1", "one operator sees all drones and video"],
        ["Timed 5-minute setup rehearsal with mission_day.py; full 3-drone mission", "P2", "≤ 5 min setup, mission under 15 min"],
    ]))
    S.append(cat("E. Competition paperwork", [
        ["Compliance sheet against rulebook v2.2 (mass, comms, GCS, geofence)", "P2", "every rule mapped to evidence"],
        ["Final report and video from field data", "P2", "submitted"],
    ]))

    # ---------------------------------------------------------------- risks + reproduce
    S.append(P("8  Top risks", "h1"))
    S += bullets([
        "<b>Detector recall</b> (30 % today) caps the whole mission: the brain cannot deliver to people the camera "
        "never reports. Mitigation: section 5 training plan, starting now.",
        "<b>No measured hardware numbers.</b> Mass, thrust, endurance and drop drift are still estimates.",
        "<b>Delivery accuracy</b> depends on the 15 m visual fix; GPS alone (1-2 m) cannot reliably hit the 1 m ring.",
        "<b>Ground station</b> has only run with simulated drones; it must be shown with real video over our own link.",
        "<b>Centralised brain:</b> one process plans for all drones today; a per-drone split is planned but not needed "
        "for the code submission.",
    ])
    S.append(P("9  How to reproduce every number here", "h1"))
    S.append(Preformatted(
        "python3 -m unittest discover                  # 172 tests\n"
        "python3 evaluate.py --seeds 20                 # scoreboard (section 2)\n"
        "python3 tools/strategy_study.py \\\n"
        "    --from-log evidence/flight_log_sitl_2026-12-09/flight_log.json   # section 4\n"
        "python3 -m fieldtest.flight_log <drone logs>.BIN   # timings used in section 4\n"
        "python3 tools/camera_loop.py --weights selected.pt --people <test_frames>   # brain on live YOLO\n"
        "python3 tools/video_bench.py --video flood_test/flood_test_clean.mp4 \\\n"
        "    --labels flood_test/labels.json --weights selected.pt --rakshak-ml ../rakshak-ml\n"
        "git -C Rakshak worktree add ../before 0109e63 && (cd ../before && python3 evaluate.py --seeds 20)",
        ss["code"]))
    S.append(P("Sources: original repo github.com/kartikeyyyyyaa/Rakshak (commit 0109e63); rescue_brain STATUS.md and "
               "results/; rakshak-ml configs and notebooks; FloodNet (Rahnemoonfar et al., IEEE Access 2021); "
               "VisDrone2019-DET; HERIDAL; SeaDronesSee; pretrained weights github.com/asanaaa/People_detection and "
               "github.com/anhtngc/SeaDronesSee_Object_Detection (no licence: testing only).", "small"))
    doc.build(S)


if __name__ == "__main__":
    build("/home/claude/report/RakshakX_before_vs_after.pdf")
    print("built")
