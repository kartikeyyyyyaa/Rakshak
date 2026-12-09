"""Assemble 'RakshakX simulation & video-test' film."""
import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, "/home/claude/video")
from PIL import Image  # noqa: E402

import engine as E  # noqa: E402
from engine import W, H, PANEL, PANEL2, LINE, INK, INK2, INK3, ACC, OK, WARN, BAD, FOUND  # noqa: E402

OUT = "/home/claude/video/out_sim"
DEMO = "/home/claude/ext/rakshak-ml/demo/before_after"


def s1_title(path, cam_summary):
    def draw(t):
        img, d = E.new_frame()
        a = E.appear(t, 0.2, 0.8)
        E.text(d, (96, 300), "RAKSHAKX · NIDAR RESCUESWARM", 26, "SemiBold", ACC, a)
        E.text(d, (96, 346), "Testing the drone brain on video", 78, "Bold", INK, a, display=True)
        b = E.appear(t, 1.0, 0.8)
        items = [
            ("1", "Strategy race", "six ways to split 3 drones into scouts and delivery drones, same flood zone"),
            ("2", "Which is fastest", "Monte Carlo over 30 random layouts, NIDAR 10 ha and the team's 1 ha plan"),
            ("3", "Camera in the loop", "the brain flying on live YOLO detections from rendered camera frames"),
            ("4", "Detector on real drone footage", "stock vs fine-tuned YOLO26n on held-out VisDrone frames"),
            ("5", "How to test your own flight video", "the four commands"),
        ]
        for i, (n, h, s) in enumerate(items):
            y = 500 + i * 70
            c = E.appear(t, 1.0 + 0.25 * i, 0.5)
            E.text(d, (96, y), n, 30, "Bold", ACC, c)
            E.text(d, (150, y), h, 30, "Bold", INK, c)
            E.text(d, (150 + E.text_w(h, 30, "Bold") + 24, y + 6), s, 22, "Regular", INK2, c)
        E.footer(d)
        return img
    E.render_scene(path, 7.0, draw)


def s4_intro_camloop(path, run):
    m = run["metrics"]
    def draw(t):
        img, d = E.new_frame()
        E.header(d, t, "Part 3 · camera in the loop", "The brain flying on a real detector, not on ground truth")
        a = E.appear(t, 0.5, 0.8)
        lines = [
            ("Each drone renders the frame its camera would take", "2304 x 1296 px, 66° lens, 40 m → 2.26 cm per pixel, every 0.67 s"),
            ("YOLO26n (fine-tuned) runs on that frame", "every box becomes a geotag with an error ellipse, fed to the same fusion + auction"),
            ("At 15 m the confirm look is another YOLO pass", "two scales (1280 and 864 px); no person → second look → rejected, kit kept"),
            ("The ground is generated; the people are real photos", "cut from held-out VisDrone frames the model never trained on, pasted at true scale"),
        ]
        for i, (h, s) in enumerate(lines):
            c = E.appear(t, 0.6 + 0.4 * i, 0.5)
            y = 250 + i * 110
            E.rrect(d, (96, y, W - 96, y + 92), 14, fill=PANEL, outline=LINE, alpha=c)
            E.text(d, (130, y + 16), h, 30, "Bold", INK, c)
            E.text(d, (130, y + 56), s, 21, "Regular", INK2, c)
        c = E.appear(t, 2.6, 0.6)
        E.text(d, (96, 730), "What it checks: camera → detector → geotag → fusion → confirm → drop, end to end and live.", 26, "SemiBold", OK, c)
        E.text(d, (96, 774), "What it cannot check: true field accuracy. That needs your own labelled flight video (part 5).", 26, "SemiBold", WARN, c)
        E.footer(d)
        return img
    E.render_scene(path, 8.0, draw)


def s5_camloop_result(path, run):
    m = run["metrics"]
    import math
    truth = run["truth"]
    tp = fp = 0
    seen = set()
    for f in run["frames"]:
        for x, y, c in f["dets"]:
            near = [s["id"] for s in truth if math.hypot(s["x"] - x, s["y"] - y) < 2.5]
            if near:
                tp += 1
                seen.add(near[0])
            else:
                fp += 1
    conf_ok = sum(1 for c in run["confirms"] if c["present"])
    stats = [
        (f"{m['rescued']}/{m['total']}", "people with a kit on target", OK if m["rescued"] >= 8 else WARN),
        (f"{len(seen)}/{len(truth)}", "people the 40 m camera ever saw", INK),
        (f"{run['detector']['frames']}", f"YOLO passes ({run['detector']['mean_s']:.2f} s each on this CPU)", INK),
        (f"{fp}", "false boxes at 40 m - none cost a kit" if m["kits_used"] == m["rescued"] else "false boxes at 40 m", INK),
        (f"{m['time']:.0f} s", "until every drone was back on the pad", INK),
        (f"{m.get('kit_error_mean') or 0:.2f} m", "mean kit-to-person distance", INK),
    ]
    def draw(t):
        img, d = E.new_frame()
        E.header(d, t, "Part 3 · result", "What the live detector run produced")
        for i, (v, s, col) in enumerate(stats):
            c = E.appear(t, 0.4 + 0.2 * i, 0.5)
            x = 96 + (i % 3) * 580
            y = 240 + (i // 3) * 190
            E.rrect(d, (x, y, x + 550, y + 160), 16, fill=PANEL, outline=LINE, alpha=c)
            E.text(d, (x + 30, y + 22), v, 60, "Bold", col, c, display=True)
            E.text(d, (x + 30, y + 112), s, 21, "Regular", INK2, c)
        c = E.appear(t, 2.0, 0.6)
        never = len(truth) - len(seen)
        lost = len(seen) - m["rescued"]
        E.text(d, (96, 650), f"Where the {len(truth) - m['rescued']} missing kits went:", 28, "SemiBold", WARN, c)
        E.text(d, (96, 700), f"· {never} people were never detected from 40 m: the brain cannot deliver to someone the camera never reports.",
               22, "Regular", INK2, c)
        if lost:
            E.text(d, (96, 736), f"· {lost} person was seen from 40 m but missed on all three 15 m confirm looks, so the brain kept the kit"
                   if lost == 1 else f"· {lost} people were seen from 40 m but missed on all 15 m confirm looks, so the brain kept the kits",
                   22, "Regular", INK2, c)
            E.text(d, (112, 768), "(the safe choice: a kit is never spent without a confirmed person).", 22, "Regular", INK2, c)
        E.text(d, (96, 830), "Both are detector limits of this 4-epoch CPU model, not brain limits. To fix: the full Colab run, our own 40 m flights,",
               22, "SemiBold", INK, c)
        E.text(d, (96, 864), "and our own 15 m confirm-stage frames (the own_15m slot in rakshak-ml's dataset recipe is still empty).", 22, "SemiBold", INK, c)
        E.footer(d)
        return img
    E.render_scene(path, 9.0, draw)


def s6_detector(path):
    frames = sorted(glob.glob(os.path.join(DEMO, "frames", "*.jpg")))[:24]
    summ = json.load(open(os.path.join(DEMO, "summary.json"))) if os.path.exists(os.path.join(DEMO, "summary.json")) else None
    ims = []
    for f in frames:
        im = Image.open(f).convert("RGB")
        sc = W / im.width
        ims.append(im.resize((W, int(im.height * sc)), Image.LANCZOS))
    per = 0.75
    intro = 4.0
    dur = intro + per * len(ims) + 7.0

    def draw(t):
        img, d = E.new_frame()
        if t < intro:
            E.header(d, t, "Part 4 · detector on real drone footage", "Stock YOLO26n vs our fine-tuned YOLO26n")
            c = E.appear(t, 0.6, 0.6)
            E.text(d, (96, 260), "64 held-out VisDrone frames, 1,236 labelled people, never seen in training.", 30, "SemiBold", INK, c)
            E.text(d, (96, 310), "Green box = person found · yellow = person missed · red = false alarm.", 26, "Regular", INK2, c)
            E.text(d, (96, 352), "Left half of each frame: stock COCO model. Right half: after 4 CPU epochs on 25 % of VisDrone.", 26, "Regular", INK2, c)
            E.text(d, (96, 430), "Honest caveat: these frames are urban and oblique, not a flood field from straight above.", 24, "Regular", WARN, c)
            E.footer(d)
            return img
        k = int((t - intro) / per)
        if k < len(ims):
            im = ims[k]
            img.paste(im, (0, (H - im.height) // 2 + 40))
            E.text(d, (40, 30), "PART 4 · REAL DRONE FOOTAGE · STOCK (LEFT) vs FINE-TUNED (RIGHT)", 22, "SemiBold", ACC)
            E.text(d, (W - 40, 30), f"frame {k + 1}/{len(ims)}", 22, "SemiBold", INK2, anchor="ra")
            return img
        tt = t - intro - per * len(ims)
        E.header(d, tt, "Part 4 · result", "Same 64 frames, same threshold (0.25)")
        rows = [("YOLO26n stock (COCO)", 305, 45, INK2), ("YOLO26n fine-tuned, 4 CPU epochs", 510, 55, OK)]
        for i, (name, found, fa, col) in enumerate(rows):
            c = E.appear(tt, 0.4 + 0.4 * i, 0.6)
            y = 260 + i * 150
            E.text(d, (96, y), name, 30, "Bold", INK, c)
            L = 1100 * found / 1236 * E.ease(min(1, max(0, c)))
            E.rrect(d, (96, y + 50, 96 + L, y + 100), 10, fill=col, alpha=c)
            E.text(d, (110 + L, y + 58), f"{found}/1236 people found ({100 * found / 1236:.1f} %) · {fa} false alarms", 26, "SemiBold", INK, c)
        c = E.appear(tt, 1.6, 0.6)
        E.text(d, (96, 600), "+67 % more people found for 10 more false alarms, from a 17-minute CPU run.", 30, "SemiBold", OK, c)
        E.text(d, (96, 648), "The full Colab run (GPU, all data, more epochs) and our own 40 m flights are what move this toward the mission target.", 24, "Regular", INK2, c)
        E.footer(d)
        return img
    E.render_scene(path, dur, draw)


def s7_howto(path):
    blocks = [
        ("1  See what the model sees on your own flight video (no labels needed)",
         "python -m rakshak_ml.demo --weights selected.pt --source flight.mp4 --height 40 --out demo/flight",
         "annotated demo.mp4 + stills: boxes and confidence on every frame"),
        ("2  Put a number on it: label ~100 frames, then evaluate",
         "python -m rakshak_ml.evaluate --weights selected.pt --frames data/built/test_frames --out eval/",
         "recall by size and pose, false alarms per ha, the thresholds.json the brain loads"),
        ("3  Fly the brain on that detector (camera in the loop)",
         "python3 tools/camera_loop.py --weights selected.pt --people <labelled frames> --out results/camera_loop",
         "mission score with the real model in charge of finding people"),
        ("4  Re-check the drone split for your field",
         "python3 tools/strategy_study.py --seeds 30 --size 100",
         "S1-S6 race over 30 random layouts; --size 316 for the NIDAR 10 ha"),
    ]

    def draw(t):
        img, d = E.new_frame()
        E.header(d, t, "Part 5 · how to test on video", "Four commands, from raw video to mission score")
        for i, (h, cmd, s) in enumerate(blocks):
            c = E.appear(t, 0.5 + 0.5 * i, 0.5)
            y = 210 + i * 190
            E.rrect(d, (96, y, W - 96, y + 172), 16, fill=PANEL, outline=LINE, alpha=c)
            E.text(d, (126, y + 18), h, 28, "Bold", INK, c)
            E.rrect(d, (126, y + 64, W - 126, y + 112), 8, fill=(8, 10, 14), alpha=c)
            E.text(d, (146, y + 74), cmd, 22, "Regular", OK, c, f=E.mono(22))
            E.text(d, (126, y + 126), s, 21, "Regular", INK2, c)
        E.footer(d)
        return img
    E.render_scene(path, 12.0, draw)


def concat(parts, out):
    lst = os.path.join(OUT, "list.txt")
    with open(lst, "w") as f:
        for p in parts:
            f.write(f"file '{p}'\n")
    tmp = out[:-4] + ".tmp.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c", "copy", "-movflags", "+faststart", tmp], check=True)
    os.replace(tmp, out)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    run = json.load(open("/home/claude/rakshak_upstream/results/camera_loop/run.json"))
    P = lambda n: os.path.join(OUT, n)  # noqa: E731
    if which in ("scenes", "all"):
        s1_title(P("s1_title.mp4"), None)
        s4_intro_camloop(P("s4_camintro.mp4"), run)
        s5_camloop_result(P("s6_camresult.mp4"), run)
        s6_detector(P("s7_detector.mp4"))
        s7_howto(P("s8_howto.mp4"))
    if which in ("concat", "all"):
        concat([P(n) for n in ["s1_title.mp4", "s2_race.mp4", "s3_results.mp4", "s4_camintro.mp4",
                               "s5_camloop.mp4", "s6_camresult.mp4", "s7_detector.mp4", "s8_howto.mp4"]],
               P("RakshakX_simulation_video_test.mp4"))
