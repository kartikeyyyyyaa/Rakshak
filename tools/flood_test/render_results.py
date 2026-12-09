"""Annotated results film for the flood test: intro, detector-in-action, scorecard."""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "/home/claude/video")
sys.path.insert(0, "/home/claude/flood")
import engine as E  # noqa: E402
from engine import W, H, PANEL, LINE, INK, INK2, INK3, ACC, OK, WARN, BAD  # noqa: E402
from evaluate_video import match, frames  # noqa: E402

OUT = "/home/claude/flood/out"
FRAME_HA = (2304 * 0.0225) * (1296 * 0.0225) / 10000      # ground covered by one frame at 40 m
SIT = {"dry": "standing, dry ground", "roof": "on a roof", "lying": "lying down", "water": "waist-deep in water",
       "swimming": "only head above water", "occluded": "half under trees"}


def scene_intro(path, L):
    prev = [os.path.join(OUT, f"scene_{s['scene']}_preview.jpg") for s in L["scenes"]]
    thumbs = [Image.open(p).resize((400, 300)) for p in prev]
    cats = {}
    for p in L["persons"]:
        cats[p["cat"]] = cats.get(p["cat"], 0) + 1

    def draw(t):
        img, d = E.new_frame()
        E.header(d, t, "Flood test video", "Real flood photos, real people, our camera's view")
        for i, th in enumerate(thumbs):
            a = E.appear(t, 0.3 + 0.12 * i, 0.4)
            if a > 0:
                x, y = 96 + (i % 4) * 420, 200 + (i // 4) * 320
                img.paste(Image.blend(Image.new("RGB", th.size, E.BG), th, min(1, a)), (x, y))
        a = E.appear(t, 1.6, 0.6)
        lines = [
            "Ground: 8 real drone photos of the Hurricane Harvey floods (FloodNet, DJI Mavic Pro, about 2 cm per pixel).",
            f"People: {len(L['persons'])} real people cut out of VisDrone frames our model never trained on, placed at our 40 m scale:",
            "   " + " · ".join(f"{n} {SIT[c]}" for c, n in sorted(cats.items(), key=lambda kv: -kv[1])),
            "Camera: 2304 x 1296 at 8 m/s, yaw wobble, height breathing, sensor noise, then H.264 - the model sees decoded video.",
        ]
        for i, s in enumerate(lines):
            E.text(d, (96, 856 + i * 38), s, 22 if i != 2 else 20, "Regular", INK if i != 2 else INK2, a)
        E.footer(d)
        return img
    E.render_scene(path, 9.0, draw)


def scene_live(path, L, recs, name, thr, speed_frames=6, max_s=75.0):
    """Every evaluated frame, held for `speed_frames` video frames (= real time at 30 fps for step 6)."""
    byk = {r["frame"]: r for r in recs}
    keys = sorted(byk)
    # keep real time but cap length: take a contiguous slice of every scene
    per_scene = {}
    for k in keys:
        per_scene.setdefault(byk[k]["scene"], []).append(k)
    budget = int(max_s * 30 / speed_frames / max(1, len(per_scene)))
    chosen = set()
    for s, ks in per_scene.items():
        mid = len(ks) // 2
        chosen.update(ks[max(0, mid - budget // 2): max(0, mid - budget // 2) + budget])
    tmp = path[:-4] + ".tmp.mp4"
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt",
                            "yuv420p", tmp], stdin=subprocess.PIPE)
    tot_tp = tot_gt = tot_fp = 0
    sc = min(W / L["width"], (H - 116) / L["height"])
    fw, fh = int(L["width"] * sc), int(L["height"] * sc)
    x0 = (W - fw) // 2
    y0 = 84
    for k, fr in frames(os.path.join(OUT, "flood_test_clean.mp4"), L["width"], L["height"], 6):
        if k not in chosen:
            continue
        r = byk[k]
        used, fp, pairs = match(r["pred"], r["gt"], r["ignore"], thr)
        tot_tp += len(used)
        tot_gt += len(r["gt"])
        tot_fp += fp
        img = Image.new("RGB", (W, H), E.BG)
        img.paste(Image.fromarray(fr).resize((fw, fh), Image.BILINEAR), (x0, y0))
        d = ImageDraw.Draw(img)
        matched_pred = set(pairs)
        for j, g in enumerate(r["gt"]):
            bx = [g[0] * sc + x0 - 6, g[1] * sc + y0 - 6, g[2] * sc + x0 + 6, g[3] * sc + y0 + 6]
            col = OK if j in used else WARN
            d.rectangle(bx, outline=col, width=3)
            lab = ("found " if j in used else "MISSED ") + SIT[g[5]]
            E.text(d, (bx[0], bx[1] - 20), lab, 15, "SemiBold", col)
        for i, p in enumerate(r["pred"]):
            if p[4] < thr or i in matched_pred:
                continue
            cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
            if any(g[0] <= cx <= g[2] and g[1] <= cy <= g[3] for g in r["ignore"]):
                continue
            bx = [p[0] * sc + x0 - 4, p[1] * sc + y0 - 4, p[2] * sc + x0 + 4, p[3] * sc + y0 + 4]
            d.rectangle(bx, outline=BAD, width=3)
            E.text(d, (bx[0], bx[3] + 2), f"false alarm {p[4]:.2f}", 14, "SemiBold", BAD)
        d.rectangle([0, 0, W, y0 - 1], fill=E.BG)
        d.rectangle([0, y0 + fh, W, H], fill=E.BG)
        E.text(d, (40, 18), f"FLOOD TEST · {name} · threshold {thr:.2f} · real time (detector at 5 frames/s)", 20, "SemiBold", ACC)
        E.text(d, (40, 50), f"scene {r['scene']} · frame {k}", 20, "Regular", INK2)
        rec = tot_tp / max(1, tot_gt)
        E.text(d, (W - 40, 18), f"found {tot_tp}/{tot_gt} person-frames ({100 * rec:.0f} %) · false alarms {tot_fp}",
               22, "Bold", INK, anchor="ra")
        E.text(d, (40, H - 28), "green = person found · yellow = person missed · red = false alarm", 18, "Regular", INK2)
        buf = np.asarray(img, np.uint8).tobytes()
        for _ in range(speed_frames):
            enc.stdin.write(buf)
    enc.stdin.close()
    enc.wait()
    os.replace(tmp, path)


def scene_scores(path, ms):
    a_, b_ = ms["stock"], ms["finetuned"]
    def draw(t):
        img, d = E.new_frame()
        E.header(d, t, "Flood test result", "How well does each model find people?")
        rows = [("Average precision (AP)", "ap", None)]
        thr = "0.10"
        c = E.appear(t, 0.4, 0.6)
        # headline table
        hdr = ["", "Stock YOLO26n (COCO)", "Fine-tuned YOLO26n (4 CPU epochs)"]
        xs = [96, 820, 1320]
        for i, h in enumerate(hdr):
            E.text(d, (xs[i], 210), h, 22, "Bold", INK2, c)
        def row(y, label, va, vb, fmt, good_high=True):
            E.text(d, (xs[0], y), label, 24, "SemiBold", INK, c)
            better_b = (vb > va) if good_high else (vb < va)
            E.text(d, (xs[1], y), fmt(va), 28, "Bold", INK if better_b else OK, c)
            E.text(d, (xs[2], y), fmt(vb), 28, "Bold", OK if better_b else INK, c)
        pc = lambda v: f"{100 * v:.0f} %"  # noqa: E731
        A, B = a_["thresholds"][thr], b_["thresholds"][thr]
        A2, B2 = a_["thresholds"]["0.25"], b_["thresholds"]["0.25"]
        row(260, "Average precision (all thresholds)", a_["ap"], b_["ap"], lambda v: f"{v:.2f}")
        row(316, "Recall per frame, scout threshold 0.10", A["recall"], B["recall"], pc)
        row(372, "Precision, scout threshold 0.10", A["precision"], B["precision"], pc)
        row(428, "False alarms per frame (0.10)", A["fp_per_frame"], B["fp_per_frame"], lambda v: f"{v:.2f}", good_high=False)
        row(484, "People seen at least 3 times (brain needs 3)", A["people_found_3plus"], B["people_found_3plus"], pc)
        row(540, "Recall per frame at 0.25", A2["recall"], B2["recall"], pc)
        c2 = E.appear(t, 1.6, 0.6)
        E.text(d, (96, 616), "Recall by situation (fine-tuned, threshold 0.10)", 24, "Bold", INK, c2)
        sits = B["recall_by_situation"]
        n = B["gt_by_situation"]
        for i, (k, v) in enumerate(sorted(sits.items(), key=lambda kv: -kv[1])):
            x = 96 + (i % 3) * 580
            y = 664 + (i // 3) * 110
            E.rrect(d, (x, y, x + 550, y + 96), 12, fill=PANEL, outline=LINE, alpha=c2)
            col = OK if v >= 0.7 else (WARN if v >= 0.4 else BAD)
            E.text(d, (x + 24, y + 14), f"{100 * v:.0f} %", 40, "Bold", col, c2)
            E.text(d, (x + 160, y + 20), SIT[k], 22, "SemiBold", INK, c2)
            E.text(d, (x + 160, y + 54), f"stock {100 * A['recall_by_situation'].get(k, 0):.0f} % · {n[k]} person-frames",
                   18, "Regular", INK2, c2)
        c3 = E.appear(t, 3.0, 0.6)
        fpha = B["fp_per_frame"] / FRAME_HA
        E.text(d, (96, 916), f"Team acceptance gate (rakshak-ml configs/eval.yaml): recall >= 90 % with <= 3 false alarms per ha.", 22, "SemiBold", INK, c3)
        E.text(d, (96, 952), f"Fine-tuned model today: {100 * B['recall']:.0f} % recall at {fpha:.1f} false alarms per ha - not ready yet. "
               f"The fix list is in the report.", 22, "SemiBold", BAD, c3)
        E.footer(d)
        return img
    E.render_scene(path, 14.0, draw)


if __name__ == "__main__":
    L = json.load(open(os.path.join(OUT, "labels.json")))
    ev = os.path.join(OUT, "eval")
    ms = {n: json.load(open(os.path.join(ev, f"metrics_{n}.json"))) for n in ("stock", "finetuned")}
    recs = json.load(open(os.path.join(ev, "preds_finetuned.json")))
    P = lambda n: os.path.join(OUT, n)  # noqa: E731
    if not os.path.exists(P("r1_intro.mp4")):
        scene_intro(P("r1_intro.mp4"), L)
    scene_live(P("r2_live.mp4"), L, recs, "fine-tuned YOLO26n", 0.10)
    scene_scores(P("r3_scores.mp4"), ms)
    with open(P("list.txt"), "w") as f:
        for n in ("r1_intro.mp4", "r2_live.mp4", "r3_scores.mp4"):
            f.write(f"file '{P(n)}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", P("list.txt"), "-c", "copy",
                    "-movflags", "+faststart", P("flood_test_results.mp4")], check=True)
    print("done")
