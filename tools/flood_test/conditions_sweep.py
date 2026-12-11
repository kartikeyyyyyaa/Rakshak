"""Same frames, every condition: a controlled weather / light test from test video 1.

compose_hard.py flies each scene in one condition, so scene and condition are mixed up. This
takes every `--every`-th frame of test video 1 (flood_test_clean.mp4 + labels.json) and writes it
once per condition (clean, haze, rain, evening, glare, blur, dusk) with the same person boxes,
so any change in recall is the condition alone.

    python3 tools/flood_test/conditions_sweep.py --video flood_test_clean.mp4 --labels labels.json \
        --out /home/claude/flood2/sweep --every 8
    python3 tools/flood_test/evaluate_video.py --video .../conditions_sweep.mp4 \
        --labels .../labels.json --weights selected.pt --name ours --step 1 --out .../eval
"""
import argparse
import json
import os
import random
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compose_hard as CH  # noqa: E402

CONDS = ["clean", "haze", "rain", "evening", "glare", "blur", "dusk_rain"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L = json.load(open(a.labels))
    W, H = L["width"], L["height"]
    keep = [f for f in L["frames"] if f["frame"] % a.every == 0 and f["boxes"]]
    want = {f["frame"] for f in keep}
    cap = cv2.VideoCapture(a.video)
    frames, i = {}, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            frames[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        i += 1
    rng, nrng = random.Random(3), np.random.default_rng(3)
    tmp = os.path.join(a.out, "conditions_sweep.tmp.mp4")
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "21", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    out, n = [], 0
    for cond in CONDS:
        look = CH.Look(cond, rng, nrng) if cond != "clean" else None
        for k, f in enumerate(keep):
            fr = frames[f["frame"]]
            if look is not None:
                fr = look(fr, k)
            enc.stdin.write(np.ascontiguousarray(fr).tobytes())
            out.append(dict(f, frame=n, t=round(n / 30, 3), condition=cond, source_frame=f["frame"]))
            n += 1
        print(cond, len(keep), "frames", flush=True)
    enc.stdin.close()
    if enc.wait() == 0:
        os.replace(tmp, os.path.join(a.out, "conditions_sweep.mp4"))
    json.dump(dict(L, frames=out, conditions=CONDS, every=a.every), open(os.path.join(a.out, "labels.json"), "w"))


if __name__ == "__main__":
    main()
