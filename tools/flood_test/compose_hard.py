"""Flood test video 2: the same real flood scenes, new people placements, harder conditions.

`compose.py` made test video 1: 8 FloodNet scenes, 65 people, clean daylight at 40 m. This
script reuses its scenes, cut-outs and placement rules with a new random seed, and flies each scene
in a different condition that a real mission can meet:

    clean_34m   clean, flown low (34 m: people 18 % bigger than in training)
    haze        light haze / smoke: contrast down, grey veil
    rain        rain streaks, wet darkening, slight blur
    evening     low sun: dark, warm, noisy (high sensor gain)
    glare       sun glint sliding over the water
    blur        motion blur and vibration (fast flight, soft gimbal)
    clean_46m   clean, flown high (46 m: people 13 % smaller)
    dusk_rain   evening + rain, at 46 m (the worst case)

Output (same format as video 1, so tools/evaluate_video.py scores it unchanged):
    flood_test_hard.mp4      2304 x 1296, 30 fps
    labels.json              every frame's person boxes + the scene's condition and altitude
    scene_<id>_<cond>.jpg    one frame per scene

    python3 tools/flood_test/compose_hard.py /home/claude/flood2/out
"""
import json
import math
import os
import random
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compose as C  # noqa: E402

CONDITIONS = [  # (scene id, condition, altitude m)
    ("10169", "clean_34m", 34.0), ("6287", "haze", 40.0), ("6598", "rain", 40.0),
    ("6629", "evening", 40.0), ("6630", "glare", 40.0), ("6279", "blur", 40.0),
    ("10165", "clean_46m", 46.0), ("6333", "dusk_rain", 46.0),
]
W, H, FPS = C.CAM_W, C.CAM_H, C.FPS


def flight(SW, SH, rng, s_alt):
    """compose.flight with the footprint scaled for the altitude (s_alt = alt / 40)."""
    yA, yB = 0.28 * SH, 0.72 * SH
    k = 1.03 * s_alt
    mx = k * (W / 2 * math.cos(0.042) + H / 2 * math.sin(0.042)) + 8
    my = k * (H / 2 * math.cos(0.042) + W / 2 * math.sin(0.042)) + 8
    xL, xR = mx, SW - mx
    yA, yB = max(yA, my), min(yB, SH - my)
    v = C.SPEED_PX                             # 8 m/s over the ground whatever the height
    pts = []

    def leg(x0, y0, x1, y1, vv):
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / vv))
        for i in range(n):
            pts.append((x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n))
    leg(xL, yA, xR, yA, v)
    if yB - yA > 50:
        leg(xR, yA, xR, yB, v * 0.8)
        leg(xR, yB, xL, yB, v)
    ph1, ph2 = rng.uniform(0, 6), rng.uniform(0, 6)
    out = []
    for i, (x, y) in enumerate(pts):
        t = i / FPS
        yaw = math.radians(1.8 * math.sin(0.35 * t + ph1) + 0.6 * math.sin(1.3 * t + ph2))
        scale = s_alt * (1.0 + 0.03 * math.sin(0.25 * t + ph2))
        jx, jy = 2.0 * math.sin(2.1 * t + ph1), 2.0 * math.cos(1.7 * t + ph2)
        out.append((x + jx, y + jy, yaw, scale))
    return out


class Look:
    """Per-condition frame effects, uint8 + OpenCV (fast enough for 2304 x 1296)."""

    def __init__(self, cond, rng, nrng):
        self.cond, self.rng = cond, rng
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
        self.vign = np.clip(255 * (1 - 0.09 * r2), 0, 255).astype(np.uint8)
        self.vign = cv2.merge([self.vign] * 3)
        sig = 2.2 * (3.2 if "evening" in cond or "dusk" in cond else 1.0)
        self.noise = [np.clip(nrng.normal(0, sig, (H, W, 3)) + 128, 0, 255).astype(np.uint8) for _ in range(6)]
        self.rain = []
        if "rain" in cond:
            for _ in range(6):
                lay = np.zeros((H, W), np.uint8)
                for _ in range(1400):
                    x, y = rng.uniform(0, W), rng.uniform(0, H)
                    L = rng.uniform(18, 46)
                    cv2.line(lay, (int(x), int(y)), (int(x + 0.18 * L), int(y + L)), int(rng.uniform(35, 95)), 1,
                             cv2.LINE_AA)
                self.rain.append(cv2.GaussianBlur(lay, (3, 3), 0))
        self.glare_ph = rng.uniform(0, 6)

    def __call__(self, fr, i):
        c = self.cond
        if c == "haze":
            fr = cv2.addWeighted(fr, 0.62, np.full_like(fr, 196), 0.38, 0)
        if c in ("evening", "dusk_rain"):
            lut = np.clip(255 * (np.arange(256) / 255.0) ** 1.6 * 0.72, 0, 255).astype(np.uint8)
            fr = cv2.LUT(fr, lut)
            fr = cv2.multiply(fr, (1.10, 0.95, 0.80, 0))                  # RGB: warm = red up, blue down
        if c == "glare":
            gl = np.zeros((H // 4, W // 4), np.uint8)
            t = i / FPS
            cx = int(W / 8 + W / 8 * math.sin(0.25 * t + self.glare_ph))
            cy = int(H / 8 + H / 10 * math.cos(0.18 * t + self.glare_ph))
            cv2.ellipse(gl, (cx, cy), (W // 22, H // 26), 30, 0, 360, 125, -1)
            gl = cv2.GaussianBlur(gl, (0, 0), 14)
            gl = cv2.resize(gl, (W, H), interpolation=cv2.INTER_LINEAR)
            fr = cv2.add(fr, cv2.merge([gl, gl, gl]))
        if c in ("rain", "dusk_rain"):
            fr = cv2.GaussianBlur(fr, (3, 3), 0)
            fr = cv2.multiply(fr, (0.88, 0.88, 0.90, 0))
            r = self.rain[(i // 2) % len(self.rain)]
            fr = cv2.add(fr, cv2.merge([r, r, r]))
        if c == "blur":
            k = np.zeros((1, 11), np.float32)
            k[0, :] = 1.0 / 11
            ang = 10 * math.sin(i / 7.0)
            M = cv2.getRotationMatrix2D((5, 5), ang, 1.0)
            kk = np.zeros((11, 11), np.float32)
            kk[5, :] = 1
            kk = cv2.warpAffine(kk, M, (11, 11))
            kk /= max(kk.sum(), 1e-6)
            fr = cv2.filter2D(fr, -1, kk)
        fr = cv2.multiply(fr, self.vign, scale=1 / 255.0)
        n = self.noise[i % len(self.noise)]
        fr = cv2.add(cv2.subtract(fr, 128 - np.minimum(n, 128)), np.maximum(n, 128) - 128)
        return fr


def main(out_dir, seed=21):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    people = C.load_people()
    tmp = os.path.join(out_dir, "flood_test_hard.tmp.mp4")
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp],
                           stdin=subprocess.PIPE)
    labels, persons, fidx, scene_meta = [], [], 0, []
    for sid, cond, alt in CONDITIONS:
        spec = C.SCENES[sid]
        scene = Image.open(C.src_path(sid)).convert("RGB")
        placed = C.place(scene, people, rng, spec)
        pid0 = len(persons)
        for k, p in enumerate(placed):
            p.update(id=f"H{pid0 + k + 1:02d}", scene=sid, condition=cond)
            persons.append(p)
        src = np.asarray(scene)
        s_alt = alt / 40.0
        fl = flight(scene.width, scene.height, rng, s_alt)
        look = Look(cond, rng, nrng)
        f0 = fidx
        for k, (cx, cy, yaw, s) in enumerate(fl):
            coeffs, to_frame = C.affine(cx, cy, yaw, s)
            M = np.array([coeffs[0:3], coeffs[3:6]], np.float32)
            fr = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            fr = look(fr, k)
            if k == len(fl) // 3:
                Image.fromarray(fr).resize((1152, 648)).save(
                    os.path.join(out_dir, f"scene_{sid}_{cond}.jpg"), quality=86)
            enc.stdin.write(fr.tobytes())
            boxes = []
            for p in placed:
                x0, y0, x1, y1 = p["box"]
                cs = [to_frame(x, y) for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
                us, vs = [c[0] for c in cs], [c[1] for c in cs]
                bx = [min(us), min(vs), max(us), max(vs)]
                area = (bx[2] - bx[0]) * (bx[3] - bx[1])
                ix = max(0, min(bx[2], W) - max(bx[0], 0)) * max(0, min(bx[3], H) - max(bx[1], 0))
                if area > 0 and ix / area >= 0.5:
                    boxes.append([round(max(bx[0], 0), 1), round(max(bx[1], 0), 1),
                                  round(min(bx[2], W), 1), round(min(bx[3], H), 1), p["id"], p["cat"]])
            ign = []
            for ix0, iy0, ix1, iy1 in spec["ignore"]:
                cs = [to_frame(x * scene.width, y * scene.height)
                      for x, y in ((ix0, iy0), (ix1, iy0), (ix0, iy1), (ix1, iy1))]
                us, vs = [c[0] for c in cs], [c[1] for c in cs]
                if max(us) > 0 and min(us) < W and max(vs) > 0 and min(vs) < H:
                    ign.append([round(min(us), 1), round(min(vs), 1), round(max(us), 1), round(max(vs), 1)])
            labels.append(dict(frame=fidx, t=round(fidx / FPS, 3), scene=sid, condition=cond,
                               altitude_m=alt, boxes=boxes, ignore=ign))
            fidx += 1
        scene_meta.append(dict(scene=sid, condition=cond, altitude_m=alt, first_frame=f0,
                               last_frame=fidx - 1, people=len(placed)))
        print(f"scene {sid} {cond} {alt:.0f} m: {len(placed)} people, {len(fl)} frames", flush=True)
    enc.stdin.close()
    if enc.wait() == 0:
        os.replace(tmp, os.path.join(out_dir, "flood_test_hard.mp4"))
    json.dump(dict(fps=FPS, width=W, height=H, gsd_cm=2.25, altitude_m="per scene", scenes=scene_meta,
                   persons=persons, frames=labels, seed=seed,
                   sources=dict(backgrounds="FloodNet (Rahnemoonfar et al., IEEE Access 2021), DJI Mavic Pro, "
                                            "Hurricane Harvey",
                                people="segmented cut-outs from held-out VisDrone2019-DET-val test frames",
                                conditions="synthetic: haze, rain, evening, glare, motion blur, 34 / 46 m")),
              open(os.path.join(out_dir, "labels.json"), "w"))
    print("frames", fidx, "people", len(persons))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/flood2/out")
