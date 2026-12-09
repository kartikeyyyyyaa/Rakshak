"""Flood test video: real FloodNet drone photos + real people, flown like our scout at 40 m.

Backgrounds: FloodNet (Rahnemoonfar et al. 2021), DJI Mavic Pro nadir photos after Hurricane Harvey,
4000 x 3000 px at roughly 2 cm/px -- close to our 2.25 cm/px at 40 m, so they are used at native scale.
People: segmented cut-outs from held-out VisDrone test frames (never used to train our model),
already at 2.25 cm/px. Placed by hand-picked zones per scene in five situations:
  dry       standing on ground / road, with a shadow
  roof      on a roof, with a shadow
  water     waist-to-chest deep in flood water: only the upper body shows, ripple ring
  swimming  only head and shoulders above water
  occluded  at a tree line, 30-60 % hidden under canopy pixels of the same photo
  lying     lying on the ground (rotated 60-120 deg)
Camera: 2304 x 1296, two passes per scene at 8 m/s, slow yaw wobble and height breathing, sensor
noise, vignette, exposure drift, then H.264 -- the detector is scored on DECODED frames.
"""
import glob
import json
import math
import os
import random
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

SRC = "/home/claude/chen-yu-zheng/fn"
CUT = "/home/claude/flood/cutouts"
CAM_W, CAM_H, FPS = 2304, 1296, 30
SPEED_PX = 8.0 / 0.0225 / FPS          # 8 m/s at 2.25 cm/px, per frame
SHADOW = (-0.45, -0.89)                # sun from lower right in these photos (tree / pole shadows)

# zones in fractions of the photo: (category, x0, y0, x1, y1); ignore = real dark objects we did not label
SCENES = {
    "10169": dict(zones=[("roof", .48, .10, .61, .24), ("roof", .71, .09, .90, .12), ("dry", .64, .22, .94, .36),
                         ("dry", .06, .46, .94, .62), ("water", .06, .75, .94, .91), ("lying", .10, .46, .90, .60)],
                  n=9, ignore=[]),
    "6287": dict(zones=[("water", .006, .10, .05, .90), ("swimming", .006, .10, .05, .90), ("dry", .60, .10, .76, .25),
                        ("dry", .62, .62, .95, .90), ("occluded", .46, .50, .50, .88), ("lying", .62, .62, .95, .88)],
                 n=8, ignore=[]),
    "6598": dict(zones=[("dry", .04, .10, .38, .58), ("dry", .41, .10, .58, .50), ("water", .63, .10, .96, .90),
                        ("swimming", .63, .55, .96, .90), ("lying", .05, .10, .35, .55)],
                 n=8, ignore=[(.68, .45, .75, .55)]),
    "6629": dict(zones=[("water", .01, .10, .28, .55), ("water", .28, .62, .62, .90), ("swimming", .02, .10, .25, .50),
                        ("occluded", .30, .22, .34, .55), ("occluded", .62, .62, .68, .80)],
                 n=8, ignore=[]),
    "6630": dict(zones=[("dry", .02, .10, .14, .24), ("dry", .03, .26, .22, .44), ("water", .30, .12, .74, .58),
                        ("water", .06, .62, .33, .90), ("swimming", .35, .15, .70, .55), ("occluded", .70, .55, .76, .68)],
                 n=8, ignore=[]),
    "6279": dict(zones=[("water", .01, .10, .07, .90), ("water", .13, .10, .24, .33), ("roof", .68, .86, .82, .92),
                        ("dry", .42, .08, .74, .28), ("occluded", .18, .40, .24, .60), ("lying", .42, .08, .74, .28)],
                 n=8, ignore=[]),
    "10165": dict(zones=[("dry", .03, .10, .18, .90), ("water", .42, .10, .96, .90), ("swimming", .45, .15, .95, .88),
                         ("lying", .04, .10, .17, .90)],
                  n=8, ignore=[(.32, .52, .39, .62)]),
    "6333": dict(zones=[("dry", .12, .10, .20, .90), ("dry", .28, .10, .33, .42), ("dry", .46, .60, .96, .70),
                        ("dry", .36, .10, .96, .48), ("water", .62, .10, .96, .17), ("lying", .36, .52, .96, .58)],
                 n=8, ignore=[]),
}


def src_path(i):
    return glob.glob(f"{SRC}/*/Images/*/{i}.JPG")[0]


def load_people():
    meta = json.load(open(os.path.join(CUT, "meta.json")))
    return [Image.open(os.path.join(CUT, m["file"])).convert("RGBA") for m in meta]


def harmonise(p, bg_patch, strength=0.55):
    """Pull the cut-out's brightness and colour cast part-way toward the local background."""
    a = np.asarray(p, np.float32)
    rgb, al = a[..., :3], a[..., 3:] / 255
    w = al[..., 0] > 0.5
    if w.sum() < 5:
        return p
    bg = np.asarray(bg_patch.convert("RGB"), np.float32).reshape(-1, 3)
    pm = rgb[w].mean(0)
    gain = np.clip((bg.mean() / max(pm.mean(), 1)) ** 0.35, 0.8, 1.25)
    cast = (bg.mean(0) / max(bg.mean(), 1)) / (pm / max(pm.mean(), 1))
    cast = 1 + strength * 0.35 * (np.clip(cast, 0.7, 1.4) - 1)
    rgb = np.clip(rgb * gain * cast, 0, 255)
    return Image.fromarray(np.concatenate([rgb, al * 255], -1).astype(np.uint8), "RGBA")


def nrng_leaf(rng, h, w):
    return (np.array([[rng.random() for _ in range(w)] for _ in range(h)]) * 255).astype(np.uint8)


def find_canopy(scene, tree, px, py, pw, ph):
    """Nearest patch of the same photo that really is tree canopy (used to hide part of a person)."""
    W, H = scene.size
    for rad in (2, 3, 4, 5, 6, 8):
        for ang in range(0, 360, 30):
            qx = int(px + math.cos(math.radians(ang)) * rad * max(pw, ph))
            qy = int(py + math.sin(math.radians(ang)) * rad * max(pw, ph))
            if 0 <= qx < W - pw and 0 <= qy < H - ph:
                t = tree[qy // 8: (qy + ph) // 8 + 1, qx // 8: (qx + pw) // 8 + 1]
                if t.size and t.mean() > 0.8:
                    return scene.crop((qx, qy, qx + pw, qy + ph))
    return None


def place(scene, people, rng, spec):
    W, H = scene.size
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from scenes import masks
    _, tree, _ = masks(scene)
    out = []
    zones = spec["zones"]
    cats = [z[0] for z in zones]
    # spread the categories: cycle through the zones so every situation appears
    order = list(range(len(zones)))
    rng.shuffle(order)
    tries = 0
    while len(out) < spec["n"] and tries < 500:
        tries += 1
        z = zones[order[len(out) % len(order)]] if tries < 400 else rng.choice(zones)
        cat, x0, y0, x1, y1 = z
        x = rng.uniform(x0, x1) * W
        y = rng.uniform(y0, y1) * H
        if any(math.hypot(x - o["cx"], y - o["cy"]) < 260 for o in out):     # >= ~6 m apart
            continue
        if any(ix0 * W - 150 < x < ix1 * W + 150 and iy0 * H - 150 < y < iy1 * H + 150 for ix0, iy0, ix1, iy1 in spec["ignore"]):
            continue
        p = people[rng.randrange(len(people))]
        if rng.random() < 0.5:
            p = p.transpose(Image.FLIP_LEFT_RIGHT)
        p = p.rotate(rng.uniform(-25, 25), expand=True, resample=Image.BICUBIC) if cat not in ("lying",) else \
            p.rotate(rng.choice([-1, 1]) * rng.uniform(60, 120), expand=True, resample=Image.BICUBIC)
        bb = p.getbbox()
        p = p.crop(bb)
        pw, ph = p.size
        px, py = int(x - pw / 2), int(y - ph / 2)
        if px < 5 or py < 5 or px + pw > W - 5 or py + ph > H - 5:
            continue
        bgp = scene.crop((px - 40, py - 40, px + pw + 40, py + ph + 40))
        p = harmonise(p, bgp)
        al = np.asarray(p.split()[3], np.float32) / 255
        visible = al.copy()
        if cat in ("water", "swimming"):
            keep = rng.uniform(0.40, 0.55) if cat == "water" else rng.uniform(0.22, 0.32)
            cut = int(ph * keep)
            # the photo's own water colour behind the person
            wcol = np.asarray(scene.crop((px, py + ph // 2, px + pw, py + ph)).convert("RGB"), np.float32).reshape(-1, 3).mean(0)
            visible[cut:] = 0
            fade = np.clip((np.arange(ph) - (cut - 3)) / 4, 0, 1)[:, None]
            visible = visible * (1 - fade)
            alpha_img = Image.fromarray((visible * 255).astype(np.uint8))
            p.putalpha(alpha_img)
            # ripple ring around the waterline, in the water's own colour (lighter + darker band)
            d = ImageDraw.Draw(scene, "RGBA")
            cx_, cy_ = px + pw / 2, py + cut
            for k, (dl, op) in enumerate([(28, 55), (-18, 45), (20, 30)]):
                rx, ry = pw * (0.75 + 0.35 * k), max(4, pw * (0.28 + 0.12 * k))
                col = tuple(int(np.clip(c + dl, 0, 255)) for c in wcol) + (op,)
                d.ellipse([cx_ - rx, cy_ - ry, cx_ + rx, cy_ + ry], outline=col, width=2)
            scene.paste(p, (px, py), p)
        else:
            canopy = None
            if cat == "occluded":
                ty, tx = int(y) // 8, int(x) // 8
                nb = tree[max(0, ty - 10): ty + 11, max(0, tx - 10): tx + 11]
                if nb.size == 0 or not (0.35 <= nb.mean() <= 0.8):
                    continue                                # not at a tree line
                canopy = find_canopy(scene, tree, px, py, pw, ph)
                if canopy is None:
                    continue                                # no real canopy near this spot
            if cat in ("dry", "roof", "lying"):
                sh = Image.fromarray((al * 255 * 0.42).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.5))
                L = 0.55 * (ph if cat != "lying" else pw * 0.3)
                ox, oy = int(SHADOW[0] * L * 0.6), int(SHADOW[1] * L * 0.6)
                dark = Image.new("RGBA", p.size, (10, 12, 10, 255))
                dark.putalpha(sh)
                scene.paste(dark, (px + ox, py + oy), dark)
            scene.paste(p, (px, py), p)
            if cat == "occluded":
                # copy canopy from just beside the person back over 30-60 % of it
                frac = rng.uniform(0.3, 0.6)
                side = rng.choice([-1, 1])
                src = canopy
                # leafy, irregular cover: low-frequency noise thresholded to the wanted fraction,
                # biased toward one side so it reads as a branch reaching over the person
                nz = np.asarray(Image.fromarray(nrng_leaf(rng, 6, 6)).resize((pw, ph), Image.BICUBIC), np.float32) / 255
                ramp = np.linspace(-1, 1, pw)[None, :] * side + np.linspace(-1, 1, ph)[:, None] * rng.uniform(-0.5, 0.5)
                field = nz + 0.6 * ramp
                m = (field >= np.quantile(field, 1 - frac)).astype(np.float32)
                mi = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
                scene.paste(src, (px, py), mi)
                visible = visible * (1 - np.asarray(mi, np.float32) / 255)
        ys, xs = np.where(visible > 0.5)
        if len(xs) < 20:
            continue
        box = [px + xs.min(), py + ys.min(), px + xs.max() + 1, py + ys.max() + 1]
        out.append(dict(cat=cat, cx=x, cy=y, box=[float(v) for v in box],
                        vis_px=int((visible > 0.5).sum()), full_px=int((al > 0.5).sum())))
    return out


def flight(W, H, rng):
    """Two passes (top band left->right, bottom band right->left) with a turn between."""
    yA, yB = 0.28 * H, 0.72 * H
    # keep the rotated, scaled footprint (+/- 2.4 deg yaw, +3 % scale, jitter) inside the photo
    mx = 1.03 * (CAM_W / 2 * math.cos(0.042) + CAM_H / 2 * math.sin(0.042)) + 8
    my = 1.03 * (CAM_H / 2 * math.cos(0.042) + CAM_W / 2 * math.sin(0.042)) + 8
    xL, xR = mx, W - mx
    yA, yB = max(yA, my), min(yB, H - my)
    pts = []
    def leg(x0, y0, x1, y1, v):
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / v))
        for k in range(n):
            pts.append((x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n))
    leg(xL, yA, xR, yA, SPEED_PX)
    leg(xR, yA, xR, yB, SPEED_PX * 0.8)
    leg(xR, yB, xL, yB, SPEED_PX)
    ph1, ph2 = rng.uniform(0, 6), rng.uniform(0, 6)
    frames = []
    for k, (x, y) in enumerate(pts):
        t = k / FPS
        yaw = math.radians(1.8 * math.sin(0.35 * t + ph1) + 0.6 * math.sin(1.3 * t + ph2))
        scale = 1.0 + 0.03 * math.sin(0.25 * t + ph2)                    # 40 m +/- 1.2 m
        jx, jy = 2.0 * math.sin(2.1 * t + ph1), 2.0 * math.cos(1.7 * t + ph2)
        frames.append((x + jx, y + jy, yaw, scale))
    return frames


def affine(cx, cy, yaw, s):
    """Frame pixel (u, v) -> scene pixel, as PIL AFFINE coefficients, and the inverse map."""
    c, sn = math.cos(yaw) * s, math.sin(yaw) * s
    ou, ov = CAM_W / 2, CAM_H / 2
    a, b = c, -sn
    d, e = sn, c
    coeffs = (a, b, cx - a * ou - b * ov, d, e, cy - d * ou - e * ov)
    det = a * e - b * d
    inv = (e / det, -b / det, -d / det, a / det)

    def to_frame(x, y):
        x0, y0 = x - coeffs[2], y - coeffs[5]
        return inv[0] * x0 + inv[1] * y0, inv[2] * x0 + inv[3] * y0
    return coeffs, to_frame


def main(out_dir, seed=7):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    people = load_people()
    yy, xx = np.mgrid[0:CAM_H, 0:CAM_W]
    r2 = ((xx - CAM_W / 2) / (CAM_W / 2)) ** 2 + ((yy - CAM_H / 2) / (CAM_H / 2)) ** 2
    vign = (1 - 0.18 * r2 / 2)[..., None].astype(np.float32)
    tmp = os.path.join(out_dir, "flood_test_clean.tmp.mp4")
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{CAM_W}x{CAM_H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp],
                           stdin=subprocess.PIPE)
    labels, persons, fidx = [], [], 0
    scene_meta = []
    for sid, spec in SCENES.items():
        scene = Image.open(src_path(sid)).convert("RGB")
        placed = place(scene, people, rng, spec)
        pid0 = len(persons)
        for k, p in enumerate(placed):
            p.update(id=f"P{pid0 + k + 1:02d}", scene=sid)
            persons.append(p)
        scene.resize((1000, 750)).save(os.path.join(out_dir, f"scene_{sid}_preview.jpg"), quality=88)
        fl = flight(scene.width, scene.height, rng)
        expo_ph = rng.uniform(0, 6)
        f_start = fidx
        for k, (cx, cy, yaw, s) in enumerate(fl):
            coeffs, to_frame = affine(cx, cy, yaw, s)
            fr = scene.transform((CAM_W, CAM_H), Image.AFFINE, coeffs, resample=Image.BILINEAR)
            a = np.asarray(fr, np.float32)
            gain = 1.0 + 0.04 * math.sin(0.4 * k / FPS + expo_ph)
            a = a * vign * gain + nrng.normal(0, 2.2, a.shape).astype(np.float32)
            enc.stdin.write(np.clip(a, 0, 255).astype(np.uint8).tobytes())
            boxes = []
            for p in placed:
                x0, y0, x1, y1 = p["box"]
                cs = [to_frame(x, y) for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
                us, vs = [c[0] for c in cs], [c[1] for c in cs]
                bx = [min(us), min(vs), max(us), max(vs)]
                area = (bx[2] - bx[0]) * (bx[3] - bx[1])
                ix = max(0, min(bx[2], CAM_W) - max(bx[0], 0)) * max(0, min(bx[3], CAM_H) - max(bx[1], 0))
                if area > 0 and ix / area >= 0.5:
                    boxes.append([round(max(bx[0], 0), 1), round(max(bx[1], 0), 1),
                                  round(min(bx[2], CAM_W), 1), round(min(bx[3], CAM_H), 1), p["id"], p["cat"]])
            ign = []
            for ix0, iy0, ix1, iy1 in spec["ignore"]:
                cs = [to_frame(x * scene.width, y * scene.height) for x, y in ((ix0, iy0), (ix1, iy0), (ix0, iy1), (ix1, iy1))]
                us, vs = [c[0] for c in cs], [c[1] for c in cs]
                if max(us) > 0 and min(us) < CAM_W and max(vs) > 0 and min(vs) < CAM_H:
                    ign.append([round(min(us), 1), round(min(vs), 1), round(max(us), 1), round(max(vs), 1)])
            labels.append(dict(frame=fidx, t=round(fidx / FPS, 3), scene=sid, boxes=boxes, ignore=ign))
            fidx += 1
        scene_meta.append(dict(scene=sid, first_frame=f_start, last_frame=fidx - 1, people=len(placed)))
        print(f"scene {sid}: {len(placed)} people, {len(fl)} frames", flush=True)
    enc.stdin.close()
    enc.wait()
    os.replace(tmp, os.path.join(out_dir, "flood_test_clean.mp4"))
    json.dump(dict(fps=FPS, width=CAM_W, height=CAM_H, gsd_cm=2.25, altitude_m=40, scenes=scene_meta,
                   persons=persons, frames=labels,
                   sources=dict(backgrounds="FloodNet (Rahnemoonfar et al., IEEE Access 2021), DJI Mavic Pro, Hurricane Harvey",
                                people="segmented cut-outs from held-out VisDrone2019-DET-val test frames")),
              open(os.path.join(out_dir, "labels.json"), "w"))
    print("frames", fidx, "people", len(persons))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/claude/flood/out")
