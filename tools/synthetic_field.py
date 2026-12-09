"""Synthetic flood-field orthophoto + real-person sprites for the camera-in-the-loop test.

The ground is generated; the people are real photos cropped from held-out
VisDrone test frames (never used in training), pasted at the camera GSD.
"""
import json, math, os, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def _noise(h, w, rng, scales=((8, 1.0), (24, 0.5), (80, 0.25), (240, 0.12))):
    out = np.zeros((h, w), np.float32)
    for cells, amp in scales:
        g = rng.random((max(2, h * cells // max(h, w)), cells)).astype(np.float32)
        im = Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        out += amp * (np.asarray(im, np.float32) / 255.0)
    out -= out.min(); out /= out.max()
    return out

def make_field(side_m, ppm, seed=0, home=None):
    rng = np.random.default_rng(seed)
    n = int(side_m * ppm)
    wet = _noise(n, n, rng)
    tex = _noise(n, n, rng, ((60, 0.5), (300, 0.5), (900, 0.4)))
    grass = np.stack([60 + 40 * tex, 95 + 45 * tex, 40 + 25 * tex], -1)
    mud = np.stack([115 + 35 * tex, 98 + 30 * tex, 72 + 22 * tex], -1)
    water = np.stack([58 + 18 * tex, 78 + 18 * tex, 84 + 20 * tex], -1)
    img = np.where((wet > 0.62)[..., None], water, np.where((wet > 0.48)[..., None], mud, grass))
    edge = np.clip(1 - np.abs(wet - 0.62) / 0.02, 0, 1)[..., None]      # muddy shoreline
    img = img * (1 - 0.5 * edge) + mud * 0.5 * edge
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    r = random.Random(seed)
    # a dirt road, a few huts, trees
    y0 = int(n * r.uniform(0.25, 0.45))
    d.line([(0, y0), (n, y0 + int(n * 0.12))], fill=(150, 135, 110), width=int(4 * ppm))
    for _ in range(int(side_m * side_m / 900)):
        x, y = r.uniform(0, n), r.uniform(0, n)
        w_, h_ = r.uniform(4, 8) * ppm, r.uniform(3, 6) * ppm
        d.rectangle([x, y, x + w_, y + h_], fill=r.choice([(150, 70, 55), (120, 120, 125), (95, 105, 120)]))
        d.line([(x, y + h_ / 2), (x + w_, y + h_ / 2)], fill=(80, 80, 80), width=max(1, int(0.2 * ppm)))
    for _ in range(int(side_m * side_m / 250)):
        x, y = r.uniform(0, n), r.uniform(0, n)
        rad = r.uniform(1.5, 3.5) * ppm
        d.ellipse([x - rad + 0.4 * ppm, y - rad + 0.4 * ppm, x + rad + 0.4 * ppm, y + rad + 0.4 * ppm], fill=(35, 50, 30))
        d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=(r.randint(30, 55), r.randint(75, 100), r.randint(30, 45)))
    if home:
        hx, hy = home[0] * ppm, home[1] * ppm
        s = 1.83 * ppm
        d.rectangle([hx - s, hy - s, hx + s, hy + s], fill=(230, 230, 230))
        d.text((hx - 0.5 * ppm, hy - 0.8 * ppm), "H", fill=(200, 30, 30))
    return im.filter(ImageFilter.GaussianBlur(0.6))

def person_bank(frames_dir, min_h=26, max_n=80, seed=0):
    """Real people cropped from held-out VisDrone test frames (never trained on)."""
    idx = json.load(open(os.path.join(frames_dir, "index.json")))
    out = []
    for e in idx:
        im = Image.open(os.path.join(os.path.dirname(frames_dir), e["image"])).convert("RGB")
        bx = e["boxes"]
        for i, (x0, y0, x1, y1, _) in enumerate(bx):
            if y1 - y0 < min_h:
                continue
            # isolated people only (no other box overlapping the padded crop)
            px, py = (x1 - x0) * 0.35, (y1 - y0) * 0.2
            cx0, cy0, cx1, cy1 = x0 - px, y0 - py, x1 + px, y1 + py
            if any(j != i and not (b[2] < cx0 or b[0] > cx1 or b[3] < cy0 or b[1] > cy1) for j, b in enumerate(bx)):
                continue
            out.append(im.crop((int(cx0), int(cy0), int(cx1), int(cy1))))
    random.Random(seed).shuffle(out)
    return out[:max_n]

def paste_person(field, crop, x_m, y_m, ppm, rng, length_m=1.75):
    h = crop.height
    scale = length_m * ppm / (h * 0.75)
    c = crop.resize((max(4, int(crop.width * scale)), max(4, int(crop.height * scale))), Image.LANCZOS)
    mask = Image.new("L", c.size, 0)
    md = ImageDraw.Draw(mask)
    md.ellipse([c.width * 0.12, c.height * 0.06, c.width * 0.88, c.height * 0.94], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(max(1, c.width * 0.08)))
    ang = rng.uniform(0, 360)
    c = c.rotate(ang, expand=True, resample=Image.BICUBIC)
    mask = mask.rotate(ang, expand=True, resample=Image.BICUBIC)
    field.paste(c, (int(x_m * ppm - c.width / 2), int(y_m * ppm - c.height / 2)), mask)

def paste_decoy(field, x_m, y_m, ppm, rng, kind):
    d = ImageDraw.Draw(field)
    cx, cy = x_m * ppm, y_m * ppm
    if kind == 0:          # blue tarp
        w, h = 2.2 * ppm, 1.4 * ppm
        d.polygon([(cx - w/2, cy - h/2), (cx + w/2, cy - h/2 + 3), (cx + w/2 - 4, cy + h/2), (cx - w/2 + 2, cy + h/2)], fill=(40, 90, 170))
    elif kind == 1:        # log
        d.line([(cx - 1.2 * ppm, cy - 0.3 * ppm), (cx + 1.2 * ppm, cy + 0.3 * ppm)], fill=(90, 60, 35), width=int(0.35 * ppm))
    else:                  # clothes pile / debris
        for _ in range(6):
            rx, ry = rng.uniform(-0.6, 0.6) * ppm, rng.uniform(-0.6, 0.6) * ppm
            d.ellipse([cx + rx - 5, cy + ry - 4, cx + rx + 5, cy + ry + 4], fill=rng.choice([(180, 40, 40), (220, 210, 200), (60, 60, 70)]))
