"""Tiny frame engine: PIL drawing helpers + per-scene ffmpeg encoding."""

import math
import os
import subprocess
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30

BG = (14, 17, 22)
PANEL = (22, 27, 34)
PANEL2 = (28, 34, 43)
LINE = (48, 56, 68)
INK = (230, 237, 243)
INK2 = (157, 167, 179)
INK3 = (107, 118, 129)
ACC = (78, 168, 255)
OK = (63, 185, 80)
WARN = (210, 153, 34)
BAD = (248, 81, 73)
FOUND = (240, 136, 62)
PURPLE = (188, 140, 255)

FD = "/usr/share/fonts/opentype/inter/"


@lru_cache(None)
def font(size, weight="Regular", display=False):
    name = ("InterDisplay-" if display else "Inter-") + weight + ".otf"
    return ImageFont.truetype(FD + name, size)


@lru_cache(None)
def mono(size):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", size)


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    """Colour c1 faded toward c2 by (1 - t): t = 1 -> c1, t = 0 -> c2."""
    t = max(0.0, min(1.0, t))
    return tuple(int(round(c2[i] + (c1[i] - c2[i]) * t)) for i in range(3))


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def appear(t, start, dur=0.5):
    return ease((t - start) / dur) if dur > 0 else (1.0 if t >= start else 0.0)


def new_frame(color=BG):
    img = Image.new("RGB", (W, H), color)
    return img, ImageDraw.Draw(img)


def text(d, xy, s, size=28, weight="Regular", fill=INK, alpha=1.0, under=BG, anchor="la",
         display=False, f=None):
    if alpha <= 0.01:
        return
    d.text(xy, s, font=f or font(size, weight, display), fill=mix(fill, under, alpha), anchor=anchor)


def text_w(s, size=28, weight="Regular", display=False, f=None):
    return (f or font(size, weight, display)).getlength(s)


def wrap(s, width, size=28, weight="Regular", f=None):
    words, lines, cur = s.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if text_w(trial, size, weight, f=f) <= width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def para(d, xy, s, width, size=28, weight="Regular", fill=INK, alpha=1.0, under=BG, lh=1.35, f=None):
    x, y = xy
    for line in wrap(s, width, size, weight, f=f):
        text(d, (x, y), line, size, weight, fill, alpha, under, f=f)
        y += int(size * lh)
    return y


def rrect(d, box, r=14, fill=None, outline=None, width=2, alpha=1.0, under=BG):
    if alpha <= 0.01:
        return
    d.rounded_rectangle(box, r, fill=mix(fill, under, alpha) if fill else None,
                        outline=mix(outline, under, alpha) if outline else None, width=width)


def arrow(d, p0, p1, color=INK2, width=3, alpha=1.0, under=BG, head=14):
    if alpha <= 0.01:
        return
    c = mix(color, under, alpha)
    d.line([p0, p1], fill=c, width=width)
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    a1, a2 = ang + math.radians(150), ang - math.radians(150)
    d.polygon([p1, (p1[0] + head * math.cos(a1), p1[1] + head * math.sin(a1)),
               (p1[0] + head * math.cos(a2), p1[1] + head * math.sin(a2))], fill=c)


def chip(d, xy, s, color, size=20, alpha=1.0, under=BG, weight="SemiBold"):
    x, y = xy
    w = text_w(s, size, weight) + 24
    h = size + 16
    rrect(d, (x, y, x + w, y + h), r=h // 2, fill=mix(color, under, 0.18), outline=color,
          width=2, alpha=alpha, under=under)
    text(d, (x + 12, y + 7), s, size, weight, color, alpha, mix(color, under, 0.18))
    return x + w


def header(d, t, kicker, title, color=ACC):
    a = appear(t, 0.0, 0.6)
    text(d, (96, 64), kicker.upper(), 22, "SemiBold", color, a)
    text(d, (96, 98), title, 52, "Bold", INK, a, display=True)


def fade_scene(img, t, dur, fin=0.35, fout=0.35):
    """Dip to background at both ends (kept inside one file)."""
    k = min(1.0, t / fin if fin else 1.0, (dur - t) / fout if fout else 1.0)
    if k >= 1.0:
        return img
    return Image.blend(Image.new("RGB", (W, H), BG), img, max(0.0, k))


def footer(d, label="RakshakX · NIDAR RescueSwarm · drone brain v2 · 9 Dec 2026"):
    text(d, (96, H - 52), label, 18, "Regular", INK3)


def render_scene(path, dur, draw, fin=0.35, fout=0.35):
    tmp = path[:-4] + ".tmp.mp4"
    n = int(round(dur * FPS))
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset",
                          "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS), tmp],
                         stdin=subprocess.PIPE)
    for i in range(n):
        t = i / FPS
        img = draw(t)
        img = fade_scene(img, t, dur, fin, fout)
        p.stdin.write(img.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {path}")
    os.replace(tmp, path)
