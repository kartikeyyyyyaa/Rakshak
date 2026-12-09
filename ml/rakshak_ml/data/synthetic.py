"""Synthetic aerial frames for tests and CI -- NOT training data.

Draws person-sized blobs (lying: long thin, standing-from-above: small round)
on textured "flood" backgrounds at a chosen GSD, in our own YOLO annotation
scheme. It exists so the whole pipeline (prepare -> train -> evaluate ->
export -> runtime) can be exercised end to end without real data. A model
trained on it learns nothing useful about real people.

    python -m rakshak_ml.data.synthetic --out data/synthetic --sessions 4 --frames 6
"""

import argparse
import math
import random
from pathlib import Path

from rakshak_ml.classes import LYING, STANDING, SITTING, DUMMY


def _frame(rng, w, h, gsd_cm, n_people):
    import numpy as np
    import cv2
    # water/mud background with low-frequency texture and debris
    base = np.array([rng.randint(60, 110), rng.randint(80, 120), rng.randint(70, 110)],
                    dtype=np.float32)
    noise = cv2.resize(np.random.default_rng(rng.randint(0, 1 << 30))
                       .normal(0, 18, (h // 16 + 1, w // 16 + 1, 3)).astype(np.float32),
                       (w, h), interpolation=cv2.INTER_CUBIC)
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    for _ in range(rng.randint(5, 15)):          # debris: decoys that are not people
        x, y = rng.randint(0, w - 1), rng.randint(0, h - 1)
        s = rng.randint(4, 30)
        cv2.rectangle(img, (x, y), (x + s, y + s // 2),
                      tuple(int(c) for c in np.array([rng.randint(30, 200)] * 3)), -1)
    labels = []
    px_per_m = 100.0 / gsd_cm
    for _ in range(n_people):
        pose = rng.choice([LYING, LYING, SITTING, STANDING, DUMMY])
        if pose in (LYING, DUMMY):
            L, W = 1.7 * px_per_m, 0.45 * px_per_m
        elif pose == SITTING:
            L, W = 0.9 * px_per_m, 0.6 * px_per_m
        else:
            L, W = 0.5 * px_per_m, 0.35 * px_per_m
        ang = rng.uniform(0, math.pi)
        cx, cy = rng.uniform(L, w - L), rng.uniform(L, h - L)
        colour = tuple(rng.randint(150, 255) if i == rng.randint(0, 2) else rng.randint(20, 90)
                       for i in range(3))
        rect = ((cx, cy), (L, W), math.degrees(ang))
        pts = cv2.boxPoints(rect).astype("int32")
        cv2.fillConvexPoly(img, pts, colour)
        cv2.circle(img, (int(cx + math.cos(ang) * L / 2), int(cy + math.sin(ang) * L / 2)),
                   max(2, int(0.12 * px_per_m)), (60, 90, 170), -1)       # head
        x0, y0 = pts[:, 0].min(), pts[:, 1].min()
        x1, y1 = pts[:, 0].max(), pts[:, 1].max()
        labels.append((pose, (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h))
    return img, labels


def generate(out, sessions=4, frames=6, w=2304, h=1296, gsd_cm=2.25, seed=0, people=(2, 6)):
    """Write <out>/images/site<i>/sess<j>/*.jpg + matching labels/."""
    import cv2
    rng = random.Random(seed)
    out = Path(out)
    for s in range(sessions):
        site, sess = f"site{s // 2}", f"sess{s}"
        for f in range(frames):
            img, labels = _frame(rng, w, h, gsd_cm, rng.randint(*people))
            ip = out / "images" / site / sess / f"f{f:03d}.jpg"
            lp = out / "labels" / site / sess / f"f{f:03d}.txt"
            ip.parent.mkdir(parents=True, exist_ok=True)
            lp.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(ip), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            lp.write_text("".join(f"{c} {a:.6f} {b:.6f} {d:.6f} {e:.6f}\n"
                                  for c, a, b, d, e in labels))
    return out


def main():
    ap = argparse.ArgumentParser(description="Synthetic aerial frames for tests/CI")
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(generate(a.out, a.sessions, a.frames, seed=a.seed))


if __name__ == "__main__":
    main()
