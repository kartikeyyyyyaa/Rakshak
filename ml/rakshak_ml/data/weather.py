"""Weather and light effects for training tiles (offline augmentation in prepare.py).

The 11 Dec conditions sweep (rescue_brain: tools/flood_test/conditions_sweep.py; the same
frames of flood test video 1 under each condition) showed what the detector cannot take yet:

    condition     recall (4-epoch model, conf 0.15)   false alarms / frame
    clean         0.21                                 0.22
    motion blur   0.04  <- worst                       0.19
    haze          0.15                                 0.19
    rain          0.26                                 0.42  (streaks look like people)
    dusk + rain   0.13                                 0.42

So a share of the TRAIN tiles (`target.weather_aug`, default 0.25) gets one of these effects.
Labels do not change; val and test tiles are never touched. Each effect is chosen from a hash
of the tile name, so a rebuild gives the same dataset.
"""

import math

import cv2
import numpy as np

EFFECTS = ("blur", "haze", "rain", "low_light", "glare")


def _rng(key):
    import hashlib
    return np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[:12], 16))


def motion_blur(img, rng):
    k = int(rng.integers(5, 12)) | 1
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
    ker = cv2.warpAffine(ker, M, (k, k))
    ker /= max(float(ker.sum()), 1e-6)
    return cv2.filter2D(img, -1, ker)


def haze(img, rng):
    a = float(rng.uniform(0.18, 0.40))
    veil = np.full_like(img, int(rng.uniform(170, 215)))
    return cv2.addWeighted(img, 1 - a, veil, a, 0)


def rain(img, rng):
    h, w = img.shape[:2]
    lay = np.zeros((h, w), np.uint8)
    n = int(rng.integers(150, 450) * h * w / (640 * 640))
    slant = float(rng.uniform(-0.3, 0.3))
    for _ in range(n):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        L = rng.uniform(10, 30)
        cv2.line(lay, (int(x), int(y)), (int(x + slant * L), int(y + L)), int(rng.uniform(30, 90)), 1,
                 cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.multiply(img, (0.88, 0.88, 0.88, 0))
    return cv2.add(img, cv2.merge([lay, lay, lay]))


def low_light(img, rng):
    g = float(rng.uniform(1.3, 1.8))
    lut = np.clip(255 * (np.arange(256) / 255.0) ** g * rng.uniform(0.6, 0.85), 0, 255).astype(np.uint8)
    img = cv2.LUT(img, lut)
    img = cv2.multiply(img, (0.82, 0.95, 1.10, 0))         # BGR: warm evening light
    noise = rng.normal(0, rng.uniform(4, 9), img.shape)
    return np.clip(img.astype(np.int16) + noise.astype(np.int16), 0, 255).astype(np.uint8)


def glare(img, rng):
    h, w = img.shape[:2]
    gl = np.zeros((h, w), np.uint8)
    c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
    ax = (int(rng.uniform(0.08, 0.2) * w), int(rng.uniform(0.06, 0.15) * h))
    cv2.ellipse(gl, c, ax, float(rng.uniform(0, 180)), 0, 360, int(rng.uniform(80, 150)), -1)
    gl = cv2.GaussianBlur(gl, (0, 0), max(3.0, ax[0] / 3))
    return cv2.add(img, cv2.merge([gl, gl, gl]))


FUNCS = dict(blur=motion_blur, haze=haze, rain=rain, low_light=low_light, glare=glare)


def pick(key, share):
    """The effect for this tile, or None (deterministic from the tile name)."""
    r = _rng("weather|" + key)
    if share <= 0 or r.random() >= share:
        return None
    return EFFECTS[int(r.integers(0, len(EFFECTS)))]


def apply(img, effect, key):
    """img: BGR uint8 tile. Returns a new tile with `effect` applied."""
    return FUNCS[effect](img, _rng("fx|" + key))
