"""Frame -> person detections, exactly as flown.

Two stages, matching the mission strategy:

  TiledDetector (scout, ~40 m): normalise the frame to the training GSD, cut
      the same overlapping 640 px tiles the training data used, run the
      model, merge across tile seams, report every box above the scout
      threshold (low, recall-first). Boxes come back in ORIGINAL frame
      pixels, ready for the flight software's pixel -> ground projection.

  ConfirmDetector (delivery quad, ~15 m): the same model on a frame taken
      from low altitude, shrunk to the training GSD (at 15 m a 2304-wide
      frame becomes ~860 px -- one or two tiles, fast even on a CPU). It
      answers "is there a person within R metres of where the scout said?"
      with a strict, precision-first threshold.

Scale matters: the model was trained on people at `train_gsd_cm`. Feeding it
frames at another GSD (another altitude) without rescaling costs recall, so
both stages take the frame's actual GSD -- the flight software knows the
height above ground -- and rescale first.
"""

import math
import time

from rakshak_ml.boxes import Detection, nms, tiles


def frame_gsd_cm(height_m, img_w, hfov_deg=66.0):
    """Nadir GSD in cm/px for a camera at `height_m` above flat ground."""
    return 100.0 * 2 * height_m * math.tan(math.radians(hfov_deg / 2)) / img_w


class TiledDetector:
    def __init__(self, backend, train_gsd_cm=2.25, tile=640, overlap=0.2,
                 conf=0.25, iou=0.5, seam_ios=0.6, max_scale=1.5, whole_frame=False):
        self.backend = backend
        self.train_gsd_cm = train_gsd_cm
        self.tile = tile
        self.overlap = overlap
        self.conf = conf
        self.iou = iou
        self.seam_ios = seam_ios
        self.max_scale = max_scale      # never upsample more than this
        # whole_frame: one inference over the whole (GSD-scaled) frame instead of
        # 640 px tiles. Same object scale, no seams, and on a CPU about half the
        # work (15 overlapping tiles cover 2x the pixels of a 2304 x 1296 frame).
        # Use it on the Pi 5 CPU; keep tiles for the Hailo, whose HEF is 640 x 640.
        self.whole_frame = whole_frame
        self.last_stats = {}

    def _scale_for(self, gsd_cm):
        if not gsd_cm:
            return 1.0
        return min(self.max_scale, gsd_cm / self.train_gsd_cm)

    def detect(self, frame, gsd_cm=None, conf=None):
        """BGR frame -> [Detection] in ORIGINAL frame pixels, conf >= threshold.

        gsd_cm: the frame's ground sample distance; None = already at the
        training GSD (e.g. evaluation frames written by prepare.py).
        conf: override the threshold (evaluation passes a low floor).
        """
        import cv2
        t0 = time.perf_counter()
        thr = self.conf if conf is None else conf
        s = self._scale_for(gsd_cm)
        img = frame
        if abs(s - 1.0) > 1e-3:
            img = cv2.resize(frame, (max(1, round(frame.shape[1] * s)),
                                     max(1, round(frame.shape[0] * s))),
                             interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        h, w = img.shape[:2]
        if self.whole_frame:
            rects = [(0, 0, w, h)]
            crops = [img]
            t1 = time.perf_counter()
            raw = self.backend.predict(crops, imgsz=(-(-h // 32) * 32, -(-w // 32) * 32))
        else:
            rects = tiles(w, h, self.tile, self.overlap)
            crops = [img[y0:y1, x0:x1] for (x0, y0, x1, y1) in rects]
            t1 = time.perf_counter()
            raw = self.backend.predict(crops)
        t2 = time.perf_counter()
        dets = []
        for ti, ((x0, y0, _, _), boxes) in enumerate(zip(rects, raw)):
            for bx0, by0, bx1, by1, c, k in boxes:
                if c < thr or k != 0:
                    continue
                dets.append(Detection(cx=(x0 + (bx0 + bx1) / 2) / s,
                                      cy=(y0 + (by0 + by1) / 2) / s,
                                      w=(bx1 - bx0) / s, h=(by1 - by0) / s,
                                      conf=c, cls=0, tile=ti))
        dets = nms(dets, self.iou, self.seam_ios)
        t3 = time.perf_counter()
        self.last_stats = dict(tiles=len(rects), scale=round(s, 4),
                               pre_ms=round((t1 - t0) * 1e3, 2),
                               infer_ms=round((t2 - t1) * 1e3, 2),
                               post_ms=round((t3 - t2) * 1e3, 2))
        return dets


class ConfirmDetector:
    """Delivery-drone check before a kit is released."""

    def __init__(self, tiled: TiledDetector, conf=0.5, radius_m=3.0):
        self.tiled = tiled
        self.conf = conf
        self.radius_m = radius_m

    def confirm(self, frame, gsd_cm, expected_px=None):
        """-> (confirmed: bool, best Detection or None).

        expected_px: (u, v) where the flight software projects the survivor
        track into THIS frame; None = anywhere in view. A person must be
        within `radius_m` of it (converted with the frame's GSD).
        """
        dets = self.tiled.detect(frame, gsd_cm=gsd_cm, conf=self.conf)
        if expected_px is not None:
            r_px = self.radius_m * 100.0 / gsd_cm
            u, v = expected_px
            dets = [d for d in dets if math.hypot(d.cx - u, d.cy - v) <= r_px]
        best = max(dets, key=lambda d: d.conf, default=None)
        return best is not None, best
