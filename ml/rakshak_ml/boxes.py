"""Boxes, tiling and seam-aware NMS -- shared by data prep, evaluation and the
on-drone runtime so all three cut frames exactly the same way.

A box is (x0, y0, x1, y1) in pixels, x right, y down.
"""

from dataclasses import dataclass, field


@dataclass
class Detection:
    """One detection in FULL-FRAME pixel coordinates.

    Field names match `PixelDetection` in the Rakshak brain
    (detector/yolo_detector.py), so detections can be handed over as-is.
    """
    cx: float
    cy: float
    w: float
    h: float
    conf: float
    cls: int = 0
    tile: int = -1          # source tile index, -1 = whole frame

    @property
    def box(self):
        return (self.cx - self.w / 2, self.cy - self.h / 2,
                self.cx + self.w / 2, self.cy + self.h / 2)

    def to_dict(self):
        return {"cx": round(self.cx, 2), "cy": round(self.cy, 2),
                "w": round(self.w, 2), "h": round(self.h, 2),
                "conf": round(self.conf, 4), "cls": self.cls, "tile": self.tile}


@dataclass
class GTBox:
    """A ground-truth box. `pose` is -1 when the source has no pose label."""
    x0: float
    y0: float
    x1: float
    y1: float
    pose: int = -1          # see rakshak_ml.classes
    extra: dict = field(default_factory=dict)

    @property
    def box(self):
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def long_side(self):
        return max(self.x1 - self.x0, self.y1 - self.y0)


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    inter = intersection(a, b)
    if inter <= 0:
        return 0.0
    return inter / (area(a) + area(b) - inter)


def ios(a, b):
    """Intersection over the smaller box's area."""
    inter = intersection(a, b)
    if inter <= 0:
        return 0.0
    small = min(area(a), area(b))
    return inter / small if small > 0 else 0.0


def tiles(w, h, tile=640, overlap=0.2):
    """List of (x0, y0, x1, y1) crops covering a w x h frame.

    Overlap keeps anyone straddling an edge whole in at least one tile; the
    last row/column is pushed flush to the far edge so nothing is missed.
    Identical to the Rakshak brain's detector/tiling.py.
    """
    if w <= tile and h <= tile:
        return [(0, 0, w, h)]
    step = max(1, int(tile * (1.0 - overlap)))
    xs = list(range(0, max(1, w - tile + 1), step)) or [0]
    ys = list(range(0, max(1, h - tile + 1), step)) or [0]
    if xs[-1] != max(0, w - tile):
        xs.append(max(0, w - tile))
    if ys[-1] != max(0, h - tile):
        ys.append(max(0, h - tile))
    return [(x0, y0, min(x0 + tile, w), min(y0 + tile, h)) for y0 in ys for x0 in xs]


def nms(dets, iou_thresh=0.5, seam_ios_thresh=0.6):
    """Greedy NMS, highest confidence first.

    Same person if IoU >= iou_thresh, OR the two boxes came from DIFFERENT
    tiles and the smaller lies mostly inside the larger (a person cut by a
    tile edge). Same-tile overlaps are left alone so two real people next to
    each other survive.
    """
    kept = []
    for d in sorted(dets, key=lambda x: x.conf, reverse=True):
        b = d.box
        dup = False
        for k in kept:
            kb = k.box
            if iou(b, kb) >= iou_thresh:
                dup = True
            elif (d.tile >= 0 and k.tile >= 0 and d.tile != k.tile
                  and ios(b, kb) >= seam_ios_thresh):
                dup = True
            if dup:
                break
        if not dup:
            kept.append(d)
    return kept
