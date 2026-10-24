"""Overlapping-tile inference helper.

A survivor at 50 m altitude is ~50 px tall in a 1920-wide frame. Running a
detector on the whole frame downscaled to 640 px throws that detail away.
So we slice the frame into overlapping tiles, detect in each, map the boxes
back to full-frame coordinates, and merge duplicates in the overlaps with
NMS. This is the single biggest accuracy lever for small aerial targets and
needs no change to the model.

Pure-Python NMS so this file has no heavy dependencies; the detector wraps
it around Ultralytics.
"""


def tiles(w, h, tile=640, overlap=0.2):
    """Yield (x0, y0, x1, y1) crops covering a w x h frame.

    Overlap (0..1) keeps a survivor that straddles a tile edge whole in at
    least one tile. The last row/column is pushed flush to the far edge so
    nothing is missed.
    """
    if w <= tile and h <= tile:
        yield (0, 0, w, h)
        return
    step = max(1, int(tile * (1.0 - overlap)))
    xs = list(range(0, max(1, w - tile + 1), step)) or [0]
    ys = list(range(0, max(1, h - tile + 1), step)) or [0]
    if xs[-1] != w - tile:
        xs.append(max(0, w - tile))
    if ys[-1] != h - tile:
        ys.append(max(0, h - tile))
    for y0 in ys:
        for x0 in xs:
            yield (x0, y0, min(x0 + tile, w), min(y0 + tile, h))


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    return inter / (area_a + area_b - inter)


def nms(dets, iou_thresh=0.5):
    """Greedy NMS over a list of PixelDetection. Highest confidence wins."""
    kept = []
    for d in sorted(dets, key=lambda x: x.conf, reverse=True):
        box = (d.cx - d.w / 2, d.cy - d.h / 2, d.cx + d.w / 2, d.cy + d.h / 2)
        if all(_iou(box, (k.cx - k.w / 2, k.cy - k.h / 2,
                          k.cx + k.w / 2, k.cy + k.h / 2)) < iou_thresh
               for k in kept):
            kept.append(d)
    return kept
