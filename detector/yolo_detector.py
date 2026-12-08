"""YoloDetector -- Ultralytics YOLO26 wrapped to emit PixelDetection.

This is the real Phase 1 detector. It replaces `MockDetector` from Phase 0;
the difference is it consumes an image frame and returns pixel-space boxes,
which `brain/camera.py` then turns into world coordinates.

Ultralytics is imported lazily inside `_load`, so this module (and the whole
brain) still imports and runs on the Phase 0 mock even when ultralytics /
torch are not installed. Install them only on the machine that runs real
detection (see requirements.txt).

YOLO26 notes (confirmed from Ultralytics docs, Sep 2026):
  * weights: yolo26n/s/m/l/x.pt, in the standard `ultralytics` package
  * NMS-free end-to-end inference with nms=False
  * STAL label assignment improves small-object recall -- ideal here
"""

from dataclasses import dataclass

from detector.tiling import tiles, nms

# COCO class id 0 == "person"; a model fine-tuned on SAR data with a single
# "person" class also uses id 0, so this default holds either way.
PERSON_CLASS = 0


@dataclass
class PixelDetection:
    cx: float        # box centre, full-frame pixels
    cy: float
    w: float
    h: float
    conf: float
    cls: int = PERSON_CLASS
    tile: int = -1   # index of the tile it came from; -1 = whole frame


class YoloDetector:
    def __init__(self, weights="yolo26s.pt", conf=0.25, imgsz=640,
                 person_class=PERSON_CLASS, tile=True, tile_size=640,
                 overlap=0.2, device=None):
        self.weights = weights
        self.conf = conf
        self.imgsz = imgsz
        self.person_class = person_class
        self.tile = tile
        self.tile_size = tile_size
        self.overlap = overlap
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO   # lazy: only needed for real runs
            self._model = YOLO(self.weights)
        return self._model

    def predict(self, frame):
        """Detect people in one frame (an HxWx3 numpy/opencv image).

        Returns a list of PixelDetection in full-frame coordinates.
        """
        model = self._load()
        h, w = frame.shape[:2]
        out = []
        crops = (tiles(w, h, self.tile_size, self.overlap)
                 if self.tile else [(0, 0, w, h)])
        for ti, (x0, y0, x1, y1) in enumerate(crops):
            crop = frame[y0:y1, x0:x1]
            res = model.predict(crop, imgsz=self.imgsz, conf=self.conf,
                                nms=False, verbose=False,
                                device=self.device)[0]
            for b in res.boxes:
                cls = int(b.cls.item())
                if cls != self.person_class:
                    continue
                bx0, by0, bx1, by1 = (float(v) for v in b.xyxy[0].tolist())
                out.append(PixelDetection(
                    cx=x0 + (bx0 + bx1) / 2, cy=y0 + (by0 + by1) / 2,
                    w=bx1 - bx0, h=by1 - by0, conf=float(b.conf.item()),
                    cls=cls, tile=ti if self.tile else -1))
        # merge duplicates from overlapping tiles
        return nms(out, iou_thresh=0.5) if self.tile else out
