"""Inference backends: one interface for PyTorch, ONNX and Hailo models.

Every backend takes a list of BGR tiles (H x W x 3 uint8, at most `imgsz`
on a side) and returns, per tile, a list of (x0, y0, x1, y1, conf, cls) in
that tile's pixels.

UltralyticsBackend loads whatever `ultralytics.YOLO` can load:
  * best.pt                       -- laptop / GPU, training machine
  * best.onnx                     -- any CPU
  * best_ncnn_model/ (directory)  -- Raspberry Pi 5 CPU (fastest CPU format on ARM);
                                     export at the whole-frame size, see export.py
  * best_hailo_model/ (directory) -- Raspberry Pi 5 + AI HAT+ (needs hailo-all)
For a Hailo export point it at the DIRECTORY (HEF + metadata.yaml together).
"""

from pathlib import Path


class Backend:
    name = "base"

    def predict(self, tiles, imgsz=None):
        raise NotImplementedError


class UltralyticsBackend(Backend):
    def __init__(self, weights, imgsz=640, conf_floor=0.05, device=None, batch=None):
        from ultralytics import YOLO
        self.weights = str(weights)
        self.model = YOLO(self.weights, task="detect")
        self.imgsz = imgsz
        self.conf_floor = conf_floor
        self.device = device
        p = Path(self.weights)
        # exported models are compiled for batch 1; PyTorch can batch tiles
        self.batch = batch or (16 if p.suffix == ".pt" else 1)
        self.name = ("hailo" if p.is_dir() and "hailo" in p.name
                     else "ncnn" if p.is_dir() and "ncnn" in p.name
                     else p.suffix.lstrip(".") or "model")
        # an NCNN / Hailo export has a fixed input size: read it from metadata.yaml
        self.fixed_imgsz = None
        meta = p / "metadata.yaml" if p.is_dir() else None
        if meta is not None and meta.exists():
            import yaml
            sz = (yaml.safe_load(meta.read_text()) or {}).get("imgsz")
            if sz:
                self.fixed_imgsz = tuple(sz) if isinstance(sz, (list, tuple)) else (sz, sz)

    def predict(self, tiles, imgsz=None):
        """imgsz: (h, w) for a whole-frame call; an exported model with a fixed
        input uses its own size (the frame is letterboxed into it)."""
        size = self.fixed_imgsz or imgsz or self.imgsz
        out = []
        for i in range(0, len(tiles), self.batch):
            chunk = tiles[i:i + self.batch]
            res = self.model.predict(chunk, imgsz=size, conf=self.conf_floor,
                                     device=self.device, verbose=False)
            for r in res:
                dets = []
                if r.boxes is not None and len(r.boxes):
                    xyxy = r.boxes.xyxy.cpu().numpy()
                    conf = r.boxes.conf.cpu().numpy()
                    cls = r.boxes.cls.cpu().numpy()
                    for (x0, y0, x1, y1), c, k in zip(xyxy, conf, cls):
                        dets.append((float(x0), float(y0), float(x1), float(y1),
                                     float(c), int(k)))
                out.append(dets)
        return out


class FakeBackend(Backend):
    """Test double: `fn(tile) -> [(x0, y0, x1, y1, conf, cls)]`."""
    name = "fake"

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def predict(self, tiles, imgsz=None):
        self.calls += len(tiles)
        return [self.fn(t) for t in tiles]


def load_backend(weights, **kw):
    return UltralyticsBackend(weights, **kw)
