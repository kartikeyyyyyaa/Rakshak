# Phase 1 — Real perception

Phase 0 flew the whole mission on a **mock** detector that read the simulator's
ground truth. Phase 1 replaces it with a **real** detector — YOLO26 running on
actual image frames — behind the exact same seam, so nothing downstream
changes. Coverage, allocation, the executor and the safety supervisor are
untouched.

## The pipeline

```
camera frame ─▶ YoloDetector (tiled) ─▶ PixelDetection ─▶ CameraModel ─▶ world Fix ─▶ SurvivorRegistry
   detector/yolo_detector.py            detector/         brain/camera.py         brain/registry.py
                                         tiling.py
```

- **`detector/yolo_detector.py`** — Ultralytics YOLO26 wrapper. Slices big
  frames into overlapping tiles (small targets survive), returns pixel boxes.
  Ultralytics is imported lazily, so the Phase 0 sim still runs with it not
  installed.
- **`detector/tiling.py`** — overlapping-tile slicing + pure-Python NMS merge.
- **`brain/camera.py`** — nadir pinhole projection: a pixel box + the drone's
  pose becomes a world coordinate with an uncertainty estimate.
- **`detector/adapter.py`** — `RealPerception`, the drop-in replacement for
  `MockDetector`; folds Fixes into the same registry.

## Prove it works, in three steps

**1. The seam — no install needed** (already verified):
```
python3 bridge_demo.py
```
Fakes YOLO outputs, projects them through the real camera + registry, and
shows a double sighting fusing into one survivor.

**2. Real detection on images** — `pip install -r requirements.txt` first:
```
python3 detect_image.py path/to/aerial_photo.jpg
```
Uses pretrained YOLO26 (COCO "person"). You get real boxes on real aerial
photos immediately — before any training — which confirms the whole detector
path end to end.

**3. Fine-tune on SAR data** (GPU or Colab/Kaggle):
```
cd train
python train_detector.py            # see train/DATASET.md to get the data
```
Then point step 2 (and the brain) at `runs/detect/sar/weights/best.pt`.

## Status

- [x] Detector wrapper + tiled inference
- [x] Camera projection + covariance
- [x] Adapter into the registry (seam proven by `bridge_demo.py`)
- [x] Training script tuned for aerial prone humans
- [x] Dataset guide (`train/DATASET.md`)
- [ ] **You:** get a dataset, run `train_detector.py`, drop `best.pt` in
- [ ] Next: feed real drone/video frames through `RealPerception` live

## Why FP16, not INT8

Keep the model in FP16. On small human targets, INT8 quantisation costs
~10-20% recall while FP16 is within a rounding error of full precision — and
your compute budget is tiny compared to your battery, so there is nothing to
save by quantising. Recall is the whole game in SAR.
