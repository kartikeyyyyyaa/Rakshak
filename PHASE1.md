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
- **`detector/tiling.py`** — overlapping-tile slicing + pure-Python NMS merge,
  with a cross-tile intersection-over-smaller rule so a person cut by a tile
  edge is not counted twice.
- **`brain/camera.py`** — pinhole projection with the full camera mount and
  airframe attitude (roll, pitch, heading): a pixel box + the drone's pose at
  exposure time becomes a world coordinate with a linearised 2x2 covariance.
  Rays too close to the horizon are rejected.
- **`flight/pose_buffer.py`** — timestamped pose history from MAVLink
  ATTITUDE + position; `pose_at(t)` interpolates the pose at a frame's
  exposure time and refuses to guess across telemetry gaps.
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

## Deployment precision: INT8 on the Hailo

The scout's AI HAT+ (Hailo-8 / Hailo-8L) only runs compiled INT8 models, so
FP16 is not an option on the drone. Plan for INT8 and measure its cost
instead of assuming it:

1. Export on a Linux x86_64 machine (the Hailo Dataflow Compiler does not
   run on the Pi):
   `yolo export model=best.pt format=hailo name=hailo8 imgsz=640 data=calib.yaml`
   (`name=hailo8l` for the 13 TOPS board).
2. Calibrate with 1,024+ tiles from OUR flights (same altitude, light and
   terrain), not COCO -- out-of-domain calibration costs accuracy.
3. Compare recall on the held-out flight before and after export. Gate:
   no more than 3 points of recall lost. Quantisation shifts scores down
   slightly, so re-pick the confidence threshold on the INT8 model.
