# Pipeline check on real drone imagery (26 Nov 2026)

**What this is:** the whole AIML pipeline (build → train → evaluate → export
→ bundle → service → benchmark) run end to end on real drone frames:
VisDrone2019-DET-val, 548 frames from the Ultralytics GitHub mirror.
Config: `configs/examples/visdrone_pipeline_check.yaml`.

**What this is not:** a mission model. VisDrone is urban, oblique, mostly
standing people, at an unknown ground resolution. Training was 3 epochs on
15% of the tiles, on a 2-core CPU with no GPU. The numbers show the
pipeline works and where the difficulty is. They don't predict mission
performance.

## Data built

| Split | Units | People | Groups (video sequences) |
| --- | --- | --- | --- |
| Train | 2,242 tiles | 27,543 person labels | 71 |
| Val | 216 tiles + 36 full frames | 2,630 person labels | 2 |
| Test | 64 full frames, never tiled for training | 1,236 people | 3 |

The build took 17 s.

## Detection on the 64 held-out frames (full-frame, tiled, as flown)

| Model | Best possible recall (thr 0.05) | Recall at ≤ 1 false alarm / frame | Recall at ≤ 3 false alarms / frame |
| --- | --- | --- | --- |
| YOLO26n, COCO-pretrained, no fine-tuning | 51.1% | 24.7% | 34.7% |
| YOLO26n, 3 CPU epochs on 15% of tiles | 73.9% | 29.6% | 40.9% |

Recall of the COCO-pretrained model by person size, at its scout threshold:
**0% under 16 px**, 4.9% at 16–32 px, 35.8% at 32–64 px. A model that has
never seen people from the air misses almost all of them. Fine-tuning on
aerial data, and above all our own flights, isn't optional.

## Export and runtime

| Check | Result |
| --- | --- |
| ONNX export vs PyTorch, same 64 frames | Identical operating points (recall 12.1%, precision 97.4% at thr 0.55) |
| Bundle (`models/deploy` layout, checksum) | OK |
| Service replay, 8 frames, UDP + JSON-lines log | 13/13 messages received, 9 boxes, frames saved for relabelling |
| First-inference warm-up | 5.4 s without warm-up. The service now warms up before reporting `ok`. |

## Throughput, ONNX on a 2-core x86 CPU (not a Pi)

| Stage | Frame | Tiles | Frames/s | Gate (3 fps) |
| --- | --- | --- | --- | --- |
| Scout, 40 m | 2304×1296 | 15 | 0.88 | FAIL, so the scout needs the Hailo HAT |
| Confirm, 15 m (frame shrunk to 2.25 cm/px) | 2304×1296 | 2 | 6.11 | PASS |

At 74 ms per tile on CPU, the scout's 15 tiles can't reach 3 fps without
the accelerator. The confirm stage at 15 m needs only 2 tiles, so a
delivery quad **may not need a Hailo HAT at all**. Check this with
`python -m rakshak_ml.bench --gsd-cm 0.84` on a real Pi 5 before deciding.

## Reproduce

```bash
mkdir -p data/raw/visdrone && cd data/raw/visdrone
curl -LO https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip
unzip -q VisDrone2019-DET-val.zip && cd -
python -m rakshak_ml.data.prepare --config configs/examples/visdrone_pipeline_check.yaml --out data/built_visdrone_check
python -m rakshak_ml.evaluate --weights yolo26n.pt --frames data/built_visdrone_check/test_frames --out reports/baseline
python -m rakshak_ml.train --data data/built_visdrone_check/data.yaml --epochs 3 --fraction 0.15 --device cpu --name visdrone_smoke
python -m rakshak_ml.evaluate --weights runs/visdrone_smoke/weights/selected.pt --frames data/built_visdrone_check/test_frames --out reports/smoke
```
