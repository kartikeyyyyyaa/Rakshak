# rakshak-ml: survivor detection for the RakshakX swarm

The AIML side of team RakshakX's NIDAR RescueSwarm entry. It covers
everything needed to turn drone camera frames into "there is a person
here" messages for the flight software: dataset building, training,
mission-level evaluation, export to the Raspberry Pi AI HAT+ (Hailo), and
the perception service that runs on each drone.

Calibration, pose, pixel → GPS projection, the survivor registry and every
flight decision belong to the aerospace/flight-software side. The boundary
is written down in **[docs/HANDOFF.md](docs/HANDOFF.md)**.

## How it works

```
 own flights + public sets
        │  rakshak_ml.data.prepare     rescale to flight GSD (2.25 cm/px @ 40 m),
        ▼                              cut the same 640 px tiles the drone uses,
 data/built/  (tiles, val/test frames, split by site + session, INT8 calib set)
        │  rakshak_ml.train            YOLO26n/s, keeps the checkpoint with the
        ▼                              best recall on full validation frames
 runs/<name>/weights/selected.pt
        │  rakshak_ml.evaluate         held-out flight, run exactly as flown:
        ▼                              recall by pose/size, false alarms per ha,
 reports/  thresholds.json             scout + confirm thresholds, PASS/FAIL gates
        │  rakshak_ml.export           ONNX (CPU) + Hailo-8 INT8 HEF, bundle
        ▼
 models/deploy/  ──►  Pi 5 + AI HAT+:  rakshak_ml.runtime.service
                      camera → tiles → model → seam-aware merge → UDP JSON
                      to the flight software (+ preview JPEG for the GCS)
```

Two stages, matching the mission strategy:

- **Scout** (40 m): recall-first threshold. Every candidate goes to the
  flight software, which needs repeated sightings before it calls a
  survivor confirmed.
- **Confirm** (delivery quad, ~15 m): the same model on a frame shrunk to the
  training scale (2 tiles). Its precision-first threshold decides whether a
  person is really there before a kit is released.

## Pi 5 without an AI HAT (our current hardware)

Our parts list has a Pi 5 with no accelerator. On its CPU, 15 tiles per frame run at about 0.9 fps, too slow
for a 10 m/s search. `configs/deploy.yaml` therefore sets `whole_frame: true`: the model runs once per frame
on an NCNN export at the full frame size (about 1.5 fps on the Pi 5, enough for ~14 m/s).

```bash
python -m rakshak_ml.export ncnn --weights runs/<name>/weights/selected.pt      # 1408 x 2496 by default
python -m rakshak_ml.bench --weights models/deploy/rakshak_person_ncnn_model --whole-frame --speed 10
```

The tiles path (and the Hailo HEF) stays for an AI HAT+. Details and test numbers: `../docs/HARDWARE_FIT.md`.

## Train on Google Colab (free GPU)

[**Open `notebooks/train_colab.ipynb` in Colab**](https://colab.research.google.com/github/kartikeyyyyyaa/Rakshak/blob/main/ml/notebooks/train_colab.ipynb).
It downloads the public datasets ([docs/DATASETS.md](docs/DATASETS.md)), trains, compares the
result with the off-the-shelf model on held-out frames, and pushes the model only if it is
better. It survives Colab disconnects. Setup: [docs/COLAB.md](docs/COLAB.md).
To fetch every dataset into your Google Drive first, one after another, run
[`notebooks/download_datasets.ipynb`](https://colab.research.google.com/github/kartikeyyyyyaa/Rakshak/blob/main/ml/notebooks/download_datasets.ipynb).

## Quick start (any machine)

```bash
pip install -e ".[train]"
python -m unittest discover -s tests -t .                   # 42 tests, no GPU needed
python -m rakshak_ml.data.prepare --config configs/datasets.yaml --out data/built
python -m rakshak_ml.train --config configs/train.yaml
python -m rakshak_ml.evaluate --weights runs/sar/weights/selected.pt --frames data/built/test_frames
```

The full step-by-step, with a gate at each step, is in
**[docs/WORKFLOW.md](docs/WORKFLOW.md)**.

## Status

| Piece | State |
| --- | --- |
| Dataset builder (YOLO, VOC, COCO, VisDrone; scale matching; flight-based splits) | ✅ done, tested |
| Training with mission-metric checkpoint selection | ✅ done, run end to end |
| Mission evaluator (recall by pose/size, false alarms per ha, thresholds, gates, error crops) | ✅ done, tested |
| ONNX export + deploy bundle | ✅ done, ONNX matches PyTorch exactly |
| Hailo HEF export | ✅ code done. Needs a Linux x86_64 machine with the Hailo DFC |
| Perception service (camera, UDP schema, status, preview, frame capture) | ✅ done, replay-tested. Pi camera path needs the hardware |
| On-device benchmark | ✅ done. Run on the Pi + HAT |
| Colab training notebook (public datasets, resume, compare, publish-if-better) | ✅ done, flow verified end to end on CPU with real VisDrone data |
| **Public-data model** | ⏳ run the Colab notebook (`public_v1`) |
| **Mission model** | ⏳ needs our own flight data. See [docs/DATA_COLLECTION.md](docs/DATA_COLLECTION.md) |

There is no mission model in `models/deploy/` yet, by design: a model
trained without our own flights would give false confidence. The pipeline
has been run end to end on 548 real drone frames
([results](docs/results/visdrone_pipeline_check.md)). The off-the-shelf
COCO model finds **0% of people under 16 px**, so fine-tuning on aerial
data is essential. A CPU alone runs the 40 m scout stage at 0.88 frames/s
(the HAT is needed). The 15 m confirm stage runs at 6 frames/s on CPU, so
the quads may not need a HAT.

### Flood test (9 Dec 2026)

On a realistic flood test video (real FloodNet flood photos, 65 placed people) the 4-epoch CPU
model finds 30 % of people; public rescue models trained on other data find 40 % each and 52 %
combined, each strong only where its own data was. Hence `degrees: 180` and the extra water /
negative sources. Details: [docs/results/flood_test_2026-12-09.md](docs/results/flood_test_2026-12-09.md).

## Demo: see what the detector sees

```bash
# held-out frames with labels: GREEN found, YELLOW missed, RED false alarm
python -m rakshak_ml.demo --weights yolo26n.pt --source data/built_visdrone_check/test_frames --out demo/baseline

# before vs after, side by side on the same frames
python -m rakshak_ml.demo --weights yolo26n.pt --compare runs/sar/weights/selected.pt \
    --source data/built/test_frames --out demo/before_after

# your own drone video or photos (no labels): boxes only
python -m rakshak_ml.demo --weights selected.pt --source flight.mp4 --height 40 --out demo/flight
```

Each run writes `demo.mp4` (H.264, plays in PowerPoint), `frames/` (one annotated still per
frame, for slides), `summary.png` (grid of the busiest frames) and `summary.json` (totals). A
strip of zoomed crops under every frame shows the small people, which are invisible in a
downscaled full frame.

![Before/after demo on real VisDrone frames](docs/results/demo/visdrone_before_after_summary.jpg)

*Real held-out VisDrone frames (urban, oblique: not our mission). Left: off-the-shelf COCO
model. Right: after only 3 CPU epochs on 15% of the data (a pipeline check, not our model).
Yellow boxes are people still missed.*

## Repo layout

```
configs/      datasets.yaml  train.yaml  eval.yaml  deploy.yaml  examples/
rakshak_ml/   boxes.py classes.py train.py evaluate.py compare.py demo.py export.py bench.py colab.py
              data/      formats.py prepare.py fetch.py download_all.py synthetic.py
              runtime/   backends.py detector.py sources.py service.py schema.py
deploy/       systemd unit for the Pi
notebooks/    download_datasets.ipynb  train_colab.ipynb
docs/         HANDOFF  WORKFLOW  COLAB  DATASETS  DATA_COLLECTION  ANNOTATION_GUIDE  MODEL_CARD  results/
tests/        unit + end-to-end tests (synthetic data, fake backends)
```

## Rules this follows (NIDAR RescueSwarm brief)

- All inference runs on the drone. No GSM, LTE, internet or cloud (§5).
- No human confirms detections: survivor tagging by the operator is manual
  intervention (§3). Thresholds and the confirm stage are fully automatic.
- Survivors may be real people or dummies (§1), so mannequins are a class
  in our annotations and in the gates.
- Daylight, outdoors (§7).
