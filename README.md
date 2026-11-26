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

## Train on Google Colab (free GPU)

[**Open `notebooks/train_colab.ipynb` in Colab**](https://colab.research.google.com/github/d-suyash/rakshak-ml/blob/main/notebooks/train_colab.ipynb).
It downloads the public datasets ([docs/DATASETS.md](docs/DATASETS.md)), trains, compares the
result with the off-the-shelf model on held-out frames, and pushes the model only if it is
better. It survives Colab disconnects. Setup: [docs/COLAB.md](docs/COLAB.md).

## Quick start (any machine)

```bash
pip install -e ".[train]"
python -m unittest discover -s tests -t .                   # 31 tests, no GPU needed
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

## Repo layout

```
configs/      datasets.yaml  train.yaml  eval.yaml  deploy.yaml  examples/
rakshak_ml/   boxes.py classes.py train.py evaluate.py compare.py export.py bench.py colab.py
              data/      formats.py prepare.py fetch.py synthetic.py
              runtime/   backends.py detector.py sources.py service.py schema.py
deploy/       systemd unit for the Pi
notebooks/    train_colab.ipynb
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
