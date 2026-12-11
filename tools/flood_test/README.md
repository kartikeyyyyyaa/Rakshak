# Flood test video kit (RakshakX, 9 Dec 2026)

A 2-minute (117 s) drone flight over real flood scenes with 65 people placed in them, plus the exact position
of every person in every frame, so any detector can be scored on it.

## Files

| File | What it is |
| --- | --- |
| `flood_test_clean.mp4` | The test video: 2304 x 1296 (our camera mode), 30 fps, 117 s, no overlays. Feed this to the model. |
| `labels.json` | Ground truth: every frame's person boxes `[x0, y0, x1, y1, person_id, situation]` and `ignore` boxes. |
| `tools/make_test_frames.py` | Cuts every 6th frame (5 fps) into JPGs + `index.json` in rakshak-ml's format, for `rakshak_ml.evaluate`. |
| `flood_test_results.mp4` | The fine-tuned model running on the video: green found, yellow missed, red false alarm. |
| `eval/metrics_*.json` | Scores per model. `eval/preds_*.json` = every detection. |
| `scene_*_preview.jpg` | The 8 composited scenes. |
| `tools/` | The scripts that made and scored it (`compose.py`, `evaluate_video.py`, `people.py`, `scenes.py`, `render_results.py`). They expect the FloodNet photos and cut-outs at the paths at the top of each file. |

## How it was made

* **Ground:** 8 real nadir drone photos from FloodNet (Rahnemoonfar et al., IEEE Access 2021): DJI Mavic Pro
  after Hurricane Harvey, 4000 x 3000 px, about 2 cm/px, close to our 2.25 cm/px at 40 m, so they are
  used at native scale.
* **People:** 86 people cut out with an instance-segmentation model (YOLO26l-seg) from the 64 held-out
  VisDrone test frames that our fine-tuned model never saw in training. They are already at 2.25 cm/px.
  65 are placed in six situations: standing on dry ground, on a roof, lying down, waist-deep in water, only
  head above water, and half hidden under tree canopy. Brightness and colour are matched to the spot, shadows
  are added on dry ground, and ripple rings in the water's own colour where they are in water.
* **Camera:** two passes per scene at 8 m/s, slow yaw wobble (about 2 degrees), height breathing (+/- 3 %), small
  jitter, exposure drift, vignette, sensor noise, then H.264. The model is scored on the decoded frames.
* `ignore` boxes cover two real dark objects in the photos (we cannot tell if they are people); a detection
  there is not counted as right or wrong.

## How to score a model

```
python3 tools/evaluate_video.py --video flood_test_clean.mp4 --labels labels.json \
    --weights selected.pt --name mymodel --step 6 --out eval
python3 tools/make_test_frames.py --video flood_test_clean.mp4 --labels labels.json --out test_frames
python -m rakshak_ml.evaluate --weights selected.pt --frames test_frames --out eval_rakshak
```

A detection is a hit when its centre is inside the person's (10 % padded) box or IoU >= 0.3: for the brain
what matters is a geotag on the person, not a tight box.

## What this can and cannot tell you

It is the closest thing to a flood flight we can make without flying one, and it is good for comparing
models and thresholds and for finding the hard situations. It is not proof of field accuracy: the people are
photos taken from an angle in a city, pasted in; real survivors (or NIDAR dummies) seen from straight above at
40 m look different. Only labelled footage from our own 40 m flights gives the number to trust.

## Results, 9 Dec 2026 (587 frames scored at 5 fps, 1,210 person boxes, 65 people)

| | Stock YOLO26n (COCO) | Fine-tuned YOLO26n (4 CPU epochs, 25 % VisDrone) |
| --- | --- | --- |
| Average precision | 0.23 | **0.29** |
| Recall per frame @ 0.10 (scout) | 18 % | **30 %** |
| Precision @ 0.10 | **97 %** | 64 % |
| False alarms per ha @ 0.10 | **0.1** | 2.3 |
| People seen >= 3 times (brain needs 3) | 32 % | **36 %** |

Recall by situation (fine-tuned @ 0.10): on a roof 76 %, standing on dry ground 50 %, waist-deep in water 40 %,
half under trees 1 %, lying down 0 %, only head above water 0 %.

Official check with rakshak-ml's own evaluator (`python -m rakshak_ml.evaluate`, tiled 640 px like the drone,
report in `eval/rakshak_ml_official/report.md`): scout threshold 0.15 -> **29.3 % recall at 2.07 false alarms per ha**.
Gate `recall_overall >= 90 %`: **FAIL**. Gate `fp_per_ha <= 3`: PASS. People smaller than 16 px (mostly swimmers):
2 % recall. The 200 missed people and the false alarms are saved as crops in `eval/rakshak_ml_official/misses/`
and `false_alarms/` -- label those first in the next round.

### What to fix, in order

1. **Train the real model.** The 4-epoch CPU run was a smoke test. Run the full rakshak-ml recipe on Colab
   (GPU, VisDrone-train + SARD + HERIDAL + TinyPerson already in `configs/datasets.yaml`).
2. **Lying people (0 %).** `configs/train.yaml` has `degrees: 15`; from straight above a person can lie at any
   angle, so use `degrees: 180` (flipud is already on).
3. **People in water (0-40 %).** Add swimmer / floating-person data: AFO (Aerial dataset of Floating Objects,
   ~40k labels, CC BY-NC-SA) and MOBDrone (people in water filmed from 10-60 m).
4. **Under trees (1 %).** Hard for any camera; at least make sure SARD/HERIDAL tiles with partial occlusion are in
   the mix, and plan the search for low passes along tree lines.
5. **Our own data.** Film team members (standing, sitting, lying, in a pond or tank) at 40 m and 15 m, label 200+
   frames into `own_40m` / `own_15m`. That is also the only test whose number we can quote with confidence.
6. Re-run this video after every training run: the numbers above are the baseline to beat.

## Pretrained rescue models (added 9 Dec, afternoon)

Two public YOLOv8s checkpoints found on GitHub, scored on this video with the same scorer
(at most 3 false alarms per ha):

| Model | AP | Recall | People seen 3x | In water | Swimming | Lying | Under trees |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ours, YOLO26n 4 CPU epochs | 0.29 | 30 % | 35 % | 40 % | 0 % | 0 % | 1 % |
| HERIDAL YOLOv8s (github.com/asanaaa/People_detection) | 0.36 | 40 % | 56 % | 56 % | 27 % | 57 % | 25 % |
| SeaDronesSee YOLOv8s (github.com/anhtngc/SeaDronesSee_Object_Detection, class `swimmer`) | 0.50 | 40 % | 52 % | 70 % | 31 % | 49 % | 4 % |
| All three merged (study only) | 0.58 | 52 % | 63 % | 73 % | 44 % | 61 % | 22 % |

`pretrained_models_comparison.mp4` shows the table and the merged models running on the video.

**Safety:** a .pt file is a pickle and can run code when loaded. `tools/scan_pickle.py` lists what a
checkpoint would import (both: only standard YOLOv8 layers), `tools/safe_load.py` loads it with
PyTorch's restricted loader (`weights_only=True`) and `tools/make_ckpt.py` rebuilds a clean checkpoint.
Neither repo has a licence: use these weights for testing, not for the competition model.

**Plan:** train one YOLO26 on the datasets behind these models -- rakshak-ml's `notebooks/train_colab.ipynb`
already selects VisDrone + HERIDAL + SeaDronesSee + KIOS by default -- with `degrees: 180` in
`configs/train.yaml`, then re-score here and with `rescue_brain/tools/video_bench.py`.

## In this repo

Scripts, labels and results live here (`tools/flood_test/`). The rendered videos are too large for
GitHub (`flood_test_clean.mp4` 79 MB, results videos 50 MB). They stay in the team's shared
`rakshax/flood_test/` folder. `run_all.sh` rebuilds the clean video from FloodNet and VisDrone.
Third-party detector weights are never committed: they have no licence and are for testing only.

## Test video 2 and the conditions sweep (11 Dec 2026)

* `compose_hard.py`: the same scenes and cut-outs, new placements (seed 21), one condition per scene
  (34 m, haze, rain, evening, glare, motion blur, 46 m, dusk + rain) -> `flood_test_hard.mp4` + `labels.json`.
* `conditions_sweep.py`: 375 frames of test video 1, repeated under 7 conditions with the same boxes,
  so the condition is the only change.

Both are scored with `evaluate_video.py` exactly like video 1. Results and the training change they led
to (weather augmentation in `ml/rakshak_ml/data/weather.py`): `evidence/test_video2_2026-12-11/README.md`.
