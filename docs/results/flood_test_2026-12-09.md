# Flood test video, 9 Dec 2026

A 117 s, 2304 x 1296 flight over 8 real FloodNet flood photos (Hurricane Harvey, DJI Mavic Pro,
about 2 cm/px) with 65 real people cut out of held-out VisDrone test frames and placed standing,
on roofs, lying, waist-deep in water, swimming (head only) and half under trees. Exact labels for
every frame. Built and scored with the scripts in the rescue_brain repo (`flood_test/tools`).

Recall at most 3 false alarms per hectare, 587 frames at 5 fps:

| Model | AP | Recall | People seen 3x | Standing | Roof | In water | Swimming | Lying | Under trees |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| YOLO26n, 4 CPU epochs on 25 % VisDrone | 0.29 | 30 % | 35 % | 50 % | 76 % | 40 % | 0 % | 0 % | 1 % |
| HERIDAL YOLOv8s (github.com/asanaaa/People_detection) | 0.36 | 40 % | 56 % | 38 % | 7 % | 56 % | 27 % | 57 % | 25 % |
| SeaDronesSee YOLOv8s (github.com/anhtngc/SeaDronesSee_Object_Detection) | 0.50 | 40 % | 52 % | 36 % | 2 % | 70 % | 31 % | 49 % | 4 % |
| All three merged (study only) | 0.58 | 52 % | 63 % | 48 % | 35 % | 73 % | 44 % | 61 % | 22 % |

Through the flight stack (`rakshak_ml.runtime.service` -> UDP -> brain decoder, 3 fps, 640 px
tiles), our model: 32 % recall at 3.5 false alarms/ha (threshold 0.10).

What changed because of it:
* `configs/train.yaml`: `degrees: 180` (lying people at any angle; was 15 -> 0 % lying recall).
* `configs/datasets.yaml`: optional AFO, MOBDrone (people in water) and FloodNet negatives.
* `fetch.detect_sources`: multi-class YOLO zips keep only person-like class names (a boat or a
  buoy is never trained as a person); an images-only zip becomes hard negatives.
* `python -m rakshak_ml.video_frames`: cut any labelled video into test frames for `evaluate`.

Caveat: the people are city photos taken at an angle, pasted in. Use these numbers to compare
models and find weak situations, not as field accuracy. Neither third-party model has a licence:
testing only.
