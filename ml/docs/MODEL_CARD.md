# Model card: rakshak_person

**Status: not yet trained on mission data.** Fill in this card from
`model_meta.json` and the evaluation reports once a model passes the gates
in `WORKFLOW.md`. Until then, the only results are the pipeline check in
`docs/results/visdrone_pipeline_check.md`.

| Field | Value |
| --- | --- |
| Version (bundle sha8) | |
| Date | |
| Base model | YOLO26n / YOLO26s (Ultralytics, COCO-pretrained) |
| Input | 640×640 tiles of 2304×1296 frames at 2.25 cm/px (40 m) |
| Output | one class, `person` (real or dummy, any pose) |
| Deployed as | Hailo-8 INT8 HEF (AI HAT+ 26 TOPS); ONNX for CPU |
| Training data | sources, frames, sessions (from `data/built/dataset_report.md`) |
| Test data | held-out sessions (names), frames, people |

## Results on the held-out flight

| Stage | Threshold | Recall | Precision | False alarms / ha |
| --- | --- | --- | --- | --- |
| Scout, PyTorch | | | | |
| Scout, INT8 on Hailo | | | | |
| Confirm, INT8 on Hailo | | | | |

| Recall by pose | Lying | Sitting | Standing | Dummy |
| --- | --- | --- | --- | --- |
| Scout, INT8 | | | | |

| On-device | Value |
| --- | --- |
| Frames/s, 2304×1296, 15 tiles | |
| SoC temperature after 30 min | |

## Intended use and limits

- Daylight, outdoors, camera looking straight down from 34–46 m (scout) or
  10–20 m (confirm, rescaled). Outside this range, recall is unknown.
- Built for the NIDAR RescueSwarm competition. **Not a certified
  search-and-rescue system.**
- Every detection is a *candidate*. The flight software confirms survivors
  with repeated sightings and the delivery drone's own check. A single
  detection must never trigger a drop.
- Known weak spots: fill in from the per-size and per-pose tables
  (typically people under 16 px, partly submerged people, and strong glare).
